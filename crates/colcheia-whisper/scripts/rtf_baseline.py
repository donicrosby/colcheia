"""Persistent CTranslate2 timing service for the guarded RTF runner.

``serve`` times ``WhisperModel.encode`` — the encoder line.
``serve --decode greedy`` times ``ctranslate2.models.Whisper.generate`` with
``beam_size=1`` (greedy search) on the same mel — the decoder line. The prompt
is the same forced prefix the candidate primes its decode with: the tokenizer's
``sot_sequence`` (start-of-transcript, language, task) followed by the
no-timestamps token (``faster_whisper.tokenizer.Tokenizer``).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import ctranslate2
import faster_whisper
import numpy as np
import torch
from faster_whisper.tokenizer import Tokenizer

GOLDEN = Path(os.environ.get("WHISPER_GOLDEN_INPUT", "/repo/golden/mel_input_f16.npy"))
MODEL_ROOT = Path(
    "/models/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots"
)

# The greedy decode contract, matching the candidate (spec §8.1).
BEAM_SIZE = 1
MAX_LENGTH = 448


def emit(**fields):
    print(json.dumps(fields, sort_keys=True), flush=True)


def load_model():
    snapshots = sorted(path for path in MODEL_ROOT.iterdir() if path.is_dir())
    if len(snapshots) != 1:
        raise RuntimeError(f"expected one model snapshot, found {len(snapshots)}")
    model = faster_whisper.WhisperModel(
        str(snapshots[0]),
        device="cuda",
        compute_type="float16",
        local_files_only=True,
    )
    array = np.load(GOLDEN, allow_pickle=False)
    if array.shape != (1, 128, 3000) or array.dtype != np.float16:
        raise RuntimeError(f"unexpected golden input {array.shape} {array.dtype}")
    # encode() itself adds the batch dimension when given a (128, 3000) array.
    features = np.squeeze(array, axis=0).astype(np.float32)
    if features.shape != (128, 3000):
        raise RuntimeError(f"encode input must be (128, 3000), got {features.shape}")
    return model, features, snapshots[0].name


def greedy_prompt(model):
    """The forced prefix the candidate decodes from, read from the tokenizer.

    ``Tokenizer.sot_sequence`` is ``[sot, language, task]``; the candidate's
    forced prefix appends ``no_timestamps`` (``Tokenizer.no_timestamps``).
    """
    tokenizer = Tokenizer(
        model.hf_tokenizer,
        model.model.is_multilingual,
        task="transcribe",
        language="en",
    )
    return list(tokenizer.sot_sequence) + [tokenizer.no_timestamps]


def greedy_features(features):
    """``generate`` wants ``[batch_size, n_mels, chunk_length]``."""
    return ctranslate2.StorageView.from_array(features[None, ...])


def greedy_decode(model, storage, prompt):
    return model.model.generate(
        storage,
        prompts=[prompt],
        beam_size=BEAM_SIZE,
        max_length=MAX_LENGTH,
        return_scores=False,
    )


def serve_encoder(model, features, revision):
    emit(
        event="ready",
        ctranslate2=ctranslate2.__version__,
        faster_whisper=faster_whisper.__version__,
        torch=torch.__version__,
        hip=torch.version.hip,
        cuda_available=torch.cuda.is_available(),
        input_shape=list(features.shape),
        input_dtype=str(features.dtype),
        model_snapshot=revision,
    )
    for line in sys.stdin:
        command = json.loads(line)
        operation = command.get("operation")
        batch = command.get("batch")
        if operation == "stop":
            emit(event="stopped")
            return
        if batch != 1:
            emit(
                event="not_measured",
                batch=batch,
                reason="WhisperModel.encode accepts one unbatched (128, 3000) mel and internally adds batch size 1; the caller must not pre-batch features.",
            )
            continue
        if operation == "warmup":
            for _ in range(10):
                model.encode(features)
            torch.cuda.synchronize()
            emit(event="warmed", batch=1, calls=10)
        elif operation == "measure":
            torch.cuda.synchronize()
            started = time.perf_counter()
            model.encode(features)
            torch.cuda.synchronize()
            emit(event="sample", batch=1, elapsed_seconds=time.perf_counter() - started)
        else:
            raise RuntimeError(f"unsupported operation {operation!r}")


def serve_decode(model, features, revision):
    prompt = greedy_prompt(model)
    storage = greedy_features(features)
    emit(
        event="ready",
        ctranslate2=ctranslate2.__version__,
        faster_whisper=faster_whisper.__version__,
        torch=torch.__version__,
        hip=torch.version.hip,
        cuda_available=torch.cuda.is_available(),
        input_shape=[1] + list(features.shape),
        input_dtype=str(features.dtype),
        model_snapshot=revision,
        decode="greedy",
        beam_size=BEAM_SIZE,
        max_length=MAX_LENGTH,
        prompt=prompt,
    )
    for line in sys.stdin:
        command = json.loads(line)
        operation = command.get("operation")
        batch = command.get("batch")
        if operation == "stop":
            emit(event="stopped")
            return
        if batch != 1:
            emit(
                event="not_measured",
                batch=batch,
                reason="The greedy decode arm runs one (1, 128, 3000) mel per call.",
            )
            continue
        if operation == "warmup":
            for _ in range(10):
                greedy_decode(model, storage, prompt)
            torch.cuda.synchronize()
            emit(event="warmed", batch=1, calls=10)
        elif operation == "measure":
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = greedy_decode(model, storage, prompt)
            torch.cuda.synchronize()
            generated = len(result[0].sequences_ids[0]) if result else 0
            emit(
                event="sample",
                batch=1,
                elapsed_seconds=time.perf_counter() - started,
                generated=generated,
            )
        else:
            raise RuntimeError(f"unsupported operation {operation!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["serve"])
    parser.add_argument("--decode", choices=["greedy"], default=None)
    args = parser.parse_args()
    model, features, revision = load_model()
    if args.decode == "greedy":
        serve_decode(model, features, revision)
    else:
        serve_encoder(model, features, revision)


if __name__ == "__main__":
    main()
