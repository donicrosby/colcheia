"""Persistent CTranslate2 timing service for the guarded RTF runner.

``serve`` times ``WhisperModel.encode`` — the encoder line.
``serve --decode greedy`` times ``ctranslate2.models.Whisper.generate`` with
``beam_size=1`` (greedy search) on the same mel — the decoder line. The prompt
is the same forced prefix the candidate primes its decode with: the tokenizer's
``sot_sequence`` (start-of-transcript, language, task) followed by the
no-timestamps token (``faster_whisper.tokenizer.Tokenizer``).
"""

import argparse
import hashlib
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

PROVENANCE = Path("/repo/crates/colcheia-whisper/golden/PROVENANCE.json")
MODEL_ROOT = Path(
    "/models/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots"
)

# The greedy decode contract, matching the candidate.
BEAM_SIZE = 1
MAX_LENGTH = 448
# The long-form line's warm-up count, matching the candidate service and the
# runner's protocol.
WARMUPS = 10


def emit(**fields):
    print(json.dumps(fields, sort_keys=True), flush=True)


def load_reference():
    provenance = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    decoder = provenance["decoder"]
    return ([int(token) for token in decoder["suppress_tokens"]],
            [int(token) for token in decoder["begin_suppress_tokens"]], 50257)


def effective_generated_bound(max_length, prefix_length):
    return min(max_length // 2, max_length - max(prefix_length - 1, 0))


def sha256_ids(token_ids):
    encoded = json.dumps(list(token_ids), separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def load_model(golden, load_features=True):
    snapshots = sorted(path for path in MODEL_ROOT.iterdir() if path.is_dir())
    if len(snapshots) != 1:
        raise RuntimeError(f"expected one model snapshot, found {len(snapshots)}")
    snapshot = snapshots[0]
    model = faster_whisper.WhisperModel(
        str(snapshot), device="cuda", compute_type="float16", local_files_only=True
    )
    features = None
    if load_features:
        array = np.load(golden, allow_pickle=False)
        if array.shape != (1, 128, 3000) or array.dtype != np.float16:
            raise RuntimeError(f"unexpected golden input {array.shape} {array.dtype}")
        features = np.squeeze(array, axis=0).astype(np.float32)
        if features.shape != (128, 3000):
            raise RuntimeError(f"encode input must be (128, 3000), got {features.shape}")
    return model, features, snapshot.name, snapshot


def greedy_prompt(model):
    tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual,
                          task="transcribe", language="en")
    return list(tokenizer.sot_sequence) + [tokenizer.no_timestamps]


def greedy_features(features):
    return ctranslate2.StorageView.from_array(features[None, ...])


def model_suppression_ids(snapshot):
    config = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
    return ([int(token) for token in config["suppress_ids"]],
            [int(token) for token in config["suppress_ids_begin"]])


def greedy_decode(model, storage, prompt, suppress_tokens, diagnostic=False):
    return model.model.generate(
        storage, prompts=[prompt], beam_size=BEAM_SIZE, max_length=MAX_LENGTH,
        return_scores=False, return_logits_vocab=diagnostic,
        suppress_tokens=suppress_tokens, suppress_blank=True,
    )


def ready_record(model, revision, snapshot, prompt, suppress_tokens, begin_suppress_tokens):
    suppress_ids, begin_ids = model_suppression_ids(snapshot)
    assert suppress_ids == suppress_tokens, (
        "converted model suppression differs from reference: "
        f"{sha256_ids(suppress_ids)} != {sha256_ids(suppress_tokens)}"
    )
    assert begin_ids == begin_suppress_tokens, (
        "converted model begin suppression differs from reference: "
        f"{sha256_ids(begin_ids)} != {sha256_ids(begin_suppress_tokens)}"
    )
    return {
        "event": "ready", "ctranslate2": ctranslate2.__version__,
        "faster_whisper": faster_whisper.__version__, "torch": torch.__version__,
        "hip": torch.version.hip, "cuda_available": torch.cuda.is_available(),
        "input_shape": [1, 128, 3000], "input_dtype": "float32", "model_snapshot": revision,
        "decode": "greedy", "beam_size": BEAM_SIZE,
        "effective_generated_bound": effective_generated_bound(MAX_LENGTH, len(prompt)),
        "prompt": prompt, "suppress_tokens_len": len(suppress_tokens),
        "suppress_tokens_sha256": sha256_ids(suppress_tokens),
        "begin_suppress_tokens_len": len(begin_ids),
        "begin_suppress_tokens_sha256": sha256_ids(begin_ids),
        "max_length": MAX_LENGTH,
        "suppression_note": "suppress_blank=True applies converted suppress_ids_begin and is checked against the reference.",
        "converted_suppress_ids_len": len(suppress_ids),
        "converted_suppress_ids_sha256": sha256_ids(suppress_ids),
        "suppression_limit": "CTranslate2 exposes per-token suppression and suppress_blank, not suppress_sequences.",
    }


def diagnostic_record(result, eos_token_id, suppress_tokens, begin_suppress_tokens):
    steps = [
        leading_candidates(
            np.asarray(step), suppress_tokens,
            begin_suppress_tokens if index == 0 else (),
        )
        for index, step in enumerate(result.logits[0])
    ] if result else []
    return {
        "event": "diagnostic", "token_ids": list(result.sequences_ids[0]) if result else [],
        "leading": steps,
        "eos_token_id": eos_token_id,
    }


def leading_candidates(logits, suppress_tokens, begin_suppress_tokens=(), count=2):
    """Return the highest unsuppressed logits, breaking ties by lower token id."""
    suppressed = set(suppress_tokens)
    suppressed.update(begin_suppress_tokens)
    candidates = [
        (index, float(value))
        for index, value in enumerate(logits)
        if index not in suppressed and np.isfinite(value)
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    leading = candidates[:count]
    return {
        "leading": [{"token_id": token, "logit": value} for token, value in leading],
        "top_two_gap": leading[0][1] - leading[1][1] if len(leading) > 1 else None,
    }


def decode_text(model, token_ids):
    """Decode generated ids as text without special tokens."""
    text_ids = [int(token) for token in token_ids if int(token) < 50257]
    return model.hf_tokenizer.decode(text_ids)


def serve_decode(model, features, revision, snapshot):
    prompt = greedy_prompt(model)
    storage = greedy_features(features)
    suppress_tokens, begin_suppress_tokens, eos_token_id = load_reference()
    emit(**ready_record(model, revision, snapshot, prompt, suppress_tokens, begin_suppress_tokens))
    for line in sys.stdin:
        command = json.loads(line)
        operation = command.get("operation")
        if operation == "stop":
            emit(event="stopped")
            return
        if command.get("batch") != 1:
            emit(event="not_measured", batch=command.get("batch"), reason="the greedy decode arm runs one mel per call")
            continue
        if operation == "warmup":
            for _ in range(10):
                greedy_decode(model, storage, prompt, suppress_tokens)
            torch.cuda.synchronize()
            emit(event="warmed", batch=1, calls=10)
        elif operation == "measure":
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = greedy_decode(model, storage, prompt, suppress_tokens)
            torch.cuda.synchronize()
            sequence = list(result[0].sequences_ids[0]) if result else []
            generated = len(sequence)
            bound = effective_generated_bound(MAX_LENGTH, len(prompt))
            emit(event="sample", batch=1, elapsed_seconds=time.perf_counter()-started,
                 generated=generated, token_ids=sequence,
                 last_token_id=sequence[-1] if sequence else None,
                 transcript=decode_text(model, sequence),
                 stop="max_length" if generated >= bound else "eos")
        elif operation == "diagnostic":
            result = greedy_decode(model, storage, prompt, suppress_tokens, diagnostic=True)
            torch.cuda.synchronize()
            emit(**diagnostic_record(
                result[0] if result else None, eos_token_id,
                suppress_tokens, begin_suppress_tokens,
            ))
        else:
            raise RuntimeError(f"unsupported operation {operation!r}")


def serve_long_form(model, waveform, revision):
    """Time the library's own chunked transcription on the fixture's waveform.

    The call is the service's: `language="en"`, `vad_filter=True` and no
    `vad_parameters`, so the library's own VAD defaults — not the batched
    pipeline's overrides, which belong to another entry point.
    """
    emit(**long_form_ready_record(revision))
    for line in sys.stdin:
        command = json.loads(line)
        operation = command.get("operation")
        if operation == "stop":
            emit(event="stopped")
            return
        if command.get("batch") != 1:
            emit(event="not_measured", batch=command.get("batch"),
                 reason="the long-form arm runs one recording per call")
            continue
        if operation == "warmup":
            for _ in range(WARMUPS):
                transcribe_long_form(model, waveform)
            torch.cuda.synchronize()
            emit(event="warmed", batch=1, calls=WARMUPS)
        elif operation == "measure":
            torch.cuda.synchronize()
            started = time.perf_counter()
            segments = transcribe_long_form(model, waveform)
            torch.cuda.synchronize()
            emit(event="sample", batch=1, elapsed_seconds=time.perf_counter()-started,
                 segments=segment_records(segments))
        else:
            raise RuntimeError(f"unsupported operation {operation!r}")


def transcribe_long_form(model, waveform):
    """One library call: the chunked transcription, materialized inside the clock.

    The runner writes the fixture's waveform as a `(1, N)` little-endian f32
    `.npy` and mounts it at `WHISPER_LONG_FORM_WAVEFORM`; the library takes a
    path through an audio demuxer, which a raw array file is not, so the file
    is loaded here and the samples handed to the call.
    """
    audio = np.load(str(waveform)).reshape(-1)
    segments, _info = model.transcribe(audio, language="en", vad_filter=True)
    return list(segments)


def segment_records(segments):
    """The service's own segment fields: bounds at its two-decimal rounding."""
    return [
        {"start": round(segment.start, 2), "end": round(segment.end, 2), "text": segment.text}
        for segment in segments
    ]


def long_form_ready_record(revision):
    return {
        "event": "ready", "line": "long-form",
        "language": "en", "vad_filter": True, "vad_parameters": None,
        "ctranslate2": ctranslate2.__version__,
        "faster_whisper": faster_whisper.__version__, "torch": torch.__version__,
        "hip": torch.version.hip, "cuda_available": torch.cuda.is_available(),
        "model_snapshot": revision,
    }


def serve_encoder(model, features, revision):
    emit(event="ready", ctranslate2=ctranslate2.__version__,
         faster_whisper=faster_whisper.__version__, torch=torch.__version__,
         hip=torch.version.hip, cuda_available=torch.cuda.is_available(),
         input_shape=list(features.shape), input_dtype=str(features.dtype), model_snapshot=revision)
    for line in sys.stdin:
        command = json.loads(line)
        operation = command.get("operation")
        if operation == "stop":
            emit(event="stopped")
            return
        if command.get("batch") != 1:
            emit(event="not_measured", batch=command.get("batch"), reason="WhisperModel.encode accepts one mel")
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
            emit(event="sample", batch=1, elapsed_seconds=time.perf_counter()-started)
        else:
            raise RuntimeError(f"unsupported operation {operation!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["serve"])
    parser.add_argument("--decode", choices=["greedy"], default=None)
    parser.add_argument("--long-form", action="store_true")
    args = parser.parse_args()
    if args.long_form:
        waveform = os.environ.get("WHISPER_LONG_FORM_WAVEFORM")
        if not waveform:
            raise RuntimeError(
                "set WHISPER_LONG_FORM_WAVEFORM to the fixture's (1, N) little-endian f32 .npy"
            )
        golden = Path(os.environ.get("WHISPER_GOLDEN_INPUT", "/repo/golden/mel_input_f16.npy"))
        model, _features, revision, _snapshot = load_model(golden, load_features=False)
        serve_long_form(model, Path(waveform), revision)
        return
    golden = Path(os.environ.get("WHISPER_GOLDEN_INPUT", "/repo/golden/mel_input_f16.npy"))
    model, features, revision, snapshot = load_model(golden)
    if args.decode == "greedy":
        serve_decode(model, features, revision, snapshot)
    else:
        serve_encoder(model, features, revision)


if __name__ == "__main__":
    main()
