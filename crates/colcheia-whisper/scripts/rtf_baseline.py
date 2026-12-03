"""Persistent CTranslate2 timing service for the guarded RTF runner."""

import json
import os
import sys
import time
from pathlib import Path

import ctranslate2
import faster_whisper
import numpy as np
import torch

GOLDEN = Path(os.environ.get("WHISPER_GOLDEN_INPUT", "/repo/golden/mel_input_f16.npy"))
MODEL_ROOT = Path(
    "/models/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots"
)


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


def main():
    if len(sys.argv) != 2 or sys.argv[1] != "serve":
        raise SystemExit("usage: rtf_baseline.py serve")
    model, features, revision = load_model()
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


if __name__ == "__main__":
    main()
