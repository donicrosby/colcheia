#!/app/.venv/bin/python3
"""Exercise the baseline service's ready path against the real library, with no device.

    /app/.venv/bin/python3 /repo/crates/colcheia-whisper/scripts/ready_probe.py

Run inside the pinned baseline image with the models volume read-only at
``/models``, the repository read-only at ``/repo``, an 8 GiB no-swap memory
limit, no network and no device flag: nothing of the accelerator is touched.
The converted model loads on the CPU, and both ready records come from the
baseline script's own code — the decode line through ``load_reference``,
``greedy_prompt`` and ``ready_record``, the encoder line by driving
``serve_encoder`` with a stop-only stdin and capturing the ready line it
emits. One JSON line is printed per fact. The owed key sets — every field
the measurement runner reads from each ready record — live in
``run_rtf_measurement.py`` and are checked here against the real library's
records. The probe calls no ``generate``: the image's own CTranslate2 build
has no CPU matrix kernel, and the ready path needs none. Exit 0 only when
both ready records were produced and every owed field is present; any
raised error prints the failure shape and exits nonzero.
"""

import hashlib
import io
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path("/repo/crates/colcheia-whisper/scripts")
sys.path.insert(0, str(SCRIPTS))

import rtf_baseline as baseline  # noqa: E402
import run_rtf_measurement as runner  # noqa: E402

OWED_READY_KEYS = {
    "ready_decode": runner.OWED_BASELINE_READY_DECODE_KEYS,
    "ready_encoder": runner.OWED_BASELINE_READY_ENCODER_KEYS,
}


def out(**fields):
    print(json.dumps(fields, sort_keys=True), flush=True)


def last_baseline_frame(error):
    frames = traceback.extract_tb(error.__traceback__)
    in_baseline = [
        f"{frame.name}:{frame.lineno}"
        for frame in frames
        if "rtf_baseline" in frame.filename
    ]
    return in_baseline[-1] if in_baseline else "none"


def main():
    started = time.monotonic()
    records = {}
    out(
        step="import",
        ctranslate2=baseline.ctranslate2.__version__,
        faster_whisper=baseline.faster_whisper.__version__,
        torch=baseline.torch.__version__,
        torch_hip=baseline.torch.version.hip,
    )
    snapshots = sorted(path for path in baseline.MODEL_ROOT.iterdir() if path.is_dir())
    out(step="snapshots", count=len(snapshots), names=[path.name for path in snapshots])
    model = baseline.faster_whisper.WhisperModel(
        str(snapshots[0]), device="cpu", compute_type="float32", local_files_only=True
    )
    out(step="loaded", device="cpu", snapshot=snapshots[0].name)

    suppress_tokens, begin_suppress_tokens, _ = baseline.load_reference()
    prompt = baseline.greedy_prompt(model)
    records["ready_decode"] = baseline.ready_record(
        model, snapshots[0].name, snapshots[0], prompt, suppress_tokens, begin_suppress_tokens
    )
    out(step="ready_decode", record=records["ready_decode"])

    golden = SCRIPTS.parent / "golden" / "mel_input_f16.npy"
    array = baseline.np.load(golden, allow_pickle=False)
    features = baseline.np.squeeze(array, axis=0).astype(baseline.np.float32)
    emitted = []
    stop_only = io.StringIO(json.dumps({"operation": "stop"}) + "\n")
    with patch.object(baseline, "emit", side_effect=lambda **fields: emitted.append(fields)), \
            patch.object(baseline.sys, "stdin", stop_only):
        baseline.serve_encoder(model, features, snapshots[0].name)
    records["ready_encoder"] = emitted[0]
    out(step="ready_encoder", record=records["ready_encoder"])

    owed_missing = {
        name: [key for key in OWED_READY_KEYS[name] if key not in record]
        for name, record in records.items()
    }
    script_sha256 = hashlib.sha256(
        Path(baseline.__file__).read_bytes()
    ).hexdigest()
    peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    out(
        step="facts",
        script_sha256=script_sha256,
        peak_rss_bytes=peak_rss_bytes,
        wall_seconds=time.monotonic() - started,
        owed_missing={name: missing for name, missing in owed_missing.items() if missing},
    )
    if any(owed_missing.values()):
        return 1
    return 0


if __name__ == "__main__":
    try:
        status = main()
    except Exception as error:  # noqa: BLE001
        out(
            step="error",
            error=type(error).__name__,
            message=str(error),
            last_frame_in_baseline=last_baseline_frame(error),
        )
        status = 1
    sys.exit(status)
