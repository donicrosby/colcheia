#!/usr/bin/env python3
"""Apply the installed library's own timestamp restore to the window references.

The long-form comparison's expected recording-time segments are the
reference's per-window paired segments carried through the speed baseline
library's ``restore_speech_timestamps`` over the chunks each window was cut
from — the library's own function, not a reimplementation, so a defect in the
engine's silence map cannot cancel out of the comparison.

Inputs are the committed per-window references
(``decoder_timestamped_windows.json`` under each voice fixture set): per
window, the cut's chunk sample bounds and the paired segments with
window-relative start, end, text and tokens. Output is
``decoder_timestamped_windows_restored.json`` for the same fixture set: per
window, those segments' start and end in recording time, rounded as the
library rounds them, with their text.

The module imports nothing the baseline image lacks: the installed library,
numpy and the standard library. It asserts the installed ``vad.py`` and
``transcribe.py`` equal the pinned sources by sha256 before any call, so a
different installation is refused rather than recorded.

Usage (inside the speed baseline image, repository mounted read-only at
``/repo``, a writable directory at ``/out``)::

    python3 <this file> --fixture-root /repo/crates/colcheia-whisper/golden/voice \\
        --out /out
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os

# The pinned library sources the windowing goldens assert at the same pin.
VAD_PY_SHA256 = "37a9c774aefdd3162d936b896c8dcf5571b2ed938d65bffecfd631770049a18d"
TRANSCRIBE_PY_SHA256 = "5d5ffb00018561d3d529b2c72e1d9f5fff055bea725f3cccc7c6c67f5cc8ffe4"

LIBRARY_PACKAGE = "faster_whisper"
LIBRARY_PIN = "tag v1.2.1, commit 65882eee9f5cdbeeb2d877f1131d48cf241b327d"
SAMPLING_RATE = 16000
WINDOWS_FILE = "decoder_timestamped_windows.json"
RESTORED_FILE = "decoder_timestamped_windows_restored.json"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def installed_sources():
    """The installed library's module directory and its two pinned sources."""
    spec = importlib.util.find_spec(LIBRARY_PACKAGE)
    if spec is None or not spec.origin:
        raise SystemExit("the installed library package %r was not found" % LIBRARY_PACKAGE)
    package_dir = os.path.dirname(spec.origin)
    installed = {}
    for filename, expected in (("vad.py", VAD_PY_SHA256), ("transcribe.py", TRANSCRIBE_PY_SHA256)):
        path = os.path.join(package_dir, filename)
        actual = sha256_file(path)
        if actual != expected:
            raise SystemExit(
                "the installed %s is %s, not the pinned %s" % (filename, actual, expected)
            )
        installed[filename] = actual
    return package_dir, installed


def restored_window(transcribe, window):
    """One window's segments carried through the library's own restore."""
    chunks = [{"start": int(start), "end": int(end)} for start, end in window["chunks"]]
    segments = [
        transcribe.Segment(
            id=index,
            seek=0,
            start=float(segment["start"]),
            end=float(segment["end"]),
            text=segment["text"],
            tokens=list(segment["tokens"]),
            avg_logprob=0.0,
            compression_ratio=0.0,
            no_speech_prob=0.0,
            words=None,
            temperature=0.0,
        )
        for index, segment in enumerate(window["segments"])
    ]
    restored = list(transcribe.restore_speech_timestamps(segments, chunks, SAMPLING_RATE))
    return [
        {"start": segment.start, "end": segment.end, "text": segment.text}
        for segment in restored
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-root", required=True, help="the voice fixture sets' directory")
    parser.add_argument("--out", required=True, help="writable output directory")
    args = parser.parse_args(argv)

    package_dir, sources = installed_sources()
    transcribe = __import__(LIBRARY_PACKAGE + ".transcribe", fromlist=["transcribe"])
    if not hasattr(transcribe, "restore_speech_timestamps") or not hasattr(transcribe, "Segment"):
        raise SystemExit("the installed library carries no restore_speech_timestamps or Segment")
    version = importlib.metadata.version(LIBRARY_PACKAGE)
    print(
        "installed %s %s at %s: vad.py and transcribe.py equal the pinned sources"
        % (LIBRARY_PACKAGE, version, package_dir),
        flush=True,
    )

    fixtures = sorted(
        name
        for name in os.listdir(args.fixture_root)
        if os.path.isfile(os.path.join(args.fixture_root, name, WINDOWS_FILE))
    )
    if not fixtures:
        raise SystemExit("no per-window reference was found under the fixture root")
    for name in fixtures:
        windows_path = os.path.join(args.fixture_root, name, WINDOWS_FILE)
        with open(windows_path, encoding="utf-8") as handle:
            record = json.load(handle)
        if record.get("fixture") != name:
            raise SystemExit(
                "%s names the fixture %r, not %r" % (WINDOWS_FILE, record.get("fixture"), name)
            )
        restored = []
        for window in record["windows"]:
            segments = restored_window(transcribe, window)
            restored.append({"index": window["index"], "segments": segments})
            print(
                "%s window %d: %d segments restored -> %s"
                % (
                    name,
                    window["index"],
                    len(segments),
                    ", ".join("%.2f-%.2f" % (s["start"], s["end"]) for s in segments),
                ),
                flush=True,
            )
        payload = {
            "fixture": name,
            "sampling_rate": SAMPLING_RATE,
            "library": {
                "name": LIBRARY_PACKAGE,
                "version": version,
                "pin": LIBRARY_PIN,
                "sources": sources,
            },
            "rounding": "two decimals, the library's get_original_time",
            "windows": restored,
        }
        out_path = os.path.join(args.out, name, RESTORED_FILE)
        write_json(out_path, payload)
        print("wrote %s" % out_path, flush=True)


if __name__ == "__main__":
    main()
