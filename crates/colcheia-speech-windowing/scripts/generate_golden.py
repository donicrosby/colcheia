#!/usr/bin/env python3
"""Generate the speech-windowing crate's goldens in the speed baseline image.

The oracle is the installed speech-timestamp library in the speed baseline
image, called through its own three functions with the options each input
names: ``get_speech_timestamps`` (the boundary machine), ``collect_chunks``
(the window collector) and ``restore_speech_timestamps`` (the silence map).
The library's package is named on the command line (``--library-package``)
rather than in this file, so that no model name enters this crate's tree; the
run asserts the installed ``vad.py`` and ``transcribe.py`` sha256s before any
call.

Inputs:

* the three committed voice fixture audios, passed as ``--fixture
  <role>=<path>`` (``human-clip``, ``window-cut``, ``synthesized-passage``),
  copied byte for byte under ``golden/audio/`` with their sha256s asserted,
  then decoded exactly as the library's entry point decodes a file
  (``decode_audio(path, sampling_rate=16000)``) and written as raw
  little-endian f32;
* constructed inputs rebuilt deterministically from committed bytes:

    - ``multi-window``: the human clip, 3.0 s of zeros, the human clip;
    - ``maximum-speech-cut``: the human clip with a 5.0 s maximum;
    - ``pad-merge``: the human clip with 0.4 s of zeros inserted at sample
      200000, a 300 ms minimum silence;
    - ``no-speech``: 10.0 s of zeros;
    - ``multiple-of-512``: the human clip truncated to 397312 samples, a
      whole multiple of 512.

For every input the generator records the probability dump the machine
consumed (``model(padded_audio)``, the same expression the machine runs), the
chunk list, the collector's windows at the default thirty-second maximum and
at a ten-second maximum (audio length, offset, duration, segments) and the
restored times of constructed segments in the concatenated-speech timeline
(including an end time landing exactly on a chunk boundary).

It also runs the installed machine with a stub model over hand-computed
probability sequences, one per ordered rule and both legacy-cut branches, and
stops when the library's output contradicts the hand-computed chunk list; the
records are the library's own output on those sequences.

All outputs are deterministic: no clock, no paths, no host names. The
provenance names every input and record by its sha256.

Usage (inside the baseline image, repository mounted read-only at ``/repo``,
a writable directory at ``/out``):

    python3 <this file> --repo /repo --out /out \
        --library-package <installed package> \
        --fixture human-clip=<committed human fixture> \
        --fixture window-cut=<committed window fixture> \
        --fixture synthesized-passage=<committed synthesized fixture>
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import struct
import sys

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
TWO_DECIMALS = 2

IMAGE_DIGEST = "sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e"
LIBRARY_PIN = "tag v1.2.1, commit 65882eee9f5cdbeeb2d877f1131d48cf241b327d"
DEFAULT_OPTIONS_FROM = (
    "the standard transcription entry point's plain default options: the "
    "voice-activity filter is on and no parameters are passed, so threshold "
    "0.5, the negative threshold by its rule, no minimum speech, no "
    "maximum-speech cut, 2000 ms minimum silence and 400 ms speech pad; not "
    "the batched pipeline, which overrides the minimum silence to 160 ms and "
    "the maximum speech to its chunk length"
)

VAD_PY_SHA256 = "37a9c774aefdd3162d936b896c8dcf5571b2ed938d65bffecfd631770049a18d"
TRANSCRIBE_PY_SHA256 = "5d5ffb00018561d3d529b2c72e1d9f5fff055bea725f3cccc7c6c67f5cc8ffe4"
BUNDLED_ASSET_SHA256 = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"

# The committed fixture sha256s, in the order the fixtures were named to this
# script. The role names describe the fixtures; no model is named.
FIXTURE_SHA256 = {
    "human-clip": "3c2a567579ba2887aceba70a639f5ef78fbd75e896c4ee1f1af417697ceb9079",
    "window-cut": "1bc8816f9b4f73c3c915193280f3905590cc01a20393924a37553d4057e17bbe",
    "synthesized-passage": "c487919cc88cfa5973a8c9e55d7c813b5c0ab21aa34ec833844ed35ce2e68478",
}
FIXTURE_SUFFIX = {
    "human-clip": ".flac",
    "window-cut": ".flac",
    "synthesized-passage": ".wav",
}

# The detector crate's committed baseline probability dump for the human clip:
# recorded beside the windowing dump as an observation, not a requirement on anyone.
DETECTOR_DUMP_PATH = (
    "crates/colcheia-voice-activity/golden/probabilities_baseline_human-clip.f32"
)
DETECTOR_DUMP_SHA256 = "7f6f19c327151c4bc3b00eb1a6c607eb9c60ae90b68aad72b3be4726114f8512"
DETECTOR_DUMP_FRAMES = 777

# The archived probe's output on the human clip with the plain defaults: one
# chunk from sample 3328 to 397600, one window of 394272 samples.
ARCHIVED_PROBE_CHUNKS = [(3328, 397600)]
ARCHIVED_PROBE_WINDOW_SAMPLES = 394272


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_bytes(path, data, records, out_root):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)
    relative = os.path.relpath(path, out_root)
    digest = sha256_bytes(data)
    records[relative] = {"bytes": len(data), "sha256": digest}
    print("%s bytes %d sha256 %s" % (relative, len(data), digest), flush=True)
    return records[relative]


def write_f32(path, samples, records, out_root):
    raw = struct.pack("<%df" % len(samples), *samples)
    return write_bytes(path, raw, records, out_root)


def read_f32(path):
    with open(path, "rb") as handle:
        raw = handle.read()
    if len(raw) % 4:
        raise SystemExit("%s is not a whole number of float32 samples" % path)
    return list(struct.unpack("<%df" % (len(raw) // 4), raw))


def frame_count(samples):
    return (samples + (FRAME_SAMPLES - samples % FRAME_SAMPLES)) // FRAME_SAMPLES


def repeat(value, count):
    return [value] * count


def chain(parts):
    out = []
    for value, count in parts:
        out.extend(repeat(value, count))
    return out


def format_float(value):
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    return repr(value)


def option_record(options):
    return {
        "threshold": options.threshold,
        "neg_threshold": options.neg_threshold,
        "min_speech_duration_ms": options.min_speech_duration_ms,
        "max_speech_duration_s": options.max_speech_duration_s,
        "min_silence_duration_ms": options.min_silence_duration_ms,
        "speech_pad_ms": options.speech_pad_ms,
    }


def options_to_vad_options(vad, options):
    values = dict(options)
    return vad.VadOptions(**values)


def input_line(name, samples, frames, options):
    neg = "auto" if options["neg_threshold"] is None else format_float(options["neg_threshold"])
    return (
        "input %s samples %d frames %d threshold %s neg_threshold %s "
        "min_speech_ms %d max_speech_s %s min_silence_ms %d pad_ms %d "
        "sampling_rate %d"
        % (
            name,
            samples,
            frames,
            format_float(options["threshold"]),
            neg,
            options["min_speech_duration_ms"],
            format_float(options["max_speech_duration_s"]),
            options["min_silence_duration_ms"],
            options["speech_pad_ms"],
            SAMPLE_RATE,
        )
    )


def time_at_sample(sample, sampling_rate):
    """A float time whose `int(time * sampling_rate)` is exactly `sample`.

    The library resolves a time's chunk by `int(time * sampling_rate)`; a
    boundary-exact case needs that product to land on the boundary sample, so
    the time is nudged by single ulps until it does.
    """
    time = sample / sampling_rate
    while int(time * sampling_rate) < sample:
        time = math.nextafter(time, math.inf)
    while int(time * sampling_rate) > sample:
        time = math.nextafter(time, -math.inf)
    if int(time * sampling_rate) != sample:
        raise SystemExit("could not construct a time at sample %d" % sample)
    return time


# The hand-computed rule sequences. Every chunk list is arithmetic from the
# library's lines: the samples in, the samples out, and why.
#
# Each sequence's length is the padded frame count for its sample length; an
# already-framed length therefore carries the full extra frame, and the
# sequences whose sample length is a multiple of 512 end with one extra
# probability for that frame (`vad.py:86-88`).
SEQUENCES = [
    {
        "name": "speech-start-and-tail",
        "samples": 5 * 512,
        "probs": chain([(0.0, 2), (0.9, 3), (0.0, 1)]),
        "options": {},
        "chunks": [(0, 2560)],
        "arithmetic": (
            "frames 0-1 silence, 2-4 speech: the chunk starts at frame 2 = "
            "1024; the tail rule ends it at the unpadded 2560; the first "
            "start's 6400-sample pad clamps to 0 and the last end's pad to 2560"
        ),
    },
    {
        "name": "tentative-end-cleared",
        "samples": 6 * 512,
        "probs": chain([(0.9, 2), (0.1, 2), (0.9, 2), (0.0, 1)]),
        "options": {},
        "chunks": [(0, 3072)],
        "arithmetic": (
            "frames 2-3 open a tentative end at 1024 (1024 samples of "
            "silence stay under the 32000-sample minimum); frames 4-5 speech "
            "clear it; the tail rule ends the chunk at 3072"
        ),
    },
    {
        "name": "silence-shorter-than-minimum",
        "samples": 67 * 512,
        "probs": chain([(0.9, 2), (0.1, 63), (0.9, 2), (0.0, 1)]),
        "options": {},
        "chunks": [(0, 34304)],
        "arithmetic": (
            "63 silence frames reach 62 * 512 = 31744 < 32000, so the chunk "
            "is not cut; speech returning at frame 65 clears the tentative "
            "end; the tail rule ends the chunk at 34304"
        ),
    },
    {
        "name": "silence-past-the-minimum",
        "samples": 68 * 512,
        "probs": chain([(0.9, 2), (0.1, 64), (0.9, 2), (0.0, 1)]),
        "options": {},
        "chunks": [(0, 7424), (27392, 34816)],
        "arithmetic": (
            "64 silence frames reach 63 * 512 = 32256 >= 32000 and the chunk "
            "ends at the tentative end 1024; the next speech start is 33792; "
            "the tail rule ends it at 34816; the 32768-sample gap is at least "
            "two pads, so each side takes 6400: 7424 and 27392"
        ),
    },
    {
        "name": "legacy-cut-with-prev-end",
        "samples": 41 * 512,
        "probs": chain([(0.9, 10), (0.1, 10), (0.9, 21), (0.0, 1)]),
        "options": {"max_speech_duration_s": 2.0},
        "chunks": [(0, 7680), (7680, 20992)],
        "arithmetic": (
            "max_speech_samples = 32000 - 512 - 12800 = 18688; the silence "
            "of frames 10-19 passes 1568 samples so prev_end = 5120 and "
            "speech returning at frame 20 moves the next start to 10240; "
            "frame 37 starts at 18944 > 18688, so the chunk is cut at "
            "prev_end 5120 and restarts at 10240; the tail rule ends it at "
            "20992; the 5120-sample gap splits into 2560 each: 7680 and 7680"
        ),
    },
    {
        "name": "legacy-cut-without-prev-end",
        "samples": 41 * 512,
        "probs": chain([(0.9, 10), (0.1, 2), (0.9, 29), (0.0, 1)]),
        "options": {"max_speech_duration_s": 2.0},
        "chunks": [(0, 19200), (19200, 20992)],
        "arithmetic": (
            "the two silence frames reach only 1024 samples, under the 1568-"
            "sample tracking point, so prev_end stays 0 and frame 37 starts "
            "at 18944 > 18688 cuts at the current frame 18944; the next "
            "speech start is 19456 and the tail rule ends it at 20992; the "
            "512-sample gap splits into 256 each: 19200 and 19200"
        ),
    },
    {
        "name": "pad-split",
        "samples": 18 * 512,
        "probs": chain([(0.9, 5), (0.1, 11), (0.9, 2), (0.0, 1)]),
        "options": {"min_silence_duration_ms": 300},
        "chunks": [(0, 5376), (5376, 9216)],
        "arithmetic": (
            "with a 4800-sample minimum silence the 10 silence frames of "
            "5120 samples cut the chunk at the tentative end 2560; the next "
            "speech start is 8192 and the tail rule ends it at 9216; the "
            "5632-sample gap splits into 2816 each: 5376 and 5376"
        ),
    },
    {
        "name": "full-extra-frame",
        "samples": 1024,
        "probs": chain([(0.0, 1), (0.9, 2)]),
        "options": {},
        "chunks": [(0, 1024)],
        "arithmetic": (
            "1024 is already a multiple of 512, so the padding adds a FULL "
            "512-sample frame: 1536 samples, three frames, of which the last "
            "covers samples 1024..1536 beyond the audio; frame 0 is silence, "
            "frames 1-2 speech start the chunk at 512, and the tail and pads "
            "clamp to 0..1024"
        ),
    },
    {
        "name": "negative-threshold",
        "samples": 18 * 512,
        "probs": chain([(0.9, 5), (0.3, 11), (0.9, 2), (0.0, 1)]),
        "options": {"threshold": 0.4, "min_silence_duration_ms": 300},
        "chunks": [(0, 9216)],
        "arithmetic": (
            "the negative threshold defaults to max(0.4 - 0.15, 0.01) = 0.25; "
            "the 0.3 frames are NOT below it, so no tentative end opens and "
            "the chunk runs to 9216"
        ),
    },
    {
        "name": "min-silence-default",
        "samples": 18 * 512,
        "probs": chain([(0.9, 5), (0.1, 11), (0.9, 2), (0.0, 1)]),
        "options": {},
        "chunks": [(0, 9216)],
        "arithmetic": (
            "the 11 silence frames (5120 samples) stay under the default "
            "32000-sample minimum, so speech returning at frame 16 keeps one "
            "chunk 0..9216"
        ),
    },
    {
        "name": "min-silence-shortened",
        "samples": 18 * 512,
        "probs": chain([(0.9, 5), (0.1, 11), (0.9, 2), (0.0, 1)]),
        "options": {"min_silence_duration_ms": 300},
        "chunks": [(0, 5376), (5376, 9216)],
        "arithmetic": (
            "the same probabilities under a 4800-sample minimum: the chunk "
            "is cut at 2560, the next starts at 8192, and the 5632-sample "
            "gap splits into 2816 each"
        ),
    },
    {
        "name": "speech-pad-default",
        "samples": 20 * 512,
        "probs": chain([(0.1, 5), (0.9, 4), (0.1, 11), (0.0, 1)]),
        "options": {"min_silence_duration_ms": 300},
        "chunks": [(0, 10240)],
        "arithmetic": (
            "speech frames 5-8 start at 2560 and the 5120-sample silence "
            "ends the chunk at 4608; the 400 ms pad (6400) clamps the start "
            "to 0 and the end to the unpadded 10240"
        ),
    },
    {
        "name": "speech-pad-narrowed",
        "samples": 20 * 512,
        "probs": chain([(0.1, 5), (0.9, 4), (0.1, 11), (0.0, 1)]),
        "options": {"min_silence_duration_ms": 300, "speech_pad_ms": 100},
        "chunks": [(960, 6208)],
        "arithmetic": (
            "the same chunk under a 100 ms pad (1600): 2560 - 1600 = 960 and "
            "4608 + 1600 = 6208"
        ),
    },
    {
        "name": "threshold-default",
        "samples": 3 * 512,
        "probs": chain([(0.4, 3), (0.0, 1)]),
        "options": {},
        "chunks": [],
        "arithmetic": "three frames at 0.4 are below the default threshold 0.5: no chunks",
    },
    {
        "name": "threshold-lowered",
        "samples": 3 * 512,
        "probs": chain([(0.4, 3), (0.0, 1)]),
        "options": {"threshold": 0.3},
        "chunks": [(0, 1536)],
        "arithmetic": (
            "under threshold 0.3 the three frames are speech: one chunk "
            "0..1536, the pads clamping at the unpadded length"
        ),
    },
]


def run_stub_machine(vad, probs, samples, options):
    """Run the installed machine over `probs` with the model stubbed out.

    The machine's own frame loop, pad pass and tail rule run unchanged; only
    the probability source is replaced, so a hand-computed sequence exercises
    the library's lines rather than a reimplementation of them.
    """
    import numpy as np

    class StubModel:
        def __init__(self, probabilities):
            self.probabilities = np.asarray(probabilities, dtype=np.float32)

        def __call__(self, audio, num_samples=512, context_size_samples=64):
            return self.probabilities

    original = vad.get_vad_model
    vad.get_vad_model = lambda: StubModel(probs)
    try:
        audio = np.zeros(samples, dtype=np.float32)
        return vad.get_speech_timestamps(audio, options)
    finally:
        vad.get_vad_model = original


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="the repository checkout, read-only")
    parser.add_argument("--out", required=True, help="the output directory")
    parser.add_argument(
        "--library-package",
        required=True,
        help="the installed speech-timestamp library's import name",
    )
    parser.add_argument(
        "--fixture",
        action="append",
        default=[],
        metavar="ROLE=PATH",
        help="a committed fixture audio and the role it plays",
    )
    args = parser.parse_args(argv)

    import numpy as np

    out_golden = os.path.join(args.out, "golden")
    os.makedirs(out_golden, exist_ok=True)
    records = {}

    # The installed library and its pinned sources.
    spec = importlib.util.find_spec(args.library_package)
    if spec is None or not spec.origin:
        raise SystemExit("the installed library package %r was not found" % args.library_package)
    package_dir = os.path.dirname(spec.origin)
    installed = {}
    for filename, expected in (
        ("vad.py", VAD_PY_SHA256),
        ("transcribe.py", TRANSCRIBE_PY_SHA256),
    ):
        path = os.path.join(package_dir, filename)
        actual = sha256_file(path)
        if actual != expected:
            raise SystemExit(
                "the installed %s is %s, not the pinned %s" % (filename, actual, expected)
            )
        installed[filename] = actual
    print("installed %s: vad.py and transcribe.py equal the pinned sources" % args.library_package, flush=True)

    vad = importlib.import_module(args.library_package + ".vad")
    transcribe = importlib.import_module(args.library_package + ".transcribe")
    audio_module = importlib.import_module(args.library_package + ".audio")
    package_version = importlib.metadata.version(args.library_package)

    # The library's bundled detector asset, found by its pinned sha256 so
    # that the asset's own file name (which carries a model name) never enters
    # this crate's tree.
    asset_path = None
    asset_sha = None
    assets_dir = vad.get_assets_path()
    for candidate in sorted(os.listdir(assets_dir)):
        path = os.path.join(assets_dir, candidate)
        if not os.path.isfile(path):
            continue
        digest = sha256_file(path)
        if digest == BUNDLED_ASSET_SHA256:
            asset_path, asset_sha = path, digest
            break
    if asset_path is None:
        raise SystemExit("the library's assets hold no file with the pinned sha256 %s" % BUNDLED_ASSET_SHA256)
    print("bundled asset bytes %d sha256 %s" % (os.path.getsize(asset_path), asset_sha), flush=True)
    print(
        "python %s %s %s numpy %s onnxruntime %s"
        % (
            platform.python_version(),
            args.library_package,
            package_version,
            np.__version__,
            _version_of("onnxruntime"),
        ),
        flush=True,
    )

    model = vad.get_vad_model()

    # The three committed voice fixtures: copy the bytes, assert the sha256,
    # decode exactly as the library decodes a file.
    fixtures = {}
    for item in args.fixture:
        if "=" not in item:
            raise SystemExit("--fixture takes ROLE=PATH, got %r" % item)
        role, path = item.split("=", 1)
        if role not in FIXTURE_SHA256:
            raise SystemExit("unknown fixture role %r" % role)
        raw = open(path, "rb").read()
        actual = sha256_bytes(raw)
        if actual != FIXTURE_SHA256[role]:
            raise SystemExit("fixture %s is %s, not the committed %s" % (role, actual, FIXTURE_SHA256[role]))
        copy_name = role + FIXTURE_SUFFIX[role]
        written = write_bytes(
            os.path.join(out_golden, "audio", copy_name), raw, records, out_golden
        )
        fixtures[role] = {"path": path, "copy_name": "audio/" + copy_name}
        fixtures[role].update(written)
    if sorted(fixtures) != sorted(FIXTURE_SHA256):
        raise SystemExit("the three committed fixtures must all be supplied")

    decoded = {}
    for role in ("human-clip", "window-cut", "synthesized-passage"):
        audio = audio_module.decode_audio(fixtures[role]["path"], sampling_rate=SAMPLE_RATE)
        audio = np.asarray(audio, dtype=np.float32)
        decoded[role] = audio
        print("%s: %d samples decoded" % (role, audio.shape[0]), flush=True)

    human = decoded["human-clip"]
    if human.shape[0] != 397600:
        raise SystemExit("the human clip decoded to %d samples, not 397600" % human.shape[0])

    def zeros(count):
        return np.zeros(count, dtype=np.float32)

    def concat(parts):
        return np.concatenate(parts).astype(np.float32)

    gap = 3 * SAMPLE_RATE
    insert_at = 200000
    insert = 6400
    constructed = {
        "multi-window": concat([human, zeros(gap), human]),
        "maximum-speech-cut": human.copy(),
        "pad-merge": concat([human[:insert_at], zeros(insert), human[insert_at:]]),
        "no-speech": zeros(10 * SAMPLE_RATE),
        "multiple-of-512": human[:397312].copy(),
    }
    recipes = {
        "human-clip": "the committed human voice fixture, decoded at 16000 Hz",
        "window-cut": "the committed window-cut voice fixture, decoded at 16000 Hz",
        "synthesized-passage": "the committed synthesized-passage fixture, decoded at 16000 Hz",
        "multi-window": "the human clip, %d samples of zeros, the human clip" % gap,
        "maximum-speech-cut": "the human clip with a 5.0 s maximum speech duration",
        "pad-merge": "the human clip with %d zeros inserted at sample %d" % (insert, insert_at),
        "no-speech": "10.0 s of zeros",
        "multiple-of-512": "the human clip truncated to 397312 samples (776 whole frames)",
    }
    options_by_input = {
        "human-clip": {},
        "window-cut": {},
        "synthesized-passage": {},
        "multi-window": {},
        "maximum-speech-cut": {"max_speech_duration_s": 5.0},
        "pad-merge": {"min_silence_duration_ms": 300},
        "no-speech": {},
        "multiple-of-512": {},
    }
    audits = {role: decoded[role] for role in decoded}
    audits.update(constructed)
    if sorted(audits) != sorted(options_by_input):
        raise SystemExit("an input has no options record")

    inputs = {}
    input_lines = [
        "# name samples frames options; every record's bytes and sha256 are in MANIFEST.txt",
    ]
    for name, audio in audits.items():
        options = options_by_input[name]
        vad_options = options_to_vad_options(vad, options)
        record = option_record(vad_options)
        samples = int(audio.shape[0])
        frames = frame_count(samples)
        waveform = write_f32(
            os.path.join(out_golden, "inputs", name + ".f32"),
            [float(value) for value in audio],
            records,
            out_golden,
        )
        padded = np.pad(audio, (0, FRAME_SAMPLES - audio.shape[0] % FRAME_SAMPLES))
        probabilities = np.asarray(model(padded), dtype=np.float32).reshape(-1)
        if probabilities.shape[0] != frames:
            raise SystemExit(
                "%s: the model returned %d frames, expected %d"
                % (name, probabilities.shape[0], frames)
            )
        probability_record = write_f32(
            os.path.join(out_golden, "probabilities", name + ".f32"),
            [float(value) for value in probabilities],
            records,
            out_golden,
        )
        probability_record["frames"] = int(probabilities.shape[0])

        chunks = vad.get_speech_timestamps(audio, vad_options)
        chunk_lines = []
        for chunk in chunks:
            chunk_lines.append("%d %d" % (chunk["start"], chunk["end"]))
        write_bytes(
            os.path.join(out_golden, "chunks", name + ".txt"),
            ("\n".join(chunk_lines) + "\n" if chunk_lines else "").encode(),
            records,
            out_golden,
        )

        for maximum in (30.0, 10.0):
            audio_chunks, metadata = vad.collect_chunks(
                audio, chunks, sampling_rate=SAMPLE_RATE, max_duration=maximum
            )
            lines = ["# audio_length_samples offset_seconds duration_seconds segments"]
            for window_audio, window in zip(audio_chunks, metadata):
                segments = ",".join(
                    "%d:%d" % (segment["start"], segment["end"]) for segment in window["segments"]
                )
                lines.append(
                    "%d %s %s %s"
                    % (
                        int(window_audio.shape[0]),
                        format_float(window["offset"]),
                        format_float(window["duration"]),
                        segments if segments else "-",
                    )
                )
            write_bytes(
                os.path.join(out_golden, "windows", "%s__max%s.txt" % (name, int(maximum))),
                ("\n".join(lines) + "\n").encode(),
                records,
                out_golden,
            )

        if chunks:
            restored_lines = ["# start_in end_in start_out end_out"]
            ts_map = vad.SpeechTimestampsMap(chunks, SAMPLE_RATE)
            boundaries = [time_at_sample(int(end), SAMPLE_RATE) for end in ts_map.chunk_end_sample]
            pairs = [(0.0, boundaries[0])]
            for index in range(1, len(boundaries)):
                pairs.append((boundaries[index - 1], boundaries[index]))
            pairs.append((boundaries[-1], boundaries[-1] + 0.5))
            pairs.append((boundaries[0] / 2.0, boundaries[0] / 2.0 + 0.5))

            class Segment:
                def __init__(self, start, end):
                    self.start = start
                    self.end = end
                    self.words = None

            constructed_segments = [Segment(start, end) for start, end in pairs]
            restored = list(
                transcribe.restore_speech_timestamps(constructed_segments, chunks, SAMPLE_RATE)
            )
            for (start_in, end_in), segment in zip(pairs, restored):
                restored_lines.append(
                    "%s %s %s %s"
                    % (
                        format_float(start_in),
                        format_float(end_in),
                        format_float(segment.start),
                        format_float(segment.end),
                    )
                )
            write_bytes(
                os.path.join(out_golden, "restored", name + ".txt"),
                ("\n".join(restored_lines) + "\n").encode(),
                records,
                out_golden,
            )

        chunk_text = ", ".join("%d-%d" % (chunk["start"], chunk["end"]) for chunk in chunks)
        print(
            "%s: %d samples, %d frames, %d chunks%s"
            % (name, samples, frames, len(chunks), " (" + chunk_text + ")" if chunks else ""),
            flush=True,
        )
        inputs[name] = {
            "role": recipes[name],
            "samples": samples,
            "frames": frames,
            "sampling_rate": SAMPLE_RATE,
            "options": record,
            "waveform_sha256": waveform["sha256"],
            "waveform_bytes": waveform["bytes"],
            "probability_dump": "probabilities/" + name + ".f32",
            "probability_dump_sha256": probability_record["sha256"],
            "chunks": [[int(chunk["start"]), int(chunk["end"])] for chunk in chunks],
        }
        if name in fixtures:
            inputs[name]["audio_copy"] = {
                "name": fixtures[name]["copy_name"],
                "sha256": fixtures[name]["sha256"],
                "bytes": fixtures[name]["bytes"],
            }
        input_lines.append(input_line(name, samples, frames, record))

    # The human clip's two checks: the archived probe's chunk list and the
    # detector crate's committed probability dump.
    human_chunks = [(int(c["start"]), int(c["end"])) for c in vad.get_speech_timestamps(human, vad.VadOptions())]
    if human_chunks != ARCHIVED_PROBE_CHUNKS:
        raise SystemExit(
            "the human clip yields %s, not the archived probe's %s"
            % (human_chunks, ARCHIVED_PROBE_CHUNKS)
        )
    human_windows, human_meta = vad.collect_chunks(human, vad.get_speech_timestamps(human, vad.VadOptions()), sampling_rate=SAMPLE_RATE, max_duration=30.0)
    if int(human_windows[0].shape[0]) != ARCHIVED_PROBE_WINDOW_SAMPLES:
        raise SystemExit(
            "the human clip's first window is %d samples, not the archived probe's %d"
            % (int(human_windows[0].shape[0]), ARCHIVED_PROBE_WINDOW_SAMPLES)
        )
    print("human clip: chunk list equals the archived probe's, one window of 394272 samples", flush=True)

    detector_path = os.path.join(args.repo, DETECTOR_DUMP_PATH)
    detector_bytes = open(detector_path, "rb").read()
    if sha256_bytes(detector_bytes) != DETECTOR_DUMP_SHA256:
        raise SystemExit("the detector crate's dump is not the committed one")
    own_bytes = struct.pack(
        "<%df" % (len(detector_bytes) // 4),
        *read_f32(os.path.join(out_golden, "probabilities", "human-clip.f32")),
    )
    bitwise_equal = own_bytes == detector_bytes
    max_abs_diff = None
    if not bitwise_equal:
        if len(own_bytes) != len(detector_bytes):
            max_abs_diff = float("inf")
        else:
            left = read_f32(os.path.join(out_golden, "probabilities", "human-clip.f32"))
            right = list(struct.unpack("<%df" % (len(detector_bytes) // 4), detector_bytes))
            max_abs_diff = max(abs(a - b) for a, b in zip(left, right))
    print(
        "human clip: probabilities vs the detector crate's committed dump: bitwise_equal=%s max_abs_diff=%s"
        % (bitwise_equal, max_abs_diff),
        flush=True,
    )

    # The hand-computed rule sequences through the installed machine.
    sequence_records = {}
    for sequence in SEQUENCES:
        name = sequence["name"]
        probs = sequence["probs"]
        samples = sequence["samples"]
        expected_frames = frame_count(samples)
        if len(probs) != expected_frames:
            raise SystemExit(
                "%s holds %d probabilities, its padded length takes %d"
                % (name, len(probs), expected_frames)
            )
        vad_options = options_to_vad_options(vad, sequence["options"])
        record = option_record(vad_options)
        probabilities = write_f32(
            os.path.join(out_golden, "probabilities", "seq-" + name + ".f32"),
            probs,
            records,
            out_golden,
        )
        probabilities["frames"] = len(probs)
        chunks = run_stub_machine(vad, probs, samples, vad_options)
        observed = [(int(chunk["start"]), int(chunk["end"])) for chunk in chunks]
        expected = [(int(start), int(end)) for start, end in sequence["chunks"]]
        if observed != expected:
            raise SystemExit(
                "hand-computed expectation contradicted: %s yielded %s, the arithmetic says %s (%s)"
                % (name, observed, expected, sequence["arithmetic"])
            )
        lines = [
            "samples %d frames %d probs probabilities/seq-%s.f32"
            % (samples, len(probs), name),
            "options threshold %s neg_threshold %s min_speech_ms %d max_speech_s %s "
            "min_silence_ms %d pad_ms %d sampling_rate %d"
            % (
                format_float(record["threshold"]),
                "auto" if record["neg_threshold"] is None else format_float(record["neg_threshold"]),
                record["min_speech_duration_ms"],
                format_float(record["max_speech_duration_s"]),
                record["min_silence_duration_ms"],
                record["speech_pad_ms"],
                SAMPLE_RATE,
            ),
        ]
        lines.extend("chunk %d %d" % chunk for chunk in observed)
        write_bytes(
            os.path.join(out_golden, "sequences", name + ".txt"),
            ("\n".join(lines) + "\n").encode(),
            records,
            out_golden,
        )
        sequence_records[name] = {
            "samples": samples,
            "frames": len(probs),
            "options": record,
            "chunks": [list(chunk) for chunk in observed],
            "arithmetic": sequence["arithmetic"],
        }
        print(
            "sequence %s: %d samples, %d frames, %s"
            % (name, samples, len(probs), observed if observed else "no chunks"),
            flush=True,
        )

    write_bytes(
        os.path.join(out_golden, "inputs.txt"),
        ("\n".join(input_lines) + "\n").encode(),
        records,
        out_golden,
    )

    provenance = {
        "generated_on": "2026-12-11",
        "image_digest": IMAGE_DIGEST,
        "interpreter": platform.python_version(),
        "library": {
            "role": "the speed baseline's speech-timestamp library",
            "version": package_version,
            "pin": LIBRARY_PIN,
            "sources": [
                {"file": "vad.py", "sha256": installed["vad.py"]},
                {"file": "transcribe.py", "sha256": installed["transcribe.py"]},
            ],
            "defaults_from": DEFAULT_OPTIONS_FROM,
        },
        "onnxruntime": _version_of("onnxruntime"),
        "numpy": np.__version__,
        "bundled_asset_sha256": asset_sha,
        "inputs": inputs,
        "records": records,
        "human_clip": {
            "archived_probe_chunks": [list(chunk) for chunk in ARCHIVED_PROBE_CHUNKS],
            "archived_probe_window_samples": ARCHIVED_PROBE_WINDOW_SAMPLES,
            "matches_archived_probe": True,
            "detector_dump": {
                "sha256": DETECTOR_DUMP_SHA256,
                "frames": DETECTOR_DUMP_FRAMES,
                "bitwise_equal": bitwise_equal,
                "max_abs_diff": max_abs_diff,
            },
        },
        "sequences": sequence_records,
    }
    write_bytes(
        os.path.join(out_golden, "PROVENANCE.json"),
        (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode(),
        records,
        out_golden,
    )

    # The manifest: every file under golden/ except itself, sorted.
    manifest_lines = []
    for directory, _, filenames in os.walk(out_golden):
        for filename in sorted(filenames):
            path = os.path.join(directory, filename)
            relative = os.path.relpath(path, out_golden)
            if relative == "MANIFEST.txt":
                continue
            manifest_lines.append(
                "%s  %d  %s" % (sha256_file(path), os.path.getsize(path), relative)
            )
    manifest_lines.sort(key=lambda line: line.split("  ")[2])
    write_bytes(
        os.path.join(out_golden, "MANIFEST.txt"),
        ("\n".join(manifest_lines) + "\n").encode(),
        records,
        out_golden,
    )
    print("files %d" % len(manifest_lines), flush=True)
    return 0


def _version_of(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
