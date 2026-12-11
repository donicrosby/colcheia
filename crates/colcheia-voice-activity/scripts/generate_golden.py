#!/usr/bin/env python3
"""Generate the detector crate's numeric goldens and their provenance.

Two weights files, two oracles, one waveform per input. Each oracle image runs
its own route on the *same* committed waveform bytes:

* the release file's oracle is the detector release's own TorchScript export
  (tag v6.3) through the tag's `init_jit_model`, on CPU, one 512-sample frame
  per call with the module's own context and recurrent state;
* the baseline file's oracle is the installed speed baseline library's
  detector model class reading its bundled asset through onnxruntime on CPU
  with one intra-op and one inter-op thread, exactly as the library runs it.

The inputs are written once by the `inputs` mode and never re-decoded by an
oracle: every later step reads the committed `.f32` file and asserts its
sha256. ``silence-and-tone`` is rebuilt deterministically from integer phase
arithmetic and a seeded integer generator, so a regeneration on any platform
produces the same bytes.

Modes (each run in the image it names in the table below):

    inputs        --source <clip.flac> --golden <dir> --out <dir>
        decode the human clip, copy its audio bytes, build the constructed
        waveform, write both as raw little-endian f32 at 16 kHz.

    decode-check  --source <clip.flac> --golden <dir> --out <dir>
        decode the clip in the *other* oracle image and record whether its
        bytes equal the committed waveform's.

    release       --golden <dir> --package <dir> --model <export.jit>
                  --expect <json> --out <dir>
        run the tag's TorchScript route in the reference image.

    baseline      --golden <dir> --model <silero_vad_v6.onnx>
                  --bundled <image asset> --expect <json> --out <dir>
        run the installed detector in the speed baseline's image.

    finalize      --golden <dir> --out <dir> [--differences <dir>]
        write `PROVENANCE.json` from the run environments, the committed
        inputs and arrays, and the differences the crate's goldens measured.
        Run it once before the tests (inputs and arrays only) and once after
        (with `--differences`), which is the committed form.

`--expect` is a JSON object with an `inputs` map of waveform sha256s: the
scratch `inputs.json` on the first run, `PROVENANCE.json` on a regeneration.
No weights file is ever written by this script; each is mounted read-only and
named in the provenance by its sha256 alone.
"""
import argparse
import hashlib
import json
import os
import struct
import sys

SAMPLE_RATE = 16000
NEW_SAMPLES = 512
CONTEXT_SAMPLES = 64
RULE = 1e-05

# The constructed waveform: 6 s at 16 kHz. The partial last frame holds 256
# real samples, so the zero padding that completes it clears the frame's last
# 64 samples on its own and the installed detector's context build, which
# zeroes that tail, sees the same bytes the port does.
CONSTRUCTED_SAMPLES = 6 * SAMPLE_RATE
CONSTRUCTED_SEED = 20261210

RELEASE_WEIGHTS_SHA256 = "64cf7fecff23d5f1c4053940a94290b21959efae78b32b6e535f69758591797d"
RELEASE_EXPORT_SHA256 = "07b3e9d41c520f59db3ca3f38fb944eb87e641bc3108ba14254f062b3fd9b24a"
BASELINE_ASSET_SHA256 = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"
HUMAN_CLIP_SHA256 = "3c2a567579ba2887aceba70a639f5ef78fbd75e896c4ee1f1af417697ceb9079"

INPUTS = ("human-clip", "silence-and-tone")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_bytes(path, data):
    with open(path, "wb") as handle:
        handle.write(data)
    print("%s bytes %d sha256 %s" % (os.path.basename(path), len(data), sha256_bytes(data)), flush=True)
    return {"bytes": len(data), "sha256": sha256_bytes(data)}


def read_f32(path):
    with open(path, "rb") as handle:
        raw = handle.read()
    if len(raw) % 4:
        raise SystemExit("%s is not a whole number of float32 samples" % path)
    return list(struct.unpack("<%df" % (len(raw) // 4), raw))


def write_f32(path, samples):
    raw = struct.pack("<%df" % len(samples), *samples)
    return write_bytes(path, raw)


def frame_count(samples):
    return (samples + NEW_SAMPLES - 1) // NEW_SAMPLES


def triangle(phase, amplitude):
    """One triangle-wave sample from an integer phase in [0, 16000)."""
    if phase < 8000:
        ramp = phase / 8000.0
    else:
        ramp = (16000 - phase) / 8000.0
    return amplitude * (2.0 * ramp - 1.0)


def build_constructed():
    """The seeded silence-and-tone waveform, from integer arithmetic only.

    Sections: 1.5 s silence; 0.75 s 200 Hz triangle at 0.4; 1.0 s silence;
    0.75 s 440 Hz triangle at 0.6; 1.0 s seeded uniform noise at 0.02;
    0.5 s 660 Hz triangle at 0.3; 0.5 s silence.
    """
    sections = [
        ("silence", 24000, 0, 0.0),
        ("tone", 12000, 200, 0.4),
        ("silence", 16000, 0, 0.0),
        ("tone", 12000, 440, 0.6),
        ("noise", 16000, 0, 0.02),
        ("tone", 8000, 660, 0.3),
        ("silence", 8000, 0, 0.0),
    ]
    total = sum(length for _, length, _, _ in sections)
    if total != CONSTRUCTED_SAMPLES:
        raise SystemExit("the constructed waveform's sections sum to %d, not %d" % (total, CONSTRUCTED_SAMPLES))
    samples = []
    state = CONSTRUCTED_SEED
    for kind, length, frequency, amplitude in sections:
        if kind == "silence":
            samples.extend([0.0] * length)
        elif kind == "tone":
            for index in range(length):
                samples.append(triangle((index * frequency) % SAMPLE_RATE, amplitude))
        elif kind == "noise":
            for _ in range(length):
                state = (1103515245 * state + 12345) % (1 << 31)
                value = (state >> 16) % 2001
                samples.append(amplitude * (value / 1000.0 - 1.0))
    return samples


def load_expect(path):
    with open(path, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    return document["inputs"]


def waveform_for(golden, name, expect):
    path = os.path.join(golden, "inputs", name + ".f32")
    actual = sha256_file(path)
    expected = expect[name]["waveform_sha256"]
    if actual != expected:
        raise SystemExit("%s is %s, expected %s" % (path, actual, expected))
    samples = read_f32(path)
    if len(samples) != expect[name]["samples"]:
        raise SystemExit("%s holds %d samples, expected %d" % (path, len(samples), expect[name]["samples"]))
    if frame_count(len(samples)) != expect[name]["frames"]:
        raise SystemExit("%s yields %d frames, expected %d" % (path, frame_count(len(samples)), expect[name]["frames"]))
    return samples


def write_dump(out, oracle, name, probabilities):
    path = os.path.join(out, "probabilities_%s_%s.f32" % (oracle, name))
    written = write_f32(path, probabilities)
    written["frames"] = len(probabilities)
    written["oracle"] = oracle
    written["input"] = name
    print("%s: %d frames" % (os.path.basename(path), len(probabilities)), flush=True)
    return written


# --------------------------------------------------------------------------
# modes


def mode_inputs(args):
    import soundfile  # only the images carry an audio decoder

    os.makedirs(args.out, exist_ok=True)

    source_bytes = open(args.source, "rb").read()
    if sha256_bytes(source_bytes) != HUMAN_CLIP_SHA256:
        raise SystemExit("the source clip is %s, not the transcription fixture" % sha256_bytes(source_bytes))
    copy_path = os.path.join(args.out, "clip.flac")
    copy = write_bytes(copy_path, source_bytes)

    audio, rate = soundfile.read(args.source, dtype="float32")
    if rate != SAMPLE_RATE:
        raise SystemExit("the clip is %d Hz, not %d" % (rate, SAMPLE_RATE))
    human = write_f32(os.path.join(args.out, "human-clip.f32"), list(audio))
    print("human-clip: %d samples, %d frames" % (len(audio), frame_count(len(audio))), flush=True)

    constructed = build_constructed()
    tone = write_f32(os.path.join(args.out, "silence-and-tone.f32"), constructed)
    print("silence-and-tone: %d samples, %d frames" % (len(constructed), frame_count(len(constructed))), flush=True)

    document = {
        "decoded_by": args.route,
        "inputs": {
            "human-clip": {
                "audio_copy_sha256": copy["sha256"],
                "audio_copy_bytes": copy["bytes"],
                "waveform_sha256": human["sha256"],
                "waveform_bytes": human["bytes"],
                "samples": len(audio),
                "frames": frame_count(len(audio)),
            },
            "silence-and-tone": {
                "seed": CONSTRUCTED_SEED,
                "builder": "triangle tones and seeded uniform noise from integer phase arithmetic",
                "waveform_sha256": tone["sha256"],
                "waveform_bytes": tone["bytes"],
                "samples": len(constructed),
                "frames": frame_count(len(constructed)),
            },
        },
    }
    write_bytes(os.path.join(args.out, "inputs.json"), json.dumps(document, indent=2).encode())


def mode_decode_check(args):
    import soundfile

    expect = load_expect(args.expect)
    audio, rate = soundfile.read(args.source, dtype="float32")
    if rate != SAMPLE_RATE:
        raise SystemExit("the clip is %d Hz, not %d" % (rate, SAMPLE_RATE))
    raw = struct.pack("<%df" % len(audio), *list(audio))
    decoded = sha256_bytes(raw)
    committed = sha256_file(os.path.join(args.golden, "inputs", "human-clip.f32"))
    document = {
        "sha256": decoded,
        "committed_sha256": committed,
        "equal": decoded == committed,
        "samples": len(audio),
    }
    os.makedirs(args.out, exist_ok=True)
    write_bytes(os.path.join(args.out, "decode-check.json"), json.dumps(document, indent=2).encode())
    print("decoding equal to the committed waveform:", document["equal"], flush=True)
    if not document["equal"]:
        raise SystemExit("the two routes decode the clip to different bytes")


def environment(route, **values):
    document = {"route": route}
    document.update(values)
    return document


def mode_release(args):
    import numpy
    import torch
    from silero_vad.utils_vad import init_jit_model

    torch.set_num_threads(1)
    actual = sha256_file(args.model)
    if actual != RELEASE_EXPORT_SHA256:
        raise SystemExit("the mounted export is %s, not the release export" % actual)
    print("model sha256", actual, flush=True)
    print("python", sys.version.split()[0], "torch", torch.__version__, "numpy", numpy.__version__, flush=True)

    model = init_jit_model(args.model)
    expect = load_expect(args.expect)
    os.makedirs(args.out, exist_ok=True)
    arrays = {}
    frames = {}
    for name in INPUTS:
        samples = waveform_for(args.golden, name, expect)
        remainder = len(samples) % NEW_SAMPLES
        if remainder:
            samples = samples + [0.0] * (NEW_SAMPLES - remainder)
        rows = numpy.asarray(samples, dtype=numpy.float32).reshape(-1, NEW_SAMPLES)
        if rows.shape[0] != expect[name]["frames"]:
            raise SystemExit("%s yields %d frames, expected %d" % (name, rows.shape[0], expect[name]["frames"]))
        model.reset_states()
        probabilities = []
        with torch.no_grad():
            for row in rows:
                probabilities.append(float(model(torch.from_numpy(row.copy()), SAMPLE_RATE).item()))
        arrays[name] = write_dump(args.out, "release", name, probabilities)
        frames[name] = len(probabilities)

    document = environment(
        "the release's TorchScript export through the tag's init_jit_model, CPU, one frame per call",
        interpreter=sys.version.split()[0],
        torch=torch.__version__,
        numpy=numpy.__version__,
        model_sha256=actual,
        frames=frames,
        arrays=arrays,
    )
    write_bytes(os.path.join(args.out, "environment_release.json"), json.dumps(document, indent=2).encode())


def mode_baseline(args):
    import numpy
    import onnxruntime
    import faster_whisper
    from faster_whisper.vad import SileroVADModel

    actual = sha256_file(args.model)
    bundled = sha256_file(args.bundled)
    if actual != BASELINE_ASSET_SHA256:
        raise SystemExit("the mounted asset is %s, not the baseline's bundled asset" % actual)
    if bundled != actual:
        raise SystemExit("the image's bundled asset is %s, the mounted file %s" % (bundled, actual))
    print("model sha256", actual, "bundled sha256", bundled, flush=True)
    print("python", sys.version.split()[0], "faster_whisper", faster_whisper.__version__,
          "onnxruntime", onnxruntime.__version__, "numpy", numpy.__version__, flush=True)

    model = SileroVADModel(args.model)
    expect = load_expect(args.expect)
    os.makedirs(args.out, exist_ok=True)
    arrays = {}
    frames = {}
    for name in INPUTS:
        samples = waveform_for(args.golden, name, expect)
        remainder = len(samples) % NEW_SAMPLES
        if remainder:
            samples = samples + [0.0] * (NEW_SAMPLES - remainder)
        audio = numpy.asarray(samples, dtype=numpy.float32)
        probabilities = numpy.asarray(model(audio), dtype=numpy.float32).reshape(-1)
        if probabilities.shape[0] != expect[name]["frames"]:
            raise SystemExit("%s yields %d frames, expected %d" % (name, probabilities.shape[0], expect[name]["frames"]))
        arrays[name] = write_dump(args.out, "baseline", name, [float(value) for value in probabilities])
        frames[name] = int(probabilities.shape[0])

    document = environment(
        "the installed detector's model class over the bundled asset through onnxruntime, CPU, intra-op and inter-op threads 1",
        interpreter=sys.version.split()[0],
        faster_whisper=faster_whisper.__version__,
        onnxruntime=onnxruntime.__version__,
        numpy=numpy.__version__,
        model_sha256=actual,
        bundled_asset_sha256=bundled,
        frames=frames,
        arrays=arrays,
    )
    write_bytes(os.path.join(args.out, "environment_baseline.json"), json.dumps(document, indent=2).encode())


def mode_finalize(args):
    inputs_path = os.path.join(args.out, "inputs.json")
    if not os.path.exists(inputs_path):
        inputs_path = os.path.join(args.golden, "inputs", "inputs.json")
    if os.path.exists(inputs_path):
        inputs = load_expect(inputs_path)
    else:
        with open(os.path.join(args.golden, "PROVENANCE.json"), "r", encoding="utf-8") as handle:
            inputs = json.load(handle)["inputs"]

    environments = {}
    for route in ("release", "baseline"):
        path = os.path.join(args.out, "environment_%s.json" % route)
        with open(path, "r", encoding="utf-8") as handle:
            environments[route] = json.load(handle)

    arrays = {}
    for route in ("release", "baseline"):
        for name in INPUTS:
            filename = "probabilities_%s_%s.f32" % (route, name)
            path = os.path.join(args.golden, filename)
            entry = {
                "sha256": sha256_file(path),
                "bytes": os.path.getsize(path),
                "dtype": "float32",
                "order": "little-endian",
                "oracle": route,
                "input": name,
                "frames": inputs[name]["frames"],
                "device": "cpu",
            }
            actual_frames = entry["bytes"] // 4
            if actual_frames != inputs[name]["frames"]:
                raise SystemExit("%s holds %d frames, expected %d" % (filename, actual_frames, inputs[name]["frames"]))
            arrays[filename] = entry

    decode_check = None
    decode_path = os.path.join(args.out, "decode-check.json")
    if os.path.exists(decode_path):
        with open(decode_path, "r", encoding="utf-8") as handle:
            decode_check = json.load(handle)

    human = dict(inputs["human-clip"])
    human["kind"] = "audio"
    human["decoded_by"] = inputs.get("decoded_by", "release")
    if decode_check:
        human["other_route_decoding"] = {"sha256": decode_check["sha256"], "equal": decode_check["equal"]}
        if not decode_check["equal"]:
            raise SystemExit("the two routes decode the clip to different bytes")
    constructed = dict(inputs["silence-and-tone"])
    constructed["kind"] = "constructed"

    numerics = None
    framing = None
    if args.differences:
        with open(os.path.join(args.differences, "release_file.json"), "r", encoding="utf-8") as handle:
            release = json.load(handle)
        with open(os.path.join(args.differences, "baseline_file.json"), "r", encoding="utf-8") as handle:
            baseline = json.load(handle)
        with open(os.path.join(args.differences, "framing.json"), "r", encoding="utf-8") as handle:
            framing_diffs = json.load(handle)
        numerics = {"release_file": release["inputs"], "baseline_file": baseline["inputs"]}
        for section in numerics.values():
            for name, measured in section.items():
                if measured["max_abs_diff"] > RULE:
                    raise SystemExit("%s: %.9g above the numeric rule" % (name, measured["max_abs_diff"]))
                if measured["nan_or_inf"]:
                    raise SystemExit("%s: the port produced NaN or Inf" % name)
        framing = framing_diffs

    document = {
        "device": "cpu",
        "numeric_rule": {"max_abs_diff": RULE, "forbids": ["NaN", "Inf"]},
        "images": {
            "release": environments["release"],
            "baseline": environments["baseline"],
        },
        "weights": {
            "release_safetensors": {"sha256": RELEASE_WEIGHTS_SHA256, "bytes": 1239740},
            "release_export_torchscript": {"sha256": RELEASE_EXPORT_SHA256, "bytes": 2241404},
            "baseline_onnx": {"sha256": BASELINE_ASSET_SHA256, "bytes": 1245151},
            "baseline_bundled_asset": {
                "sha256": environments["baseline"].get("bundled_asset_sha256"),
                "equal_to_the_loaded_file": environments["baseline"].get("bundled_asset_sha256") == environments["baseline"].get("model_sha256"),
            },
        },
        "inputs": {"human-clip": human, "silence-and-tone": constructed},
        "arrays": arrays,
        "numerics": numerics,
        "framing": framing,
    }
    write_bytes(os.path.join(args.golden, "PROVENANCE.json"), (json.dumps(document, indent=2) + "\n").encode())


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)

    p = sub.add_parser("inputs")
    p.add_argument("--source", required=True)
    p.add_argument("--route", required=True, choices=("release", "baseline"))
    p.add_argument("--out", required=True)
    p.set_defaults(run=mode_inputs)

    p = sub.add_parser("decode-check")
    p.add_argument("--source", required=True)
    p.add_argument("--expect", required=True)
    p.add_argument("--golden", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(run=mode_decode_check)

    p = sub.add_parser("release")
    p.add_argument("--golden", required=True)
    p.add_argument("--package", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--expect", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(run=mode_release)

    p = sub.add_parser("baseline")
    p.add_argument("--golden", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--bundled", required=True)
    p.add_argument("--expect", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(run=mode_baseline)

    p = sub.add_parser("finalize")
    p.add_argument("--golden", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--differences")
    p.set_defaults(run=mode_finalize)

    args = parser.parse_args(argv)
    if args.mode == "release":
        sys.path.insert(0, args.package)
    args.run(args)


if __name__ == "__main__":
    main(sys.argv[1:])
