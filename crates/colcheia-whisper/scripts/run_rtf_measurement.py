#!/usr/bin/env python3
"""Run interleaved, guarded encoder-line RTF measurements on the host."""

import argparse
import collections
import hashlib
import json
import math
import os
import re
import select
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

from voice_text import word_agreement
from rocm_userspace import HIP_VERSION_COMMAND, ROCM_CORE_LIB

ROOT = Path(__file__).resolve().parents[3]
CRATE = ROOT / "crates" / "colcheia-whisper"
IMAGE_CANDIDATE = os.environ.get(
    "WHISPER_IMAGE",
    "ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697",
)
IMAGE_BASELINE = os.environ.get("SPEAKEASY_IMAGE", "ghcr.io/donicrosby/speakeasy:rocm")
CHECKPOINT = CACHE = TARGET = None
GPU_GROUP = None
GPU_SYSFS = Path("/sys/class/drm/card1/device")
MEMBERSHIP = "speakeasy_speakeasy_models"
RTF_BINARY = "/target/release/whisper-rtf"
BUILD_PROFILE = "release"
RAW = CRATE / "results" / "raw" / "rtf-host"

GPU_TENANTS = ["comfyui", "lemonade-server", "speakeasy", "insanely-fast-whisper-rocm"]
CANDIDATE_NAME = f"colcheia-rtf-candidate-{os.getpid()}"
BASELINE_NAME = f"colcheia-rtf-baseline-{os.getpid()}"
MAX_SYSTEM_MEM_USED = 0.90
SAMPLE_SECONDS = 1.0
SAMPLE_RATE = 16000
WARMUPS = 10
REPETITIONS = 5

_current_raw_file = None

def runtime_settings():
    """Read paths supplied by the caller when a measurement actually starts."""
    return {
        "checkpoint": Path(os.environ["WHISPER_CHECKPOINT_HOST"]).resolve(),
        "cache": Path(os.environ["WHISPER_CACHE_HOST"]).resolve(),
        "target": Path(os.environ["WHISPER_TARGET_HOST"]).resolve(),
        "gpu_group": os.environ["WHISPER_GPU_GID"],
        "gpu_sysfs": Path(os.environ.get("WHISPER_GPU_SYSFS", "/sys/class/drm/card1/device")),
        "membership": os.environ.get("SPEAKEASY_MODELS_VOLUME", "speakeasy_speakeasy_models"),
        "rtf_binary": os.environ.get("WHISPER_RTF_BINARY", "/target/release/whisper-rtf"),
        "build_profile": os.environ.get("WHISPER_RTF_PROFILE", "release"),
        "raw": CRATE / "results" / "raw" / "rtf-host",
    }


def configure_runner(settings):
    global CHECKPOINT, CACHE, TARGET, GPU_GROUP, GPU_SYSFS, MEMBERSHIP, RTF_BINARY, BUILD_PROFILE, RAW
    CHECKPOINT = settings["checkpoint"]
    CACHE = settings["cache"]
    TARGET = settings["target"]
    GPU_GROUP = settings["gpu_group"]
    GPU_SYSFS = settings["gpu_sysfs"]
    MEMBERSHIP = settings["membership"]
    RTF_BINARY = settings["rtf_binary"]
    BUILD_PROFILE = settings["build_profile"]
    RAW = settings["raw"]
    RAW.mkdir(parents=True, exist_ok=True)


def reference_suppression():
    provenance = json.loads((CRATE / "golden" / "PROVENANCE.json").read_text(encoding="utf-8"))
    decoder = provenance["decoder"]
    return {
        "suppress_tokens": [int(token) for token in decoder["suppress_tokens"]],
        "begin_suppress_tokens": [int(token) for token in decoder["begin_suppress_tokens"]],
        "eos_token_id": 50257,
        "forced_prefix": [int(token) for token in decoder["forced_prefix"]],
    }


def effective_generated_bound(max_length, prefix_length):
    start_step = max(prefix_length - 1, 0)
    return min(max_length // 2, max_length - start_step)


def assert_baseline_layout(returned_ids, forced_prefix):
    """Accept generated-only ids and refuse prompt-led or start-token-led layouts."""
    returned = [int(token) for token in returned_ids]
    prefix = [int(token) for token in forced_prefix]
    if len(returned) >= len(prefix) and returned[:len(prefix)] == prefix:
        layout = "contains the forced prompt"
    elif prefix and returned and returned[0] == prefix[-1]:
        layout = "starts with the start token"
    else:
        return returned
    raise ValueError(f"baseline returned sequence {layout}; first eight ids: {returned[:8]}")


def token_identity(candidate_ids, baseline_ids, eos_token_id=50257, candidate_stop="eos", baseline_stop="eos"):
    """Compare transcriptions, keeping stop causes separate from identity."""
    candidate = [int(token) for token in candidate_ids]
    baseline = [int(token) for token in baseline_ids]
    candidate_transcription = candidate[:-1] if candidate and candidate[-1] == eos_token_id else candidate
    baseline_transcription = baseline
    leading = 0
    for candidate_id, baseline_id in zip(candidate_transcription, baseline_transcription):
        if candidate_id != baseline_id:
            break
        leading += 1
    difference = None
    if leading < len(candidate_transcription) and leading < len(baseline_transcription):
        difference = {"index": leading, "candidate_id": candidate_transcription[leading],
                      "baseline_id": baseline_transcription[leading]}
    return {
        "identical": candidate_transcription == baseline_transcription,
        "identical_leading": leading,
        "first_difference": difference,
        "candidate_stop": candidate_stop,
        "baseline_stop": baseline_stop,
        "candidate_transcription_ids": candidate_transcription,
        "baseline_transcription_ids": baseline_transcription,
    }


def decode_token_identity(candidate_sample, baseline_sample, eos_token_id):
    """Compare one pair of arm samples and retain their individual stop reasons."""
    result = token_identity(
        candidate_sample["token_ids"],
        baseline_sample["token_ids"],
        eos_token_id,
        candidate_sample["stop"],
        baseline_sample["stop"],
    )
    result.pop("candidate_transcription_ids")
    result.pop("baseline_transcription_ids")
    return result


def resolve_fixture_path(crate_root, fixture=None):
    """Resolve the default synthetic mel or a named voice fixture mel."""
    if not fixture:
        return crate_root / "golden" / "mel_input_f16.npy"
    return resolve_fixture_directory(crate_root, fixture) / "mel_input_f16.npy"


def fixture_transcript(crate_root, fixture):
    """Read the selected voice fixture's committed transcript."""
    if not fixture:
        raise ValueError("text agreement requires a voice fixture")
    return (crate_root / "golden" / "voice" / fixture / "transcript.txt").read_text(encoding="utf-8")


def suppression_hashes(token_ids):
    payload = json.dumps(list(token_ids), separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def require_suppression_parity(ready, reference):
    mismatches = []
    for name in ("suppress_tokens", "begin_suppress_tokens"):
        expected = reference[name]
        expected_hash = suppression_hashes(expected)
        actual_hash = ready.get(f"{name}_sha256")
        actual_len = ready.get(f"{name}_len")
        if actual_hash != expected_hash or actual_len != len(expected):
            mismatches.append(
                f"{name} mismatch: baseline len={actual_len} sha256={actual_hash}; "
                f"reference len={len(expected)} sha256={expected_hash}"
            )
    if mismatches:
        raise RuntimeError("baseline suppression parity refused: " + "; ".join(mismatches))


# Every field the measurement runner reads from each baseline reply, in one
# place: the ready probe checks the ready sets against the real library
# before a device session, and the host tests assert the operation replies
# carry their set — a writer that drops a field the runner reads fails.
OWED_BASELINE_READY_DECODE_KEYS = (
    "event", "decode",
    "suppress_tokens_len", "suppress_tokens_sha256",
    "begin_suppress_tokens_len", "begin_suppress_tokens_sha256",
    "effective_generated_bound",
    "ctranslate2", "faster_whisper", "torch", "hip", "prompt",
)
OWED_BASELINE_READY_ENCODER_KEYS = (
    "event", "input_shape", "input_dtype", "ctranslate2", "torch", "hip",
)
OWED_BASELINE_ENCODER_MEASURE_KEYS = ("event", "elapsed_seconds")
OWED_BASELINE_DECODE_MEASURE_KEYS = (
    "event", "token_ids", "generated", "elapsed_seconds", "transcript",
)
OWED_BASELINE_NOT_MEASURED_KEYS = ("event",)

# The long-form line's replies: the candidate service's ready record,
# measure sample and breakdown, and the baseline's ready record and measure
# sample.
OWED_CANDIDATE_LONG_FORM_READY_KEYS = (
    "event", "device", "userspace", "detector_weights_sha256", "waveform_sha256",
    "options",
)
OWED_CANDIDATE_LONG_FORM_SAMPLE_KEYS = (
    "event", "elapsed_seconds", "windows", "generated", "stop", "segments",
)
# The breakdown reply is recorded whole for the record to read: the runner
# keys nothing inside its data block, so the two fields it takes are pinned
# and the block's own shape is the writer's contract test's.
OWED_CANDIDATE_LONG_FORM_BREAKDOWN_KEYS = ("event", "data")
OWED_BASELINE_READY_LONG_FORM_KEYS = (
    "event", "line", "language", "vad_filter", "vad_parameters",
    "ctranslate2", "faster_whisper", "torch", "hip", "model_snapshot",
)
OWED_BASELINE_LONG_FORM_MEASURE_KEYS = ("event", "elapsed_seconds", "segments")


def require_owed_keys(reply, owed, what):
    """Refuse a reply that drops a field the runner reads."""
    missing = [key for key in owed if key not in reply]
    if missing:
        raise RuntimeError(f"{what} reply is missing {missing}")


def require_long_form_environment():
    """Refuse a long-form session before any container when a variable is unset."""
    for name in (
        "WHISPER_CHECKPOINT_HOST", "WHISPER_CACHE_HOST", "WHISPER_TARGET_HOST",
        "WHISPER_GPU_GID", "WHISPER_DETECTOR_WEIGHTS_HOST",
    ):
        if not os.environ.get(name):
            raise RuntimeError(f"set {name} before a long-form session")


def resolve_fixture_directory(crate_root, fixture):
    """Resolve one voice fixture set's directory under the golden root."""
    if not fixture or Path(fixture).name != fixture or fixture in {".", ".."}:
        raise ValueError("fixture name must be one path component")
    return crate_root / "golden" / "voice" / fixture


AUDIO_SUFFIXES = (".flac", ".wav", ".mp3")


def fixture_audio(fixture_directory):
    """The one committed audio file a fixture set carries."""
    candidates = sorted(
        path for path in fixture_directory.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    )
    if len(candidates) != 1:
        names = [path.name for path in candidates]
        raise FileNotFoundError(
            f"{fixture_directory} holds {len(candidates)} audio files, expected one: {names}"
        )
    return candidates[0]


# The baseline image's own reader decodes the fixture audio; the waveform is
# the exact bytes both arms are then fed.
WAVEFORM_READER = (
    "import sys\n"
    "import numpy as np\n"
    "from faster_whisper.audio import decode_audio\n"
    "samples = decode_audio('/audio/' + sys.argv[1], sampling_rate=%d)\n"
    "np.save('/out/waveform.npy', np.asarray(samples, dtype='<f4').reshape(1, -1))\n"
) % SAMPLE_RATE


def waveform_container_command(fixture_directory, output_directory, audio_name, image=None):
    """The bounded, device-free container that decodes a fixture's audio."""
    return [
        "docker", "run", "--rm", "--network", "none",
        "--user", "1000:1000", "-e", "HOME=/tmp",
        "--cpus", "4", "--memory", "12g", "--memory-swap", "12g",
        "-v", f"{fixture_directory}:/audio:ro",
        "-v", f"{output_directory}:/out",
        image or IMAGE_BASELINE,
        "/app/.venv/bin/python3", "-c", WAVEFORM_READER, audio_name,
    ]


def decode_fixture_waveform(fixture_directory, audio, output_path):
    """Decode one fixture's committed audio to a `(1, N)` f32 `.npy`."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    run(waveform_container_command(fixture_directory, Path(output_path).parent, audio.name))
    return output_path


def read_waveform_samples(path):
    """The sample count of a `(1, N)` little-endian f32 `.npy` waveform."""
    data = Path(path).read_bytes()
    if len(data) < 10 or data[:6] != b"\x93NUMPY":
        raise ValueError(f"{path} is not an npy file")
    if data[6] == 1:
        offset, length = 10, struct.unpack("<H", data[8:10])[0]
    else:
        offset, length = 12, struct.unpack("<I", data[8:12])[0]
    header = data[offset:offset + length].decode("latin-1")
    if "'<f4'" not in header or "'fortran_order': False" not in header:
        raise ValueError(f"{path} is not a C-order little-endian f32 array: {header}")
    match = re.search(r"'shape':\s*\(([^)]*)\)", header)
    if not match:
        raise ValueError(f"{path} carries no shape: {header}")
    shape = tuple(int(field) for field in match.group(1).split(",") if field.strip())
    if len(shape) != 2 or shape[0] != 1:
        raise ValueError(f"{path} is not a (1, N) waveform: {shape}")
    payload = data[offset + length:]
    if len(payload) != shape[1] * 4:
        raise ValueError(f"{path} carries {len(payload)} bytes for {shape[1]} f32 samples")
    return shape[1]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def segment_text_sha256(segments):
    """The sha256 of the segments' texts in order, newline-joined as UTF-8."""
    text = "\n".join(str(segment["text"]) for segment in segments)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def require_baseline_input_contract(metadata):
    """Refuse a baseline encoder ready whose input contract drifted."""
    if metadata.get("input_shape") != [128, 3000] or metadata.get("input_dtype") != "float32":
        raise RuntimeError(f"baseline input contract mismatch: {metadata}")


def summarize_baseline_bound(generated, ready):
    """Attach the library's effective generated bound and derived stop reason."""
    bound = int(ready["effective_generated_bound"])
    return {
        "generated": generated,
        "effective_generated_bound": bound,
        "stop": "max_length" if generated >= bound else "eos",
    }


def candidate_decode_sample(reply, bound):
    """Build the candidate record sample from the fields its reply carries."""
    token_ids = [int(token) for token in reply["token_ids"]]
    return {
        "token_ids": token_ids,
        "generated": reply["generated"],
        "last_token_id": token_ids[-1] if token_ids else None,
        "stop": reply["stop"],
        "baseline_effective_generated_bound": bound,
        "transcript": reply.get("transcript", ""),
    }


def baseline_decode_sample(reply, summary):
    """Build the baseline record sample from the fields its reply carries."""
    token_ids = [int(token) for token in reply["token_ids"]]
    return {
        "token_ids": token_ids,
        "generated": reply["generated"],
        "last_token_id": token_ids[-1] if token_ids else None,
        "stop": summary["stop"],
        "effective_generated_bound": summary["effective_generated_bound"],
        "transcript": reply.get("transcript", ""),
    }


def first_difference_diagnostic(candidate_diagnostic, baseline_diagnostic, identity, radius=1):
    difference = identity["first_difference"]
    if difference is None:
        return {"first_difference": None, "neighborhood": []}
    center = difference["index"]
    neighborhood = []
    for index in range(max(0, center - radius), center + radius + 1):
        row = {"index": index}
        for arm, diagnostic in (("candidate", candidate_diagnostic), ("baseline", baseline_diagnostic)):
            leading = diagnostic.get("leading", [])
            if index >= len(leading):
                row[arm] = None
                continue
            row[arm] = leading[index]
        neighborhood.append(row)
    return {"first_difference": difference, "neighborhood": neighborhood}


def run_first_difference_diagnostic(candidate, baseline, identity, batch=1):
    """Request diagnostic operations only after timed calls have completed."""
    differences = [item for item in identity if item["first_difference"] is not None]
    if not differences:
        return {"first_difference": None, "neighborhood": []}
    first = differences[0]
    candidate_diagnostic = candidate.call("diagnostic", batch)
    baseline_diagnostic = baseline.call("diagnostic", batch)
    return first_difference_diagnostic(candidate_diagnostic, baseline_diagnostic, first)



def container_rss(container_name, container_pid):
    """The container's resident set size.

    The host /proc entry is reachable where the runner shares the host PID
    namespace; where it does not (the host PID is not a valid path in the
    runner's own namespace), `docker stats` reads the container's cgroup
    memory instead.
    """
    try:
        status = Path(f"/proc/{container_pid}/status").read_text()
        return next(
            int(row.split()[1]) * 1024
            for row in status.splitlines()
            if row.startswith("VmRSS:")
        )
    except (OSError, StopIteration, ValueError):
        pass
    completed = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container_name],
        capture_output=True,
        text=True,
    )
    match = re.match(r"([\d.]+)\s*(KiB|MiB|GiB|B)", completed.stdout.strip())
    if not match:
        return None
    scale = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}
    return int(float(match.group(1)) * scale[match.group(2)])


def run(command, **kwargs):
    return subprocess.run(command, check=True, text=True, capture_output=True, **kwargs)


def read_candidate_userspace(container_name):
    """Read the HIP userspace version from the running candidate container.

    The read is the loader-path toolkit's own hipconfig, addressed by path
    (the HIP_VERSION_COMMAND constant) — not the hipconfig the container's
    PATH resolves, which reports the Python SDK's build for the image's
    torch. The read goes through the same command helper as the container-pid
    read, so a host test stubs the helper the same way. The recorded version
    is the first dash-separated field of the reported line; the whole line
    goes to the run's raw stream in a record of its own. A failed read
    refuses the session: there is no typed fallback.
    """
    try:
        completed = run(["docker", "exec", container_name, *HIP_VERSION_COMMAND])
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"reading the candidate userspace version from {container_name} failed: {error}"
        ) from error
    line = completed.stdout.strip()
    if not line:
        raise RuntimeError(
            f"reading the candidate userspace version from {container_name} printed nothing"
        )
    version = line.split("-", 1)[0]
    append_jsonl({
        "kind": "candidate_userspace",
        "container": container_name,
        "reported_line": line,
        "userspace_version": version,
    })
    return version


def integer(path):
    return int(Path(path).read_text().strip())


def system_memory(path=Path("/proc/meminfo")):
    values = {}
    try:
        for line in Path(path).read_text().splitlines():
            name, separator, value = line.partition(":")
            if name in {"MemTotal", "MemAvailable"}:
                if not separator or not value.split():
                    raise ValueError(f"invalid {name} value in host memory information")
                values[name] = int(value.split()[0]) * 1024
    except (OSError, ValueError) as error:
        raise RuntimeError(f"cannot read host memory information: {error}") from error
    try:
        total = values["MemTotal"]
        available = values["MemAvailable"]
    except KeyError as error:
        raise RuntimeError(f"missing {error.args[0]} in host memory information") from error
    if total <= 0 or available < 0 or available > total:
        raise ValueError("invalid host memory values")
    return total, available


def system_mem_used_fraction(path=Path("/proc/meminfo")):
    total, available = system_memory(path)
    return (total - available) / total


def memory_watchdog_reason(used_fraction):
    if used_fraction is not None and (math.isnan(used_fraction) or not 0.0 <= used_fraction <= 1.0):
        return f"invalid system_mem_used_fraction={used_fraction!r}"
    if used_fraction is not None and used_fraction > MAX_SYSTEM_MEM_USED:
        return (
            f"system_mem_used_fraction={used_fraction:.6f} "
            f"exceeds {MAX_SYSTEM_MEM_USED:.2f}"
        )
    return None


def gpu_clock():
    # The active DPM level marker in pp_dpm_sclk is the reliable load signal on
    # this APU: idle sits at the low level (~600 MHz) and real work pins the top
    # level (~2900 MHz). gpu_busy_percent is NOT usable — the CubeCL HIP runtime
    # keeps a resident server that holds the driver's busy counter at 100 % while
    # the clock stays idle (see the record's autotune/quiet-window section).
    record = {"hwmon_freq1_input_hz": None, "pp_dpm_sclk": None, "sclk_current_mhz": None, "sclk_max_mhz": None}
    paths = sorted(GPU_SYSFS.glob("hwmon/hwmon*/freq1_input"))
    if paths and paths[0].exists():
        record["hwmon_freq1_input_hz"] = integer(paths[0])
    pstate = GPU_SYSFS / "pp_dpm_sclk"
    if pstate.exists():
        text = pstate.read_text().strip()
        record["pp_dpm_sclk"] = text
        current = max_level = None
        for line in text.splitlines():
            match = re.match(r"\s*\d+:\s*(\d+)Mhz\s*(\*?)", line)
            if match:
                value = int(match.group(1))
                if match.group(2) == "*":
                    current = value
                max_level = value if max_level is None else max(max_level, value)
        record["sclk_current_mhz"] = current
        record["sclk_max_mhz"] = max_level
    return record


def docker_stats(names):
    # Enumerate every running container rather than naming them: `docker stats`
    # exits non-zero when any named container is absent, and a named list also
    # blind-spots a stray container that is not on the tenant list (one such
    # 100 %-CPU debug container was found this way).
    completed = run(
        ["docker", "stats", "--no-stream", "--format", "{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}\t{{.MemPerc}}"]
    )
    result = {}
    for row in completed.stdout.splitlines():
        name, cpu, memory, percent = row.split("\t", 3)
        if name not in names:
            continue
        result[name] = {
            "cpu_percent": float(cpu.rstrip("%")),
            "memory": memory,
            "memory_percent": float(percent.rstrip("%")),
        }
    return result


def gpu_device_holders():
    """Enumerate all running containers granted GPU device nodes."""
    holders = set()
    for container_id in run(["docker", "ps", "-q"]).stdout.splitlines():
        inspected = json.loads(run(["docker", "inspect", container_id]).stdout)[0]
        devices = inspected.get("HostConfig", {}).get("Devices") or []
        if any(
            device.get("PathOnHost") in {"/dev/kfd", "/dev/dri"}
            for device in devices
        ):
            holders.add(inspected["Name"].lstrip("/"))
    return holders


def agent_sandbox_names():
    """Containers running the image of the shell this runner runs in.

    A sandbox is granted the GPU device nodes by default, so it appears among
    the device holders; its CPU load is processor work, not a co-tenant's use
    of the accelerator. The gate records these containers' CPU beside the
    co-tenant violations and never counts them as tenants. An own image that
    cannot be read names no sandbox, leaving the gate as it was.
    """
    try:
        image = run(["docker", "inspect", "-f", "{{.Config.Image}}", os.uname().nodename]).stdout.strip()
        if not image:
            return set()
        listed = run(["docker", "ps", "--filter", f"ancestor={image}",
                      "--format", "{{.Names}}"])
    except (subprocess.CalledProcessError, FileNotFoundError):
        return set()
    return {line.strip().lstrip("/") for line in listed.stdout.splitlines() if line.strip()}


def drm_process_memory(container_name):
    """Read GPU memory allocated by processes inside a container."""
    command = [
        "docker", "exec", container_name, "sh", "-c",
        "for f in /proc/[0-9]*/fdinfo/*; do "
        "grep -hE '^drm-memory-(gtt|vram):' \"$f\" 2>/dev/null; done",
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    values = {"gtt": 0, "vram": 0}
    for line in completed.stdout.splitlines():
        match = re.match(r"drm-memory-(gtt|vram):\s*(\d+) KiB", line)
        if match:
            values[match.group(1)] = max(values[match.group(1)], int(match.group(2)) * 1024)
    return values if any(values.values()) else {}

def snapshot(arm, batch, repetition, excluded=(), wait_seconds=180):
    deadline = time.monotonic() + wait_seconds
    while True:
        record = _snapshot_once(arm, batch, repetition, excluded)
        if record["quiet"]:
            append_jsonl({"kind": "snapshot", **record})
            return record
        if time.monotonic() >= deadline:
            append_jsonl({"kind": "snapshot_refused", **record})
            raise RuntimeError("quiet-window gate refused measurement: " + json.dumps(record, sort_keys=True))
        time.sleep(2.0)


def _snapshot_once(arm, batch, repetition, excluded=()):
    holders = gpu_device_holders()
    sandboxes = agent_sandbox_names()
    # Gate and record every GPU-device holder, not only the known tenants and
    # the arm's own containers: a stray container granted the GPU nodes — the
    # exact case the enumerate-all `docker_stats` above exists to catch — must
    # reach both the CPU gate and the snapshot's `docker_stats` field.
    names = list(dict.fromkeys(GPU_TENANTS + [CANDIDATE_NAME, BASELINE_NAME] + sorted(holders)))
    stats = docker_stats(names)
    sandbox_stats = docker_stats(sorted(sandboxes))
    busy = integer(GPU_SYSFS / "gpu_busy_percent")
    clock = gpu_clock()
    load = os.getloadavg()
    total_memory, mem_available = system_memory()
    mem_used_fraction = (total_memory - mem_available) / total_memory
    cpu_violations = {
        name: data["cpu_percent"]
        for name, data in stats.items()
        if name in holders
        and name not in excluded
        and name not in sandboxes
        and data["cpu_percent"] > 10.0
    }
    # The busy counter and clocks are evidence fields, not quiet signals; the
    # predicate excludes only active GPU-device co-tenants above the CPU
    # threshold, and the guard assumes no build runs beside the measurement.
    host_quiet = None
    mem_quiet = None
    gpu_quiet = None
    record = {
        "arm": arm,
        "batch": batch,
        "repetition": repetition,
        "timestamp_unix": time.time(),
        "gpu_busy_percent": busy,
        "gpu_busy_percent_note": "Recorded but not used as the quiet-window gate; the resident HIP context may hold it at 100% while idle.",
        "mem_info_vram_used_bytes": integer(GPU_SYSFS / "mem_info_vram_used"),
        "mem_info_gtt_used_bytes": integer(GPU_SYSFS / "mem_info_gtt_used"),
        "gpu_clock": clock,
        "host_load_average": load,
        "host_mem_available_bytes": mem_available,
        "system_mem_used_fraction": mem_used_fraction,
        "docker_stats": stats,
        "gpu_quiet": gpu_quiet,
        "host_quiet": host_quiet,
        "mem_quiet": mem_quiet,
        "co_tenants_quiet": not cpu_violations,
        "co_tenant_cpu_violations": cpu_violations,
        "agent_sandbox_cpu": {
            name: data["cpu_percent"] for name, data in sandbox_stats.items()
        },
        "quiet": not cpu_violations,
        "gpu_device_holders": sorted(holders),
        "device_gtt_by_container": {
            name: drm_process_memory(name)
            for name in holders
            if name not in {CANDIDATE_NAME, BASELINE_NAME, "lemonade-server"}
        },
        "resident_llm_gtt_bytes": drm_process_memory("lemonade-server").get("gtt"),
        "resident_llm_gtt_note": "DRM fdinfo allocation of the largest single process in the container's PID namespace (the maximum across its matched fdinfo lines), not a sum across processes.",
    }
    return record


def start_run(run_id):
    """Open this run's own raw file; a reused run id refuses.

    The file is created exclusively — `<run id>.jsonl` under the raw
    directory — so a second run in one tree never appends to the first
    run's evidence.
    """
    global _current_raw_file
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{run_id}.jsonl"
    try:
        with path.open("x", encoding="utf-8"):
            pass
    except FileExistsError:
        raise RuntimeError(f"run id {run_id} already has a raw file: {path}") from None
    _current_raw_file = path
    return path


def append_jsonl(value):
    if _current_raw_file is None:
        # An error raised before any run started still owes its record: it
        # gets a file of its own, named by an id minted at this moment, and
        # never joins another run's file.
        start_run(f"run-error-{time.time_ns()}-{os.getpid()}")
    with _current_raw_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def container_command(name, image, batch_memory, command, candidate, autotune_log=False, line="encoder", relative_mel="golden/mel_input_f16.npy", long_form_waveform=None, detector_weights=None):
    docker = [
        "docker", "run", "--rm", "-i", "--name", name,
        "--network", "none",
        "--device", "/dev/kfd", "--device", "/dev/dri",
        "--group-add", "video", "--group-add", GPU_GROUP,
        "--memory", batch_memory, "--memory-swap", batch_memory,
        "--workdir", "/repo/crates/colcheia-whisper",
        "-v", f"{CHECKPOINT}:/checkpoint:ro",
        "-v", f"{ROOT}:/repo:ro",
        "-v", f"{CACHE}:/cache",
        "-v", f"{TARGET}:/target:ro",
        "-v", f"{RAW}:/out",
        "-e", "WHISPER_CHECKPOINT=/checkpoint",
        "-e", f"WHISPER_GOLDEN_INPUT=/repo/crates/colcheia-whisper/{relative_mel}",
        "-e", "XDG_CACHE_HOME=/cache",
    ]
    if candidate:
        # The candidate needs the ROCm 7.13 userspace on the loader path; the
        # baseline image already exports its own (the venv's bundled ROCm).
        docker += ["-e", f"LD_LIBRARY_PATH={ROCM_CORE_LIB}"]
        docker += ["-e", "WHISPER_RTF_RESULTS_DIR=/out"]
        if long_form_waveform is not None:
            docker += [
                "-v", f"{long_form_waveform}:/waveform.npy:ro",
                "-e", "WHISPER_LONG_FORM_WAVEFORM=/waveform.npy",
            ]
        if detector_weights is not None:
            docker += [
                "-v", f"{detector_weights}:/detector.onnx:ro",
                "-e", "VOICE_ACTIVITY_BASELINE_WEIGHTS=/detector.onnx",
            ]
        binary = RTF_BINARY
        if autotune_log:
            docker += ["-e", "CUBECL_DEBUG_LOG=/out/cubecl-autotune.log"]
        mode = {"decode": "decode-serve", "long-form": "long-form-serve"}.get(line, "serve")
        runline = f"mkdir -p /cache/cubecl && exec {binary} {mode}"
        return docker + [image, "sh", "-c", runline]
    docker += ["-v", f"{MEMBERSHIP}:/models:ro"]
    baseline = ["/app/.venv/bin/python3", "/repo/crates/colcheia-whisper/scripts/rtf_baseline.py", "serve"]
    if line == "decode":
        baseline += ["--decode", "greedy"]
    elif line == "long-form":
        if long_form_waveform is None:
            raise ValueError("the long-form baseline arm needs the waveform file")
        docker += [
            "-v", f"{long_form_waveform}:/waveform.npy:ro",
            "-e", "WHISPER_LONG_FORM_WAVEFORM=/waveform.npy",
        ]
        baseline += ["--long-form"]
    return docker + [image] + baseline


def docker_kill(name):
    """Stop one of this runner's service containers.

    The production kill command; a ``Service`` built over a stub process takes
    a recording stand-in at construction instead, so a host test's cleanup
    never reaches the real binary.
    """
    subprocess.run(["docker", "kill", name], capture_output=True, text=True)


class Service:
    """One measurement service process and its line protocol.

    `process_command` and `container_pid_read` default to the production
    container path (`docker run` and `docker inspect`); a host test injects a
    stub command and a stub pid read. The deadlines keep the production
    defaults and are injectable so a test can wait a short bound.
    """

    STDERR_TAIL_LINES = 30
    DRAIN_JOIN_SECONDS = 2.0

    def __init__(self, name, image=None, memory=None, candidate=False, autotune_log=False,
                 line="encoder", relative_mel="golden/mel_input_f16.npy",
                 long_form_waveform=None, detector_weights=None,
                 process_command=None, container_pid_read=None, kill_command=None,
                 ready_deadline=600.0, call_deadline=1800.0, autotune_deadline=600.0):
        self.name = name
        self.ready_deadline = ready_deadline
        self.call_deadline = call_deadline
        self.autotune_deadline = autotune_deadline
        self.kill_command = kill_command if kill_command is not None else docker_kill
        self._managed_container = process_command is None
        if process_command is None:
            command = container_command(name, image, memory, None, candidate, autotune_log,
                                        line, relative_mel, long_form_waveform, detector_weights)
        elif callable(process_command):
            command = process_command()
        else:
            command = process_command
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.stderr_tail_lines = collections.deque(maxlen=self.STDERR_TAIL_LINES)
        self.stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self.stderr_thread.start()
        self.container_pid = None
        started = time.monotonic()
        ready, cause = self._readline(time.monotonic() + ready_deadline)
        if ready is None:
            self._abort_after_failed_start()
            raise RuntimeError(self._compose_error("while reporting ready", cause, started))
        self.metadata = json.loads(ready)
        if self.metadata.get("event") != "ready":
            self._abort_after_failed_start()
            raise RuntimeError(f"{self.name} startup failed: {ready}; stderr={self.stderr_tail()}")
        if container_pid_read is None:
            self.container_pid = self._container_pid()
        else:
            self.container_pid = container_pid_read()
        append_jsonl({"kind": "service_ready", "container": name, "metadata": self.metadata})

    def _container_pid(self):
        pid = run(["docker", "inspect", "--format", "{{.State.Pid}}", self.name]).stdout.strip()
        return int(pid)

    def _abort_after_failed_start(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self._managed_container:
            self.kill_command(self.name)
        for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
            if pipe is not None:
                pipe.close()
        self.stderr_thread.join(timeout=self.DRAIN_JOIN_SECONDS)

    def _drain_stderr(self):
        assert self.process.stderr is not None
        for line in self.process.stderr:
            self.stderr_tail_lines.append(line.rstrip("\n"))

    def stderr_tail(self):
        return list(self.stderr_tail_lines)

    def _readline(self, deadline):
        """Wait for one stdout line: return (line, None) or (None, cause).

        The cause names which of the three no-line outcomes happened — the
        process exited (with its code), stdout closed while the process was
        alive, or the deadline passed with the process still running — so the
        composed error never describes one as another.
        """
        assert self.process.stdout is not None
        fd = self.process.stdout.fileno()
        while time.monotonic() < deadline:
            ready, _, _ = select.select([fd], [], [], 0.25)
            if ready:
                line = self.process.stdout.readline()
                if line == "":
                    # EOF means every writer closed the pipe: a process that
                    # just exited may still be finalizing, so reap it briefly
                    # before concluding stdout closed on a live process.
                    try:
                        code = self.process.wait(timeout=1.0)
                        return None, ("exit", code)
                    except subprocess.TimeoutExpired:
                        return None, ("stdout_closed",)
                line = line.rstrip("\n")
                if line:
                    return line, None
            if self.process.poll() is not None:
                return None, ("exit", self.process.returncode)
        return None, ("deadline",)

    def _compose_error(self, operation, cause, started):
        # The drain thread may still hold the last lines in the pipe when the
        # exit is noticed: join it (bounded) before reading the tail. The tail
        # is a deque the drain appends to, so reading it never consumes it.
        self.stderr_thread.join(timeout=self.DRAIN_JOIN_SECONDS)
        tail = self.stderr_tail()
        elapsed = time.monotonic() - started
        kind = cause[0]
        if kind == "exit":
            what = f"exited with code {cause[1]} after {elapsed:.1f}s {operation}"
        elif kind == "stdout_closed":
            what = f"closed stdout after {elapsed:.1f}s {operation} (the process is still running)"
        else:
            what = f"reported no line within the deadline; the process is still running after {elapsed:.1f}s {operation}"
        return f"{self.name} {what}; stderr tail (last {len(tail)} lines): {tail}"

    def call(self, operation, batch):
        if self.process.poll() is not None:
            raise RuntimeError(f"{self.name} exited before {operation}; stderr={self.stderr_tail()}")
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps({"operation": operation, "batch": batch}) + "\n")
        self.process.stdin.flush()
        baseline_gtt = integer(GPU_SYSFS / "mem_info_gtt_used")
        monitor_stop = threading.Event()
        monitor_error = []
        peaks = {"rss_bytes": 0, "gtt_delta_bytes": 0, "system_mem_used_fraction": None}
        monitor = threading.Thread(
            target=self._watch_memory,
            args=(monitor_stop, baseline_gtt, peaks, monitor_error),
            daemon=True,
        )
        monitor.start()
        deadline = self.autotune_deadline if operation == "autotune" else self.call_deadline
        started = time.monotonic()
        line, cause = self._readline(time.monotonic() + deadline)
        if monitor:
            monitor_stop.set()
            monitor.join(timeout=2)
        if line is None:
            if monitor_error:
                # A watchdog kill ends the process before its reply; the
                # reason it killed must reach the reader, not only the exit.
                raise RuntimeError("memory watchdog: " + monitor_error[0])
            raise RuntimeError(self._compose_error(f"during the {operation} operation", cause, started))
        if monitor_error:
            raise RuntimeError("memory watchdog: " + monitor_error[0])
        result = json.loads(line)
        if result.get("event") in {"error", "not_measured"}:
            append_jsonl({"kind": "service_event", "container": self.name, **result})
        result["watchdog_peak"] = peaks
        return result

    def _watch_memory(self, stop, baseline_gtt, peaks, errors):
        while not stop.wait(SAMPLE_SECONDS):
            try:
                rss = container_rss(self.name, self.container_pid)
            except (OSError, StopIteration, ValueError):
                rss = None
            try:
                gtt = integer(GPU_SYSFS / "mem_info_gtt_used")
                delta = max(gtt - baseline_gtt, 0)
            except (OSError, StopIteration, ValueError):
                delta = None
            if rss is not None:
                peaks["rss_bytes"] = max(peaks["rss_bytes"], rss)
            if delta is not None:
                peaks["gtt_delta_bytes"] = max(peaks["gtt_delta_bytes"], delta)
            try:
                used_fraction = system_mem_used_fraction()
                peaks["system_mem_used_fraction"] = (
                    used_fraction
                    if peaks["system_mem_used_fraction"] is None
                    else max(peaks["system_mem_used_fraction"], used_fraction)
                )
                reason = memory_watchdog_reason(used_fraction)
                if reason:
                    errors.append(reason)
                    self.kill_command(self.name)
                    return
            except (OSError, StopIteration, ValueError, KeyError, RuntimeError) as error:
                errors.append(f"host memory usage could not be read: {error}")
                self.kill_command(self.name)
                return

    def close(self):
        if self.process.poll() is not None:
            return
        try:
            assert self.process.stdin is not None
            self.process.stdin.write('{"operation":"stop"}\n')
            self.process.stdin.flush()
            self._readline(time.monotonic() + 15)
        except (BrokenPipeError, OSError):
            pass
        if self.process.poll() is None:
            self.kill_command(self.name)
        self.process.wait(timeout=30)
        self.stderr_thread.join(timeout=2)


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2


def render_markdown(result):
    """The measurement as a markdown table set (the JSON is the machine copy)."""
    cand = result["candidate"]
    base = result["baseline"]
    b16 = result["candidate_batch16"]
    rows = [
        "| Arm | Build | Min (s) | Median (s) | RTF (median) | Repetitions (s) |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| Burn encoder (autotune off) | {result['run_id']}, batch 1 | {cand['min_seconds']:.4f} | "
        f"{cand['median_seconds']:.4f} | {cand['rtf_median']:.4f} | "
        f"{', '.join(f'{v:.4f}' for v in cand['repetitions_seconds'])} |",
        f"| CTranslate2 {base['ctranslate2']} | {result['run_id']}, batch 1 | {base['min_seconds']:.4f} | "
        f"{base['median_seconds']:.4f} | {base['rtf_median']:.4f} | "
        f"{', '.join(f'{v:.4f}' for v in base['repetitions_seconds'])} |",
        f"| Burn encoder (autotune off) | {result['run_id']}, batch 16 | {b16['min_seconds']:.4f} | "
        f"{b16['median_seconds']:.4f} | {b16['rtf_median']:.4f} | "
        f"{', '.join(f'{v:.4f}' for v in b16['repetitions_seconds'])} |",
    ]
    ratio = result["batch_1_ratio_candidate_over_baseline"]
    table = "\n".join(rows)
    return (
        f"# RTF timing summary — {result['run_id']}\n\n"
        f"{table}\n\n"
        f"Batch-1 ratio candidate/baseline: **{ratio:.3f}x**; decision rule: "
        f"**{result['decision_rule']}** (< 2.0x is \"worth building\").\n\n"
        f"Batch 16 baseline: {result['baseline_batch16']}\n"
    )


def main_encoder():
    configure_runner(runtime_settings())
    run_id = f"run-{int(time.time())}-{os.getpid()}"
    start_run(run_id)
    build_record = {
        "kind": "measurement_setup",
        "run_id": run_id,
        "candidate_image": IMAGE_CANDIDATE,
        "baseline_image": IMAGE_BASELINE,
        "candidate_checkpoint_sha256": Path(os.environ.get("WHISPER_CHECKPOINT_SHA", "" )).read_text().strip()
        if os.environ.get("WHISPER_CHECKPOINT_SHA") else None,
        "candidate_build_profile": BUILD_PROFILE,
        "baseline_model_input": {"shape": [128, 3000], "dtype": "float32", "prebatched": False},
        "warmups": 10,
        "timed_repetitions": 5,
        "batch_16_baseline_policy": "not measured: WhisperModel.encode receives one (128, 3000) float32 mel and internally adds batch dimension 1; no batch-16 baseline API is invoked.",
    }
    append_jsonl(build_record)
    candidate = None
    baseline = None
    try:
        candidate = Service(CANDIDATE_NAME, IMAGE_CANDIDATE, "12g", True)
        candidate_userspace = read_candidate_userspace(CANDIDATE_NAME)
        baseline = Service(BASELINE_NAME, IMAGE_BASELINE, "12g", False)
        require_baseline_input_contract(baseline.metadata)
        candidate.call("warmup", 1)
        baseline.call("warmup", 1)
        raw_results = {"run_id": run_id, "batches": {}}
        excluded_repetitions = []
        for repetition in range(1, 6):
            candidate_snapshot = snapshot("candidate", 1, repetition, excluded={CANDIDATE_NAME})
            c = candidate.call("measure", 1)
            declines = c.get("decline_count", 0)
            layernorm_declines = c.get("layernorm_decline_count", 0)
            append_jsonl({"kind": "timing", "arm": "candidate", "batch": 1, "repetition": repetition, "elapsed_seconds": c["elapsed_seconds"], "decline_count": declines, "layernorm_decline_count": layernorm_declines, "watchdog_peak": c.get("watchdog_peak"), "snapshot": candidate_snapshot})
            baseline_snapshot = snapshot("baseline", 1, repetition, excluded={BASELINE_NAME})
            b = baseline.call("measure", 1)
            append_jsonl({"kind": "timing", "arm": "baseline", "batch": 1, "repetition": repetition, "elapsed_seconds": b["elapsed_seconds"], "watchdog_peak": b.get("watchdog_peak"), "snapshot": baseline_snapshot})
            # The routine's figures come only from zero-decline repetitions; a
            # repetition with a decline is recorded with its count and excluded.
            if declines or layernorm_declines:
                excluded_repetitions.append({"arm": "candidate", "batch": 1, "repetition": repetition, "elapsed_seconds": c["elapsed_seconds"], "decline_count": declines, "layernorm_decline_count": layernorm_declines})
            else:
                raw_results.setdefault("candidate_batch1", []).append(c["elapsed_seconds"])
            raw_results.setdefault("baseline_batch1", []).append(b["elapsed_seconds"])

        candidate_snapshot = snapshot("candidate_breakdown", 1, 1, excluded={CANDIDATE_NAME})
        breakdown = candidate.call("breakdown", 1)
        raw_results["breakdown_batch1"] = breakdown["data"]
        append_jsonl({"kind": "breakdown", "batch": 1, "data": breakdown["data"], "snapshot": candidate_snapshot})

        baseline_versions = {
            "ctranslate2": baseline.metadata.get("ctranslate2"),
            "torch": baseline.metadata.get("torch"),
            "hip": baseline.metadata.get("hip"),
        }
        baseline.close()
        baseline = None
        candidate.close()
        candidate = Service(CANDIDATE_NAME, IMAGE_CANDIDATE, "36g", True)
        candidate.call("warmup", 16)
        candidate_times = []
        for repetition in range(1, 6):
            row = snapshot("candidate", 16, repetition, excluded={CANDIDATE_NAME})
            result = candidate.call("measure", 16)
            declines = result.get("decline_count", 0)
            layernorm_declines = result.get("layernorm_decline_count", 0)
            if declines or layernorm_declines:
                excluded_repetitions.append({"arm": "candidate", "batch": 16, "repetition": repetition, "elapsed_seconds": result["elapsed_seconds"], "decline_count": declines, "layernorm_decline_count": layernorm_declines})
            else:
                candidate_times.append(result["elapsed_seconds"])
            append_jsonl({"kind": "timing", "arm": "candidate", "batch": 16, "repetition": repetition, "elapsed_seconds": result["elapsed_seconds"], "decline_count": declines, "layernorm_decline_count": layernorm_declines, "watchdog_peak": result.get("watchdog_peak"), "snapshot": row})
        raw_results["candidate_batch16"] = candidate_times
        row = snapshot("candidate_breakdown", 16, 1, excluded={CANDIDATE_NAME})
        breakdown = candidate.call("breakdown", 16)
        raw_results["breakdown_batch16"] = breakdown["data"]
        append_jsonl({"kind": "breakdown", "batch": 16, "data": breakdown["data"], "snapshot": row})

        c1 = raw_results.get("candidate_batch1", [])
        b1 = raw_results["baseline_batch1"]
        if not c1 or not candidate_times:
            raise RuntimeError(
                "every candidate repetition recorded a decline; there is no "
                f"zero-decline routine figure (excluded: {excluded_repetitions})"
            )
        result = {
            "run_id": run_id,
            "candidate": {"image": IMAGE_CANDIDATE, "hip": candidate_userspace, "min_seconds": min(c1), "median_seconds": median(c1), "rtf_median": median(c1) / 30.0, "repetitions_seconds": c1},
            "baseline": {"image": IMAGE_BASELINE, **baseline_versions, "min_seconds": min(b1), "median_seconds": median(b1), "rtf_median": median(b1) / 30.0, "repetitions_seconds": b1},
            "batch_1_ratio_candidate_over_baseline": median(c1) / median(b1),
            "decision_rule": "worth building" if median(c1) / median(b1) < 2.0 else "ASSESS",
            "candidate_batch16": {"min_seconds": min(candidate_times), "median_seconds": median(candidate_times), "rtf_median": median(candidate_times) / 30.0, "repetitions_seconds": candidate_times},
            "baseline_batch16": "not measured: WhisperModel.encode takes one (128, 3000) input and internally adds batch size 1; caller must not pre-batch.",
            "excluded_repetitions": excluded_repetitions,
            "breakdown": {"batch1": raw_results["breakdown_batch1"], "batch16": raw_results["breakdown_batch16"]},
        }

        (RAW / "timing-summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        (RAW / "timing-summary.md").write_text(render_markdown(result))
        print(json.dumps(result, sort_keys=True))
    finally:
        if candidate is not None:
            candidate.close()


def main_decode(line, fixture=None):
    """Interleave timed decodes, then run an untimed diagnostic if needed."""
    configure_runner(runtime_settings())
    golden_input = resolve_fixture_path(CRATE, fixture)
    if not golden_input.is_file():
        raise FileNotFoundError(f"fixture mel does not exist: {golden_input}")
    relative_mel = str(golden_input.relative_to(CRATE))
    reference = reference_suppression()
    run_id = f"run-{int(time.time())}-{os.getpid()}"
    start_run(run_id)
    append_jsonl({"kind": "measurement_setup", "line": "decode", "run_id": run_id,
                  "fixture": fixture or "synthetic", "fixture_mel": relative_mel,
                  "candidate_image": IMAGE_CANDIDATE, "baseline_image": IMAGE_BASELINE,
                  "candidate_build_profile": BUILD_PROFILE, "warmups": 10, "timed_repetitions": 5})
    candidate = baseline = None
    try:
        candidate = Service(CANDIDATE_NAME, IMAGE_CANDIDATE, "12g", True,
                            line=line, relative_mel=relative_mel)
        candidate_userspace = read_candidate_userspace(CANDIDATE_NAME)
        baseline = Service(BASELINE_NAME, IMAGE_BASELINE, "12g", False,
                           line=line, relative_mel=relative_mel)
        if baseline.metadata.get("decode") != "greedy":
            raise RuntimeError(f"baseline decode contract mismatch: {baseline.metadata}")
        require_suppression_parity(baseline.metadata, reference)
        bound = baseline.metadata["effective_generated_bound"]
        candidate.call("warmup", 1)
        baseline.call("warmup", 1)

        candidate_totals, candidate_encoder, candidate_decoder = [], [], []
        baseline_totals = []
        samples = []
        excluded_repetitions = []
        for repetition in range(1, 6):
            candidate_snapshot = snapshot("candidate", 1, repetition, excluded={CANDIDATE_NAME})
            c = candidate.call("decode", 1)
            declines = c.get("decline_count", 0)
            layernorm_declines = c.get("layernorm_decline_count", 0)
            candidate_sample = candidate_decode_sample(c, bound)
            append_jsonl({"kind": "timing", "arm": "candidate", "line": "decode", "batch": 1,
                          "repetition": repetition, **candidate_sample,
                          "encoder_seconds": c["encoder_seconds"], "decoder_seconds": c["decoder_seconds"],
                          "total_seconds": c["total_seconds"], "decline_count": declines,
                          "layernorm_decline_count": layernorm_declines,
                          "watchdog_peak": c.get("watchdog_peak"), "snapshot": candidate_snapshot})
            if declines or layernorm_declines:
                excluded_repetitions.append({"arm": "candidate", "line": "decode", "batch": 1,
                                             "repetition": repetition, "total_seconds": c["total_seconds"],
                                             "decline_count": declines, "layernorm_decline_count": layernorm_declines})
            else:
                candidate_totals.append(c["total_seconds"])
                candidate_encoder.append(c["encoder_seconds"])
                candidate_decoder.append(c["decoder_seconds"])

            baseline_snapshot = snapshot("baseline", 1, repetition, excluded={BASELINE_NAME})
            b = baseline.call("measure", 1)
            baseline_ids = assert_baseline_layout(b["token_ids"], reference["forced_prefix"])
            baseline_summary = summarize_baseline_bound(b["generated"], baseline.metadata)
            baseline_sample = baseline_decode_sample(
                {**b, "token_ids": baseline_ids}, baseline_summary
            )
            append_jsonl({"kind": "timing", "arm": "baseline", "line": "decode", "batch": 1,
                          "repetition": repetition, **baseline_sample,
                          "elapsed_seconds": b["elapsed_seconds"], "watchdog_peak": b.get("watchdog_peak"),
                          "snapshot": baseline_snapshot})
            baseline_totals.append(b["elapsed_seconds"])
            samples.append((candidate_sample, baseline_sample))

        identities = []
        for candidate_sample, baseline_sample in samples:
            identity = decode_token_identity(candidate_sample, baseline_sample, reference["eos_token_id"])
            identities.append(identity)
            append_jsonl({"kind": "token_identity", "candidate": candidate_sample,
                          "baseline": baseline_sample, "result": identity})

        launch_snapshot = snapshot("candidate_launchcount", 1, 1, excluded={CANDIDATE_NAME})
        launch = candidate.call("launchcount", 1)
        append_jsonl({"kind": "launch_count", "data": launch, "snapshot": launch_snapshot})

        diagnostic = run_first_difference_diagnostic(
            candidate, baseline, identities, 1
        )
        append_jsonl({"kind": "first_difference_diagnostic", **diagnostic})

        baseline_versions = {key: baseline.metadata.get(key)
                             for key in ("ctranslate2", "faster_whisper", "torch", "hip", "prompt")}
        baseline.close()
        baseline = None
        if not candidate_totals:
            raise RuntimeError(f"every candidate repetition recorded a decline: {excluded_repetitions}")
        ratio = median(candidate_totals) / median(baseline_totals)
        text_agreement = None
        if fixture:
            transcript = fixture_transcript(CRATE, fixture)
            text_agreement = [
                {
                    "candidate": word_agreement(transcript, candidate_sample["transcript"]),
                    "baseline": word_agreement(transcript, baseline_sample["transcript"]),
                }
                for candidate_sample, baseline_sample in samples
            ]
        result = {
            "run_id": run_id, "line": "decode", "fixture": fixture or "synthetic",
            "candidate": {"image": IMAGE_CANDIDATE, "hip": candidate_userspace,
                          "total_seconds": {"min": min(candidate_totals), "median": median(candidate_totals),
                                            "repetitions": candidate_totals},
                          "encoder_seconds": {"min": min(candidate_encoder), "median": median(candidate_encoder),
                                              "repetitions": candidate_encoder},
                          "decoder_seconds": {"min": min(candidate_decoder), "median": median(candidate_decoder),
                                              "repetitions": candidate_decoder},
                          "rtf_median": median(candidate_totals) / 30.0},
            "baseline": {"image": IMAGE_BASELINE, **baseline_versions,
                         "min_seconds": min(baseline_totals), "median_seconds": median(baseline_totals),
                         "rtf_median": median(baseline_totals) / 30.0,
                         "repetitions_seconds": baseline_totals, "effective_generated_bound": bound},
            "token_identity": identities, "first_difference_diagnostic": diagnostic,
            "text_agreement": text_agreement,
            "ratio_candidate_over_baseline": ratio,
            "ratio_by_minima": min(candidate_totals) / min(baseline_totals),
            "decision_rule": "worth building" if ratio < 2.0 else "ASSESS",
            "excluded_repetitions": excluded_repetitions, "launch_count": launch,
        }
        (RAW / "decode-timing-summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, sort_keys=True))
    finally:
        if candidate is not None:
            candidate.close()
        if baseline is not None:
            baseline.close()


def main_long_form(fixture):
    """Interleave the long-form entry point with the library's own chunked transcription."""
    require_long_form_environment()
    configure_runner(runtime_settings())
    if not fixture:
        raise RuntimeError("the long-form line requires --fixture <set>")
    detector_weights = Path(os.environ["WHISPER_DETECTOR_WEIGHTS_HOST"]).resolve()
    if not detector_weights.is_file():
        raise FileNotFoundError(f"detector weights do not exist: {detector_weights}")
    fixture_directory = resolve_fixture_directory(CRATE, fixture)
    if not fixture_directory.is_dir():
        raise FileNotFoundError(f"fixture set does not exist: {fixture_directory}")
    audio = fixture_audio(fixture_directory)

    run_id = f"run-{int(time.time())}-{os.getpid()}"
    start_run(run_id)
    scratch = RAW / run_id
    scratch.mkdir(parents=True, exist_ok=True)
    waveform = scratch / "waveform.npy"
    decode_fixture_waveform(fixture_directory, audio, waveform)
    audio_samples = read_waveform_samples(waveform)
    audio_seconds = audio_samples / SAMPLE_RATE
    waveform_sha256 = file_sha256(waveform)
    committed = fixture_directory / "waveform_f32.npy"
    committed_sha256 = None
    if committed.is_file():
        committed_sha256 = file_sha256(committed)
        if committed_sha256 != waveform_sha256:
            raise RuntimeError(
                f"the decoded waveform is sha256 {waveform_sha256}, not the committed "
                f"{committed.name} {committed_sha256}"
            )
    append_jsonl({
        "kind": "measurement_setup", "line": "long-form", "run_id": run_id,
        "fixture": fixture, "audio_file": audio.name,
        "audio_samples": audio_samples, "audio_seconds": audio_seconds,
        "sample_rate": SAMPLE_RATE,
        "waveform_sha256": waveform_sha256,
        "committed_waveform_sha256": committed_sha256,
        "candidate_image": IMAGE_CANDIDATE, "baseline_image": IMAGE_BASELINE,
        "candidate_build_profile": BUILD_PROFILE,
        "warmups": WARMUPS, "timed_repetitions": REPETITIONS,
    })
    candidate = baseline = None
    try:
        candidate = Service(CANDIDATE_NAME, IMAGE_CANDIDATE, "12g", True,
                            line="long-form", long_form_waveform=waveform,
                            detector_weights=detector_weights)
        candidate_userspace = read_candidate_userspace(CANDIDATE_NAME)
        require_owed_keys(candidate.metadata, OWED_CANDIDATE_LONG_FORM_READY_KEYS,
                          "candidate ready")
        baseline = Service(BASELINE_NAME, IMAGE_BASELINE, "12g", False,
                           line="long-form", long_form_waveform=waveform)
        require_owed_keys(baseline.metadata, OWED_BASELINE_READY_LONG_FORM_KEYS,
                          "baseline ready")
        if baseline.metadata.get("line") != "long-form":
            raise RuntimeError(f"baseline long-form contract mismatch: {baseline.metadata}")
        candidate_warmup = candidate.call("warmup", 1)
        baseline_warmup = baseline.call("warmup", 1)
        for arm, warmed in (("candidate", candidate_warmup), ("baseline", baseline_warmup)):
            if warmed.get("calls") != WARMUPS:
                raise RuntimeError(f"{arm} warmed {warmed.get('calls')} calls, not {WARMUPS}")

        candidate_times, baseline_times = [], []
        candidate_hashes, baseline_hashes = [], []
        for repetition in range(1, REPETITIONS + 1):
            candidate_snapshot = snapshot("candidate", 1, repetition, excluded={CANDIDATE_NAME})
            c = candidate.call("measure", 1)
            require_owed_keys(c, OWED_CANDIDATE_LONG_FORM_SAMPLE_KEYS, "candidate measure")
            candidate_text_sha256 = segment_text_sha256(c["segments"])
            candidate_hashes.append(candidate_text_sha256)
            append_jsonl({
                "kind": "timing", "arm": "candidate", "line": "long-form", "batch": 1,
                "repetition": repetition, "elapsed_seconds": c["elapsed_seconds"],
                "windows": c["windows"], "generated": c["generated"], "stop": c["stop"],
                "segments": c["segments"], "segment_text_sha256": candidate_text_sha256,
                "watchdog_peak": c.get("watchdog_peak"), "snapshot": candidate_snapshot,
            })
            candidate_times.append(c["elapsed_seconds"])

            baseline_snapshot = snapshot("baseline", 1, repetition, excluded={BASELINE_NAME})
            b = baseline.call("measure", 1)
            require_owed_keys(b, OWED_BASELINE_LONG_FORM_MEASURE_KEYS, "baseline measure")
            baseline_text_sha256 = segment_text_sha256(b["segments"])
            baseline_hashes.append(baseline_text_sha256)
            append_jsonl({
                "kind": "timing", "arm": "baseline", "line": "long-form", "batch": 1,
                "repetition": repetition, "elapsed_seconds": b["elapsed_seconds"],
                "segments": b["segments"], "segment_text_sha256": baseline_text_sha256,
                "watchdog_peak": b.get("watchdog_peak"), "snapshot": baseline_snapshot,
            })
            baseline_times.append(b["elapsed_seconds"])

        # The breakdown is its own instrumented pass over the same
        # composition, recorded beside the uninstrumented timings: the
        # service runs ten instrumented warm-ups and five repetitions and
        # syncs at every boundary, so each stage's device time is its own
        # (`crates/colcheia-whisper/src/bin/rtf.rs`, the long-form serve
        # loop's `breakdown` operation).
        candidate_snapshot = snapshot("candidate_breakdown", 1, 1, excluded={CANDIDATE_NAME})
        breakdown = candidate.call("breakdown", 1)
        require_owed_keys(breakdown, OWED_CANDIDATE_LONG_FORM_BREAKDOWN_KEYS,
                          "candidate breakdown")
        append_jsonl({
            "kind": "breakdown", "line": "long-form", "batch": 1,
            "data": breakdown["data"], "snapshot": candidate_snapshot,
        })

        baseline_versions = {key: baseline.metadata.get(key)
                             for key in ("ctranslate2", "faster_whisper", "torch", "hip")}
        baseline.close()
        baseline = None
        result = {
            "run_id": run_id, "line": "long-form", "fixture": fixture,
            "audio_file": audio.name, "audio_samples": audio_samples,
            "audio_seconds": audio_seconds, "sample_rate": SAMPLE_RATE,
            "waveform_sha256": waveform_sha256,
            "committed_waveform_sha256": committed_sha256,
            "warmups": WARMUPS, "timed_repetitions": REPETITIONS,
            "candidate": {
                "image": IMAGE_CANDIDATE, "hip": candidate_userspace,
                "min_seconds": min(candidate_times), "median_seconds": median(candidate_times),
                "rtf_min": min(candidate_times) / audio_seconds,
                "rtf_median": median(candidate_times) / audio_seconds,
                "repetitions_seconds": candidate_times,
                "segment_text_sha256": candidate_hashes,
            },
            "baseline": {
                "image": IMAGE_BASELINE, **baseline_versions,
                "min_seconds": min(baseline_times), "median_seconds": median(baseline_times),
                "rtf_min": min(baseline_times) / audio_seconds,
                "rtf_median": median(baseline_times) / audio_seconds,
                "repetitions_seconds": baseline_times,
                "segment_text_sha256": baseline_hashes,
            },
            "ratio_candidate_over_baseline": median(candidate_times) / median(baseline_times),
            "ratio_by_minima": min(candidate_times) / min(baseline_times),
            "breakdown": breakdown["data"],
        }
        (RAW / "long-form-timing-summary.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, sort_keys=True))
    finally:
        if candidate is not None:
            candidate.close()
        if baseline is not None:
            baseline.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--line", choices=["encoder", "decode", "long-form"], default="encoder")
    parser.add_argument("--fixture", default=None)
    args = parser.parse_args()
    if args.line == "decode":
        main_decode(args.line, args.fixture)
    elif args.line == "long-form":
        main_long_form(args.fixture)
    else:
        main_encoder()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        append_jsonl({"kind": "runner_error", "error": str(error)})
        print(f"measurement stopped: {error}", file=sys.stderr)
        raise SystemExit(2)
