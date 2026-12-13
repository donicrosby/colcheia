#!/usr/bin/env python3
"""Warm the persistent CubeCL cache for the autotune-on build.

The autotuner keys on shapes, so a batch-1 cache does not serve batch 16: this
script starts the autotune-on ``whisper-rtf`` in its ``serve`` mode inside a
throwaway container with the persistent CubeCL cache mounted and the CubeCL
debug log on, and drives the harness's warm-up path at each batch. Run it once
per cache before a measurement run; a warm cache is then the normal case.

``--line long-form`` drives the long-form line instead: one ``long-form-serve``
session per committed voice fixture, from that fixture's waveform and the
host's detector weights, sending the batchless ``{\"operation\":\"warmup\"}``
and waiting for ``{\"event\":\"warmed\",\"calls\":10}``. The long-form loop's
warm-up takes no batch (the long-form serve loop's ``warmup`` arm).

It records the wall time, the log size and line count, the compilation count
(the ``[END_KERNEL_COMPILATION]`` markers), the cache directory size, the peak
container RSS and GTT delta, and the co-tenant snapshot. A watchdog
aborts only when host memory use exceeds 90 percent of total; the other memory
figures are recorded, and a wall cap bounds each session.

Environment (the measured RTF runner's variables, plus the caps):

- ``WHISPER_CHECKPOINT_HOST``   host directory holding ``model.safetensors``
- ``WHISPER_CACHE_HOST``        persistent host cache directory (mounted at
                                ``/cache``; the store lands in ``cubecl/``)
- ``WHISPER_TARGET_HOST``       host ``cargo`` target directory with
                                ``release/whisper-rtf`` built for the autotune-on
                                (default) feature set
- ``WHISPER_GPU_GID``           host group that owns ``/dev/kfd`` and ``/dev/dri``
- ``WHISPER_IMAGE``             candidate image (default: the pinned ROCm image)
- ``WHISPER_GPU_SYSFS``         amdgpu sysfs directory (default ``card1/device``)
- ``WHISPER_DETECTOR_WEIGHTS_HOST``
                                host detector weights file, mounted at
                                ``/detector.onnx`` and read through
                                ``VOICE_ACTIVITY_BASELINE_WEIGHTS``
- ``WHISPER_PRETUNE_BATCHES``   comma-separated batches to warm up (default ``1,16``)
- ``WHISPER_PRETUNE_CGROUP``    cgroup memory limit, no swap (default ``12g``)
- ``WHISPER_PRETUNE_CAP_SECONDS`` wall cap per batch (default ``5400``)
- ``WHISPER_PRETUNE_MAX_SYSTEM_MEM_USED`` host-memory watchdog limit (default ``0.90``)

The runner writes its evidence under ``crates/colcheia-whisper/results/raw/``
(ignored); the raw CubeCL debug log is kept beside the JSON summary.
"""

import argparse
import json
import math
import os
import re
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

import golden_voice
import run_rtf_measurement as rtf_measurement
from rocm_userspace import ROCM_CORE_LIB

ROOT = Path(__file__).resolve().parents[3]
CRATE = ROOT / "crates" / "colcheia-whisper"
RAW = CRATE / "results" / "raw" / "rtf-pretune"
IMAGE = os.environ.get(
    "WHISPER_IMAGE",
    "ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:"
    "f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697",
)
CHECKPOINT = Path(os.environ["WHISPER_CHECKPOINT_HOST"]).resolve()
CACHE = Path(os.environ["WHISPER_CACHE_HOST"]).resolve()
TARGET = Path(os.environ["WHISPER_TARGET_HOST"]).resolve()
GPU_GROUP = os.environ["WHISPER_GPU_GID"]
GPU_SYSFS = Path(os.environ.get("WHISPER_GPU_SYSFS", "/sys/class/drm/card1/device"))
BINARY = os.environ.get("WHISPER_RTF_BINARY", "/target/release/whisper-rtf")
BATCHES = [int(b) for b in os.environ.get("WHISPER_PRETUNE_BATCHES", "1,16").split(",") if b]
CGROUP = os.environ.get("WHISPER_PRETUNE_CGROUP", "12g")
CAP_SECONDS = int(os.environ.get("WHISPER_PRETUNE_CAP_SECONDS", "5400"))


def system_memory_limit(value):
    limit = float(value)
    if not math.isfinite(limit) or not 0.0 <= limit <= 1.0:
        raise ValueError("system memory use limit must be finite and between 0 and 1")
    return limit


MAX_SYSTEM_MEM_USED = system_memory_limit(os.environ.get("WHISPER_PRETUNE_MAX_SYSTEM_MEM_USED", "0.90"))
GPU_TENANTS = ["comfyui", "lemonade-server", "speakeasy", "insanely-fast-whisper-rocm"]
SAMPLE_SECONDS = 15.0
READY_SECONDS = 600
POLL_SECONDS = 1.0
RAW.mkdir(parents=True, exist_ok=True)


def integer(path):
    return int(Path(path).read_text().strip())


def system_mem_used_fraction(path=Path("/proc/meminfo")):
    values = {}
    try:
        with open(Path(path), "r", encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        for line in lines:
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
        raise RuntimeError("invalid host memory values")
    return (total - available) / total


def docker_stats(names):
    out = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}"],
        text=True,
        capture_output=True,
    ).stdout
    result = {}
    for row in out.splitlines():
        name, cpu, memory = row.split("\t", 2)
        if name in names:
            result[name] = {"cpu_percent": float(cpu.rstrip("%")), "memory": memory}
    return result


def gpu_device_holders():
    holders = set()
    for cid in subprocess.run(["docker", "ps", "-q"], text=True, capture_output=True).stdout.split():
        insp = json.loads(
            subprocess.run(["docker", "inspect", cid], text=True, capture_output=True).stdout
        )[0]
        devices = insp.get("HostConfig", {}).get("Devices") or []
        if any(d.get("PathOnHost") in {"/dev/kfd", "/dev/dri"} for d in devices):
            holders.add(insp["Name"].lstrip("/"))
    return holders


def rss_of(memory):
    match = re.match(r"([\d.]+)\s*(KiB|MiB|GiB|B)", memory or "")
    if not match:
        return None
    scale = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}
    return int(float(match.group(1)) * scale[match.group(2)])


def watchdog_reason(used_fraction):
    if used_fraction is not None and (math.isnan(used_fraction) or not 0.0 <= used_fraction <= 1.0):
        return f"invalid system_mem_used_fraction={used_fraction!r}"
    if used_fraction is not None and used_fraction > MAX_SYSTEM_MEM_USED:
        return (
            f"system_mem_used_fraction={used_fraction:.6f} "
            f"exceeds {MAX_SYSTEM_MEM_USED:.2f}"
        )
    return None


def snapshot(container, excluded=()):
    holders = gpu_device_holders()
    names = list(dict.fromkeys(GPU_TENANTS + [container] + sorted(holders)))
    stats = docker_stats(names)
    violations = {
        n: d["cpu_percent"]
        for n, d in stats.items()
        if n in holders and n not in excluded and d["cpu_percent"] > 10.0
    }
    return {
        "timestamp_unix": time.time(),
        "gpu_busy_percent": integer(GPU_SYSFS / "gpu_busy_percent"),
        "mem_info_gtt_used_bytes": integer(GPU_SYSFS / "mem_info_gtt_used"),
        "mem_info_vram_used_bytes": integer(GPU_SYSFS / "mem_info_vram_used"),
        "system_mem_used_fraction": system_mem_used_fraction(),
        "host_load_average": os.getloadavg(),
        "container_rss_bytes": rss_of(stats.get(container, {}).get("memory")),
        "docker_stats": stats,
        "co_tenant_cpu_violations": violations,
        "quiet": not violations,
    }


def memory_sample(container, excluded=()):
    try:
        return snapshot(container, excluded=excluded)
    except Exception as sample_error:  # noqa: BLE001
        try:
            used_fraction = system_mem_used_fraction()
        except (RuntimeError, ValueError) as error:
            raise RuntimeError(f"host memory usage sample failed: {error}") from error
        reason = watchdog_reason(used_fraction)
        if reason:
            raise RuntimeError(reason) from sample_error
        return {
            "container_rss_bytes": None,
            "system_mem_used_fraction": used_fraction,
            "sampling_error": str(sample_error),
        }


def container_command(name, out):
    return [
        "docker", "run", "--rm", "-i", "--name", name,
        "--network", "none",
        "--device", "/dev/kfd", "--device", "/dev/dri",
        "--group-add", "video", "--group-add", GPU_GROUP,
        "--memory", CGROUP, "--memory-swap", CGROUP,
        "--workdir", "/repo/crates/colcheia-whisper",
        "-v", f"{CHECKPOINT}:/checkpoint:ro",
        "-v", f"{ROOT}:/repo:ro",
        "-v", f"{CACHE}:/cache",
        "-v", f"{TARGET}:/target:ro",
        "-v", f"{out}:/out",
        "-e", "WHISPER_CHECKPOINT=/checkpoint",
        "-e", "WHISPER_GOLDEN_INPUT=/repo/crates/colcheia-whisper/golden/mel_input_f16.npy",
        "-e", "XDG_CACHE_HOME=/cache",
        "-e", f"LD_LIBRARY_PATH={ROCM_CORE_LIB}",
        "-e", "CUBECL_DEBUG_LOG=/out/cubecl-autotune.log",
        IMAGE, "sh", "-c",
        f"mkdir -p /cache/cubecl && exec timeout -s KILL {CAP_SECONDS + 120} {BINARY} serve",
    ]


def long_form_container_command(name, out, waveform, detector_weights):
    """The autotune-on service in its long-form mode, inputs mounted read-only."""
    return [
        "docker", "run", "--rm", "-i", "--name", name,
        "--network", "none",
        "--device", "/dev/kfd", "--device", "/dev/dri",
        "--group-add", "video", "--group-add", GPU_GROUP,
        "--memory", CGROUP, "--memory-swap", CGROUP,
        "--workdir", "/repo/crates/colcheia-whisper",
        "-v", f"{CHECKPOINT}:/checkpoint:ro",
        "-v", f"{ROOT}:/repo:ro",
        "-v", f"{CACHE}:/cache",
        "-v", f"{TARGET}:/target:ro",
        "-v", f"{out}:/out",
        "-v", f"{waveform}:/waveform.npy:ro",
        "-v", f"{detector_weights}:/detector.onnx:ro",
        "-e", "WHISPER_CHECKPOINT=/checkpoint",
        "-e", "WHISPER_LONG_FORM_WAVEFORM=/waveform.npy",
        "-e", "VOICE_ACTIVITY_BASELINE_WEIGHTS=/detector.onnx",
        "-e", "XDG_CACHE_HOME=/cache",
        "-e", f"LD_LIBRARY_PATH={ROCM_CORE_LIB}",
        "-e", "CUBECL_DEBUG_LOG=/out/cubecl-autotune.log",
        IMAGE, "sh", "-c",
        f"mkdir -p /cache/cubecl && exec timeout -s KILL {CAP_SECONDS + 120} {BINARY} long-form-serve",
    ]


def detector_weights_path():
    """The host's detector weights, mounted at the service's variable."""
    value = os.environ.get("WHISPER_DETECTOR_WEIGHTS_HOST")
    if not value:
        raise RuntimeError("set WHISPER_DETECTOR_WEIGHTS_HOST before a long-form pre-tune")
    return Path(value).resolve()


def long_form_warmup_request():
    return json.dumps({"operation": "warmup"})


def long_form_warmed_reply(line):
    try:
        reply = json.loads(line)
    except json.JSONDecodeError:
        return False
    if reply.get("event") != "warmed" or reply.get("calls") != 10:
        return False
    return "batch" not in reply


def long_form_fixtures():
    """Every committed voice fixture, each warmed in its own session."""
    return sorted(golden_voice.FIXTURES)


def select_long_form_fixtures(requested=None):
    """Return requested committed fixtures in order, or all fixtures by default."""
    available = long_form_fixtures()
    if not requested:
        return available
    unknown = [fixture for fixture in requested if fixture not in available]
    if unknown:
        raise ValueError(
            f"unknown voice fixture {unknown[0]!r}; committed fixtures: {', '.join(available)}"
        )
    return list(requested)


def prepare_long_form_waveform(fixture, out, output_path=None):
    """The fixture's committed waveform, or the baseline reader's decode of it."""
    fixture_directory = rtf_measurement.resolve_fixture_directory(CRATE, fixture)
    committed = fixture_directory / golden_voice.WAVEFORM_FILE
    if committed.is_file():
        return committed
    audio = rtf_measurement.fixture_audio(fixture_directory)
    waveform = Path(output_path or out / "waveform.npy")
    rtf_measurement.decode_fixture_waveform(fixture_directory, audio, waveform)
    return waveform


def cache_bytes():
    return int(subprocess.run(["du", "-sb", str(CACHE)], text=True, capture_output=True).stdout.split()[0] or 0)


def session_record(identity):
    """The fields every pre-tune session records, before its container starts."""
    return {
        **identity,
        "image": IMAGE, "binary": BINARY, "cgroup": CGROUP,
        "hard_cap_seconds": CAP_SECONDS,
        "max_system_mem_used": MAX_SYSTEM_MEM_USED,
        "cache_bytes_before": cache_bytes(), "samples": [], "events": [],
        "started_unix": time.time(),
    }


def run_session(label, record, name, out, command, drive):
    """Run one pre-tune session under the tool's bounds and write its record.

    ``drive`` gets the process, the record, the wall deadline and a callback
    that starts the monitor; it returns the outcome. The monitor samples the
    co-tenants, the container RSS and the GTT delta, enforcing the host-memory
    watchdog; the other memory figures are recorded only. The finalizer kills
    the container, joins the monitor and records the peaks, the cache's growth
    and where the log stopped.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "cubecl-autotune.log"
    if log_path.exists():
        log_path.unlink()
    summary_path = out / "pretune.json"
    record["gpu_at_start"] = snapshot(name, excluded={name})
    summary_path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True)
    process = subprocess.Popen(command, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    deadline = time.monotonic() + CAP_SECONDS
    baseline_gtt = integer(GPU_SYSFS / "mem_info_gtt_used")
    peaks = {"rss_bytes": 0, "gtt_delta_bytes": 0, "system_mem_used_fraction": None}
    watchdog_abort = {"reason": None}
    stop = threading.Event()
    monitor_thread = None

    def monitor():
        while not stop.wait(SAMPLE_SECONDS):
            try:
                sample = memory_sample(name, excluded={name})
            except RuntimeError as error:
                watchdog_abort["reason"] = str(error)
                subprocess.run(["docker", "kill", name], capture_output=True, text=True)
                return
            used_fraction = sample["system_mem_used_fraction"]
            delta = max(integer(GPU_SYSFS / "mem_info_gtt_used") - baseline_gtt, 0)
            peaks["rss_bytes"] = max(peaks["rss_bytes"], sample["container_rss_bytes"] or 0)
            peaks["gtt_delta_bytes"] = max(peaks["gtt_delta_bytes"], delta)
            peaks["system_mem_used_fraction"] = (
                used_fraction
                if peaks["system_mem_used_fraction"] is None
                else max(peaks["system_mem_used_fraction"], used_fraction)
            )
            sample["gtt_delta_bytes"] = delta
            if log_path.exists():
                text = log_path.read_text(errors="replace")
                sample["tuner_log_bytes"] = len(text.encode())
                sample["tuner_log_lines"] = len(text.splitlines())
                sample["tuner_log_tail"] = text[-1000:]
            record["samples"].append(sample)
            summary_path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
            watchdog_abort["reason"] = watchdog_reason(used_fraction)
            if watchdog_abort["reason"]:
                subprocess.run(["docker", "kill", name], capture_output=True, text=True)
                return

    def start_monitor():
        nonlocal monitor_thread
        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()

    outcome = "no_ready"
    try:
        outcome = drive(process, record, deadline, start_monitor)
    finally:
        subprocess.run(["docker", "kill", name], capture_output=True, text=True)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
        stop.set()
        if monitor_thread is not None:
            monitor_thread.join(timeout=SAMPLE_SECONDS + 1)
        outcome = watchdog_abort["reason"] or outcome
        record["outcome"] = outcome
        record["watchdog_abort"] = watchdog_abort["reason"]
        record["ended_unix"] = time.time()
        record["elapsed_seconds"] = round(record["ended_unix"] - record["started_unix"], 1)
        record["watchdog_peaks"] = peaks
        record["gpu_at_end"] = snapshot(name, excluded={name})
        record["cache_bytes_after"] = cache_bytes()
        if log_path.exists():
            lines = log_path.read_text(errors="replace").splitlines()
            record["tuner_log_lines"] = len(lines)
            record["kernels_compiled"] = sum(1 for line in lines if line.startswith("[END_KERNEL_COMPILATION]"))
            record["tuner_log_last_entry"] = "\n".join(lines[-3:])
            record["tuner_log_tail"] = lines[-30:]
        summary_path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        print(f"{label}: {outcome} in {record['elapsed_seconds']}s; "
              f"kernels compiled: {record.get('kernels_compiled')}; "
              f"cache: {record['cache_bytes_before']} -> {record['cache_bytes_after']} bytes; "
              f"peaks rss={peaks['rss_bytes']} gtt_delta={peaks['gtt_delta_bytes']}")
        print(f"  summary: {summary_path}")
    return outcome


def drive_encoder_warmup(process, batch, record, deadline, start_monitor):
    """The encoder line's warm-up: ready, the batch's request, then its reply."""
    outcome = "no_ready"
    ready_deadline = time.monotonic() + READY_SECONDS
    while time.monotonic() < ready_deadline:
        line = process.stdout.readline()
        if not line:
            break
        if '"event":"ready"' in line or '"event": "ready"' in line:
            record["ready_line"] = line.strip()
            outcome = "unknown"
            break
    if outcome != "unknown":
        return outcome
    start_monitor()
    process.stdin.write(json.dumps({"operation": "warmup", "batch": batch}) + "\n")
    process.stdin.flush()
    record["events"].append({"event": "warmup_requested", "batch": batch,
                             "t_seconds": round(CAP_SECONDS - (deadline - time.monotonic()), 1)})
    while time.monotonic() < deadline:
        ready, _, _ = select.select([process.stdout], [], [], POLL_SECONDS)
        if ready:
            line = process.stdout.readline()
            if not line:
                break
            if f'"event":"warmed","batch":{batch}' in line or \
               f'"event": "warmed", "batch": {batch}' in line:
                return "completed"
        if process.poll() is not None:
            return "process_exited"
    else:
        return "wall_cap_abort"
    return outcome


def drive_long_form_warmup(process, record, deadline, start_monitor):
    """The long-form line's warm-up: ready, the batchless request, its reply."""
    outcome = "no_ready"
    ready_deadline = time.monotonic() + READY_SECONDS
    while time.monotonic() < ready_deadline:
        line = process.stdout.readline()
        if not line:
            break
        if '"event":"ready"' in line or '"event": "ready"' in line:
            record["ready_line"] = line.strip()
            outcome = "unknown"
            break
    if outcome != "unknown":
        return outcome
    start_monitor()
    process.stdin.write(long_form_warmup_request() + "\n")
    process.stdin.flush()
    record["events"].append({"event": "warmup_requested",
                             "t_seconds": round(CAP_SECONDS - (deadline - time.monotonic()), 1)})
    while time.monotonic() < deadline:
        ready, _, _ = select.select([process.stdout], [], [], POLL_SECONDS)
        if ready:
            line = process.stdout.readline()
            if not line:
                break
            if long_form_warmed_reply(line):
                record["events"].append({"event": "warmed", "calls": 10})
                return "completed"
        if process.poll() is not None:
            return "process_exited"
    else:
        return "wall_cap_abort"
    return outcome


def warm_batch(batch):
    out = RAW / f"batch-{batch}"
    name = f"colcheia-rtf-pretune-b{batch}"
    record = session_record({"batch": batch})
    return run_session(
        f"batch {batch}", record, name, out, container_command(name, out),
        lambda process, session, deadline, start_monitor: drive_encoder_warmup(
            process, batch, session, deadline, start_monitor
        ),
    )


def warm_long_form(fixture):
    """One long-form session for one committed fixture, under the same bounds."""
    out = RAW / "long-form" / fixture
    out.mkdir(parents=True, exist_ok=True)
    detector = detector_weights_path()
    record = session_record({
        "line": "long-form", "fixture": fixture,
        "detector_weights": str(detector),
    })
    try:
        used_fraction = system_mem_used_fraction()
    except RuntimeError as error:
        raise SystemExit(f"host memory use could not be read: {error}") from error
    record["system_mem_used_fraction_at_start"] = used_fraction
    reason = watchdog_reason(used_fraction)
    if reason:
        record.update({"outcome": "host_memory_limit_not_met", "ended_unix": time.time(),
                       "cache_bytes_after": cache_bytes()})
        summary_path = out / "pretune.json"
        summary_path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        print(f"long-form {fixture}: {reason}; "
              f"summary: {summary_path}")
        return "host_memory_limit_not_met"
    waveform = prepare_long_form_waveform(fixture, out)
    record["waveform"] = str(waveform)
    name = f"colcheia-rtf-pretune-long-form-{fixture}"
    return run_session(
        f"long-form {fixture}", record, name, out,
        long_form_container_command(name, out, waveform, detector),
        lambda process, session, deadline, start_monitor: drive_long_form_warmup(
            process, session, deadline, start_monitor
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--line", choices=["encoder", "long-form"], default="encoder",
                        help="which line's shapes to warm")
    parser.add_argument("--fixture", action="append", dest="fixtures",
                        help="long-form fixture to warm; may be repeated; "
                             "with none given, every committed fixture is warmed")
    args = parser.parse_args(argv)
    if args.fixtures and args.line != "long-form":
        parser.error("--fixture is only supported with --line long-form")
    if args.line == "long-form":
        try:
            fixtures = select_long_form_fixtures(args.fixtures)
        except ValueError as error:
            parser.error(str(error))
    try:
        used_fraction = system_mem_used_fraction()
    except RuntimeError as error:
        raise SystemExit(f"host memory use could not be read: {error}") from error
    reason = watchdog_reason(used_fraction)
    if reason:
        raise SystemExit(f"host memory use limit not met: {reason}")
    if args.line == "long-form":
        outcomes = {}
        for fixture in fixtures:
            outcomes[fixture] = warm_long_form(fixture)
            if outcomes[fixture] != "completed":
                print(f"long-form {fixture} did not complete ({outcomes[fixture]}); "
                      f"stopping the pre-tune")
                break
        print(json.dumps({"line": "long-form", "outcomes": outcomes}, sort_keys=True))
        return 0 if all(value == "completed" for value in outcomes.values()) else 2
    outcomes = {}
    for batch in BATCHES:
        outcomes[batch] = warm_batch(batch)
        if outcomes[batch] != "completed":
            print(f"batch {batch} did not complete ({outcomes[batch]}); stopping the pre-tune")
            break
    print(json.dumps({"outcomes": outcomes}, sort_keys=True))
    return 0 if all(v == "completed" for v in outcomes.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
