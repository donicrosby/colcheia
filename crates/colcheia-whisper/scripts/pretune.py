#!/usr/bin/env python3
"""Warm the persistent CubeCL cache for the autotune-on build.

The autotuner keys on shapes, so a batch-1 cache does not serve batch 16: this
script starts the autotune-on ``whisper-rtf`` in its ``serve`` mode inside a
throwaway container with the persistent CubeCL cache mounted and the CubeCL
debug log on, and drives the harness's warm-up path at each batch. Run it once
per cache before a measurement run; a warm cache is then the normal case.

It records the wall time, the log size and line count, the compilation count
(the ``[END_KERNEL_COMPILATION]`` markers), the cache directory size, the peak
container RSS and GTT delta, and the co-tenant snapshot. A 10 GiB RSS watchdog,
the GTT-delta watchdog and a wall cap bound each session; a session that does
not finish is reported by where the log stopped.

Environment (the measured RTF runner's variables, plus the two caps):

- ``WHISPER_CHECKPOINT_HOST``   host directory holding ``model.safetensors``
- ``WHISPER_CACHE_HOST``        persistent host cache directory (mounted at
                                ``/cache``; the store lands in ``cubecl/``)
- ``WHISPER_TARGET_HOST``       host ``cargo`` target directory with
                                ``release/whisper-rtf`` built for the autotune-on
                                (default) feature set
- ``WHISPER_GPU_GID``           host group that owns ``/dev/kfd`` and ``/dev/dri``
- ``WHISPER_IMAGE``             candidate image (default: the pinned ROCm image)
- ``WHISPER_GPU_SYSFS``         amdgpu sysfs directory (default ``card1/device``)
- ``WHISPER_PRETUNE_BATCHES``   comma-separated batches to warm up (default ``1,16``)
- ``WHISPER_PRETUNE_CGROUP``    cgroup memory limit, no swap (default ``12g``)
- ``WHISPER_PRETUNE_CAP_SECONDS`` wall cap per batch (default ``5400``)
- ``WHISPER_PRETUNE_GTT_LIMIT_BYTES`` GTT-delta abort (default ``6`` GiB)
- The pre-tune RSS abort is fixed at ``10`` GiB.

The runner writes its evidence under ``crates/colcheia-whisper/results/raw/``
(ignored); the raw CubeCL debug log is kept beside the JSON summary.
"""

import json
import os
import re
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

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
GTT_LIMIT = int(os.environ.get("WHISPER_PRETUNE_GTT_LIMIT_BYTES", str(6 * 1024**3)))
RSS_LIMIT = 10 * 1024**3
HOST_FLOOR = 40 * 1024**3
GPU_TENANTS = ["comfyui", "lemonade-server", "speakeasy", "insanely-fast-whisper-rocm"]
SAMPLE_SECONDS = 15.0
RAW.mkdir(parents=True, exist_ok=True)


def integer(path):
    return int(Path(path).read_text().strip())


def mem_available():
    return next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )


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


def watchdog_reason(rss_bytes, gtt_delta_bytes):
    if rss_bytes is not None and rss_bytes > RSS_LIMIT:
        return f"rss>{RSS_LIMIT}"
    if gtt_delta_bytes > GTT_LIMIT:
        return f"gtt_delta>{GTT_LIMIT}"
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
        "host_mem_available_bytes": mem_available(),
        "host_load_average": os.getloadavg(),
        "container_rss_bytes": rss_of(stats.get(container, {}).get("memory")),
        "docker_stats": stats,
        "co_tenant_cpu_violations": violations,
        "quiet": not violations,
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


def cache_bytes():
    return int(subprocess.run(["du", "-sb", str(CACHE)], text=True, capture_output=True).stdout.split()[0] or 0)


def warm_batch(batch):
    out = RAW / f"batch-{batch}"
    out.mkdir(parents=True, exist_ok=True)
    name = f"colcheia-rtf-pretune-b{batch}"
    log_path = out / "cubecl-autotune.log"
    if log_path.exists():
        log_path.unlink()
    summary_path = out / "pretune.json"
    record = {
        "batch": batch, "image": IMAGE, "binary": BINARY, "cgroup": CGROUP,
        "hard_cap_seconds": CAP_SECONDS, "rss_limit_bytes": RSS_LIMIT,
        "gtt_limit_bytes": GTT_LIMIT,
        "cache_bytes_before": cache_bytes(), "samples": [], "events": [],
        "gpu_at_start": snapshot(name, excluded={name}),
        "started_unix": time.time(),
    }
    summary_path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True)
    process = subprocess.Popen(container_command(name, out), stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    deadline = time.monotonic() + CAP_SECONDS
    baseline_gtt = integer(GPU_SYSFS / "mem_info_gtt_used")
    peaks = {"rss_bytes": 0, "gtt_delta_bytes": 0}
    watchdog_abort = {"reason": None}
    stop = threading.Event()

    def monitor():
        while not stop.wait(SAMPLE_SECONDS):
            try:
                sample = snapshot(name, excluded={name})
            except Exception:  # noqa: BLE001
                continue
            delta = max(integer(GPU_SYSFS / "mem_info_gtt_used") - baseline_gtt, 0)
            peaks["rss_bytes"] = max(peaks["rss_bytes"], sample["container_rss_bytes"] or 0)
            peaks["gtt_delta_bytes"] = max(peaks["gtt_delta_bytes"], delta)
            sample["gtt_delta_bytes"] = delta
            if log_path.exists():
                text = log_path.read_text(errors="replace")
                sample["tuner_log_bytes"] = len(text.encode())
                sample["tuner_log_lines"] = len(text.splitlines())
                sample["tuner_log_tail"] = text[-1000:]
            record["samples"].append(sample)
            summary_path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
            watchdog_abort["reason"] = watchdog_reason(
                sample["container_rss_bytes"], delta
            )
            if watchdog_abort["reason"]:
                subprocess.run(["docker", "kill", name], capture_output=True, text=True)
                return

    outcome = "no_ready"
    monitor_thread = None
    try:
        ready_deadline = time.monotonic() + 600
        while time.monotonic() < ready_deadline:
            line = process.stdout.readline()
            if not line:
                break
            if '"event":"ready"' in line or '"event": "ready"' in line:
                record["ready_line"] = line.strip()
                outcome = "unknown"
                break
        if outcome == "unknown":
            monitor_thread = threading.Thread(target=monitor, daemon=True)
            monitor_thread.start()
            process.stdin.write(json.dumps({"operation": "warmup", "batch": batch}) + "\n")
            process.stdin.flush()
            record["events"].append({"event": "warmup_requested", "batch": batch,
                                     "t_seconds": round(CAP_SECONDS - (deadline - time.monotonic()), 1)})
            while time.monotonic() < deadline:
                ready, _, _ = select.select([process.stdout], [], [], 1.0)
                if ready:
                    line = process.stdout.readline()
                    if not line:
                        break
                    if f'"event":"warmed","batch":{batch}' in line or \
                       f'"event": "warmed", "batch": {batch}' in line:
                        outcome = "completed"
                        break
                if process.poll() is not None:
                    outcome = "process_exited"
                    break
            else:
                outcome = "wall_cap_abort"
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
        print(f"batch {batch}: {outcome} in {record['elapsed_seconds']}s; "
              f"kernels compiled: {record.get('kernels_compiled')}; "
              f"cache: {record['cache_bytes_before']} -> {record['cache_bytes_after']} bytes; "
              f"peaks rss={peaks['rss_bytes']} gtt_delta={peaks['gtt_delta_bytes']}")
        print(f"  summary: {summary_path}")
    return outcome


def main():
    if mem_available() < HOST_FLOOR:
        raise SystemExit(f"host floor not met: {mem_available()} < {HOST_FLOOR}")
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
