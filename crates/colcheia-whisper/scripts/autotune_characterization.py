#!/usr/bin/env python3
"""Characterize the autotune-on stall: one bounded attempt, no fix.

Runs the autotune-on ``whisper-rtf`` binary on a single full-length forward
under a 12 GiB cgroup, the documented memory watchdog (3 GiB process-tree RSS /
6 GiB GTT growth) and a hard 10-minute wall-clock cap, with CubeCL's autotune
logging enabled. Records where the tuner was when the cap fired and the GPU
state at that moment. Writes a JSON summary; the raw CubeCL autotune log is
copied out of the container mount.

The tuner log knob is ``CUBECL_DEBUG_LOG=<path>``: at the pin
(``1f933c32852973c052e2eac3ae08eb62235aa725``) ``cubecl-runtime``'s
``config/env.rs`` ``with_debug_log`` treats a bare path as the sink file and
raises the autotune log level to ``AutotuneLogLevel::Full``, whose
``TuneLogger`` records each candidate step and the winner.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from rocm_userspace import ROCM_CORE_LIB

ROOT = Path(__file__).resolve().parents[3]
CRATE = ROOT / "crates" / "colcheia-whisper"
RAW = CRATE / "results" / "raw" / "rtf-host"
RAW.mkdir(parents=True, exist_ok=True)
SUMMARY = RAW / "autotune-characterization.json"

IMAGE = os.environ.get(
    "WHISPER_IMAGE",
    "ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697",
)
CHECKPOINT = Path(os.environ["WHISPER_CHECKPOINT_HOST"]).resolve()
CACHE = Path(os.environ["WHISPER_CACHE_HOST"]).resolve()
TARGET = Path(os.environ["WHISPER_TARGET_ON"]).resolve()
GPU_GROUP = os.environ["WHISPER_GPU_GID"]
GPU_SYSFS = Path(os.environ.get("WHISPER_GPU_SYSFS", "/sys/class/drm/card1/device"))
BINARY = os.environ.get("WHISPER_RTF_BINARY_ON", "/target/release/whisper-rtf")

CGROUP = "12g"
WALL_CAP_SECONDS = 600
RSS_LIMIT = 3 * 1024**3
GTT_LIMIT = 6 * 1024**3
HOST_FLOOR = 80 * 1024**3
CONTAINER = "colcheia-rtf-autotune"


def integer(path):
    return int(Path(path).read_text().strip())


def mem_available():
    return next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )


def sclk():
    text = (GPU_SYSFS / "pp_dpm_sclk").read_text().strip()
    active = [l for l in text.splitlines() if "*" in l]
    return active[0].strip() if active else text


def gpu_state():
    return {
        "gpu_busy_percent": integer(GPU_SYSFS / "gpu_busy_percent"),
        "sclk_active": sclk(),
        "mem_info_gtt_used_bytes": integer(GPU_SYSFS / "mem_info_gtt_used"),
        "mem_info_vram_used_bytes": integer(GPU_SYSFS / "mem_info_vram_used"),
        "host_load_average": os.getloadavg(),
        "host_mem_available_bytes": mem_available(),
    }


def container_rss(init_pid):
    """Sum VmRSS over the container's process tree, read from the host."""
    rows = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            stat = (proc / "stat").read_text()
            end = stat.rfind(")")
            fields = stat[end + 2 :].split()
            status = (proc / "status").read_text().splitlines()
            rss = next(int(line.split()[1]) * 1024 for line in status if line.startswith("VmRSS:"))
            rows[int(proc.name)] = (int(fields[1]), rss)
        except (OSError, ValueError, StopIteration):
            continue
    if init_pid not in rows:
        return None
    descendants = {init_pid}
    changed = True
    while changed:
        changed = False
        for pid, (ppid, _) in rows.items():
            if ppid in descendants and pid not in descendants:
                descendants.add(pid)
                changed = True
    return sum(rows[pid][1] for pid in descendants)

def container_command():
    return [
        "docker", "run", "--rm", "-i", "--name", CONTAINER,
        "--network", "none",
        "--device", "/dev/kfd", "--device", "/dev/dri",
        "--group-add", "video", "--group-add", GPU_GROUP,
        "--memory", CGROUP, "--memory-swap", CGROUP,
        "--workdir", "/repo/crates/colcheia-whisper",
        "-v", f"{CHECKPOINT}:/checkpoint:ro",
        "-v", f"{ROOT}:/repo:ro",
        "-v", f"{CACHE}:/cache",
        "-v", f"{TARGET}:/target:ro",
        "-v", f"{RAW}:/out",
        "-e", "WHISPER_CHECKPOINT=/checkpoint",
        "-e", "WHISPER_GOLDEN_INPUT=/repo/crates/colcheia-whisper/golden/mel_input_f16.npy",
        "-e", "XDG_CACHE_HOME=/cache",
        "-e", f"LD_LIBRARY_PATH={ROCM_CORE_LIB}",
        "-e", "CUBECL_DEBUG_LOG=/out/cubecl-autotune.log",
        IMAGE, "sh", "-c", f"mkdir -p /cache/cubecl && exec {BINARY} serve",
    ]


def main():
    if mem_available() < HOST_FLOOR:
        raise SystemExit(f"host floor not met: {mem_available()} < {HOST_FLOOR}")

    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True, text=True)
    log_path = RAW / "cubecl-autotune.log"
    if log_path.exists():
        log_path.unlink()

    process = subprocess.Popen(
        container_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )

    record = {
        "attempt": "autotune-on, single full-length batch-1 forward",
        "binary": BINARY,
        "image": IMAGE,
        "cgroup": CGROUP,
        "watchdog": {"rss_limit_bytes": RSS_LIMIT, "gtt_limit_bytes": GTT_LIMIT},
        "hard_wall_cap_seconds": WALL_CAP_SECONDS,
        "tuner_log_env": "CUBECL_DEBUG_LOG=/out/cubecl-autotune.log",
        "tuner_log_pin": "1f933c32852973c052e2eac3ae08eb62235aa725",
        "started_unix": time.time(),
        "gpu_at_start": gpu_state(),
        "samples": [],
    }
    SUMMARY.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")

    deadline = time.monotonic() + WALL_CAP_SECONDS
    ready_deadline = time.monotonic() + 600
    outcome = "unknown"
    last_line = None
    try:
        # Wait for the service to report ready (model load is not the stall).
        while time.monotonic() < ready_deadline:
            line = process.stdout.readline()
            if not line:
                break
            last_line = line.strip()
            record["ready_line"] = last_line
            if '"event":"ready"' in last_line or '"event": "ready"' in last_line:
                break
        process_container_pid = int(subprocess.run(
            ["docker", "inspect", "--format", "{{.State.Pid}}", CONTAINER],
            capture_output=True, text=True, check=True,
        ).stdout.strip())
        record["container_pid"] = process_container_pid

        baseline_gtt = integer(GPU_SYSFS / "mem_info_gtt_used")
        record["baseline_gtt_bytes"] = baseline_gtt
        assert process.stdin is not None
        process.stdin.write(json.dumps({"operation": "measure", "batch": 1}) + "\n")
        process.stdin.flush()

        index = 0
        while time.monotonic() < deadline:
            time.sleep(20)
            index += 1
            rss = container_rss(process_container_pid)
            gtt = integer(GPU_SYSFS / "mem_info_gtt_used")
            delta = max(gtt - baseline_gtt, 0)
            tail = None
            if log_path.exists():
                text = log_path.read_text(errors="replace")
                lines = text.splitlines()
                tail = text[-4096:]
                record["tuner_log_bytes"] = len(text.encode())
                record["tuner_log_lines"] = len(lines)
            record["samples"].append(
                {
                    "t_seconds": round(index * 20, 1),
                    "rss_bytes": rss,
                    "gtt_delta_bytes": delta,
                    "tuner_log_last_line": tail,
                    **gpu_state(),
                }
            )
            SUMMARY.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
            if rss is not None and (rss > RSS_LIMIT or delta > GTT_LIMIT):
                outcome = "watchdog_abort"
                record["abort_reason"] = f"rss={rss} limit={RSS_LIMIT} gtt_delta={delta} limit={GTT_LIMIT}"
                break
            if process.poll() is not None:
                outcome = "process_exited"
                break
        else:
            outcome = "wall_cap_abort"
            record["abort_reason"] = f"hard wall-clock cap of {WALL_CAP_SECONDS}s reached"

        # Drain anything the service wrote before the kill.
        try:
            process.stdin.close()
        except OSError:
            pass
        record["stdout_tail"] = last_line
        record["gpu_at_abort"] = gpu_state()
        if log_path.exists():
            lines = log_path.read_text(errors="replace").splitlines()
            record["tuner_log_lines"] = len(lines)
            record["tuner_log_tail"] = lines[-40:]
            record["tuner_log_last_entry"] = text[-8192:]
            record["tuner_log_first_line"] = lines[0] if lines else None
        else:
            record["tuner_log_lines"] = 0
            record["tuner_log_tail"] = []
    finally:
        subprocess.run(["docker", "kill", CONTAINER], capture_output=True, text=True)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
        record["outcome"] = outcome
        record["ended_unix"] = time.time()
        record["elapsed_seconds"] = round(record["ended_unix"] - record["started_unix"], 1)
        SUMMARY.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        print(json.dumps({k: v for k, v in record.items() if k != "samples"}, indent=1)[:4000])
        print(f"\nsummary: {SUMMARY}")
        print(f"samples: {len(record['samples'])}; tuner log lines: {record.get('tuner_log_lines')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
