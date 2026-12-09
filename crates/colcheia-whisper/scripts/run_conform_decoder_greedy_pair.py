#!/usr/bin/env python3
"""Run cold/warm decoder-greedy conformance with cache-state records."""

import argparse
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
IMAGE = os.environ.get(
    "WHISPER_IMAGE",
    "ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697",
)


def cache_state(cache_dir):
    total_bytes = 0
    files = 0
    if cache_dir.exists():
        for path in cache_dir.rglob("*"):
            if path.is_file():
                total_bytes += path.stat().st_size
                files += 1
    return total_bytes, files


def gpu_holder_snapshot():
    containers = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    holders = []
    for name in containers:
        devices = subprocess.run(
            ["docker", "inspect", "-f", "{{json .HostConfig.Devices}}", name],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        if "/dev/kfd" not in devices and "/dev/dri" not in devices:
            continue
        stats = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.CPUPerc}}", name],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        holders.append((name, float(stats.rstrip("%"))))
    return holders


def wait_for_quiet_window():
    started = time.monotonic()
    while True:
        available_kb = next(
            int(line.split()[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        holders = gpu_holder_snapshot()
        concurrent = subprocess.run(
            ["ps", "-eo", "args"], capture_output=True, text=True, check=True
        ).stdout.splitlines()
        competing = [
            line.strip()
            for line in concurrent
            if any(
                token in line
                for token in (
                    "cargo build",
                    "cargo test",
                    "whisper-rtf",
                    "whisper-conform",
                    "run_rtf_measurement",
                )
            )
            and "run_conform_decoder_greedy_pair.py" not in line
            and "wait_for_quiet_window" not in line
        ]
        quiet = (
            available_kb >= 40 * 1024**2
            and all(cpu <= 10.0 for _, cpu in holders)
            and not competing
        )
        print(
            f"guard available_kb={available_kb} gpu_holders={holders} competing={competing}",
            flush=True,
        )
        if quiet:
            return
        if time.monotonic() - started >= 30 * 60:
            raise SystemExit("quiet-window guard remained unmet for 30 minutes")
        time.sleep(60)


def conform_command(label, checkpoint, cache_home, binary, gpu_group):
    name = f"colcheia-conform-decoder-greedy-{label}-{os.getpid()}"
    probe = f"/out/conform-decoder-greedy-{label}.probe.jsonl"
    return [
        "docker", "run", "--rm", "-i", "--name", name,
        "--network", "none",
        "--device", "/dev/kfd", "--device", "/dev/dri",
        "--group-add", "video", "--group-add", gpu_group,
        "--memory", "12g", "--memory-swap", "12g",
        "--workdir", "/repo/crates/colcheia-whisper",
        "-v", f"{checkpoint}:/checkpoint:ro",
        "-v", f"{ROOT}:/repo:ro",
        "-v", f"{cache_home}:/cache",
        "-v", f"{binary}:/conform:ro",
        "-v", f"{RAW}:/out",
        "-e", "XDG_CACHE_HOME=/cache",
        "-e", f"LD_LIBRARY_PATH={ROCM_CORE_LIB}",
        "-e", "WHISPER_CHECKPOINT=/checkpoint",
        "-e", "CONFORM_RESULTS_DIR=/out",
        IMAGE, "sh", "-c",
        f"mkdir -p /cache/cubecl && python3 scripts/whisper_memory_probe.py {probe} -- /conform decoder-greedy",
    ]


def gpu_holder_snapshot():
    containers = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    holders = []
    for name in containers:
        devices = subprocess.run(
            ["docker", "inspect", "-f", "{{json .HostConfig.Devices}}", name],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        if "/dev/kfd" not in devices and "/dev/dri" not in devices:
            continue
        stats = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.CPUPerc}}", name],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        holders.append((name, float(stats.rstrip("%"))))
    return holders


def wait_for_quiet_window():
    started = time.monotonic()
    while True:
        available_kb = next(
            int(line.split()[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        holders = gpu_holder_snapshot()
        concurrent = subprocess.run(
            ["ps", "-eo", "args"], capture_output=True, text=True, check=True
        ).stdout.splitlines()
        competing = [
            line.strip()
            for line in concurrent
            if any(token in line for token in ("cargo build", "cargo test", "whisper-rtf", "whisper-conform", "run_rtf_measurement"))
            and "run_conform_decoder_greedy_pair.py" not in line
            and "wait_for_quiet_window" not in line
        ]
        quiet = available_kb >= 40 * 1024**2 and all(cpu <= 10.0 for _, cpu in holders) and not competing
        print(f"guard available_kb={available_kb} gpu_holders={holders} competing={competing}", flush=True)
        if quiet:
            return
        if time.monotonic() - started >= 30 * 60:
            raise SystemExit("quiet-window guard remained unmet for 30 minutes")
        time.sleep(60)


def run_one(label, checkpoint, cache_home, binary, gpu_group):
    wait_for_quiet_window()
    cache_dir = cache_home / "cubecl"
    before_bytes, before_files = cache_state(cache_dir)
    log_path = RAW / f"conform-decoder-greedy-{label}.log"
    out_path = RAW / f"conform-decoder-greedy-{label}.out"
    cache_path = RAW / f"conform-decoder-greedy-{label}.cache.json"
    probe_path = RAW / f"conform-decoder-greedy-{label}.probe.jsonl"
    probe_path.unlink(missing_ok=True)
    completed = subprocess.run(
        conform_command(label, checkpoint, cache_home, binary, gpu_group),
        capture_output=True,
        text=True,
        check=False,
    )
    after_bytes, after_files = cache_state(cache_dir)
    log_path.write_text(completed.stdout + completed.stderr, encoding="utf-8")

    summary = None
    for line in completed.stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if candidate.get("subcommand") == "decoder-greedy":
            summary = candidate
    if summary is not None:
        out_path.write_text(json.dumps(summary, sort_keys=True) + "\n", encoding="utf-8")

    cache_record = {
        "path": "/cache/cubecl",
        "bytes_before": before_bytes,
        "bytes_after": after_bytes,
        "files_before": before_files,
        "files_after": after_files,
    }
    cache_path.write_text(json.dumps(cache_record, indent=2) + "\n", encoding="utf-8")
    print(f"{label}: docker_exit={completed.returncode} summary={summary is not None}")
    print(f"  log={log_path}")
    print(f"  out={out_path}")
    print(f"  cache={cache_path} {cache_record}")
    if completed.returncode != 0 or summary is None or summary.get("pass") is not True:
        raise SystemExit(f"{label} conformance failed; inspect {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-home", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--gpu-group", required=True)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    cache_home = args.cache_home.resolve()
    binary = args.binary.resolve()
    if not (checkpoint / "model.safetensors").is_file():
        parser.error(f"checkpoint has no model.safetensors: {checkpoint}")
    if not binary.is_file():
        parser.error(f"conformance binary not found: {binary}")
    cache_dir = cache_home / "cubecl"
    if cache_dir.exists():
        parser.error(f"cache must be fresh for the cold run: {cache_dir}")
    cache_home.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    run_one("cold", checkpoint, cache_home, binary, args.gpu_group)
    run_one("warm", checkpoint, cache_home, binary, args.gpu_group)


if __name__ == "__main__":
    main()
