import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

if len(sys.argv) < 3:
    raise SystemExit("usage: whisper-memory-probe.py OUTPUT_PATH -- COMMAND...")
output_path = Path(sys.argv[1])
command = sys.argv[3:] if sys.argv[2] == "--" else sys.argv[2:]
output_path.parent.mkdir(parents=True, exist_ok=True)

MAX_RSS_BYTES = int(os.environ.get("WHISPER_PROBE_MAX_RSS_BYTES", str(3 * 1024**3)))
MAX_PEAK_GTT_DELTA_BYTES = int(os.environ.get("WHISPER_PROBE_MAX_GTT_DELTA_BYTES", str(6 * 1024**3)))
MAX_INSTANT_GTT_DELTA_BYTES = int(os.environ.get("WHISPER_PROBE_MAX_INSTANT_GTT_DELTA_BYTES", str(MAX_PEAK_GTT_DELTA_BYTES)))
# The host-availability floor applies to both builds: the autotune-on forward
# measured 7.0 GB process RSS / 1.5 GB GTT delta under its 12 GiB cgroup, so the
# host's exposure is the cgroup, and the box's steady state (the live model
# server holds tens of GiB of GTT resident) leaves MemAvailable at 65-80 GiB.
MIN_MEM_AVAILABLE_BYTES = int(os.environ.get("WHISPER_PROBE_MIN_MEM_AVAILABLE_BYTES", str(40 * 1024**3)))
SAMPLE_INTERVAL_SECONDS = 0.25
GTT_PATH = Path(os.environ.get("WHISPER_GTT_PATH", "/sys/class/drm/card1/device/mem_info_gtt_used"))
VRAM_PATH = Path(os.environ.get("WHISPER_VRAM_PATH", "/sys/class/drm/card1/device/mem_info_vram_used"))
phase = "startup"
phase_lock = threading.Lock()


def read_int(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def mem_available_bytes():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def process_snapshot(root_pid):
    rows = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            stat = (proc / "stat").read_text()
            end = stat.rfind(")")
            fields = stat[end + 2 :].split()
            ppid = int(fields[1])
            status = (proc / "status").read_text().splitlines()
            rss_kb = next(int(line.split()[1]) for line in status if line.startswith("VmRSS:"))
            argv = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            comm = (proc / "comm").read_text().strip()
            rows[int(proc.name)] = {"ppid": ppid, "rss": rss_kb * 1024, "cmd": argv or comm, "comm": comm}
        except (OSError, ValueError, StopIteration):
            continue
    descendants = {root_pid}
    changed = True
    while changed:
        changed = False
        for pid, row in rows.items():
            if row["ppid"] in descendants and pid not in descendants:
                descendants.add(pid)
                changed = True
    tree = [row for pid, row in rows.items() if pid in descendants]
    compilers = [row for row in rows.values() if any(token in (row["cmd"] + " " + row["comm"]).lower() for token in ("hipcc", "clang", "amdgpu"))]
    return {
        "tree_rss_bytes": sum(row["rss"] for row in tree),
        "tree_process_count": len(tree),
        "compiler_process_count": len(compilers),
        "compiler_rss_bytes": sum(row["rss"] for row in compilers),
        "compiler_processes": [{"rss_bytes": row["rss"], "cmd": row["cmd"][:180]} for row in compilers],
    }


def emit(record):
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()


start_gtt = read_int(GTT_PATH)
start_vram = read_int(VRAM_PATH)
start_available = mem_available_bytes()
start_time = time.monotonic()
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
lines = []
output_done = threading.Event()


def read_output():
    global phase
    assert process.stdout is not None
    for line in process.stdout:
        line = line.rstrip("\n")
        lines.append(line)
        print(line, flush=True)
        if line.startswith("phase="):
            with phase_lock:
                phase = line.split("=", 1)[1]
        emit({"kind": "output", "elapsed_seconds": round(time.monotonic() - start_time, 3), "line": line})
    output_done.set()


reader = threading.Thread(target=read_output, daemon=True)
reader.start()
peak_rss = 0
peak_gtt_delta = 0
abort_reason = None
last_phase = None
while process.poll() is None or not output_done.is_set():
    with phase_lock:
        current_phase = phase
    snapshot = process_snapshot(process.pid)
    rss = snapshot["tree_rss_bytes"]
    gtt = read_int(GTT_PATH)
    vram = read_int(VRAM_PATH)
    available = mem_available_bytes()
    gtt_delta = None if gtt is None or start_gtt is None else gtt - start_gtt
    gtt_delta = None if gtt_delta is None else max(gtt_delta, 0)
    peak_rss = max(peak_rss, rss)
    if gtt_delta is not None:
        peak_gtt_delta = max(peak_gtt_delta, gtt_delta)
    record = {
        "kind": "sample",
        "elapsed_seconds": round(time.monotonic() - start_time, 3),
        "phase": current_phase,
        "rss_bytes": rss,
        "peak_rss_bytes": peak_rss,
        "host_mem_available_bytes": available,
        "start_host_mem_available_bytes": start_available,
        "gtt_used_bytes": gtt,
        "gtt_delta_bytes": gtt_delta,
        "peak_gtt_delta_bytes": peak_gtt_delta,
        "vram_used_bytes": vram,
        "compiler_process_count": snapshot["compiler_process_count"],
        "compiler_rss_bytes": snapshot["compiler_rss_bytes"],
        "compiler_processes": snapshot["compiler_processes"],
    }
    emit(record)
    if current_phase != last_phase:
        print("probe=" + json.dumps(record, sort_keys=True), flush=True)
        last_phase = current_phase
    if rss > MAX_RSS_BYTES:
        abort_reason = f"process-tree RSS {rss} exceeded the {MAX_RSS_BYTES}-byte probe limit"
    elif gtt_delta is not None and (gtt_delta > MAX_INSTANT_GTT_DELTA_BYTES or peak_gtt_delta > MAX_PEAK_GTT_DELTA_BYTES):
        abort_reason = (
            f"GTT delta {gtt_delta} exceeded the {MAX_INSTANT_GTT_DELTA_BYTES}-byte "
            f"instant limit or peak GTT delta {peak_gtt_delta} exceeded the "
            f"{MAX_PEAK_GTT_DELTA_BYTES}-byte probe limit"
        )
    elif available is not None and available < MIN_MEM_AVAILABLE_BYTES:
        abort_reason = f"host MemAvailable {available} fell below the {MIN_MEM_AVAILABLE_BYTES}-byte probe floor"
    if abort_reason:
        emit({"kind": "watchdog_abort", "phase": current_phase, "reason": abort_reason, **record})
        print("MEMORY WATCHDOG ABORT: " + abort_reason, file=sys.stderr, flush=True)
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        break
    time.sleep(SAMPLE_INTERVAL_SECONDS)
reader.join(timeout=2)
end_gtt = read_int(GTT_PATH)
end_vram = read_int(VRAM_PATH)
end_available = mem_available_bytes()
summary = {
    "kind": "summary",
    "returncode": process.returncode,
    "abort_reason": abort_reason,
    "start_gtt_used_bytes": start_gtt,
    "end_gtt_used_bytes": end_gtt,
    "gtt_delta_bytes": None if end_gtt is None or start_gtt is None else end_gtt - start_gtt,
    "peak_gtt_delta_bytes": peak_gtt_delta,
    "start_vram_used_bytes": start_vram,
    "end_vram_used_bytes": end_vram,
    "start_host_mem_available_bytes": start_available,
    "end_host_mem_available_bytes": end_available,
    "peak_process_tree_rss_bytes": peak_rss,
    "test_output_lines": lines,
}
emit(summary)
print("probe_summary=" + json.dumps(summary, sort_keys=True), flush=True)
if abort_reason:
    raise SystemExit(124)
raise SystemExit(process.returncode or 0)
