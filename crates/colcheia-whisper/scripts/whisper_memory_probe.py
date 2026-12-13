import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

MAX_SYSTEM_MEM_USED_ENV = "WHISPER_PROBE_MAX_SYSTEM_MEM_USED"


def system_memory_limit(value):
    try:
        limit = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{MAX_SYSTEM_MEM_USED_ENV} must be a finite fraction between 0 and 1"
        ) from error
    if not math.isfinite(limit) or not 0.0 <= limit <= 1.0:
        raise ValueError(
            f"{MAX_SYSTEM_MEM_USED_ENV} must be a finite fraction between 0 and 1"
        )
    return limit


try:
    MAX_SYSTEM_MEM_USED = system_memory_limit(os.environ.get(MAX_SYSTEM_MEM_USED_ENV, "0.90"))
except ValueError as error:
    raise SystemExit(str(error)) from error
SAMPLE_INTERVAL_SECONDS = 0.25
MEMINFO_PATH = Path("/proc/meminfo")
GTT_PATH = Path(os.environ.get("WHISPER_GTT_PATH", "/sys/class/drm/card1/device/mem_info_gtt_used"))
VRAM_PATH = Path(os.environ.get("WHISPER_VRAM_PATH", "/sys/class/drm/card1/device/mem_info_vram_used"))


def read_int(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def read_system_memory(path=MEMINFO_PATH):
    """Read the host's memory totals and the fraction of it in use.

    Raises ``RuntimeError`` when the file or either field cannot be read.
    """
    total = None
    available = None
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError) as error:
        raise RuntimeError(f"cannot read host memory information: {error}") from error
    if total is None or available is None:
        missing = "MemTotal" if total is None else "MemAvailable"
        raise RuntimeError(f"missing {missing} in host memory information")
    if total <= 0 or available < 0 or available > total:
        raise RuntimeError("invalid host memory values")
    return {
        "total_bytes": total,
        "available_bytes": available,
        "used_fraction": (total - available) / total,
    }


def abort_reason(used, limit):
    """Return an abort reason for an invalid or over-limit memory fraction."""
    if not math.isfinite(used) or not 0.0 <= used <= 1.0:
        return f"invalid system_mem_used_fraction={used!r}"
    if used <= limit:
        return None
    return f"host memory in use {used!r} exceeds the {limit:.2f} probe limit"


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


def emit(output_path, record):
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()


def main(argv=None):
    argv = sys.argv if argv is None else argv
    if len(argv) < 3:
        raise SystemExit("usage: whisper-memory-probe.py OUTPUT_PATH -- COMMAND...")
    output_path = Path(argv[1])
    command = argv[3:] if argv[2] == "--" else argv[2:]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    phase = "startup"
    phase_lock = threading.Lock()
    start_gtt = read_int(GTT_PATH)
    start_vram = read_int(VRAM_PATH)
    try:
        start_memory = read_system_memory()
    except RuntimeError as error:
        reason = str(error)
        sample = {
            "kind": "sample",
            "elapsed_seconds": 0.0,
            "phase": phase,
            "rss_bytes": None,
            "peak_rss_bytes": None,
            "host_mem_available_bytes": None,
            "start_host_mem_available_bytes": None,
            "system_mem_used_fraction": None,
            "system_mem_read_error": reason,
            "peak_system_mem_used_fraction": None,
            "gtt_used_bytes": start_gtt,
            "gtt_delta_bytes": None,
            "peak_gtt_delta_bytes": None,
            "vram_used_bytes": start_vram,
            "compiler_process_count": None,
            "compiler_rss_bytes": None,
            "compiler_processes": [],
        }
        emit(output_path, sample)
        try:
            end_gtt = read_int(GTT_PATH)
            end_vram = read_int(VRAM_PATH)
        except RuntimeError:
            end_gtt = None
            end_vram = None
        emit(output_path, {"kind": "watchdog_abort", "reason": reason})
        summary = {
            "kind": "summary",
            "returncode": 124,
            "abort_reason": reason,
            "start_gtt_used_bytes": start_gtt,
            "end_gtt_used_bytes": end_gtt,
            "gtt_delta_bytes": None,
            "peak_gtt_delta_bytes": sample["peak_gtt_delta_bytes"],
            "start_vram_used_bytes": start_vram,
            "end_vram_used_bytes": end_vram,
            "start_host_mem_available_bytes": None,
            "end_host_mem_available_bytes": None,
            "system_mem_used_fraction": None,
            "system_mem_read_error": reason,
            "peak_system_mem_used_fraction": None,
            "peak_process_tree_rss_bytes": None,
            "test_output_lines": [],
        }
        emit(output_path, summary)
        print("MEMORY WATCHDOG ABORT: " + reason, file=sys.stderr, flush=True)
        print("probe_summary=" + json.dumps(summary, sort_keys=True), flush=True)
        raise SystemExit(124)
    start_available = start_memory["available_bytes"]
    start_time = time.monotonic()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    output_done = threading.Event()

    def read_output():
        nonlocal phase
        assert process.stdout is not None
        for line in process.stdout:
            line = line.rstrip("\n")
            lines.append(line)
            print(line, flush=True)
            if line.startswith("phase="):
                with phase_lock:
                    phase = line.split("=", 1)[1]
            emit(output_path, {"kind": "output", "elapsed_seconds": round(time.monotonic() - start_time, 3), "line": line})
        output_done.set()

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    peak_rss = 0
    peak_gtt_delta = 0
    peak_system_mem_used_fraction = None
    reason = None
    last_phase = None
    while process.poll() is None or not output_done.is_set():
        with phase_lock:
            current_phase = phase
        snapshot = process_snapshot(process.pid)
        rss = snapshot["tree_rss_bytes"]
        gtt = read_int(GTT_PATH)
        vram = read_int(VRAM_PATH)
        memory_error = None
        try:
            memory = read_system_memory()
        except RuntimeError as error:
            memory = None
            memory_error = str(error)
        available = None if memory is None else memory["available_bytes"]
        used_fraction = None if memory is None else memory["used_fraction"]
        gtt_delta = None if gtt is None or start_gtt is None else gtt - start_gtt
        gtt_delta = None if gtt_delta is None else max(gtt_delta, 0)
        peak_rss = max(peak_rss, rss)
        if gtt_delta is not None:
            peak_gtt_delta = max(peak_gtt_delta, gtt_delta)
        if used_fraction is not None:
            peak_system_mem_used_fraction = used_fraction if peak_system_mem_used_fraction is None else max(peak_system_mem_used_fraction, used_fraction)
        record = {
            "kind": "sample",
            "elapsed_seconds": round(time.monotonic() - start_time, 3),
            "phase": current_phase,
            "rss_bytes": rss,
            "peak_rss_bytes": peak_rss,
            "host_mem_available_bytes": available,
            "start_host_mem_available_bytes": start_available,
            "system_mem_used_fraction": used_fraction,
            "system_mem_read_error": memory_error,
            "peak_system_mem_used_fraction": peak_system_mem_used_fraction,
            "gtt_used_bytes": gtt,
            "gtt_delta_bytes": gtt_delta,
            "peak_gtt_delta_bytes": peak_gtt_delta,
            "vram_used_bytes": vram,
            "compiler_process_count": snapshot["compiler_process_count"],
            "compiler_rss_bytes": snapshot["compiler_rss_bytes"],
            "compiler_processes": snapshot["compiler_processes"],
        }
        emit(output_path, record)
        if current_phase != last_phase:
            print("probe=" + json.dumps(record, sort_keys=True), flush=True)
            last_phase = current_phase
        reason = memory_error or abort_reason(used_fraction, MAX_SYSTEM_MEM_USED)
        if reason:
            emit(output_path, {**record, "kind": "watchdog_abort", "reason": reason})
            print("MEMORY WATCHDOG ABORT: " + reason, file=sys.stderr, flush=True)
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
    try:
        end_memory = read_system_memory()
        end_memory_error = None
    except RuntimeError as error:
        end_memory = None
        end_memory_error = str(error)
    if end_memory_error and reason is None:
        reason = end_memory_error
        emit(output_path, {
            "kind": "watchdog_abort",
            "elapsed_seconds": round(time.monotonic() - start_time, 3),
            "phase": phase,
            "reason": reason,
        })
        print("MEMORY WATCHDOG ABORT: " + reason, file=sys.stderr, flush=True)
    end_available = None if end_memory is None else end_memory["available_bytes"]
    summary = {
        "kind": "summary",
        "returncode": 124 if reason else process.returncode,
        "abort_reason": reason,
        "start_gtt_used_bytes": start_gtt,
        "end_gtt_used_bytes": end_gtt,
        "gtt_delta_bytes": None if end_gtt is None or start_gtt is None else end_gtt - start_gtt,
        "peak_gtt_delta_bytes": peak_gtt_delta,
        "start_vram_used_bytes": start_vram,
        "end_vram_used_bytes": end_vram,
        "start_host_mem_available_bytes": start_available,
        "end_host_mem_available_bytes": end_available,
        "system_mem_used_fraction": None if end_memory is None else end_memory["used_fraction"],
        "system_mem_read_error": end_memory_error,
        "peak_system_mem_used_fraction": peak_system_mem_used_fraction,
        "peak_process_tree_rss_bytes": peak_rss,
        "test_output_lines": lines,
    }
    emit(output_path, summary)
    print("probe_summary=" + json.dumps(summary, sort_keys=True), flush=True)
    if reason:
        raise SystemExit(124)
    raise SystemExit(process.returncode or 0)


if __name__ == "__main__":
    main()
