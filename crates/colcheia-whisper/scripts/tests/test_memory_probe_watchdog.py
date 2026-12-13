"""Host tests for the conformance probe's watchdog rule.

One rule decides an abort: the host's memory in use over the limit. The
process tree's RSS, the GTT delta and VRAM are recorded and never abort.
Nothing here starts a container or opens a device: the meminfo file is
synthetic and the sample fields are the record's own.
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

CRATE = Path(__file__).resolve().parents[2]
SCRIPTS = CRATE / "scripts"
_SCRIPTS_ENTRY = str(SCRIPTS)
_TESTS_ENTRY = str(SCRIPTS / "tests")
sys.path.insert(0, _SCRIPTS_ENTRY)
sys.path.insert(0, _TESTS_ENTRY)
from import_helpers import load_module

probe = load_module("whisper_memory_probe", SCRIPTS / "whisper_memory_probe.py")

_MODULE_NAMES_ADDED = ("whisper_memory_probe", "import_helpers")

GIB = 1024**3


def tearDownModule():
    # Remove exactly what this module added — one occurrence of each path
    # entry and the module names it loaded. Discovery imports every test
    # module before any test runs, so a teardown never starves a later
    # module of an entry it is still importing.
    for entry in (_TESTS_ENTRY, _SCRIPTS_ENTRY):
        if entry in sys.path:
            sys.path.remove(entry)
    for name in _MODULE_NAMES_ADDED:
        sys.modules.pop(name, None)


def write_meminfo(directory, total_bytes, available_bytes):
    path = Path(directory) / "meminfo"
    path.write_text(
        f"MemTotal:       {total_bytes // 1024} kB\n"
        f"MemFree:        {available_bytes // 1024} kB\n"
        f"MemAvailable:   {available_bytes // 1024} kB\n"
    )
    return path


class WatchdogRuleTests(unittest.TestCase):
    def test_invalid_probe_memory_limits_are_refused_with_a_named_error(self):
        variable = "WHISPER_PROBE_MAX_SYSTEM_MEM_USED"
        source_path = str(SCRIPTS)
        code = f"import sys; sys.path.insert(0, {source_path!r}); import whisper_memory_probe"
        for value in ("abc", "", "-0.1", "1.1", "nan", "inf"):
            environment = dict(os.environ, **{variable: value})
            with self.subTest(value=value):
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    env=environment,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(variable, result.stderr)
                self.assertIn("finite", result.stderr)

        for value in ("0", "1"):
            environment = dict(os.environ, **{variable: value})
            with self.subTest(value=value):
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    env=environment,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_fraction_below_the_limit_has_no_reason(self):
        self.assertIsNone(probe.abort_reason(0.78, 0.90))

    def test_the_limit_is_inclusive(self):
        self.assertIsNone(probe.abort_reason(0.90, 0.90))

    def test_a_fraction_over_the_limit_names_the_fraction_and_the_limit(self):
        reason = probe.abort_reason(0.91, 0.90)
        self.assertIsNotNone(reason)
        self.assertIn("0.91", reason)
        self.assertIn("0.90", reason)

    def test_the_fraction_is_mem_total_less_mem_available(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_meminfo(directory, 128 * GIB, 12 * GIB)
            memory = probe.read_system_memory(path)
        self.assertEqual(memory["total_bytes"], 128 * GIB)
        self.assertEqual(memory["available_bytes"], 12 * GIB)
        self.assertEqual(memory["used_fraction"], 0.90625)

    def test_unreadable_or_invalid_meminfo_fails_closed_with_a_named_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "meminfo"
            for contents in (
                "",
                "MemTotal: 128 kB\n",
                "MemTotal: invalid kB\nMemAvailable: 12 kB\n",
            ):
                path.write_text(contents)
                with self.subTest(contents=contents), self.assertRaisesRegex(
                    RuntimeError, "host memory information"
                ):
                    probe.read_system_memory(path)
            with self.assertRaisesRegex(RuntimeError, "host memory information"):
                probe.read_system_memory(directory)

    def test_probe_refuses_to_start_when_host_memory_cannot_be_read(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "probe.jsonl"
            with patch.object(
                probe,
                "read_system_memory",
                side_effect=RuntimeError("missing MemAvailable in host memory information"),
            ), \
                    patch.object(probe, "read_int", return_value=None), \
                    patch.object(probe.subprocess, "Popen") as popen:
                with self.assertRaises(SystemExit) as raised:
                    probe.main([
                        "whisper-memory-probe.py",
                        str(output),
                        "--",
                        sys.executable,
                        "-c",
                        "pass",
                    ])
            records = [json.loads(line) for line in output.read_text().splitlines()]

        self.assertEqual(raised.exception.code, 124)
        popen.assert_not_called()
        sample = next(record for record in records if record["kind"] == "sample")
        self.assertIn("missing MemAvailable", sample["system_mem_read_error"])
        summary = next(record for record in records if record["kind"] == "summary")
        self.assertEqual(summary["abort_reason"], sample["system_mem_read_error"])

    def test_probe_aborts_and_records_a_meminfo_read_failure(self):
        initial_memory = {
            "total_bytes": 128 * GIB,
            "available_bytes": 64 * GIB,
            "used_fraction": 0.5,
        }
        spawned = []
        real_popen = subprocess.Popen

        def recording_popen(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            spawned.append(process)
            return process

        def read_memory():
            if not spawned:
                return initial_memory
            raise RuntimeError("cannot read host memory information: missing MemAvailable")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "probe.jsonl"
            with patch.object(probe, "read_system_memory", side_effect=read_memory), \
                    patch.object(probe, "read_int", return_value=None), \
                    patch.object(
                        probe,
                        "process_snapshot",
                        return_value={
                            "tree_rss_bytes": 0,
                            "compiler_process_count": 0,
                            "compiler_rss_bytes": 0,
                            "compiler_processes": [],
                        },
                    ), \
                    patch.object(probe, "SAMPLE_INTERVAL_SECONDS", 0.01), \
                    patch.object(probe.subprocess, "Popen", side_effect=recording_popen):
                with self.assertRaises(SystemExit) as raised:
                    probe.main([
                        "whisper-memory-probe.py",
                        str(output),
                        "--",
                        sys.executable,
                        "-c",
                        "import time; time.sleep(10)",
                    ])

            records = [json.loads(line) for line in output.read_text().splitlines()]

        self.assertEqual(raised.exception.code, 124)
        self.assertEqual(len(spawned), 1)
        self.assertEqual(spawned[0].returncode, -subprocess.signal.SIGTERM)
        if spawned[0].stdout is not None:
            spawned[0].stdout.close()
        sample = next(record for record in records if record["kind"] == "sample")
        self.assertIn("missing MemAvailable", sample["system_mem_read_error"])
        abort = next(record for record in records if record["kind"] == "watchdog_abort")
        self.assertEqual(abort["reason"], sample["system_mem_read_error"])
        summary = next(record for record in records if record["kind"] == "summary")
        self.assertIn("missing MemAvailable", summary["abort_reason"])


    def test_probe_records_large_rss_and_gtt_without_aborting_below_host_limit(self):
        initial_memory = {
            "total_bytes": 128 * GIB,
            "available_bytes": 64 * GIB,
            "used_fraction": 0.5,
        }
        snapshot = {
            "tree_rss_bytes": 99 * GIB,
            "compiler_process_count": 0,
            "compiler_rss_bytes": 0,
            "compiler_processes": [],
        }
        spawned = []
        real_popen = subprocess.Popen
        gtt_reads = 0

        def recording_popen(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            spawned.append(process)
            return process

        def read_device_value(path):
            nonlocal gtt_reads
            if path == probe.GTT_PATH:
                gtt_reads += 1
                return 0 if gtt_reads == 1 else 12 * GIB
            return GIB

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "probe.jsonl"
            with patch.object(probe, "read_system_memory", return_value=initial_memory), \
                    patch.object(probe, "read_int", side_effect=read_device_value), \
                    patch.object(probe, "process_snapshot", return_value=snapshot), \
                    patch.object(probe, "SAMPLE_INTERVAL_SECONDS", 0.01), \
                    patch.object(probe.subprocess, "Popen", side_effect=recording_popen):
                with self.assertRaises(SystemExit) as raised:
                    probe.main([
                        "whisper-memory-probe.py",
                        str(output),
                        "--",
                        sys.executable,
                        "-c",
                        "import time; time.sleep(0.2)",
                    ])
            records = [json.loads(line) for line in output.read_text().splitlines()]

        self.assertEqual(raised.exception.code, 0)
        self.assertEqual(len(spawned), 1)
        if spawned[0].stdout is not None:
            spawned[0].stdout.close()
        self.assertFalse(any(record["kind"] == "watchdog_abort" for record in records))
        sample = next(record for record in records if record["kind"] == "sample")
        self.assertEqual(sample["rss_bytes"], 99 * GIB)
        self.assertEqual(sample["gtt_delta_bytes"], 12 * GIB)
        self.assertEqual(sample["system_mem_used_fraction"], 0.5)
        summary = next(record for record in records if record["kind"] == "summary")
        self.assertEqual(summary["returncode"], 0)
        self.assertIsNone(summary["abort_reason"])

    def test_probe_aborts_when_host_memory_use_exceeds_the_limit(self):
        over_limit_memory = {
            "total_bytes": 128 * GIB,
            "available_bytes": int(128 * GIB * 0.05),
            "used_fraction": 0.95,
        }
        spawned = []
        real_popen = subprocess.Popen

        def recording_popen(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            spawned.append(process)
            return process

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "probe.jsonl"
            with patch.object(probe, "read_system_memory", return_value=over_limit_memory), \
                    patch.object(probe, "read_int", return_value=None), \
                    patch.object(
                        probe,
                        "process_snapshot",
                        return_value={
                            "tree_rss_bytes": 2 * GIB,
                            "compiler_process_count": 0,
                            "compiler_rss_bytes": 0,
                            "compiler_processes": [],
                        },
                    ), \
                    patch.object(probe, "SAMPLE_INTERVAL_SECONDS", 0.01), \
                    patch.object(probe.subprocess, "Popen", side_effect=recording_popen):
                with self.assertRaises(SystemExit) as raised:
                    probe.main([
                        "whisper-memory-probe.py",
                        str(output),
                        "--",
                        sys.executable,
                        "-c",
                        "import time; time.sleep(10)",
                    ])
            records = [json.loads(line) for line in output.read_text().splitlines()]

        self.assertEqual(raised.exception.code, 124)
        self.assertEqual(len(spawned), 1)
        self.assertEqual(spawned[0].returncode, -subprocess.signal.SIGTERM)
        if spawned[0].stdout is not None:
            spawned[0].stdout.close()
        sample = next(record for record in records if record["kind"] == "sample")
        self.assertEqual(sample["system_mem_used_fraction"], 0.95)
        self.assertEqual(sample["peak_system_mem_used_fraction"], 0.95)
        abort = next(record for record in records if record["kind"] == "watchdog_abort")
        self.assertIn("0.95", abort["reason"])
        self.assertIn("0.90", abort["reason"])
        summary = next(record for record in records if record["kind"] == "summary")
        self.assertEqual(summary["returncode"], 124)
        self.assertEqual(summary["abort_reason"], abort["reason"])
        self.assertEqual(summary["peak_system_mem_used_fraction"], 0.95)

    def test_probe_kills_child_when_meminfo_fails_after_startup(self):
        initial_memory = {
            "total_bytes": 128 * GIB,
            "available_bytes": 64 * GIB,
            "used_fraction": 0.5,
        }
        memory_reads = 0
        end_read = threading.Event()
        meminfo_failure = threading.Event()
        spawned = []
        real_popen = subprocess.Popen

        def recording_popen(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            spawned.append(process)
            return process

        def read_memory():
            nonlocal memory_reads
            memory_reads += 1
            if memory_reads <= 2:
                return initial_memory
            if memory_reads == 3:
                meminfo_failure.set()
                raise RuntimeError("cannot read host memory information: missing MemAvailable")
            end_read.set()
            raise RuntimeError("cannot read host memory information: missing MemTotal")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "probe.jsonl"
            with patch.object(probe, "read_system_memory", side_effect=read_memory), \
                    patch.object(probe, "read_int", return_value=None), \
                    patch.object(
                        probe,
                        "process_snapshot",
                        return_value={
                            "tree_rss_bytes": 0,
                            "compiler_process_count": 0,
                            "compiler_rss_bytes": 0,
                            "compiler_processes": [],
                        },
                    ), \
                    patch.object(probe, "SAMPLE_INTERVAL_SECONDS", 0.01), \
                    patch.object(probe.subprocess, "Popen", side_effect=recording_popen):
                with self.assertRaises(SystemExit) as raised:
                    probe.main([
                        "whisper-memory-probe.py",
                        str(output),
                        "--",
                        sys.executable,
                        "-c",
                        "import time; time.sleep(10)",
                    ])
            self.assertTrue(meminfo_failure.wait(timeout=2))
            self.assertTrue(end_read.is_set())
            records = [json.loads(line) for line in output.read_text().splitlines()]

        self.assertEqual(raised.exception.code, 124)
        self.assertEqual(spawned[0].returncode, -subprocess.signal.SIGTERM)
        if spawned[0].stdout is not None:
            spawned[0].stdout.close()
        self.assertTrue(meminfo_failure.wait(timeout=2))
        abort = next(record for record in records if record["kind"] == "watchdog_abort")
        self.assertIn("missing MemAvailable", abort["reason"])
        summary = next(record for record in records if record["kind"] == "summary")
        self.assertEqual(summary["returncode"], 124)
        self.assertEqual(abort["reason"], summary["abort_reason"])
        self.assertIn("missing MemTotal", summary["system_mem_read_error"])

    def test_co_tenant_gtt_load_never_trips_the_rule(self):
        # A 10 GiB GTT delta with the host at half its memory is a
        # co-tenant's load: the rule reads only the host's fraction.
        with tempfile.TemporaryDirectory() as directory:
            path = write_meminfo(directory, 128 * GIB, 64 * GIB)
            memory = probe.read_system_memory(path)
        sample = {
            "rss_bytes": 2 * GIB,
            "gtt_delta_bytes": 10 * GIB,
            "peak_gtt_delta_bytes": 10 * GIB,
            "vram_used_bytes": 1 * GIB,
            "system_mem_used_fraction": memory["used_fraction"],
            "peak_system_mem_used_fraction": memory["used_fraction"],
        }
        self.assertEqual(sample["system_mem_used_fraction"], 0.5)
        self.assertIsNone(probe.abort_reason(sample["system_mem_used_fraction"], probe.MAX_SYSTEM_MEM_USED))
