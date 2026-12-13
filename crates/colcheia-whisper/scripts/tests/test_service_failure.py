import re
import sys
import tempfile
import time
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

runner = load_module("run_rtf_measurement", SCRIPTS / "run_rtf_measurement.py")

_MODULE_NAMES_ADDED = ("run_rtf_measurement", "voice_text", "import_helpers", "rocm_userspace")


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


STUB_TRACEBACK = (
    "import sys\n"
    "sys.stderr.write(\n"
    "    'Traceback (most recent call last):\\n'\n"
    "    '  File \"<string>\", line 2, in <module>\\n'\n"
    "    'RuntimeError: stub service defect\\n'\n"
    ")\n"
    "sys.exit(1)\n"
)

STUB_SILENT = "import time; time.sleep(30)"

STUB_READY = (
    "import sys\n"
    "print('{\"event\": \"ready\", \"device\": \"stub\"}', flush=True)\n"
    "sys.stdin.readline()\n"
)

STUB_MID_OPERATION = (
    "import sys\n"
    "print('{\"event\": \"ready\"}', flush=True)\n"
    "sys.stdin.readline()\n"
    "sys.stderr.write('stub defect mid operation\\n')\n"
    "sys.stderr.flush()\n"
    "sys.exit(3)\n"
)

STUB_HANG_AFTER_COMMAND = (
    "import sys, time\n"
    "print('{\"event\": \"ready\"}', flush=True)\n"
    "sys.stdin.readline()\n"
    "time.sleep(0.3)\n"
)

STUB_REPLY_AFTER_COMMAND = (
    "import sys, time\n"
    "print('{\"event\": \"ready\"}', flush=True)\n"
    "sys.stdin.readline()\n"
    "time.sleep(0.1)\n"
    "print('{\"event\": \"sample\", \"elapsed_seconds\": 0.1}', flush=True)\n"
)


class ServiceFailureTests(unittest.TestCase):
    """Drive the runner's Service class against real stub processes."""

    def setUp(self):
        self._raw_stack = []
        self._sysfs_stack = []
        self.addCleanup(self._restore_runner_state)

    def _restore_runner_state(self):
        while self._raw_stack:
            runner.RAW = self._raw_stack.pop()
        while self._sysfs_stack:
            runner.GPU_SYSFS = self._sysfs_stack.pop()
        current = getattr(runner, "_current_raw_file", None)
        if current is not None:
            runner._current_raw_file = None

    def use_raw_directory(self, directory):
        self._raw_stack.append(runner.RAW)
        runner.RAW = Path(directory)
        runner.start_run(f"run-service-test-{time.time_ns()}")

    def use_stub_sysfs(self, directory):
        # call() reads the GTT counter before every operation; a stub file
        # keeps the test independent of the host's GPU state.
        Path(directory, "mem_info_gtt_used").write_text("0\n", encoding="utf-8")
        self._sysfs_stack.append(runner.GPU_SYSFS)
        runner.GPU_SYSFS = Path(directory)

    def test_exit_with_traceback_before_ready_names_code_elapsed_and_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            with self.assertRaises(RuntimeError) as caught:
                runner.Service(
                    "stub-exit-before-ready",
                    process_command=[sys.executable, "-c", STUB_TRACEBACK],
                )
        message = str(caught.exception)
        self.assertIn("exited with code 1", message)
        self.assertRegex(message, re.compile(r"after \d+\.\ds"))
        self.assertIn("RuntimeError: stub service defect", message)
        self.assertNotIn("ten minutes", message)
        self.assertNotIn("ten-minute", message)

    def test_silent_stub_is_reported_against_the_deadline_and_cleaned_up(self):
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            started = time.monotonic()
            with self.assertRaises(RuntimeError) as caught:
                runner.Service(
                    "stub-silent",
                    process_command=[sys.executable, "-c", STUB_SILENT],
                    ready_deadline=0.6,
                )
            elapsed = time.monotonic() - started
        message = str(caught.exception)
        self.assertIn("within the deadline", message)
        self.assertIn("still running", message)
        self.assertNotIn("exited with code", message)
        # The failed start aborts the stub; a leaked 30 s sleep would make
        # the constructor outlive its own deadline by far more than the
        # bounded terminate wait.
        self.assertLess(elapsed, 10)

    def test_ready_stub_parses_metadata_and_starts(self):
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            service = runner.Service(
                "stub-ready",
                process_command=[sys.executable, "-c", STUB_READY],
                container_pid_read=lambda: 4242,
            )
            try:
                self.assertEqual(service.metadata["event"], "ready")
                self.assertEqual(service.metadata["device"], "stub")
                self.assertEqual(service.container_pid, 4242)
            finally:
                service.close()
            records = [
                record
                for path in Path(directory).glob("*.jsonl")
                for record in path.read_text(encoding="utf-8").splitlines()
            ]
        ready_records = [record for record in records if '"service_ready"' in record]
        self.assertEqual(len(ready_records), 1)
        self.assertIn('"container": "stub-ready"', ready_records[0])

    def test_exit_during_call_names_exit_operation_and_carries_stderr_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            self.use_stub_sysfs(directory)
            service = runner.Service(
                "stub-mid-operation",
                process_command=[sys.executable, "-c", STUB_MID_OPERATION],
                container_pid_read=lambda: 7,
            )
            try:
                with self.assertRaises(RuntimeError) as caught:
                    service.call("decode", 1)
            finally:
                service.close()
        message = str(caught.exception)
        self.assertIn("exited with code 3", message)
        self.assertIn("the decode operation", message)
        self.assertIn("stub defect mid operation", message)
        self.assertNotIn("timed out", message)
        self.assertNotIn("within the deadline", message)

    def test_large_rss_and_gtt_are_recorded_without_stopping_below_the_host_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            self.use_stub_sysfs(directory)
            killed = []

            def stop(name):
                killed.append(name)

            service = runner.Service(
                "stub-watchdog",
                process_command=[sys.executable, "-c", STUB_REPLY_AFTER_COMMAND],
                container_pid_read=lambda: 7,
                kill_command=stop,
            )
            try:
                gtt_reads = 0

                def gtt_value(_path):
                    nonlocal gtt_reads
                    gtt_reads += 1
                    return 0 if gtt_reads == 1 else 12 * 1024**3

                with patch.object(runner, "SAMPLE_SECONDS", 0.01), \
                     patch.object(runner, "system_mem_used_fraction", return_value=0.5), \
                     patch.object(runner, "container_rss", return_value=99 * 1024**3), \
                     patch.object(runner, "integer", side_effect=gtt_value):
                    result = service.call("measure", 1)
            finally:
                service.close()

        self.assertEqual(result["event"], "sample")
        self.assertEqual(result["watchdog_peak"], {
            "rss_bytes": 99 * 1024**3,
            "gtt_delta_bytes": 12 * 1024**3,
            "system_mem_used_fraction": 0.5,
        })
        self.assertEqual(killed, [])

    def test_host_memory_over_limit_stops_the_service_and_names_the_fraction(self):
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            self.use_stub_sysfs(directory)
            holder = {}
            killed = []

            def stop(name):
                killed.append(name)
                holder["service"].process.terminate()

            service = runner.Service(
                "stub-watchdog",
                process_command=[sys.executable, "-c", STUB_HANG_AFTER_COMMAND],
                container_pid_read=lambda: 7,
                kill_command=stop,
            )
            holder["service"] = service
            try:
                with patch.object(runner, "SAMPLE_SECONDS", 0.01), \
                     patch.object(runner, "system_mem_used_fraction", return_value=0.91):
                    with self.assertRaises(RuntimeError) as caught:
                        service.call("measure", 1)
            finally:
                service.close()

        message = str(caught.exception)
        self.assertIn("memory watchdog", message)
        self.assertIn("0.91", message)
        self.assertEqual(killed, ["stub-watchdog"])


if __name__ == "__main__":
    unittest.main()
