import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

CRATE = Path(__file__).resolve().parents[2]
SCRIPTS = CRATE / "scripts"
_SCRIPTS_ENTRY = str(SCRIPTS)
_TESTS_ENTRY = str(SCRIPTS / "tests")
sys.path.insert(0, _SCRIPTS_ENTRY)
sys.path.insert(0, _TESTS_ENTRY)
from import_helpers import load_module

runner = load_module("run_rtf_measurement", SCRIPTS / "run_rtf_measurement.py")

_PATH_ENTRIES_ADDED = (_TESTS_ENTRY, _SCRIPTS_ENTRY)
_MODULE_NAMES_ADDED = ("run_rtf_measurement", "voice_text", "import_helpers", "rocm_userspace")


def tearDownModule():
    # Remove exactly what this module added — one occurrence of each path
    # entry and the module names it loaded. Discovery imports every test
    # module before any test runs, so a teardown never starves a later
    # module of an entry it is still importing.
    for entry in _PATH_ENTRIES_ADDED:
        if entry in sys.path:
            sys.path.remove(entry)
    for name in _MODULE_NAMES_ADDED:
        sys.modules.pop(name, None)


class RunRawFileTests(unittest.TestCase):
    def setUp(self):
        self._raw_stack = []
        self.addCleanup(self._restore_runner_state)

    def _restore_runner_state(self):
        while self._raw_stack:
            runner.RAW = self._raw_stack.pop()
        if getattr(runner, "_current_raw_file", None) is not None:
            runner._current_raw_file = None

    def use_raw_directory(self, directory):
        self._raw_stack.append(runner.RAW)
        runner.RAW = Path(directory)

    def test_two_runs_write_their_own_files_and_a_reused_run_id_refuses(self):
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            runner.start_run("run-one")
            runner.append_jsonl({"kind": "marker", "run": "one"})
            runner.start_run("run-two")
            runner.append_jsonl({"kind": "marker", "run": "two"})
            one = [json.loads(line) for line in Path(directory, "run-one.jsonl").read_text(encoding="utf-8").splitlines()]
            two = [json.loads(line) for line in Path(directory, "run-two.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["run"] for record in one], ["one"])
            self.assertEqual([record["run"] for record in two], ["two"])
            with self.assertRaises(RuntimeError):
                runner.start_run("run-one")

    def test_error_during_a_run_lands_in_that_runs_file(self):
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            runner.start_run("run-live")
            try:
                raise ValueError("mid-run defect")
            except ValueError as error:
                runner.append_jsonl({"kind": "runner_error", "error": str(error)})
            lines = [
                json.loads(line)
                for line in Path(directory, "run-live.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(lines[-1]["error"], "mid-run defect")
            self.assertEqual(list(Path(directory).glob("run-error-*.jsonl")), [])

    def test_error_with_no_run_current_gets_a_file_of_its_own(self):
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            runner.append_jsonl({"kind": "runner_error", "error": "missing environment variable"})
            files = sorted(Path(directory).glob("run-error-*.jsonl"))
            self.assertEqual(len(files), 1)
            record = json.loads(files[0].read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(record["error"], "missing environment variable")
            self.assertEqual(
                [path.name for path in sorted(Path(directory).glob("*.jsonl"))],
                [files[0].name],
            )


if __name__ == "__main__":
    unittest.main()
