import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CRATE = Path(__file__).resolve().parents[2]
SCRIPTS = CRATE / "scripts"
TESTS_DIR = SCRIPTS / "tests"
_SCRIPTS_ENTRY = str(SCRIPTS)
_TESTS_ENTRY = str(TESTS_DIR)
sys.path.insert(0, _SCRIPTS_ENTRY)
sys.path.insert(0, _TESTS_ENTRY)
from import_helpers import load_module

_PATH_ENTRIES_ADDED = (_TESTS_ENTRY, _SCRIPTS_ENTRY)
_MODULE_NAMES_ADDED = ("import_helpers",)

_SCRIPT_MODULE_NAMES = (
    "run_rtf_measurement",
    "voice_text",
    "golden_voice",
    "import_helpers",
    "rocm_userspace",
    "pretune",
    "autotune_characterization",
    "run_conform_decoder_greedy_pair",
)

_SUBRUN_FLAG = "HOST_RESTORATION_SUBRUN"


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


class RestorationTests(unittest.TestCase):
    """The host tests remove every sys.path and sys.modules entry they add."""

    def test_sentinel_load_is_gone_after_the_test_that_loaded_it(self):
        with tempfile.TemporaryDirectory() as directory:
            sentinel = Path(directory, "sentinel_measure.py")
            sentinel.write_text("MARKER = 'sentinel'\n", encoding="utf-8")
            name = f"sentinel_measure_{os.getpid()}"
            before_path = list(sys.path)
            before_modules = set(sys.modules)
            load_module(name, sentinel)
            self.assertIn(str(sentinel.parent), sys.path)
            self.assertIn(name, sys.modules)
            # The cleanup the loading test owes: remove exactly what the load
            # added, then the process state matches what it found.
            while str(sentinel.parent) in sys.path:
                sys.path.remove(str(sentinel.parent))
            sys.modules.pop(name, None)
            self.addCleanup(sys.modules.pop, name, None)
            self.assertEqual(list(sys.path), before_path)
            self.assertEqual(set(sys.modules), before_modules)

    def test_full_suite_leaves_no_path_or_module_residue(self):
        if os.environ.get(_SUBRUN_FLAG):
            self.skipTest("already the in-suite subrun")
        wrapper = (
            "import json, sys, unittest\n"
            "before_path = list(sys.path)\n"
            "before_modules = set(sys.modules)\n"
            f"suite = unittest.TestLoader().discover({str(TESTS_DIR)!r})\n"
            "result = unittest.TextTestRunner(stream=open('/dev/null', 'w'), verbosity=0).run(suite)\n"
            "path_residue = [entry for entry in sys.path if entry not in before_path]\n"
            "module_residue = sorted(name for name in sys.modules if name not in before_modules)\n"
            "print('RESIDUE ' + json.dumps({'ok': result.wasSuccessful(), "
            "'path': path_residue, 'modules': module_residue}))\n"
        )
        env = dict(os.environ)
        env[_SUBRUN_FLAG] = "1"
        completed = subprocess.run(
            [sys.executable, "-c", wrapper],
            capture_output=True,
            text=True,
            cwd=CRATE,
            env=env,
            timeout=180,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        residue_line = next(
            line for line in completed.stdout.splitlines() if line.startswith("RESIDUE ")
        )
        residue = json.loads(residue_line[len("RESIDUE "):])
        self.assertTrue(residue["ok"], completed.stderr)
        # Only unittest discover's own insertion of the tests directory may
        # remain; every path entry a test module added is gone.
        self.assertEqual(residue["path"], [str(TESTS_DIR)])
        # The measurement modules the test modules loaded are all restored;
        # only the loader's own test modules may remain.
        for name in _SCRIPT_MODULE_NAMES:
            self.assertNotIn(name, residue["modules"])


if __name__ == "__main__":
    unittest.main()
