"""Host tests for the conformance probe's watchdog rule.

One rule decides an abort: the host's memory in use over the limit. The
process tree's RSS, the GTT delta and VRAM are recorded and never abort.
Nothing here starts a container or opens a device: the meminfo file is
synthetic and the sample fields are the record's own.
"""

import sys
import tempfile
import unittest
from pathlib import Path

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
    def test_a_fraction_below_the_limit_has_no_reason(self):
        self.assertIsNone(probe.abort_reason(0.78, 0.90))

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
