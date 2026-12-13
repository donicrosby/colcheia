"""Host tests for the quiet window's agent-sandbox tenant.

One test per scenario of the measurement rule's quiet gate: a sandbox above
the CPU threshold is recorded and never blocks, a tenant above it blocks,
the arm's own container is neither, an unreadable own image leaves the gate
as it was, the sandbox lookup fails safe, and `snapshot` waits and refuses.

`_snapshot_once` reads the host as it runs, so every input is injected here:
the device holders, the sandbox names, `docker_stats`, the DRM-memory read,
the clock and the sysfs reads. Nothing here starts a container or opens a
device.
"""

import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

CRATE = Path(__file__).resolve().parents[2]
SCRIPTS = CRATE / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "tests"))
from import_helpers import load_module

runner = load_module("run_rtf_measurement", SCRIPTS / "run_rtf_measurement.py")


def stat_row(cpu_percent):
    return {
        "cpu_percent": cpu_percent,
        "memory": "1GiB / 10GiB",
        "memory_percent": 0.1,
    }


class QuietGateSnapshotTests(unittest.TestCase):
    """`_snapshot_once` with the host's readings replaced by fixtures."""

    def snapshot_once(self, holders, sandboxes, stats, excluded=()):
        def fake_docker_stats(names):
            return {name: dict(data) for name, data in stats.items() if name in names}

        with patch.object(runner, "gpu_device_holders", return_value=set(holders)), \
                patch.object(runner, "agent_sandbox_names", return_value=set(sandboxes)), \
                patch.object(runner, "docker_stats", side_effect=fake_docker_stats), \
                patch.object(runner, "drm_process_memory", return_value={}), \
                patch.object(runner, "integer", return_value=0), \
                patch.object(runner, "gpu_clock", return_value={}), \
                patch.object(runner.os, "getloadavg", return_value=(0.0, 0.0, 0.0)):
            return runner._snapshot_once("candidate", 1, 0, excluded)

    def test_a_busy_sandbox_does_not_block_the_measurement(self):
        record = self.snapshot_once(
            holders={"sandbox-a", "tenant-idle", "tenant-boundary"},
            sandboxes={"sandbox-a"},
            stats={
                "sandbox-a": stat_row(55.0),
                "tenant-idle": stat_row(0.5),
                "tenant-boundary": stat_row(10.0),
            },
        )

        self.assertTrue(record["quiet"])
        self.assertEqual(record["co_tenant_cpu_violations"], {})
        self.assertEqual(record["agent_sandbox_cpu"], {"sandbox-a": 55.0})
        self.assertIn("sandbox-a", record["docker_stats"])
        keys = list(record)
        self.assertEqual(
            keys[keys.index("co_tenant_cpu_violations") + 1], "agent_sandbox_cpu"
        )

    def test_a_busy_tenant_blocks_the_measurement(self):
        record = self.snapshot_once(
            holders={"tenant-busy", "sandbox-a"},
            sandboxes={"sandbox-a"},
            stats={"tenant-busy": stat_row(60.0), "sandbox-a": stat_row(55.0)},
        )

        self.assertEqual(record["co_tenant_cpu_violations"], {"tenant-busy": 60.0})
        self.assertFalse(record["quiet"])
        self.assertEqual(record["agent_sandbox_cpu"], {"sandbox-a": 55.0})

    def test_the_arms_own_container_is_not_a_tenant(self):
        record = self.snapshot_once(
            holders={"colcheia-rtf-candidate-1"},
            sandboxes=set(),
            stats={"colcheia-rtf-candidate-1": stat_row(80.0)},
            excluded={"colcheia-rtf-candidate-1"},
        )

        self.assertEqual(record["co_tenant_cpu_violations"], {})
        self.assertEqual(record["agent_sandbox_cpu"], {})

    def test_an_unreadable_own_image_leaves_the_gate_as_it_was(self):
        record = self.snapshot_once(
            holders={"tenant-busy"},
            sandboxes=set(),
            stats={"tenant-busy": stat_row(50.0)},
        )

        self.assertEqual(record["co_tenant_cpu_violations"], {"tenant-busy": 50.0})
        self.assertFalse(record["quiet"])
        self.assertEqual(record["agent_sandbox_cpu"], {})


class AgentSandboxNamesTests(unittest.TestCase):
    """The own-image lookup: how it fails, and what it returns on success."""

    def test_agent_sandbox_names_fails_safe_when_the_inspect_fails(self):
        failed = subprocess.CalledProcessError(1, ["docker", "inspect"])
        with patch.object(runner, "run", side_effect=failed):
            self.assertEqual(runner.agent_sandbox_names(), set())

    def test_agent_sandbox_names_fails_safe_when_docker_is_missing(self):
        missing = FileNotFoundError(2, "No such file or directory", "docker")
        with patch.object(runner, "run", side_effect=missing):
            self.assertEqual(runner.agent_sandbox_names(), set())

    def test_agent_sandbox_names_strips_a_leading_slash_from_the_listing(self):
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            if command[1] == "inspect":
                return types.SimpleNamespace(stdout="the-runner-image\n")
            return types.SimpleNamespace(stdout="/sandbox-a\n/sandbox-b\n")

        with patch.object(runner, "run", side_effect=fake_run):
            self.assertEqual(runner.agent_sandbox_names(), {"sandbox-a", "sandbox-b"})

        self.assertEqual(calls[0][:2], ["docker", "inspect"])
        self.assertEqual(calls[0][3], "{{.Config.Image}}")
        self.assertEqual(calls[0][4], runner.os.uname().nodename)
        self.assertIn("ancestor=the-runner-image", calls[1])

    def test_agent_sandbox_names_returns_empty_for_an_empty_image(self):
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            return types.SimpleNamespace(stdout="\n")

        with patch.object(runner, "run", side_effect=fake_run):
            self.assertEqual(runner.agent_sandbox_names(), set())

        self.assertEqual(len(calls), 1)


class SnapshotWaitTests(unittest.TestCase):
    """`snapshot`'s retry, wait and refusal around `_snapshot_once`."""

    def test_snapshot_refuses_and_records_a_busy_window(self):
        refused = {
            "quiet": False,
            "co_tenant_cpu_violations": {"tenant-busy": 60.0},
        }
        records = []
        with patch.object(runner, "_snapshot_once", return_value=dict(refused)), \
                patch.object(runner, "append_jsonl", side_effect=records.append), \
                patch.object(runner.time, "sleep") as sleep, \
                patch.object(runner.time, "monotonic", side_effect=[0.0, 0.0]):
            with self.assertRaisesRegex(
                    RuntimeError, "quiet-window gate refused measurement"):
                runner.snapshot("candidate", 1, 0, wait_seconds=0)

        self.assertEqual([record["kind"] for record in records], ["snapshot_refused"])
        self.assertEqual(records[0]["co_tenant_cpu_violations"], {"tenant-busy": 60.0})
        sleep.assert_not_called()

    def test_snapshot_returns_and_records_a_quiet_window(self):
        quiet = {"quiet": True, "co_tenant_cpu_violations": {}, "agent_sandbox_cpu": {}}
        records = []
        with patch.object(runner, "_snapshot_once", return_value=dict(quiet)), \
                patch.object(runner, "append_jsonl", side_effect=records.append):
            record = runner.snapshot("candidate", 1, 0, wait_seconds=0)

        self.assertEqual(record, quiet)
        self.assertEqual(records, [{"kind": "snapshot", **quiet}])


_PATH_ENTRIES_ADDED = (str(SCRIPTS / "tests"), str(SCRIPTS))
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


if __name__ == "__main__":
    unittest.main()
