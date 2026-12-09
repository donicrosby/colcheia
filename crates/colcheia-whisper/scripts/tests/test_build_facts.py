import contextlib
import json
import os
import subprocess
import sys
import tempfile
import types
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
import rocm_userspace

runner = load_module("run_rtf_measurement", SCRIPTS / "run_rtf_measurement.py")

BASELINE_READY_DECODE_PATH = SCRIPTS / "tests" / "baseline_ready_decode.json"
BASELINE_READY_ENCODER_PATH = SCRIPTS / "tests" / "baseline_ready_encoder.json"

_PATH_ENTRIES_ADDED = (_TESTS_ENTRY, _SCRIPTS_ENTRY)
_MODULE_NAMES_ADDED = ("run_rtf_measurement", "voice_text", "import_helpers", "rocm_userspace")

_REPORTED_LINE = "7.13.99004-3309c6114a---"
_REPORTED_VERSION = "7.13.99004"

_HOST_RAW = CRATE / "results" / "raw" / "rtf-host"
_PRETUNE_RAW = CRATE / "results" / "raw" / "rtf-pretune"

_IMPORT_ENV = {
    "WHISPER_CHECKPOINT_HOST": "/probe-checkpoint",
    "WHISPER_CACHE_HOST": "/probe-cache",
    "WHISPER_TARGET_HOST": "/probe-target",
    "WHISPER_TARGET_ON": "/probe-target-on",
    "WHISPER_GPU_GID": "993",
}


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


@contextlib.contextmanager
def preserved_runner_globals():
    names = ("CHECKPOINT", "CACHE", "TARGET", "GPU_GROUP", "GPU_SYSFS", "MEMBERSHIP", "RTF_BINARY", "BUILD_PROFILE", "RAW")
    saved = {name: getattr(runner, name) for name in names}
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(runner, name, value)


def raw_records(directory):
    return [
        json.loads(line)
        for path in Path(directory).glob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def stubbed_userspace_run():
    return patch.object(
        runner,
        "run",
        return_value=subprocess.CompletedProcess(
            args=[], returncode=0, stdout=_REPORTED_LINE + "\n"
        ),
    )


def probe_settings(directory):
    return {
        "checkpoint": Path("/probe-checkpoint"),
        "cache": Path("/probe-cache"),
        "target": Path("/probe-target"),
        "gpu_group": "993",
        "gpu_sysfs": Path("/probe-sysfs"),
        "membership": "probe-models",
        "rtf_binary": "/target/release/whisper-rtf",
        "build_profile": "release",
        "raw": Path(directory),
    }


class UserspaceReadTests(unittest.TestCase):
    def setUp(self):
        self._raw_stack = []
        self.addCleanup(self._restore_runner_state)

    def _restore_runner_state(self):
        while self._raw_stack:
            runner.RAW = self._raw_stack.pop()
        current = getattr(runner, "_current_raw_file", None)
        if current is not None:
            runner._current_raw_file = None

    def use_raw_directory(self, directory):
        self._raw_stack.append(runner.RAW)
        runner.RAW = Path(directory)
        runner.start_run(f"run-build-facts-test-{os.getpid()}-{len(self._raw_stack)}")

    def test_read_records_the_first_field_and_the_whole_line(self):
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            with stubbed_userspace_run():
                version = runner.read_candidate_userspace("stub-candidate")
            records = raw_records(directory)
        self.assertEqual(version, _REPORTED_VERSION)
        record = next(item for item in records if item["kind"] == "candidate_userspace")
        self.assertEqual(record["container"], "stub-candidate")
        self.assertEqual(record["reported_line"], _REPORTED_LINE)
        self.assertEqual(record["userspace_version"], _REPORTED_VERSION)

    def test_read_addresses_the_toolkits_own_program_by_path(self):
        calls = []

        def recording_run(command, **kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(
                args=command, returncode=0, stdout=_REPORTED_LINE + "\n"
            )

        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            with patch.object(runner, "run", side_effect=recording_run):
                runner.read_candidate_userspace("stub-candidate")
        self.assertEqual(
            calls,
            [["docker", "exec", "stub-candidate", *rocm_userspace.HIP_VERSION_COMMAND]],
        )
        expected_program = str(
            Path(rocm_userspace.ROCM_CORE_LIB).parent / "bin/hipconfig"
        )
        self.assertEqual(rocm_userspace.HIP_VERSION_COMMAND[0], expected_program)
        self.assertEqual(rocm_userspace.HIP_VERSION_COMMAND[1], "--version")

    def test_failed_read_refuses_the_session(self):
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            with patch.object(
                runner,
                "run",
                side_effect=subprocess.CalledProcessError(1, ["docker"], output="", stderr="boom"),
            ):
                with self.assertRaises(RuntimeError):
                    runner.read_candidate_userspace("stub-candidate")
            with patch.object(
                runner,
                "run",
                return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout="\n"),
            ):
                with self.assertRaises(RuntimeError):
                    runner.read_candidate_userspace("stub-candidate")
            records = raw_records(directory)
        self.assertEqual([item for item in records if item["kind"] == "candidate_userspace"], [])


class ResultRecordTests(unittest.TestCase):
    """Drive each measurement main with services faked at the seam; the
    userspace read under test is the real function behind a stubbed helper."""

    def drive_main(self, main, directory, baseline_metadata=None):
        reference = runner.reference_suppression()
        baseline_metadata = baseline_metadata if baseline_metadata is not None else {
            "event": "ready",
            "input_shape": [128, 3000],
            "input_dtype": "float32",
            "decode": "greedy",
            "effective_generated_bound": 224,
            "suppress_tokens_len": len(reference["suppress_tokens"]),
            "suppress_tokens_sha256": runner.suppression_hashes(reference["suppress_tokens"]),
            "begin_suppress_tokens_len": len(reference["begin_suppress_tokens"]),
            "begin_suppress_tokens_sha256": runner.suppression_hashes(reference["begin_suppress_tokens"]),
            "ctranslate2": "4.8.2",
            "faster_whisper": "1.2.1",
            "torch": "2.14.0",
            "hip": "7.16.26385",
            "prompt": [50258, 50259, 50360, 50364],
        }
        candidate = runner.CANDIDATE_NAME
        baseline = runner.BASELINE_NAME
        decode_replies = {
            (candidate, "warmup"): {},
            (candidate, "decode"): {
                "token_ids": [1, 2],
                "generated": 2,
                "stop": "eos",
                "transcript": "stub transcript",
                "encoder_seconds": 0.5,
                "decoder_seconds": 0.5,
                "total_seconds": 1.0,
            },
            (candidate, "launchcount"): {"count": 1},
            (baseline, "warmup"): {},
            (baseline, "measure"): {
                "token_ids": [1, 2],
                "generated": 2,
                "elapsed_seconds": 0.8,
                "transcript": "stub transcript",
            },
        }
        encoder_replies = {
            (candidate, "warmup"): {},
            (candidate, "measure"): {"elapsed_seconds": 0.1},
            (candidate, "breakdown"): {"data": {"stub": True}},
            (baseline, "warmup"): {},
            (baseline, "measure"): {"elapsed_seconds": 0.2},
        }
        table = encoder_replies if main == runner.main_encoder else decode_replies

        def fake_service(name, *args, **kwargs):
            metadata = baseline_metadata if name == baseline else {"event": "ready"}
            service = types.SimpleNamespace(name=name, metadata=dict(metadata), close=lambda: None)
            service.call = (
                lambda operation, batch, memory_budget=None, _name=name:
                table[(_name, operation)]
            )
            return service

        with preserved_runner_globals(), \
                patch.object(runner, "runtime_settings", lambda: probe_settings(directory)), \
                patch.object(runner, "Service", side_effect=fake_service), \
                patch.object(
                    runner, "snapshot",
                    lambda arm, batch, repetition, excluded=(): {"quiet": True},
                ), \
                patch.object(runner, "integer", lambda path: 0), \
                patch("builtins.print"), \
                stubbed_userspace_run():
            if main == runner.main_encoder:
                main()
                summary = json.loads((Path(directory) / "timing-summary.json").read_text(encoding="utf-8"))
            else:
                main("decode", None)
                summary = json.loads((Path(directory) / "decode-timing-summary.json").read_text(encoding="utf-8"))
            records = raw_records(directory)
        return summary, records

    def test_encoder_record_carries_the_read_userspace_version(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, records = self.drive_main(runner.main_encoder, directory)
        self.assertEqual(summary["candidate"]["hip"], _REPORTED_VERSION)
        record = next(item for item in records if item["kind"] == "candidate_userspace")
        self.assertEqual(record["reported_line"], _REPORTED_LINE)

    def test_decode_record_carries_the_read_userspace_version(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, records = self.drive_main(runner.main_decode, directory)
        self.assertEqual(summary["candidate"]["hip"], _REPORTED_VERSION)
        record = next(item for item in records if item["kind"] == "candidate_userspace")
        self.assertEqual(record["reported_line"], _REPORTED_LINE)


class BaselineReadySampleTests(unittest.TestCase):
    """The committed baseline ready records, captured by the CPU-only ready
    probe against the real library. They are labelled CPU-captured:
    cuda_available reads false on the processor and true on the device, and
    the runner reads neither it nor any device-dependent field."""

    def setUp(self):
        self.decode_ready = json.loads(BASELINE_READY_DECODE_PATH.read_text(encoding="utf-8"))
        self.encoder_ready = json.loads(BASELINE_READY_ENCODER_PATH.read_text(encoding="utf-8"))

    def test_samples_carry_every_field_the_runner_reads(self):
        for owed, sample in (
            (runner.OWED_BASELINE_READY_DECODE_KEYS, self.decode_ready),
            (runner.OWED_BASELINE_READY_ENCODER_KEYS, self.encoder_ready),
        ):
            with self.subTest(owed=owed):
                self.assertTrue(set(owed).issubset(sample))

    def test_encoder_sample_passes_the_input_contract_and_refuses_drift(self):
        runner.require_baseline_input_contract(self.encoder_ready)
        broken = {**self.encoder_ready, "input_dtype": "float16"}
        with self.assertRaisesRegex(RuntimeError, "baseline input contract mismatch"):
            runner.require_baseline_input_contract(broken)

    def test_decode_sample_passes_suppression_parity_and_derives_the_bound(self):
        reference = runner.reference_suppression()
        runner.require_suppression_parity(self.decode_ready, reference)
        bound = self.decode_ready["effective_generated_bound"]
        at_bound = runner.summarize_baseline_bound(bound, self.decode_ready)
        self.assertEqual(at_bound, {"generated": bound, "effective_generated_bound": bound, "stop": "max_length"})
        below = runner.summarize_baseline_bound(82, self.decode_ready)
        self.assertEqual(below, {"generated": 82, "effective_generated_bound": bound, "stop": "eos"})

    def test_encoder_main_runs_on_the_committed_encoder_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, _ = ResultRecordTests().drive_main(
                runner.main_encoder, directory, self.encoder_ready
            )
        self.assertEqual(summary["baseline"]["ctranslate2"], self.encoder_ready["ctranslate2"])
        self.assertEqual(summary["baseline"]["hip"], self.encoder_ready["hip"])

    def test_decode_main_runs_on_the_committed_decode_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, _ = ResultRecordTests().drive_main(
                runner.main_decode, directory, self.decode_ready
            )
        self.assertEqual(summary["baseline"]["prompt"], self.decode_ready["prompt"])
        self.assertEqual(summary["baseline"]["effective_generated_bound"], 224)


class LoaderConstantTests(unittest.TestCase):
    def setUp(self):
        self._created_markers = [(path, path.exists()) for path in (_HOST_RAW, _PRETUNE_RAW)]
        self.addCleanup(self._remove_created_raw_dirs)
        self._loaded_names = []
        self.addCleanup(self._pop_loaded_modules)

    def _remove_created_raw_dirs(self):
        for path, existed in self._created_markers:
            if existed:
                continue
            while path.is_dir() and not any(path.iterdir()):
                parent = path.parent
                path.rmdir()
                path = parent
                if path.name == "results":
                    break

    def _pop_loaded_modules(self):
        for name in self._loaded_names:
            sys.modules.pop(name, None)

    def load_script(self, name, filename):
        with patch.dict(os.environ, _IMPORT_ENV, clear=False):
            module = load_module(name, SCRIPTS / filename)
        self._loaded_names.append(name)
        return module

    def assert_carries_constant(self, command):
        self.assertIn(f"LD_LIBRARY_PATH={rocm_userspace.ROCM_CORE_LIB}", command)

    def test_runner_container_command_carries_the_constant(self):
        self._loaded_names.append("run_rtf_measurement_command_probe")
        probe = load_module("run_rtf_measurement_command_probe", SCRIPTS / "run_rtf_measurement.py")
        with preserved_runner_globals(), tempfile.TemporaryDirectory() as directory:
            probe.configure_runner(probe_settings(directory))
            self.assert_carries_constant(probe.container_command("probe", "image", "12g", None, True))

    def test_pretune_container_command_carries_the_constant(self):
        probe = self.load_script("pretune_command_probe", "pretune.py")
        self.assert_carries_constant(probe.container_command("probe", Path("/out")))

    def test_autotune_characterization_command_carries_the_constant(self):
        probe = self.load_script("autotune_command_probe", "autotune_characterization.py")
        self.assert_carries_constant(probe.container_command())

    def test_conform_command_carries_the_constant(self):
        probe = self.load_script("conform_command_probe", "run_conform_decoder_greedy_pair.py")
        self.assert_carries_constant(
            probe.conform_command("label", "/checkpoint", "/cache", "/binary", "993")
        )


if __name__ == "__main__":
    unittest.main()
