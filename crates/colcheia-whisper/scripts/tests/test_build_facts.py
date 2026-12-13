import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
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

_REPORTED_LINE = "7.13.99004-3309c6114a"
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
                lambda operation, batch, _name=name:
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

    def test_encoder_warmup_still_sends_its_batch_and_waits_for_its_reply(self):
        probe = self.load_script("pretune_encoder_warmup_probe", "pretune.py")
        read_fd, write_fd = os.pipe()
        os.write(write_fd, b'{"event":"ready"}\n{"event":"warmed","batch":1,"calls":10}\n')
        os.close(write_fd)
        record = {"events": []}
        with os.fdopen(read_fd) as stdout:
            process = types.SimpleNamespace(
                stdin=io.StringIO(), stdout=stdout, poll=lambda: None,
            )
            outcome = probe.drive_encoder_warmup(
                process, 1, record, time.monotonic() + 10, lambda: None
            )

        self.assertEqual(outcome, "completed")
        self.assertEqual(json.loads(process.stdin.getvalue()), {"operation": "warmup", "batch": 1})
        self.assertTrue(any(event["event"] == "warmup_requested" for event in record["events"]))

    def test_long_form_command_mounts_its_inputs_and_starts_the_service(self):
        probe = self.load_script("pretune_long_form_command_probe", "pretune.py")
        command = probe.long_form_container_command(
            "fixture", Path("/out"), Path("/waveform.npy"), Path("/detector.onnx")
        )

        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertIn("/dev/kfd", command)
        self.assertIn("/dev/dri", command)
        self.assertIn("/waveform.npy:/waveform.npy:ro", command)
        self.assertIn("/detector.onnx:/detector.onnx:ro", command)
        self.assertIn("WHISPER_LONG_FORM_WAVEFORM=/waveform.npy", command)
        self.assertIn("VOICE_ACTIVITY_BASELINE_WEIGHTS=/detector.onnx", command)
        self.assertEqual(command[command.index("--memory") + 1], probe.CGROUP)
        self.assertIn(f"{probe.BINARY} long-form-serve", command[-1])

    def test_long_form_warmup_uses_the_batchless_wire_reply(self):
        probe = self.load_script("pretune_long_form_protocol_probe", "pretune.py")
        request = json.loads(probe.long_form_warmup_request())

        self.assertEqual(request, {"operation": "warmup"})
        self.assertTrue(probe.long_form_warmed_reply('{"event":"warmed","calls":10}'))
        self.assertFalse(probe.long_form_warmed_reply('{"event":"warmed","calls":10,"batch":1}'))
        self.assertFalse(probe.long_form_warmed_reply('{"event":"warmed","calls":9}'))

    def test_long_form_fixture_list_covers_every_committed_fixture(self):
        probe = self.load_script("pretune_long_form_fixtures_probe", "pretune.py")

        self.assertEqual(probe.long_form_fixtures(), sorted(probe.golden_voice.FIXTURES))

    def test_long_form_waveform_uses_committed_bytes_or_the_baseline_reader(self):
        probe = self.load_script("pretune_long_form_waveform_probe", "pretune.py")
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory, "fixture")
            fixture.mkdir()
            committed = fixture / "waveform_f32.npy"
            committed.write_bytes(b"committed waveform")
            with patch.object(probe.rtf_measurement, "resolve_fixture_directory", return_value=fixture), \
                    patch.object(probe.rtf_measurement, "decode_fixture_waveform") as decode:
                self.assertEqual(probe.prepare_long_form_waveform("fixture", Path(directory)), committed)
            decode.assert_not_called()

            fixture = Path(directory, "derived")
            fixture.mkdir()
            audio = fixture / "clip.flac"
            audio.write_bytes(b"audio")
            output = Path(directory, "derived-waveform.npy")
            with patch.object(probe.rtf_measurement, "resolve_fixture_directory", return_value=fixture), \
                    patch.object(probe.rtf_measurement, "fixture_audio", return_value=audio), \
                    patch.object(probe.rtf_measurement, "decode_fixture_waveform") as decode:
                result = probe.prepare_long_form_waveform("derived", Path(directory), output)
            self.assertEqual(result, output)
            decode.assert_called_once_with(fixture, audio, output)

    def test_long_form_warmup_writer_sends_the_expected_request_and_waits_for_the_reply(self):
        probe = self.load_script("pretune_long_form_warmup_probe", "pretune.py")
        read_fd, write_fd = os.pipe()
        os.write(write_fd, b'{"event":"ready"}\n{"event":"warmed","calls":10}\n')
        os.close(write_fd)
        record = {"events": []}
        monitor_started = []
        with os.fdopen(read_fd) as stdout:
            process = types.SimpleNamespace(
                stdin=io.StringIO(), stdout=stdout, poll=lambda: None,
            )
            outcome = probe.drive_long_form_warmup(
                process, record, time.monotonic() + 10, lambda: monitor_started.append(True)
            )

        self.assertEqual(outcome, "completed")
        self.assertEqual(json.loads(process.stdin.getvalue()), {"operation": "warmup"})
        self.assertEqual(monitor_started, [True])
        self.assertTrue(any(event["event"] == "warmed" for event in record["events"]))

    def test_pretune_watchdog_uses_only_the_host_memory_fraction(self):
        probe = self.load_script("pretune_watchdog_probe", "pretune.py")
        self.assertIsNone(probe.watchdog_reason(0.5))
        self.assertIn("0.910000", probe.watchdog_reason(0.91))
        self.assertIsNotNone(probe.watchdog_reason(float("nan")))
        self.assertIsNotNone(probe.watchdog_reason(-0.1))
        self.assertIsNotNone(probe.watchdog_reason(1.1))

    def test_pretune_system_memory_fraction_and_read_failures(self):
        probe = self.load_script("pretune_system_memory_probe", "pretune.py")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "meminfo")
            path.write_text("MemTotal: 128 kB\nMemAvailable: 12 kB\n")
            self.assertAlmostEqual(probe.system_mem_used_fraction(path), 0.90625)
            for contents in ("", "MemTotal: 128 kB\n"):
                path.write_text(contents)
                with self.subTest(contents=contents), self.assertRaises((KeyError, ValueError, RuntimeError)):
                    probe.system_mem_used_fraction(path)
        with self.assertRaises((OSError, RuntimeError)):
            probe.system_mem_used_fraction(Path(directory))

    def test_pretune_watchdog_records_fraction_on_a_non_memory_snapshot_failure(self):
        probe = self.load_script("pretune_snapshot_failure_probe", "pretune.py")
        with patch.object(probe, "snapshot", side_effect=OSError("snapshot unavailable")), \
             patch.object(probe, "system_mem_used_fraction", return_value=0.5):
            sample = probe.memory_sample("stub", excluded={"stub"})

        self.assertEqual(sample["system_mem_used_fraction"], 0.5)
        self.assertIn("snapshot unavailable", sample["sampling_error"])

    def test_pretune_memory_sample_stops_on_fraction_over_limit_when_snapshot_fails(self):
        probe = self.load_script("pretune_snapshot_limit_probe", "pretune.py")
        with patch.object(probe, "snapshot", side_effect=OSError("snapshot unavailable")), \
             patch.object(probe, "system_mem_used_fraction", return_value=0.91):
            with self.assertRaisesRegex(RuntimeError, "0.910000"):
                probe.memory_sample("stub", excluded={"stub"})

    def test_pretune_memory_sample_fails_closed_when_fraction_cannot_be_read(self):
        probe = self.load_script("pretune_snapshot_meminfo_failure_probe", "pretune.py")
        with patch.object(probe, "snapshot", side_effect=OSError("snapshot unavailable")), \
             patch.object(probe, "system_mem_used_fraction", side_effect=RuntimeError("missing MemAvailable")):
            with self.assertRaisesRegex(RuntimeError, "host memory usage sample failed"):
                probe.memory_sample("stub", excluded={"stub"})

    def test_pretune_session_aborts_only_on_the_host_memory_fraction(self):
        probe = self.load_script("pretune_session_watchdog_probe", "pretune.py")
        sample = {
            "container_rss_bytes": 99 * 1024**3,
            "system_mem_used_fraction": 0.5,
        }
        checked = threading.Event()
        killed = []
        original_watchdog_reason = probe.watchdog_reason
        process = types.SimpleNamespace(
            wait=lambda timeout=None: 0,
            kill=lambda: None,
        )

        def checked_reason(value):
            result = original_watchdog_reason(value)
            checked.set()
            return result

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(probe, "cache_bytes", side_effect=[100, 200]):
                record = probe.session_record({"test": True})
            original_memory_sample = probe.memory_sample
            record["started_unix"] = time.time()

            def checked_sample(*args, **kwargs):
                return_value = original_memory_sample(*args, **kwargs)
                checked.set()
                return {**sample, **return_value}

            def drive(_process, _record, _deadline, start_monitor):
                start_monitor()
                self.assertTrue(checked.wait(timeout=2))
                return "completed"

            with patch.object(probe, "snapshot", return_value={}), \
                    patch.object(probe, "RAW", out), \
                    patch.object(probe, "memory_sample", side_effect=checked_sample), \
                    patch.object(probe, "watchdog_reason", side_effect=checked_reason), \
                    patch.object(probe, "integer", side_effect=[0, 12 * 1024**3]), \
                    patch.object(probe, "cache_bytes", side_effect=[100, 200]), \
                    patch.object(probe, "SAMPLE_SECONDS", 0.01), \
                    patch.object(probe.subprocess, "Popen", return_value=process), \
                    patch.object(probe.subprocess, "run", side_effect=lambda command, **kwargs: (
                        killed.append(command) or subprocess.CompletedProcess(command, 0)
                    )):
                outcome = probe.run_session(
                    "test", record, "stub", out, ["stub"], drive
                )

        self.assertEqual(outcome, "completed")
        self.assertIsNone(record["watchdog_abort"])
        self.assertEqual(record["watchdog_peaks"]["rss_bytes"], 99 * 1024**3)
        self.assertEqual(record["watchdog_peaks"]["gtt_delta_bytes"], 12 * 1024**3)
        self.assertEqual(len(record["samples"]), 1)
        self.assertEqual(len(killed), 2)

    def test_pretune_session_stops_when_host_memory_use_exceeds_the_limit(self):
        probe = self.load_script("pretune_session_fraction_trip_probe", "pretune.py")
        sample = {
            "container_rss_bytes": 2 * 1024**3,
            "system_mem_used_fraction": 0.95,
        }
        killed = []
        kill_issued = threading.Event()
        process = types.SimpleNamespace(
            wait=lambda timeout=None: 0,
            kill=lambda: None,
        )

        def record_run(command, **kwargs):
            killed.append(command)
            if command[:2] == ["docker", "kill"]:
                kill_issued.set()
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(probe, "cache_bytes", side_effect=[100, 200]):
                record = probe.session_record({"test": True})
            record["started_unix"] = time.time()

            def drive(_process, _record, _deadline, start_monitor):
                start_monitor()
                kill_issued.wait(timeout=2)
                return "completed"

            with patch.object(probe, "snapshot", return_value={}), \
                    patch.object(probe, "RAW", out), \
                    patch.object(probe, "memory_sample", return_value=sample), \
                    patch.object(probe, "integer", return_value=0), \
                    patch.object(probe, "cache_bytes", side_effect=[100, 200]), \
                    patch.object(probe, "SAMPLE_SECONDS", 0.01), \
                    patch.object(probe.subprocess, "Popen", return_value=process), \
                    patch.object(probe.subprocess, "run", side_effect=record_run):
                outcome = probe.run_session("test", record, "stub", out, ["stub"], drive)

        reason = f"system_mem_used_fraction=0.950000 exceeds {probe.MAX_SYSTEM_MEM_USED:.2f}"
        self.assertEqual(outcome, reason)
        self.assertEqual(record["watchdog_abort"], reason)
        self.assertEqual(record["watchdog_peaks"]["system_mem_used_fraction"], 0.95)
        self.assertEqual(record["watchdog_peaks"]["rss_bytes"], 2 * 1024**3)
        self.assertEqual(len(record["samples"]), 1)
        self.assertTrue(any(command[:2] == ["docker", "kill"] for command in killed))

    def test_pretune_session_stops_when_the_host_memory_sample_raises(self):
        probe = self.load_script("pretune_session_sample_failure_probe", "pretune.py")
        failure = RuntimeError(
            "host memory usage sample failed: cannot read host memory information: "
            "missing MemAvailable"
        )
        killed = []
        kill_issued = threading.Event()
        process = types.SimpleNamespace(
            wait=lambda timeout=None: 0,
            kill=lambda: None,
        )

        def record_run(command, **kwargs):
            killed.append(command)
            if command[:2] == ["docker", "kill"]:
                kill_issued.set()
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.object(probe, "cache_bytes", side_effect=[100, 200]):
                record = probe.session_record({"test": True})
            record["started_unix"] = time.time()

            def drive(_process, _record, _deadline, start_monitor):
                start_monitor()
                kill_issued.wait(timeout=2)
                return "completed"

            with patch.object(probe, "snapshot", return_value={}), \
                    patch.object(probe, "RAW", out), \
                    patch.object(probe, "memory_sample", side_effect=failure), \
                    patch.object(probe, "integer", return_value=0), \
                    patch.object(probe, "cache_bytes", side_effect=[100, 200]), \
                    patch.object(probe, "SAMPLE_SECONDS", 0.01), \
                    patch.object(probe.subprocess, "Popen", return_value=process), \
                    patch.object(probe.subprocess, "run", side_effect=record_run):
                outcome = probe.run_session("test", record, "stub", out, ["stub"], drive)

        self.assertEqual(outcome, str(failure))
        self.assertEqual(record["watchdog_abort"], str(failure))
        self.assertEqual(record["samples"], [])
        self.assertTrue(any(command[:2] == ["docker", "kill"] for command in killed))

    def test_pretune_environment_limit_rejects_invalid_values(self):
        for index, value in enumerate(("bad", "", "-0.1", "1.1", "nan")):
            module_name = f"pretune_invalid_limit_{index}"
            with self.subTest(value=value), patch.dict(
                os.environ, {"WHISPER_PRETUNE_MAX_SYSTEM_MEM_USED": value}
            ):
                try:
                    with self.assertRaises((ValueError, TypeError)):
                        self.load_script(module_name, "pretune.py")
                finally:
                    sys.modules.pop(module_name, None)

    def test_a_long_form_session_records_the_bounds_cache_and_log_stop(self):
        probe = self.load_script("pretune_long_form_session_probe", "pretune.py")
        read_fd, write_fd = os.pipe()
        os.write(write_fd, b'{"event":"ready"}\n{"event":"warmed","calls":10}\n')
        os.close(write_fd)
        process = types.SimpleNamespace(
            stdin=io.StringIO(), stdout=os.fdopen(read_fd), poll=lambda: None,
            wait=lambda timeout=None: 0,
        )
        fixture = "librispeech-scarlet-letter-window"
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "long-form" / fixture

            def start(command, **kwargs):
                (out / "cubecl-autotune.log").write_text(
                    "[END_KERNEL_COMPILATION] one\n[END_KERNEL_COMPILATION] two\nlast line\n"
                )
                return process

            with patch.object(probe, "RAW", Path(directory)), \
                    patch.object(probe, "prepare_long_form_waveform", return_value=Path("/waveform.npy")), \
                    patch.object(probe, "detector_weights_path", return_value=Path("/detector.onnx")), \
                    patch.object(probe, "system_mem_used_fraction", return_value=0.5), \
                    patch.object(probe, "cache_bytes", side_effect=[100, 200]), \
                    patch.object(probe, "snapshot", return_value={"container_rss_bytes": 12, "system_mem_used_fraction": 0.5}), \
                    patch.object(probe, "integer", return_value=7), \
                    patch.object(probe.subprocess, "Popen", side_effect=start), \
                    patch.object(probe.subprocess, "run",
                                 return_value=subprocess.CompletedProcess([], 0)):
                outcome = probe.warm_long_form(fixture)
                process.stdout.close()

            record = json.loads((out / "pretune.json").read_text())

        self.assertEqual(outcome, "completed")
        self.assertEqual(record["line"], "long-form")
        self.assertEqual(record["fixture"], fixture)
        self.assertEqual(record["waveform"], "/waveform.npy")
        self.assertEqual(record["detector_weights"], "/detector.onnx")
        self.assertEqual(record["cache_bytes_before"], 100)
        self.assertEqual(record["cache_bytes_after"], 200)
        self.assertEqual(record["hard_cap_seconds"], probe.CAP_SECONDS)
        self.assertEqual(record["max_system_mem_used"], probe.MAX_SYSTEM_MEM_USED)
        self.assertIsNone(record["watchdog_peaks"]["system_mem_used_fraction"])
        self.assertEqual(record["cgroup"], probe.CGROUP)
        self.assertEqual(record["kernels_compiled"], 2)
        self.assertTrue(record["tuner_log_last_entry"].endswith("last line"))
        self.assertEqual([event["event"] for event in record["events"]],
                         ["warmup_requested", "warmed"])

    def test_a_long_form_session_refuses_to_start_when_host_memory_cannot_be_read(self):
        probe = self.load_script("pretune_long_form_read_probe", "pretune.py")
        fixture = "librispeech-scarlet-letter-window"
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(probe, "RAW", Path(directory)), \
                patch.object(probe, "detector_weights_path", return_value=Path("/detector.onnx")), \
                patch.object(probe, "cache_bytes", return_value=0), \
                patch.object(probe, "system_mem_used_fraction",
                             side_effect=RuntimeError("missing MemAvailable")), \
                patch.object(probe, "prepare_long_form_waveform") as prepare:
            with self.assertRaises(SystemExit) as raised:
                probe.warm_long_form(fixture)
        self.assertIn("host memory use could not be read", str(raised.exception))
        self.assertIn("missing MemAvailable", str(raised.exception))
        prepare.assert_not_called()

    def test_the_long_form_drive_warms_one_session_per_committed_fixture(self):
        probe = self.load_script("pretune_long_form_drive_probe", "pretune.py")
        with patch.object(probe, "system_mem_used_fraction", return_value=0.5), \
                patch.object(probe, "long_form_fixtures", return_value=["a", "b"]), \
                patch.object(probe, "warm_long_form", side_effect=["completed", "completed"]) as warm:
            status = probe.main(["--line", "long-form"])

        self.assertEqual(status, 0)
        self.assertEqual([call.args[0] for call in warm.call_args_list], ["a", "b"])

    def test_the_long_form_drive_stops_at_the_first_incomplete_fixture(self):
        probe = self.load_script("pretune_long_form_stop_probe", "pretune.py")
        with patch.object(probe, "system_mem_used_fraction", return_value=0.5), \
                patch.object(probe, "long_form_fixtures", return_value=["a", "b", "c"]), \
                patch.object(probe, "warm_long_form", side_effect=["completed", "wall_cap_abort"]) as warm:
            status = probe.main(["--line", "long-form"])

        self.assertEqual(status, 2)
        self.assertEqual([call.args[0] for call in warm.call_args_list], ["a", "b"])

    def test_fixture_selection_defaults_to_every_committed_fixture(self):
        probe = self.load_script("pretune_fixture_selection_default_probe", "pretune.py")

        self.assertEqual(
            probe.select_long_form_fixtures(),
            sorted(probe.golden_voice.FIXTURES),
        )

    def test_fixture_selection_accepts_one_committed_fixture(self):
        probe = self.load_script("pretune_fixture_selection_one_probe", "pretune.py")
        fixture = "librispeech-scarlet-letter"

        self.assertEqual(probe.select_long_form_fixtures([fixture]), [fixture])

    def test_fixture_selection_preserves_requested_order(self):
        probe = self.load_script("pretune_fixture_selection_order_probe", "pretune.py")
        fixtures = ["librispeech-scarlet-letter", "kokoro-pride-and-prejudice"]

        self.assertEqual(probe.select_long_form_fixtures(fixtures), fixtures)

    def test_fixture_selection_names_unknown_fixtures_and_committed_sets(self):
        probe = self.load_script("pretune_fixture_selection_unknown_probe", "pretune.py")

        with self.assertRaises(ValueError) as raised:
            probe.select_long_form_fixtures(["missing"])

        message = str(raised.exception)
        self.assertIn("unknown voice fixture 'missing'", message)
        self.assertIn("committed fixtures", message)
        for fixture in sorted(probe.golden_voice.FIXTURES):
            self.assertIn(fixture, message)

    def test_long_form_drive_warms_only_a_named_fixture(self):
        probe = self.load_script("pretune_named_fixture_drive_probe", "pretune.py")
        fixture = "librispeech-scarlet-letter-window"
        with patch.object(probe, "system_mem_used_fraction", return_value=0.5), \
                patch.object(probe, "warm_long_form", return_value="completed") as warm:
            status = probe.main(["--line", "long-form", "--fixture", fixture])

        self.assertEqual(status, 0)
        warm.assert_called_once_with(fixture)

    def test_long_form_drive_warms_repeated_fixtures_in_requested_order(self):
        probe = self.load_script("pretune_repeated_fixture_drive_probe", "pretune.py")
        fixtures = ["librispeech-scarlet-letter", "kokoro-pride-and-prejudice"]
        args = ["--line", "long-form"]
        for fixture in fixtures:
            args.extend(["--fixture", fixture])
        with patch.object(probe, "system_mem_used_fraction", return_value=0.5), \
                patch.object(probe, "warm_long_form", return_value="completed") as warm:
            status = probe.main(args)

        self.assertEqual(status, 0)
        self.assertEqual([call.args[0] for call in warm.call_args_list], fixtures)

    def test_unknown_fixture_is_refused_before_host_check_and_warmup(self):
        probe = self.load_script("pretune_unknown_fixture_drive_probe", "pretune.py")
        with patch.object(probe, "system_mem_used_fraction") as host_memory, \
                patch.object(probe, "warm_long_form") as warm, \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                probe.main(["--line", "long-form", "--fixture", "missing"])

        host_memory.assert_not_called()
        warm.assert_not_called()

    def test_fixture_is_rejected_for_encoder_line(self):
        probe = self.load_script("pretune_fixture_encoder_drive_probe", "pretune.py")
        with patch.object(probe, "system_mem_used_fraction") as host_memory, \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                probe.main(["--line", "encoder", "--fixture", "librispeech-scarlet-letter"])

        host_memory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
