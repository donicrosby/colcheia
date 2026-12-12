"""Host tests for the long-form timing line.

Three pieces are covered: the runner's long-form plan (the interleaved
repetitions, the summary's factors and ratio, the waveform hand-off and the
owed reply keys), the waveform container command, and the baseline script's
chunked-transcription arm against a stand-in model. Nothing here opens a
device or starts a container.
"""

import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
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
BASELINE_PATH = SCRIPTS / "rtf_baseline.py"
CANDIDATE_READY_PATH = SCRIPTS / "tests" / "candidate_long_form_ready.json"
CANDIDATE_SAMPLE_PATH = SCRIPTS / "tests" / "candidate_long_form_sample.json"
CANDIDATE_BREAKDOWN_SAMPLE_PATH = (
    SCRIPTS / "tests" / "candidate_long_form_breakdown_sample.json"
)

# The samples `numpy.load` hands the transcription when the stub loads the
# waveform file; a stand-in no path can be mistaken for.
SAMPLES = object()


def waveform_npy(values):
    """A `.npy` v1 file with a `(1, N)` little-endian f32 array."""
    header = "{'descr': '<f4', 'fortran_order': False, 'shape': (1, %d), }" % len(values)
    while (10 + len(header) + 1) % 64 != 0:
        header += " "
    header += "\n"
    data = b"\x93NUMPY" + bytes([1, 0]) + struct.pack("<H", len(header))
    return data + header.encode("ascii") + struct.pack("<%df" % len(values), *values)


def load_baseline_with_fake_library():
    """Load the baseline script against stub modules.

    The stub names mirror the installed library's source (faster-whisper
    1.2.1, CTranslate2 4.8.2, torch); a name the real library does not carry
    is not invented here, and no stub is shaped by the script under test.
    """
    ctranslate2 = types.ModuleType("ctranslate2")
    ctranslate2.__version__ = "4.8.2"
    ctranslate2.StorageView = types.SimpleNamespace(from_array=lambda array: array)
    faster_whisper = types.ModuleType("faster_whisper")
    faster_whisper.__version__ = "1.2.1"
    torch = types.ModuleType("torch")
    torch.__version__ = "2.14.0+rocm10.1.0"
    torch.version = types.SimpleNamespace(hip="7.16.26385")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, synchronize=lambda: None)
    numpy = types.ModuleType("numpy")
    numpy.load = lambda *args, **kwargs: types.SimpleNamespace(reshape=lambda shape: SAMPLES)
    tokenizer_module = types.ModuleType("faster_whisper.tokenizer")
    tokenizer_module.Tokenizer = object
    modules = {
        "ctranslate2": ctranslate2,
        "faster_whisper": faster_whisper,
        "faster_whisper.tokenizer": tokenizer_module,
        "numpy": numpy,
        "torch": torch,
    }
    with patch.dict(sys.modules, modules):
        return load_module("rtf_baseline_long_form_test", BASELINE_PATH)


class FakeLongFormModel:
    """A stand-in carrying only `transcribe`, the one library name the arm calls."""

    def __init__(self, segments):
        self.segments = segments
        self.calls = []

    def transcribe(self, audio, **kwargs):
        # The installed library hands a path to an audio demuxer and takes a
        # samples array as-is; a path here is the defect this stand-in refuses.
        if isinstance(audio, str):
            raise TypeError("the waveform must reach transcribe as samples, not a path")
        self.calls.append((audio, kwargs))
        return iter(self.segments), types.SimpleNamespace(language="en")


class BaselineLongFormArmTests(unittest.TestCase):
    def setUp(self):
        self.baseline = load_baseline_with_fake_library()

    def drive(self, model, commands, waveform="waveform.npy"):
        emitted = []
        stdin = io.StringIO("".join(json.dumps(command) + "\n" for command in commands))
        with patch.object(self.baseline, "emit", side_effect=lambda **fields: emitted.append(fields)), \
                patch.object(self.baseline.sys, "stdin", stdin):
            self.baseline.serve_long_form(model, Path(waveform), "snapshot-revision")
        return emitted

    def test_the_calls_hand_the_library_samples_from_the_waveform_file(self):
        model = FakeLongFormModel([types.SimpleNamespace(start=0.1, end=0.2, text="hello")])

        self.drive(model, [{"operation": "measure", "batch": 1}, {"operation": "stop"}])

        self.assertEqual(len(model.calls), 1)
        audio, kwargs = model.calls[0]
        self.assertIs(audio, SAMPLES)
        self.assertEqual(kwargs, {"language": "en", "vad_filter": True})

    def test_warmup_runs_ten_transcriptions_and_reports_them(self):
        model = FakeLongFormModel([])

        emitted = self.drive(model, [{"operation": "warmup", "batch": 1}, {"operation": "stop"}])

        self.assertEqual(len(model.calls), 10)
        warmed = next(event for event in emitted if event.get("event") == "warmed")
        self.assertEqual(warmed["calls"], 10)

    def test_the_measure_reply_carries_elapsed_seconds_and_rounded_segments(self):
        model = FakeLongFormModel([
            types.SimpleNamespace(start=0.1234, end=1.2345, text="hello"),
            types.SimpleNamespace(start=1.2345, end=2.3456, text="world"),
        ])

        emitted = self.drive(model, [{"operation": "measure", "batch": 1}, {"operation": "stop"}])

        sample = next(event for event in emitted if event.get("event") == "sample")
        runner.require_owed_keys(
            sample, runner.OWED_BASELINE_LONG_FORM_MEASURE_KEYS, "baseline measure"
        )
        self.assertGreaterEqual(sample["elapsed_seconds"], 0.0)
        self.assertEqual(sample["segments"], [
            {"start": 0.12, "end": 1.23, "text": "hello"},
            {"start": 1.23, "end": 2.35, "text": "world"},
        ])

    def test_the_ready_record_names_the_line_and_the_arguments(self):
        model = FakeLongFormModel([])

        emitted = self.drive(model, [{"operation": "stop"}])

        ready = emitted[0]
        runner.require_owed_keys(ready, runner.OWED_BASELINE_READY_LONG_FORM_KEYS, "baseline ready")
        self.assertEqual(ready["line"], "long-form")
        self.assertEqual(ready["language"], "en")
        self.assertIs(ready["vad_filter"], True)
        self.assertIsNone(ready["vad_parameters"])

    def test_a_batch_other_than_one_is_not_measured(self):
        model = FakeLongFormModel([])

        emitted = self.drive(model, [{"operation": "measure", "batch": 16}, {"operation": "stop"}])

        refused = next(event for event in emitted if event.get("event") == "not_measured")
        self.assertEqual(refused["batch"], 16)
        self.assertEqual(model.calls, [])


class LongFormRunnerTests(unittest.TestCase):
    def setUp(self):
        self._raw_stack = []
        self._current_raw = runner._current_raw_file
        self.addCleanup(self._restore)

    def _restore(self):
        while self._raw_stack:
            runner.RAW = self._raw_stack.pop()
        runner._current_raw_file = self._current_raw

    def test_the_waveform_reader_takes_the_sample_count_from_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "waveform.npy")
            path.write_bytes(waveform_npy([0.0] * 32000))
            self.assertEqual(runner.read_waveform_samples(path), 32000)

    def test_the_waveform_container_opens_no_device_and_is_bounded(self):
        command = runner.waveform_container_command(Path("/fixture"), Path("/out"), "clip.flac")
        self.assertNotIn("--device", command)
        self.assertNotIn("--group-add", command)
        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertEqual(command[command.index("--user") + 1], "1000:1000")
        self.assertEqual(command[command.index("--cpus") + 1], "4")
        self.assertEqual(command[command.index("--memory") + 1], "12g")
        self.assertIn("/fixture:/audio:ro", command)
        self.assertIn("/out:/out", command)
        self.assertIn(runner.IMAGE_BASELINE, command)
        self.assertEqual(command[command.index("-c") + 2], "clip.flac")

    def test_fixture_audio_finds_the_one_audio_file_and_refuses_two(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "notes.txt").write_text("x", encoding="utf-8")
            (directory / "clip.flac").write_bytes(b"fLaC")
            self.assertEqual(runner.fixture_audio(directory), directory / "clip.flac")
            (directory / "other.wav").write_bytes(b"RIFF")
            with self.assertRaisesRegex(FileNotFoundError, "2 audio files"):
                runner.fixture_audio(directory)

    def test_segment_text_hash_is_over_the_texts_in_order(self):
        segments = [{"text": "a"}, {"text": "b"}]
        self.assertEqual(
            runner.segment_text_sha256(segments), hashlib.sha256(b"a\nb").hexdigest()
        )

    def test_a_missing_variable_refuses_by_name_before_any_container(self):
        with patch.dict(runner.os.environ, {}, clear=True), \
                patch.object(runner, "Service") as service:
            with self.assertRaisesRegex(RuntimeError, "WHISPER_CHECKPOINT_HOST"):
                runner.main_long_form("librispeech-scarlet-letter-window")
        service.assert_not_called()

    def test_the_owed_keys_refuse_a_dropped_field(self):
        with self.assertRaisesRegex(RuntimeError, "missing.*'segments'"):
            runner.require_owed_keys(
                {"event": "sample", "elapsed_seconds": 1.0},
                runner.OWED_BASELINE_LONG_FORM_MEASURE_KEYS,
                "baseline measure",
            )

    def test_the_committed_candidate_sample_satisfies_the_lines_owed_keys(self):
        sample = json.loads(CANDIDATE_SAMPLE_PATH.read_text(encoding="utf-8"))
        ready = json.loads(CANDIDATE_READY_PATH.read_text(encoding="utf-8"))
        runner.require_owed_keys(
            sample, runner.OWED_CANDIDATE_LONG_FORM_SAMPLE_KEYS, "candidate measure"
        )
        runner.require_owed_keys(
            ready, runner.OWED_CANDIDATE_LONG_FORM_READY_KEYS, "candidate ready"
        )
        self.assertEqual(sample["generated"], 6)
        self.assertEqual(
            [segment["text"] for segment in sample["segments"]], ["Hello world", " 't"]
        )
        self.assertEqual(ready["options"]["boundary"]["max_speech_duration_s"], 30)

    def test_the_committed_breakdown_sample_satisfies_the_lines_owed_keys(self):
        sample = json.loads(
            CANDIDATE_BREAKDOWN_SAMPLE_PATH.read_text(encoding="utf-8")
        )
        runner.require_owed_keys(
            sample, runner.OWED_CANDIDATE_LONG_FORM_BREAKDOWN_KEYS,
            "candidate breakdown",
        )
        self.assertEqual(sample["event"], "breakdown")
        data = sample["data"]
        self.assertIs(data["instrumented"], True)
        self.assertEqual(data["windows"], 1)
        total = data["instrumented_total"]["median"]
        self.assertEqual(len(data["instrumented_total"]["repetitions"]), 5)
        stages = data["stages"]
        self.assertEqual(
            list(stages),
            ["call_setup", "detector", "windowing", "window_audio", "frontend",
             "encoder", "decode", "decode_cache", "decode_prefix",
             "decode_step_device", "decode_step_host", "segments", "silence_map"],
        )
        for name, stage in stages.items():
            self.assertLessEqual(stage["min"], stage["median"], name)
            self.assertAlmostEqual(stage["share"], stage["median"] / total, msg=name)
            self.assertEqual(len(stage["repetitions"]), 5, name)

    def test_the_lines_owed_key_sets_are_pinned(self):
        self.assertEqual(
            set(runner.OWED_CANDIDATE_LONG_FORM_READY_KEYS),
            {"event", "device", "userspace", "detector_weights_sha256", "waveform_sha256",
             "options"},
        )
        self.assertEqual(
            set(runner.OWED_CANDIDATE_LONG_FORM_SAMPLE_KEYS),
            {"event", "elapsed_seconds", "windows", "generated", "stop", "segments"},
        )
        self.assertEqual(
            set(runner.OWED_CANDIDATE_LONG_FORM_BREAKDOWN_KEYS),
            {"event", "data"},
        )
        self.assertEqual(
            set(runner.OWED_BASELINE_READY_LONG_FORM_KEYS),
            {"event", "line", "language", "vad_filter", "vad_parameters", "ctranslate2",
             "faster_whisper", "torch", "hip", "model_snapshot"},
        )
        self.assertEqual(
            set(runner.OWED_BASELINE_LONG_FORM_MEASURE_KEYS),
            {"event", "elapsed_seconds", "segments"},
        )

    def _fixture_environment(self, directory, committed):
        fixture_directory = directory / "fixture"
        fixture_directory.mkdir()
        (fixture_directory / "clip.flac").write_bytes(b"fLaC")
        (fixture_directory / "transcript.txt").write_text("hello", encoding="utf-8")
        (fixture_directory / "waveform_f32.npy").write_bytes(committed)
        detector = directory / "detector.onnx"
        detector.write_bytes(b"onnx")
        settings = {
            "checkpoint": directory, "cache": directory, "target": directory,
            "gpu_group": "993", "gpu_sysfs": directory, "membership": "models",
            "rtf_binary": "/target/release/whisper-rtf", "build_profile": "release",
            "raw": directory / "raw",
        }
        environment = {
            "WHISPER_CHECKPOINT_HOST": str(directory),
            "WHISPER_CACHE_HOST": str(directory),
            "WHISPER_TARGET_HOST": str(directory),
            "WHISPER_GPU_GID": "993",
            "WHISPER_DETECTOR_WEIGHTS_HOST": str(detector),
        }
        return fixture_directory, settings, environment

    def test_main_long_form_interleaves_five_repetitions_and_summarizes(self):
        committed = waveform_npy([0.0] * 32000)
        candidate_ready = json.loads(CANDIDATE_READY_PATH.read_text(encoding="utf-8"))
        candidate_sample = json.loads(CANDIDATE_SAMPLE_PATH.read_text(encoding="utf-8"))
        candidate_breakdown = json.loads(
            CANDIDATE_BREAKDOWN_SAMPLE_PATH.read_text(encoding="utf-8")
        )
        baseline_ready = {
            "event": "ready", "line": "long-form", "language": "en", "vad_filter": True,
            "vad_parameters": None, "ctranslate2": "4.8.2", "faster_whisper": "1.2.1",
            "torch": "2.14.0+rocm10.1.0", "hip": "7.16.26385", "model_snapshot": "revision",
        }
        baseline_sample = {
            "event": "sample", "elapsed_seconds": 0.5,
            "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}],
        }
        candidate_times = [1.0, 2.0, 3.0, 4.0, 5.0]
        baseline_times = [0.5, 0.6, 0.7, 0.8, 0.9]
        records = []
        services = []

        class FakeService:
            def __init__(self, name, image=None, memory=None, candidate=False, **kwargs):
                self.name = name
                self.candidate = candidate
                self.metadata = candidate_ready if candidate else baseline_ready
                self.calls = []
                self.times = candidate_times if candidate else baseline_times
                self.measured = 0
                services.append(self)

            def call(self, operation, batch, memory_budget=None):
                self.calls.append(operation)
                if operation == "warmup":
                    return {"event": "warmed", "calls": 10}
                if operation == "breakdown":
                    return candidate_breakdown
                sample = dict(candidate_sample if self.candidate else baseline_sample)
                sample["elapsed_seconds"] = self.times[self.measured]
                self.measured += 1
                return sample

            def close(self):
                self.calls.append("close")

        def write_waveform(fixture_dir, audio, output_path):
            Path(output_path).write_bytes(committed)

        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            fixture_directory, settings, environment = self._fixture_environment(
                directory, committed
            )
            with patch.dict(runner.os.environ, environment, clear=True), \
                    patch.object(runner, "runtime_settings", return_value=settings), \
                    patch.object(runner, "resolve_fixture_directory",
                                 return_value=fixture_directory), \
                    patch.object(runner, "decode_fixture_waveform", side_effect=write_waveform), \
                    patch.object(runner, "Service", FakeService), \
                    patch.object(runner, "snapshot", return_value={"quiet": True}), \
                    patch.object(runner, "read_candidate_userspace",
                                 return_value="7.13.99004"), \
                    patch.object(runner, "append_jsonl", side_effect=records.append), \
                    contextlib.redirect_stdout(stdout):
                runner.main_long_form("librispeech-scarlet-letter-window")

        candidate, baseline = services
        self.assertEqual(candidate.calls, ["warmup"] + ["measure"] * 5 + ["breakdown", "close"])
        self.assertEqual(baseline.calls, ["warmup"] + ["measure"] * 5 + ["close"])
        self.assertEqual([record["arm"] for record in records
                          if record.get("kind") == "timing"],
                         ["candidate", "baseline"] * 5)
        breakdown_records = [record for record in records
                             if record.get("kind") == "breakdown"]
        self.assertEqual(len(breakdown_records), 1)
        self.assertEqual(breakdown_records[0]["line"], "long-form")
        self.assertEqual(breakdown_records[0]["data"], candidate_breakdown["data"])
        setup = records[0]
        self.assertEqual(setup["kind"], "measurement_setup")
        self.assertEqual(setup["warmups"], 10)
        self.assertEqual(setup["timed_repetitions"], 5)
        self.assertEqual(setup["audio_samples"], 32000)
        self.assertEqual(setup["audio_seconds"], 2.0)
        self.assertEqual(setup["waveform_sha256"], hashlib.sha256(committed).hexdigest())
        self.assertEqual(setup["committed_waveform_sha256"], setup["waveform_sha256"])

        summary = json.loads(stdout.getvalue())
        self.assertEqual(summary["line"], "long-form")
        self.assertEqual(summary["audio_seconds"], 2.0)
        self.assertEqual(summary["candidate"]["min_seconds"], 1.0)
        self.assertEqual(summary["candidate"]["median_seconds"], 3.0)
        self.assertEqual(summary["candidate"]["rtf_min"], 0.5)
        self.assertEqual(summary["candidate"]["rtf_median"], 1.5)
        self.assertEqual(summary["baseline"]["min_seconds"], 0.5)
        self.assertEqual(summary["baseline"]["median_seconds"], 0.7)
        self.assertEqual(summary["baseline"]["rtf_min"], 0.25)
        self.assertEqual(summary["baseline"]["rtf_median"], 0.35)
        self.assertAlmostEqual(summary["ratio_candidate_over_baseline"], 3.0 / 0.7)
        self.assertEqual(summary["ratio_by_minima"], 2.0)
        self.assertEqual(summary["breakdown"], candidate_breakdown["data"])
        expected_text_hash = runner.segment_text_sha256(candidate_sample["segments"])
        self.assertEqual(summary["candidate"]["segment_text_sha256"], [expected_text_hash] * 5)
        self.assertEqual(
            summary["baseline"]["segment_text_sha256"],
            [runner.segment_text_sha256(baseline_sample["segments"])] * 5,
        )
        self.assertNotIn("token_identity", summary)

    def test_a_decoded_waveform_that_differs_from_the_committed_file_refuses(self):
        committed = waveform_npy([0.0] * 32000)
        other = waveform_npy([0.5] * 32000)
        records = []

        def write_other(fixture_dir, audio, output_path):
            Path(output_path).write_bytes(other)

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            fixture_directory, settings, environment = self._fixture_environment(
                directory, committed
            )
            with patch.dict(runner.os.environ, environment, clear=True), \
                    patch.object(runner, "runtime_settings", return_value=settings), \
                    patch.object(runner, "resolve_fixture_directory",
                                 return_value=fixture_directory), \
                    patch.object(runner, "decode_fixture_waveform", side_effect=write_other), \
                    patch.object(runner, "Service") as service, \
                    patch.object(runner, "append_jsonl", side_effect=records.append):
                with self.assertRaisesRegex(RuntimeError, "not the committed waveform_f32.npy"):
                    runner.main_long_form("librispeech-scarlet-letter-window")
        service.assert_not_called()


_PATH_ENTRIES_ADDED = (str(SCRIPTS / "tests"), str(SCRIPTS))
_MODULE_NAMES_ADDED = (
    "run_rtf_measurement", "voice_text", "import_helpers", "rocm_userspace",
    "rtf_baseline_long_form_test",
)


def tearDownModule():
    for entry in _PATH_ENTRIES_ADDED:
        if entry in sys.path:
            sys.path.remove(entry)
    for name in _MODULE_NAMES_ADDED:
        sys.modules.pop(name, None)


if __name__ == "__main__":
    unittest.main()
