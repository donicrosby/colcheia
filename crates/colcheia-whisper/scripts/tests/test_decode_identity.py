import io
import json
import math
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
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "tests"))
from import_helpers import load_module

voice_text = load_module("voice_text", SCRIPTS / "voice_text.py")
runner = load_module("run_rtf_measurement", SCRIPTS / "run_rtf_measurement.py")
BASELINE_PATH = SCRIPTS / "rtf_baseline.py"
VECTORS_PATH = SCRIPTS / "tests" / "coverage_vectors.json"
CANDIDATE_SAMPLE_PATH = SCRIPTS / "tests" / "candidate_decode_sample.json"
CANDIDATE_READY_PATH = SCRIPTS / "tests" / "candidate_ready.json"
CANDIDATE_ENCODER_SAMPLE_PATH = SCRIPTS / "tests" / "candidate_encoder_sample.json"
CANDIDATE_BREAKDOWN_REPLY_PATH = SCRIPTS / "tests" / "candidate_breakdown_reply.json"
CANDIDATE_DIAGNOSTIC_PATH = SCRIPTS / "tests" / "candidate_diagnostic.json"


class FakeWhisperModel:
    """Stand-ins carrying only the names the installed library's source carries."""
    def __init__(self):
        self.hf_tokenizer = types.SimpleNamespace(decode=lambda ids: "test transcript")
        self.calls = []
        self.model = types.SimpleNamespace(is_multilingual=True, generate=self.generate)
        self.encode_calls = 0

    def encode(self, features):
        self.encode_calls += 1

    def generate(self, storage, **kwargs):
        self.calls.append(kwargs)
        result = types.SimpleNamespace(
            sequences_ids=[[10, 11]],
            logits=[[[0.5, 1.5, 2.0]]],
        )
        return [result]


def load_baseline():
    """Load the baseline service script against fake library modules.

    Every fake name is read from the installed library's source; a name the
    real library does not carry is the defect class this loader exists to
    avoid certifying.
    """
    ctranslate2 = types.ModuleType("ctranslate2")
    ctranslate2.__version__ = "test"
    ctranslate2.StorageView = types.SimpleNamespace(from_array=lambda array: array)
    faster_whisper = types.ModuleType("faster_whisper")
    faster_whisper.__version__ = "test"
    torch = types.ModuleType("torch")
    torch.__version__ = "test"
    torch.version = types.SimpleNamespace(hip="test")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: None)
    numpy = types.ModuleType("numpy")

    class FakeArray(list):
        def tolist(self):
            return list(self)

    numpy.asarray = lambda value: FakeArray(value)
    numpy.isfinite = math.isfinite

    class FeatureArray:
        def __getitem__(self, item):
            return [0.0]

    numpy.load = lambda *args, **kwargs: FeatureArray()
    tokenizer_module = types.ModuleType("faster_whisper.tokenizer")

    class FakeTokenizer:
        sot_sequence = [4, 5, 6]
        no_timestamps = 7

        def __init__(self, *args, **kwargs):
            pass

        def decode(self, token_ids):
            self.last_tokens = token_ids
            return "test transcript"

    tokenizer_module.Tokenizer = FakeTokenizer
    modules = {
        "ctranslate2": ctranslate2,
        "faster_whisper": faster_whisper,
        "faster_whisper.tokenizer": tokenizer_module,
        "numpy": numpy,
        "torch": torch,
    }
    scripts_dir = str(BASELINE_PATH.parent)
    added_path = scripts_dir not in sys.path
    try:
        with patch.dict(sys.modules, modules):
            baseline = load_module("rtf_baseline_test", BASELINE_PATH)
    finally:
        if added_path and scripts_dir in sys.path:
            sys.path.remove(scripts_dir)
    return baseline, modules


def assert_owed_keys(testcase, reply, owed):
    """A reply the writer emitted must carry every field the runner reads."""
    testcase.assertEqual([key for key in owed if key not in reply], [])


class FakeFeatures:
    """Accepts the numpy-style indexing ``greedy_features`` applies."""
    def __getitem__(self, item):
        return [[0.0]]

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


class CoverageRuleTests(unittest.TestCase):
    def test_currency_apostrophe_and_number_fold(self):
        self.assertEqual(
            voice_text.normalize_words("MAN'S six months' $300 THREE HUNDRED DOLLARS"),
            ["man", "s", "<num>", "months", "<num>", "dollars", "<num>", "dollars"],
        )
        self.assertEqual(voice_text.normalize_words("1,000.25 pounds"), ["<num>", "pounds"])
        self.assertEqual(voice_text.normalize_words("$ 300"), ["<num>"])

    def test_three_real_decode_vectors_match_recorded_coverage(self):
        rows = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 3)
        for row in rows:
            with self.subTest(uid=row["uid"]):
                result = voice_text.coverage_alignment(row["transcript"], row["decoded"])
                self.assertEqual(
                    {key: result[key] for key in row["expected"]}, row["expected"]
                )

    def test_word_agreement_returns_description_not_score(self):
        description = voice_text.word_agreement("a small house", "a small house")
        self.assertIsInstance(description, str)
        self.assertIn("3 of 3", description)

    def test_decode_word_agreement_is_the_shared_function(self):
        self.assertIs(runner.word_agreement, voice_text.word_agreement)


class DecodeSampleTests(unittest.TestCase):
    def test_candidate_reply_file_produces_timing_sample(self):
        reply = json.loads(CANDIDATE_SAMPLE_PATH.read_text(encoding="utf-8"))

        sample = runner.candidate_decode_sample(reply, 224)

        self.assertTrue(
            {"token_ids", "generated", "last_token_id", "stop"}.issubset(sample)
        )
        self.assertEqual(sample["token_ids"], [5, 6, 7, 8])
        self.assertEqual(sample["generated"], 4)
        self.assertEqual(sample["last_token_id"], 8)
        self.assertEqual(sample["stop"], "eos")
        self.assertEqual(sample["baseline_effective_generated_bound"], 224)
        self.assertEqual(sample["transcript"], "transcript")
        # main_decode reads the reply's own seconds beside the sample.
        self.assertEqual(reply["encoder_seconds"], 0.5)
        self.assertEqual(reply["decoder_seconds"], 1.5)
        self.assertEqual(reply["total_seconds"], 2)

    def test_candidate_last_token_id_tracks_ids_with_eos_without_eos_and_empty(self):
        cases = (([1, 50257], 50257), ([1, 2], 2), ([], None))
        for token_ids, expected in cases:
            with self.subTest(token_ids=token_ids):
                sample = runner.candidate_decode_sample(
                    {"token_ids": token_ids, "generated": len(token_ids), "stop": "eos"},
                    224,
                )
                self.assertEqual(sample["last_token_id"], expected)

    def test_baseline_last_token_id_tracks_ids_with_eos_without_eos_and_empty(self):
        summary = {"effective_generated_bound": 224, "stop": "eos"}
        cases = (([1, 50257], 50257), ([1, 2], 2), ([], None))
        for token_ids, expected in cases:
            with self.subTest(token_ids=token_ids):
                sample = runner.baseline_decode_sample(
                    {"token_ids": token_ids, "generated": len(token_ids)}, summary
                )
                self.assertTrue(
                    {"token_ids", "generated", "last_token_id", "stop"}.issubset(sample)
                )
                self.assertEqual(sample["last_token_id"], expected)


class CandidateSampleReaderTests(unittest.TestCase):
    """Each committed candidate sample — asserted byte-identical by its
    writer's unit test in `src/bin/rtf.rs` — feeds the runner's read."""

    def test_candidate_ready_feeds_the_service_ready_check(self):
        metadata = json.loads(CANDIDATE_READY_PATH.read_text(encoding="utf-8"))
        # runner.Service's ready check on the metadata it parsed.
        self.assertEqual(metadata.get("event"), "ready")
        self.assertEqual(metadata.get("device"), "hip")

    def test_candidate_encoder_sample_feeds_the_encoder_line_reads(self):
        reply = json.loads(CANDIDATE_ENCODER_SAMPLE_PATH.read_text(encoding="utf-8"))
        # main_encoder's measure read: elapsed_seconds indexed, the decline
        # counts optional.
        declines = reply.get("decline_count", 0)
        layernorm_declines = reply.get("layernorm_decline_count", 0)
        self.assertEqual((declines, layernorm_declines), (0, 0))
        self.assertGreater(reply["elapsed_seconds"], 0.0)

    def test_candidate_breakdown_reply_feeds_the_breakdown_read(self):
        reply = json.loads(CANDIDATE_BREAKDOWN_REPLY_PATH.read_text(encoding="utf-8"))
        # main_encoder's breakdown read: the reply's data field.
        data = reply["data"]
        self.assertEqual(reply["batch"], 1)
        self.assertEqual(set(data["stages"]), {"stem", "block_loop", "final_layer_norm"})

    def test_candidate_diagnostic_feeds_the_first_difference_read(self):
        diagnostic = json.loads(CANDIDATE_DIAGNOSTIC_PATH.read_text(encoding="utf-8"))
        identity = {"first_difference": {"index": 0, "candidate_id": 12, "baseline_id": 1}}
        baseline = {"leading": [
            {"leading": [{"token_id": 1, "logit": 1.0}], "top_two_gap": 1.0},
        ]}
        result = runner.first_difference_diagnostic(diagnostic, baseline, identity)
        self.assertEqual(result["neighborhood"][0]["candidate"]["leading"][0]["token_id"], 12)
        self.assertEqual(result["neighborhood"][0]["candidate"]["top_two_gap"], 1.5)


class TokenIdentityTests(unittest.TestCase):
    def test_candidate_eos_tail_is_removed_from_transcription(self):
        result = runner.token_identity([10, 11, 50257], [10, 11], 50257, "eos", "eos")
        self.assertTrue(result["identical"])
        self.assertEqual(result["first_difference"], None)

    def test_middle_difference_reports_index_and_both_ids(self):
        result = runner.token_identity([10, 12, 13], [10, 11, 13], 50257, "eos", "eos")
        self.assertEqual(result["identical_leading"], 1)
        self.assertEqual(result["first_difference"], {"index": 1, "candidate_id": 12, "baseline_id": 11})
        self.assertFalse(result["identical"])

    def test_first_token_difference_is_reported(self):
        result = runner.token_identity([12, 11], [10, 11], 50257, "eos", "eos")
        self.assertEqual(result["identical_leading"], 0)
        self.assertEqual(result["first_difference"]["index"], 0)

    def test_proper_prefix_is_not_identical_and_has_no_difference_index(self):
        result = runner.token_identity([10, 11], [10, 11, 12], 50257, "eos", "eos")
        self.assertEqual(result["identical_leading"], 2)
        self.assertIsNone(result["first_difference"])
        self.assertFalse(result["identical"])

    def test_equal_transcription_at_cap_keeps_both_stop_reasons(self):
        result = runner.token_identity([10, 11], [10, 11], 50257, "max_length", "eos")
        self.assertTrue(result["identical"])
        self.assertEqual(result["candidate_stop"], "max_length")
        self.assertEqual(result["baseline_stop"], "eos")

    def test_generated_only_baseline_layout_is_returned_verbatim(self):
        prompt = [50258, 50259, 50360, 50364]
        returned = [1097, 1097]
        self.assertEqual(runner.assert_baseline_layout(returned, prompt), returned)

    def test_prompt_led_baseline_layout_is_refused_with_first_eight_ids(self):
        prompt = [50258, 50259, 50360, 50364]
        returned = prompt + list(range(8))
        with self.assertRaisesRegex(ValueError, r"first eight ids.*\[50258, 50259, 50360, 50364, 0, 1, 2, 3\]"):
            runner.assert_baseline_layout(returned, prompt)

    def test_start_token_only_baseline_layout_is_refused(self):
        prompt = [50258, 50259, 50360, 50364]
        with self.assertRaisesRegex(ValueError, "start token"):
            runner.assert_baseline_layout([prompt[-1], 1097], prompt)

    def test_effective_baseline_bound_uses_prompt_length(self):
        self.assertEqual(runner.effective_generated_bound(448, 4), 224)

    def test_candidate_and_baseline_text_agreement_share_normalization(self):
        transcript = "MAN'S six months' $300 THREE HUNDRED DOLLARS"
        description = voice_text.word_agreement(
            transcript, "man s six months 300 dollars 300 dollars"
        )
        self.assertIn("covers 8 of 8", description)

    def test_token_identity_keeps_stop_reasons_and_strips_only_candidate_eos(self):
        result = runner.decode_token_identity(
            {"token_ids": [1, 2, 50257], "stop": "eos"},
            {"token_ids": [1, 2], "stop": "eos"},
            50257,
        )
        self.assertTrue(result["identical"])
        self.assertEqual(result["first_difference"], None)


class FixtureAndProtocolTests(unittest.TestCase):
    def test_fixture_paths_cover_default_and_both_voice_fixtures(self):
        expected = {
            None: CRATE / "golden" / "mel_input_f16.npy",
            "librispeech-scarlet-letter": CRATE / "golden" / "voice" / "librispeech-scarlet-letter" / "mel_input_f16.npy",
            "kokoro-pride-and-prejudice": CRATE / "golden" / "voice" / "kokoro-pride-and-prejudice" / "mel_input_f16.npy",
        }
        for name, path in expected.items():
            with self.subTest(fixture=name):
                self.assertEqual(runner.resolve_fixture_path(CRATE, name), path)

    def test_suppression_hash_mismatch_refuses_and_names_hashes(self):
        reference = {"suppress_tokens": [1, 2], "begin_suppress_tokens": [3]}
        ready = {
            "suppress_tokens_len": 2,
            "suppress_tokens_sha256": runner.suppression_hashes([1, 4]),
            "begin_suppress_tokens_len": 1,
            "begin_suppress_tokens_sha256": runner.suppression_hashes([3]),
        }
        with self.assertRaisesRegex(RuntimeError, "suppress_tokens mismatch") as caught:
            runner.require_suppression_parity(ready, reference)
        self.assertIn(ready["suppress_tokens_sha256"], str(caught.exception))
        self.assertIn(runner.suppression_hashes([1, 2]), str(caught.exception))

    def test_fixture_name_cannot_escape_voice_fixture_root(self):
        with self.assertRaises(ValueError):
            runner.resolve_fixture_path(CRATE, "../other")

    def test_timed_operation_does_not_request_logits(self):
        baseline, modules = load_baseline()
        model = None
        with tempfile.TemporaryDirectory() as model_dir:
            Path(model_dir, "config.json").write_text(
                json.dumps({"suppress_ids": [2], "suppress_ids_begin": [3]}),
                encoding="utf-8",
            )
            model = FakeWhisperModel()
            class Features:
                def __getitem__(self, item):
                    return [[0.0]]

            emitted = []
            commands = "".join(
                json.dumps({"operation": operation, "batch": 1}) + "\n"
                for operation in ("warmup", "measure", "diagnostic", "stop")
            )
            with patch.object(baseline, "load_reference", return_value=([2], [3], 50257)), \
                 patch.object(baseline.sys, "stdin", io.StringIO(commands)), \
                 patch.object(baseline, "emit", side_effect=lambda **fields: emitted.append(fields)):
                baseline.serve_decode(model, Features(), "revision", Path(model_dir))

        ready = emitted[0]
        self.assertEqual(ready["suppress_tokens_len"], 1)
        self.assertEqual(ready["begin_suppress_tokens_len"], 1)
        self.assertEqual(ready["effective_generated_bound"], 224)
        self.assertEqual(ready["max_length"], 448)
        sample = next(event for event in emitted if event.get("event") == "sample")
        self.assertEqual(sample["token_ids"], [10, 11])
        self.assertEqual(sample["last_token_id"], 11)
        self.assertEqual(sample["stop"], "eos")
        self.assertEqual(sample["transcript"], "test transcript")
        summary = runner.summarize_baseline_bound(
            sample["generated"], {"effective_generated_bound": ready["effective_generated_bound"]}
        )
        baseline_sample = runner.baseline_decode_sample(sample, summary)
        self.assertEqual(baseline_sample["last_token_id"], 11)
        self.assertEqual(baseline_sample["effective_generated_bound"], 224)

        diagnostic = next(event for event in emitted if event.get("event") == "diagnostic")
        self.assertEqual(diagnostic["token_ids"], [10, 11])
        self.assertEqual(diagnostic["leading"][0]["leading"][1]["token_id"], 0)
        self.assertTrue(all(not call["return_logits_vocab"] for call in model.calls[:-1]))
        self.assertTrue(model.calls[-1]["return_logits_vocab"])
        self.assertTrue(all(call["suppress_blank"] for call in model.calls))
        self.assertTrue(all(call["suppress_tokens"] == [2] for call in model.calls))

    def test_baseline_stop_is_derived_from_library_bound(self):
        baseline, _ = load_baseline()
        model = FakeWhisperModel()
        sequences = [
            [types.SimpleNamespace(sequences_ids=[[i for i in range(224)]], logits=[])],
            [types.SimpleNamespace(sequences_ids=[[i for i in range(223)]], logits=[])],
        ]
        with (
            patch.object(baseline, "greedy_prompt", return_value=[1, 2, 3, 4]),
            patch.object(baseline, "greedy_features", return_value=object()),
            patch.object(baseline, "load_reference", return_value=([1], [2], 50257)),
            patch.object(baseline.torch.cuda, "synchronize"),
            patch.object(baseline, "emit") as emit,
            patch.object(baseline.sys, "stdin", io.StringIO(
                '{"operation":"measure","batch":1}\n'
                '{"operation":"measure","batch":1}\n'
                '{"operation":"stop"}\n'
            )),
            patch.object(baseline, "greedy_decode", side_effect=sequences),
            patch.object(baseline, "model_suppression_ids", return_value=([1], [2])),
        ):
            baseline.serve_decode(model, [[0.0]], "revision", Path("."))
        samples = [call.kwargs for call in emit.call_args_list if call.kwargs.get("event") == "sample"]
        self.assertEqual([sample["stop"] for sample in samples], ["max_length", "eos"])

    def test_baseline_ready_reads_suppressions_from_snapshot_config(self):
        baseline, _ = load_baseline()
        model = FakeWhisperModel()
        with tempfile.TemporaryDirectory() as snapshot_dir:
            Path(snapshot_dir, "config.json").write_text(
                json.dumps({"suppress_ids": [4, 6], "suppress_ids_begin": [5]}),
                encoding="utf-8",
            )
            ready = baseline.ready_record(
                model, "revision", Path(snapshot_dir), [1, 2], [4, 6], [5]
            )
        self.assertEqual(ready["suppress_tokens_len"], 2)
        self.assertEqual(ready["suppress_tokens_sha256"], baseline.sha256_ids([4, 6]))
        self.assertEqual(ready["begin_suppress_tokens_len"], 1)
        self.assertEqual(ready["begin_suppress_tokens_sha256"], baseline.sha256_ids([5]))
        self.assertEqual(ready["converted_suppress_ids_len"], 2)
        self.assertEqual(ready["converted_suppress_ids_sha256"], baseline.sha256_ids([4, 6]))
        self.assertEqual(ready["max_length"], 448)

    def test_baseline_ready_refuses_converted_suppression_drift(self):
        baseline, _ = load_baseline()
        model = FakeWhisperModel()
        with patch.object(baseline, "model_suppression_ids", return_value=([3], [2])):
            with self.assertRaisesRegex(AssertionError, "converted model suppression differs"):
                baseline.ready_record(model, "revision", Path("/unused"), [1], [1], [2])

    def test_first_difference_diagnostic_uses_candidate_leading_pairs(self):
        identity = {"first_difference": {"index": 2, "candidate_id": 7, "baseline_id": 8}}
        candidate = {"leading": [
            {"leading": [{"token_id": 1, "logit": 3.0}], "top_two_gap": 1.0},
            {"leading": [{"token_id": 2, "logit": 4.0}], "top_two_gap": 2.0},
            {"leading": [{"token_id": 7, "logit": 5.0}], "top_two_gap": 0.5},
        ]}
        baseline = {"leading": [
            {"leading": [{"token_id": 1, "logit": 1.0}], "top_two_gap": 1.0},
            {"leading": [{"token_id": 2, "logit": 2.0}], "top_two_gap": 1.0},
            {"leading": [{"token_id": 0, "logit": 3.0}], "top_two_gap": 1.0},
        ]}
        result = runner.first_difference_diagnostic(candidate, baseline, identity)
        self.assertEqual(result["neighborhood"][1]["candidate"]["top_two_gap"], 0.5)

    def test_diagnostic_calls_are_distinct_and_follow_timed_samples(self):
        events = []

        class ServiceDouble:
            def __init__(self, name):
                self.name = name

            def call(self, operation, batch):
                events.append((self.name, operation))
                return {
                    "leading": [
                        {"leading": [{"token_id": 1, "logit": 2.0}], "top_two_gap": 0.5}
                    ]
                }

        candidate = ServiceDouble("candidate")
        baseline = ServiceDouble("baseline")
        events.extend([("candidate", "measure"), ("baseline", "measure")])
        result = runner.run_first_difference_diagnostic(
            candidate,
            baseline,
            [{"first_difference": {"index": 0, "candidate_id": 1, "baseline_id": 2}}],
        )
        self.assertEqual(events, [
            ("candidate", "measure"), ("baseline", "measure"),
            ("candidate", "diagnostic"), ("baseline", "diagnostic"),
        ])
        self.assertEqual(result["first_difference"]["index"], 0)

    def test_runner_import_creates_nothing_and_reads_no_measurement_environment(self):
        # The import must leave the raw directory exactly as it found it —
        # absent or present with a sentinel — so the test's truth never
        # depends on the tree's results state.
        raw = runner.RAW
        for present in (False, True):
            with self.subTest(raw_directory_present=present):
                created_dir = False
                sentinel = None
                if present:
                    created_dir = not raw.exists()
                    raw.mkdir(parents=True, exist_ok=True)
                    sentinel = raw / "import-probe-sentinel.txt"
                    sentinel.write_text("sentinel\n", encoding="utf-8")
                try:
                    before_exists = raw.exists()
                    before_listing = sorted(p.name for p in raw.iterdir()) if before_exists else None
                    had_userspace = "rocm_userspace" in sys.modules
                    probe = load_module(
                        "run_rtf_measurement_import_probe", SCRIPTS / "run_rtf_measurement.py"
                    )
                    try:
                        self.assertIsNone(probe.CHECKPOINT)
                        self.assertIsNone(probe.CACHE)
                        self.assertIsNone(probe.TARGET)
                        self.assertIsNone(probe.GPU_GROUP)
                    finally:
                        sys.modules.pop("run_rtf_measurement_import_probe", None)
                        if not had_userspace:
                            sys.modules.pop("rocm_userspace", None)
                    after_exists = raw.exists()
                    after_listing = sorted(p.name for p in raw.iterdir()) if after_exists else None
                    self.assertEqual((after_exists, after_listing), (before_exists, before_listing))
                    if present:
                        self.assertEqual(sentinel.read_text(encoding="utf-8"), "sentinel\n")
                finally:
                    if sentinel is not None:
                        sentinel.unlink()
                    if created_dir:
                        raw.rmdir()
                        for parent in raw.parents:
                            if parent.name and parent.is_dir() and not any(parent.iterdir()):
                                parent.rmdir()
                            else:
                                break

    def test_runner_memory_watchdog_records_large_gtt_without_aborting(self):
        stop = threading.Event()
        peaks = {"rss_bytes": 0, "gtt_delta_bytes": 0, "system_mem_used_fraction": None}
        errors = []
        with patch.object(runner, "container_rss", return_value=99 * 1024**3), \
             patch.object(runner, "integer", return_value=12 * 1024**3) as read_integer, \
             patch.object(runner, "system_mem_used_fraction", return_value=0.5), \
             patch.object(stop, "wait", side_effect=[False, True]), \
             patch.object(runner, "SAMPLE_SECONDS", 0):
            runner.Service._watch_memory(
                types.SimpleNamespace(name="stub", container_pid=1, kill_command=lambda name: None),
                stop,
                0,
                peaks,
                errors,
            )
        self.assertEqual(errors, [])
        self.assertEqual(peaks, {
            "rss_bytes": 99 * 1024**3,
            "gtt_delta_bytes": 12 * 1024**3,
            "system_mem_used_fraction": 0.5,
        })

    def test_runner_memory_watchdog_aborts_over_host_limit(self):
        stop = threading.Event()
        peaks = {"rss_bytes": 0, "gtt_delta_bytes": 0, "system_mem_used_fraction": None}
        errors = []
        killed = []
        with patch.object(runner, "container_rss", return_value=0), \
             patch.object(runner, "integer", return_value=12 * 1024**3), \
             patch.object(runner, "system_mem_used_fraction", return_value=0.91), \
             patch.object(stop, "wait", return_value=False), \
             patch.object(runner, "SAMPLE_SECONDS", 0):
            runner.Service._watch_memory(
                types.SimpleNamespace(name="stub", container_pid=1, kill_command=killed.append),
                stop,
                12 * 1024**3,
                peaks,
                errors,
            )
        self.assertEqual(killed, ["stub"])
        self.assertEqual(len(errors), 1)
        self.assertIn("0.910000", errors[0])

    def test_runner_system_memory_fraction_uses_memtotal_less_memavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "meminfo")
            path.write_text("MemTotal: 128 kB\nMemAvailable: 12 kB\n")
            self.assertAlmostEqual(runner.system_mem_used_fraction(path), 0.90625)

    def test_runner_system_memory_read_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "meminfo")
            for contents in ("", "MemTotal: 128 kB\n"):
                path.write_text(contents)
                with self.subTest(contents=contents), self.assertRaises((KeyError, ValueError, RuntimeError)):
                    runner.system_mem_used_fraction(path)
        with self.assertRaises((OSError, RuntimeError)):
            runner.system_mem_used_fraction(Path(directory))

    def test_invalid_runner_memory_fractions_abort(self):
        for value in (float("nan"), -0.1, 1.1):
            with self.subTest(value=value):
                self.assertIsNotNone(runner.memory_watchdog_reason(value))

    def test_runner_limit_is_fixed_and_ignores_old_limit_environment(self):
        with patch.dict(runner.os.environ, {"WHISPER_RTF_MAX_SYSTEM_MEM_USED": "nan"}):
            self.assertEqual(runner.MAX_SYSTEM_MEM_USED, 0.90)
        self.assertIsNone(runner.memory_watchdog_reason(0.90))
        self.assertIn("exceeds", runner.memory_watchdog_reason(0.91))


class BaselineServeReplyTests(unittest.TestCase):
    """Drive the real baseline serve code with the fake library objects and
    feed the replies it emits to the runner's reads; the emitted reply's
    runner-read key set is asserted from the owed list, so a field the
    runner reads and the writer drops fails on the host."""

    # Replays recorded wire lines through a real stub process: the ready
    # line first, then one reply per command until a stop. After the stop
    # reply the stub stays alive for a while, so the service's close path
    # reaches its kill command every time and the stand-in below ends it.
    _REPLAY_STUB = (
        "import sys, json, time\n"
        "replies = json.loads(sys.argv[1])\n"
        "print(replies.pop(0), flush=True)\n"
        "for line in sys.stdin:\n"
        "    command = json.loads(line)\n"
        "    if command.get('operation') == 'stop':\n"
        "        print('{\"event\": \"stopped\"}', flush=True)\n"
        "        time.sleep(5)\n"
        "        break\n"
        "    print(replies.pop(0), flush=True)\n"
    )

    def setUp(self):
        self._raw_stack = []
        self._sysfs_stack = []
        self.kills = []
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
        runner.start_run(f"run-serve-reply-test-{time.time_ns()}")

    def use_stub_sysfs(self, directory):
        # call() reads the GTT counter before every operation; a stub file
        # keeps the test independent of the host's GPU state.
        Path(directory, "mem_info_gtt_used").write_text("0\n", encoding="utf-8")
        self._sysfs_stack.append(runner.GPU_SYSFS)
        runner.GPU_SYSFS = Path(directory)

    def drive_serve(self, baseline, serve, model, commands, *args):
        emitted = []
        stdin = io.StringIO("".join(json.dumps(command) + "\n" for command in commands))
        with patch.object(baseline, "emit", side_effect=lambda **fields: emitted.append(fields)), \
                patch.object(baseline.sys, "stdin", stdin):
            serve(model, *args)
        return emitted

    def _recording_kill(self, holder):
        """A stand-in for the service's kill command.

        It records what the cleanup asked for and ends the stub process, so a
        test never reaches the real container command.
        """

        def kill(name):
            self.kills.append(name)
            service = holder.get("service")
            if service is not None and service.process.poll() is None:
                service.process.terminate()
                try:
                    service.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    service.process.kill()
                    service.process.wait(timeout=5)

        return kill

    def feed_through_service(self, ready_record, reply_records):
        """Replay the emitted records' wire bytes through the runner's real
        Service read path: one command per reply, as the runner consumes. The
        service is built with a recording kill command for its whole life,
        cleanup included."""
        wire = [json.dumps(record, sort_keys=True) for record in (ready_record, *reply_records)]
        holder = {}
        service = runner.Service(
            "stub-replay",
            process_command=[sys.executable, "-c", self._REPLAY_STUB, json.dumps(wire)],
            container_pid_read=lambda: 7,
            kill_command=self._recording_kill(holder),
        )
        holder["service"] = service
        self.addCleanup(self._close_service, service)
        return service

    @staticmethod
    def _close_service(service):
        if service.process.poll() is None:
            service.close()
        for pipe in (service.process.stdin, service.process.stdout, service.process.stderr):
            if pipe is not None and not pipe.closed:
                pipe.close()

    def test_encoder_measure_and_not_measured_reach_the_runners_reads(self):
        baseline, _ = load_baseline()
        model = FakeWhisperModel()
        features = types.SimpleNamespace(shape=(128, 3000), dtype="float32")
        emitted = self.drive_serve(
            baseline,
            baseline.serve_encoder,
            model,
            (
                {"operation": "measure", "batch": 1},
                {"operation": "measure", "batch": 16},
                {"operation": "stop"},
            ),
            features,
            "revision",
        )
        sample = next(event for event in emitted if event.get("event") == "sample")
        refused = next(event for event in emitted if event.get("event") == "not_measured")
        assert_owed_keys(self, sample, runner.OWED_BASELINE_ENCODER_MEASURE_KEYS)
        assert_owed_keys(self, refused, runner.OWED_BASELINE_NOT_MEASURED_KEYS)
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            self.use_stub_sysfs(directory)
            service = self.feed_through_service(emitted[0], [sample, refused])
            try:
                measured = service.call("measure", 1)
                not_measured = service.call("measure", 16)
            finally:
                service.close()
        # main_encoder's timing read: elapsed_seconds indexed, with watchdog peaks.
        timing = {"elapsed_seconds": measured["elapsed_seconds"], "watchdog_peak": measured.get("watchdog_peak")}
        self.assertGreater(timing["elapsed_seconds"], 0.0)
        self.assertEqual(timing["watchdog_peak"]["rss_bytes"], 0)
        # Service.call's event classification: an error or not_measured
        # reply rides the raw stream as a service_event record.
        self.assertEqual(not_measured.get("event"), "not_measured")
        self.assertEqual(model.encode_calls, 1)

    def test_decode_measure_reaches_the_runners_reads(self):
        baseline, _ = load_baseline()
        model = FakeWhisperModel()
        with tempfile.TemporaryDirectory() as model_dir:
            Path(model_dir, "config.json").write_text(
                json.dumps({"suppress_ids": [2], "suppress_ids_begin": [3]}),
                encoding="utf-8",
            )
            with patch.object(baseline, "load_reference", return_value=([2], [3], 50257)):
                emitted = self.drive_serve(
                    baseline,
                    baseline.serve_decode,
                    model,
                    ({"operation": "measure", "batch": 1}, {"operation": "stop"}),
                    FakeFeatures(),
                    "revision",
                    Path(model_dir),
                )
        ready = emitted[0]
        sample = next(event for event in emitted if event.get("event") == "sample")
        assert_owed_keys(self, sample, runner.OWED_BASELINE_DECODE_MEASURE_KEYS)
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            self.use_stub_sysfs(directory)
            service = self.feed_through_service(ready, [sample])
            try:
                measured = service.call("measure", 1)
            finally:
                service.close()
        # main_decode's reads on the reply.
        reference = runner.reference_suppression()
        baseline_ids = runner.assert_baseline_layout(measured["token_ids"], reference["forced_prefix"])
        summary = runner.summarize_baseline_bound(measured["generated"], ready)
        record_sample = runner.baseline_decode_sample({**measured, "token_ids": baseline_ids}, summary)
        self.assertEqual(record_sample["token_ids"], [10, 11])
        self.assertEqual(record_sample["stop"], "eos")
        self.assertEqual(record_sample["effective_generated_bound"], 224)
        self.assertEqual(record_sample["transcript"], "test transcript")
        self.assertGreater(measured["elapsed_seconds"], 0.0)

    def test_owed_key_assertion_fails_on_a_dropped_field(self):
        with self.assertRaises(AssertionError):
            assert_owed_keys(
                self,
                {"event": "sample"},
                runner.OWED_BASELINE_ENCODER_MEASURE_KEYS,
            )

    def test_the_close_path_reaches_the_injected_kill_command_only(self):
        baseline, _ = load_baseline()
        model = FakeWhisperModel()
        features = types.SimpleNamespace(shape=(128, 3000), dtype="float32")
        emitted = self.drive_serve(
            baseline,
            baseline.serve_encoder,
            model,
            ({"operation": "measure", "batch": 1}, {"operation": "stop"}),
            features,
            "revision",
        )
        sample = next(event for event in emitted if event.get("event") == "sample")
        with tempfile.TemporaryDirectory() as directory:
            self.use_raw_directory(directory)
            self.use_stub_sysfs(directory)
            service = self.feed_through_service(emitted[0], [sample])
            service.call("measure", 1)
            # The stub stays alive after its stop reply, so close() reaches
            # the kill command; the real binary must not be run.
            with patch.object(runner.subprocess, "run") as run_mock:
                service.close()
            run_mock.assert_not_called()
        self.assertEqual(self.kills, ["stub-replay"])


if __name__ == "__main__":
    unittest.main()
