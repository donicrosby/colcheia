import io
import json
import math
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

voice_text = load_module("voice_text", SCRIPTS / "voice_text.py")
runner = load_module("run_rtf_measurement", SCRIPTS / "run_rtf_measurement.py")
BASELINE_PATH = SCRIPTS / "rtf_baseline.py"
VECTORS_PATH = SCRIPTS / "tests" / "coverage_vectors.json"
CANDIDATE_SAMPLE_PATH = SCRIPTS / "tests" / "candidate_decode_sample.json"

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
        baseline, modules = self.load_baseline()
        model = None
        with tempfile.TemporaryDirectory() as model_dir:
            Path(model_dir, "config.json").write_text(
                json.dumps({"suppress_ids": [2], "suppress_ids_begin": [3]}),
                encoding="utf-8",
            )
            model = self.FakeWhisperModel()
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

    class FakeWhisperModel:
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

    def load_baseline(self):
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
        with patch.dict(sys.modules, modules):
            baseline = load_module("rtf_baseline_test", BASELINE_PATH)
        if added_path:
            self.addCleanup(self._remove_added_path_entry, scripts_dir)
        return baseline, modules

    @staticmethod
    def _remove_added_path_entry(entry):
        if entry in sys.path:
            sys.path.remove(entry)

    def test_baseline_stop_is_derived_from_library_bound(self):
        baseline, _ = self.load_baseline()
        model = self.FakeWhisperModel()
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
        baseline, _ = self.load_baseline()
        model = self.FakeWhisperModel()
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
        baseline, _ = self.load_baseline()
        model = self.FakeWhisperModel()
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

            def call(self, operation, batch, memory_budget):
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


if __name__ == "__main__":
    unittest.main()
