"""Tests a person runs on their own system for the shared voice-text rule and
the committed candidate samples they can regenerate."""

import json
import sys
import unittest
from pathlib import Path

CRATE = Path(__file__).resolve().parents[2]
SCRIPTS = CRATE / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "tests"))
from import_helpers import load_module

voice_text = load_module("voice_text", SCRIPTS / "voice_text.py")
VECTORS_PATH = SCRIPTS / "tests" / "coverage_vectors.json"
CANDIDATE_READY_PATH = SCRIPTS / "tests" / "candidate_ready.json"
CANDIDATE_ENCODER_SAMPLE_PATH = SCRIPTS / "tests" / "candidate_encoder_sample.json"
CANDIDATE_BREAKDOWN_REPLY_PATH = SCRIPTS / "tests" / "candidate_breakdown_reply.json"

_PATH_ENTRIES_ADDED = (str(SCRIPTS / "tests"), str(SCRIPTS))
_MODULE_NAMES_ADDED = ("voice_text", "import_helpers")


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


class TokenIdentityTests(unittest.TestCase):

    def test_candidate_and_baseline_text_agreement_share_normalization(self):
        transcript = "MAN'S six months' $300 THREE HUNDRED DOLLARS"
        description = voice_text.word_agreement(
            transcript, "man s six months 300 dollars 300 dollars"
        )
        self.assertIn("covers 8 of 8", description)


if __name__ == "__main__":
    unittest.main()
