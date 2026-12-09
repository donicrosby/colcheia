import copy
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

CRATE = Path(__file__).resolve().parents[2]
SCRIPTS = CRATE / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "tests"))
from import_helpers import load_module

golden_voice = load_module("golden_voice", SCRIPTS / "golden_voice.py")

_PATH_ENTRIES_ADDED = (str(SCRIPTS / "tests"), str(SCRIPTS))
_MODULE_NAMES_ADDED = ("golden_voice", "import_helpers")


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

EOT = 50257

ACCEPTANCE_FIGURES = {
    "transcript_words",
    "decode_words",
    "covered_words",
    "uncovered_words",
    "substitutions",
    "exact_matches",
    "insertions",
    "closing_matches",
    "accepted",
}
COMMON_FIELDS = {
    "kind",
    "audio_file",
    "audio_sha256",
    "source_url",
    "license_url",
    "license_sentence",
    "license_read",
    "attribution",
    "sample_rate_hz",
    "sha256",
    "devices",
    "greedy_fp32_len",
    "greedy_f16_len",
    "fp32_ends_with_eos",
    "f16_matches_fp32",
    "acceptance",
}
HUMAN_FIELDS = {
    "librivox_public_domain_sentence",
    "librivox_us_limit_sentence",
    "archive_md5",
    "clip_id",
    "duration_seconds",
}
SYNTHESIZED_FIELDS = {
    "model",
    "model_card_url",
    "model_license",
    "service_image_digest",
    "voice",
    "speed",
    "request_json_sha256",
    "resample_method",
    "resample_version",
    "audio_read",
    "audio_bytes",
}


def write_f16_npy(path, shape):
    """A little-endian F16 .npy v1.0 file, written by hand (no numpy here)."""
    header = "{'descr': '<f2', 'fortran_order': False, 'shape': %s, }" % (
        str(tuple(shape)),
    )
    pad = (-(10 + len(header) + 1)) % 64
    header = header + " " * pad + "\n"
    elements = 1
    for dimension in shape:
        elements *= dimension
    with open(path, "wb") as handle:
        handle.write(b"\x93NUMPY\x01\x00")
        handle.write(struct.pack("<H", len(header)))
        handle.write(header.encode("latin1"))
        handle.write(b"\x00" * (2 * elements))


def make_fixture_dir(root, name):
    """A complete on-disk fixture with fabricated derived files."""
    fixture_dir = Path(root) / name
    fixture_dir.mkdir(parents=True)
    spec = golden_voice.FIXTURES[name]
    audio_size = spec.get("audio_size") or len(b"audio-bytes")
    (fixture_dir / spec["audio_file"]).write_bytes(b"\x00" * audio_size)
    write_f16_npy(fixture_dir / "mel_input_f16.npy", (1, 128, 3000))
    (fixture_dir / "decoder_greedy_fp32.npy").write_bytes(b"fp32-ids")
    (fixture_dir / "decoder_greedy_f16.npy").write_bytes(b"f16-ids")
    (fixture_dir / "transcript.txt").write_text("a transcript\n", encoding="utf-8")
    return fixture_dir


def sample_entry(name="librispeech-scarlet-letter"):
    spec = golden_voice.FIXTURES[name]
    sha256 = {
        filename: hashlib.sha256(filename.encode("utf-8")).hexdigest()
        for filename in golden_voice.inventory(name)
    }
    sha256[spec["audio_file"]] = spec["audio_sha256"] or sha256[spec["audio_file"]]
    acceptance = {
        "transcript_words": 6,
        "decode_words": 6,
        "covered_words": 6,
        "uncovered_words": 0,
        "substitutions": 1,
        "exact_matches": 5,
        "insertions": 0,
        "closing_matches": True,
        "accepted": True,
    }
    return golden_voice.fixture_entry(
        name,
        sha256=sha256,
        devices={filename: "cpu" for filename in sha256},
        greedy_fp32_len=6,
        greedy_f16_len=6,
        f16_matches_fp32=True,
        fp32_eos=True,
        acceptance=acceptance,
        resample={"method": "torchaudio.transforms.Resample", "version": "0.0.0"}
        if spec["kind"] == "synthesized"
        else None,
        audio_read="soundfile" if spec["kind"] == "synthesized" else None,
        audio_bytes=1034108 if spec["kind"] == "synthesized" else None,
    )


class InventoryTests(unittest.TestCase):
    def test_inventory_lists_the_committed_files_with_the_fixed_sizes(self):
        for name in golden_voice.FIXTURES:
            with self.subTest(fixture=name):
                files = golden_voice.inventory(name)
                self.assertEqual(
                    set(files),
                    {
                        golden_voice.FIXTURES[name]["audio_file"],
                        "mel_input_f16.npy",
                        "decoder_greedy_fp32.npy",
                        "decoder_greedy_f16.npy",
                        "transcript.txt",
                    },
                )
                self.assertEqual(files["mel_input_f16.npy"], 768128)
        self.assertEqual(
            golden_voice.inventory("librispeech-scarlet-letter")["1221-135767-0000.flac"],
            500040,
        )

    def test_inventory_check_passes_on_a_complete_fixture(self):
        with tempfile.TemporaryDirectory() as root:
            fixture_dir = make_fixture_dir(root, "librispeech-scarlet-letter")
            # The hand-written mel is a real .npy of the design's fixed size.
            mel = fixture_dir / "mel_input_f16.npy"
            self.assertEqual(mel.stat().st_size, 768128)
            self.assertEqual(mel.read_bytes()[:6], b"\x93NUMPY")
            golden_voice.check_inventory(str(fixture_dir), "librispeech-scarlet-letter")

    def test_inventory_check_stops_on_a_missing_file(self):
        with tempfile.TemporaryDirectory() as root:
            fixture_dir = make_fixture_dir(root, "librispeech-scarlet-letter")
            (fixture_dir / "transcript.txt").unlink()
            with self.assertRaises(SystemExit) as caught:
                golden_voice.check_inventory(str(fixture_dir), "librispeech-scarlet-letter")
            self.assertIn("transcript.txt", str(caught.exception))

    def test_inventory_check_stops_on_a_wrong_mel_size(self):
        with tempfile.TemporaryDirectory() as root:
            fixture_dir = make_fixture_dir(root, "librispeech-scarlet-letter")
            (fixture_dir / "mel_input_f16.npy").write_bytes(b"\x00" * 100)
            with self.assertRaises(SystemExit) as caught:
                golden_voice.check_inventory(str(fixture_dir), "librispeech-scarlet-letter")
            self.assertIn("mel_input_f16.npy", str(caught.exception))


class HashTableTests(unittest.TestCase):
    def test_sha256_table_hashes_every_committed_file(self):
        with tempfile.TemporaryDirectory() as root:
            fixture_dir = make_fixture_dir(root, "librispeech-scarlet-letter")
            table = golden_voice.sha256_table(str(fixture_dir), "librispeech-scarlet-letter")
            self.assertEqual(set(table), set(golden_voice.inventory("librispeech-scarlet-letter")))
            self.assertEqual(
                table["transcript.txt"],
                hashlib.sha256(b"a transcript\n").hexdigest(),
            )


class DriftTests(unittest.TestCase):
    def test_identical_entries_do_not_stop(self):
        entry = sample_entry()
        golden_voice.assert_no_drift(entry, copy.deepcopy(entry))

    def test_an_altered_hash_stops_and_names_the_file(self):
        recorded = sample_entry()
        regenerated = copy.deepcopy(recorded)
        regenerated["sha256"]["transcript.txt"] = "0" * 64
        with self.assertRaises(SystemExit) as caught:
            golden_voice.assert_no_drift(recorded, regenerated)
        message = str(caught.exception)
        self.assertIn("regeneration changed", message)
        self.assertIn("transcript.txt", message)

    def test_an_altered_figure_stops_and_names_the_figure(self):
        recorded = sample_entry()
        regenerated = copy.deepcopy(recorded)
        regenerated["acceptance"]["exact_matches"] = 4
        with self.assertRaises(SystemExit) as caught:
            golden_voice.assert_no_drift(recorded, regenerated)
        message = str(caught.exception)
        self.assertIn("regeneration changed", message)
        self.assertIn("exact_matches", message)

    def test_an_altered_length_stops_and_names_the_field(self):
        recorded = sample_entry()
        regenerated = copy.deepcopy(recorded)
        regenerated["greedy_fp32_len"] = 7
        with self.assertRaises(SystemExit) as caught:
            golden_voice.assert_no_drift(recorded, regenerated)
        self.assertIn("greedy_fp32_len", str(caught.exception))

    def test_a_missing_field_stops(self):
        recorded = sample_entry()
        regenerated = copy.deepcopy(recorded)
        del regenerated["f16_matches_fp32"]
        with self.assertRaises(SystemExit) as caught:
            golden_voice.assert_no_drift(recorded, regenerated)
        self.assertIn("f16_matches_fp32", str(caught.exception))

    def test_an_unexpected_field_stops(self):
        recorded = sample_entry()
        regenerated = copy.deepcopy(recorded)
        regenerated["surprise"] = True
        with self.assertRaises(SystemExit) as caught:
            golden_voice.assert_no_drift(recorded, regenerated)
        self.assertIn("surprise", str(caught.exception))


class AcceptanceVerdictTests(unittest.TestCase):
    def test_the_verdict_uses_the_designs_names(self):
        verdict = golden_voice.acceptance_verdict(
            "alpha bravo charlie delta echo foxtrot",
            "alpha bravo charlie delta echo foxtrot",
            [11, 22, EOT],
        )
        self.assertEqual(set(verdict), ACCEPTANCE_FIGURES)
        self.assertEqual(verdict["covered_words"], 6)
        self.assertEqual(verdict["uncovered_words"], 0)
        self.assertEqual(verdict["insertions"], 0)
        self.assertTrue(verdict["accepted"])

    def test_a_substitution_still_accepts(self):
        verdict = golden_voice.acceptance_verdict(
            "alpha bravo charlie delta echo foxtrot",
            "alpha bravo wrong delta echo foxtrot",
            [11, EOT],
        )
        self.assertEqual(verdict["substitutions"], 1)
        self.assertEqual(verdict["uncovered_words"], 0)
        self.assertTrue(verdict["closing_matches"])
        self.assertTrue(verdict["accepted"])

    def test_a_decode_without_the_end_token_refuses(self):
        verdict = golden_voice.acceptance_verdict(
            "alpha bravo charlie delta echo foxtrot",
            "alpha bravo charlie delta echo foxtrot",
            [11, 22, 33],
        )
        self.assertEqual(verdict["uncovered_words"], 0)
        self.assertTrue(verdict["closing_matches"])
        self.assertFalse(verdict["accepted"])

    def test_an_uncovered_word_refuses(self):
        verdict = golden_voice.acceptance_verdict(
            "alpha bravo charlie delta echo foxtrot",
            "alpha bravo charlie echo foxtrot",
            [11, EOT],
        )
        self.assertEqual(verdict["uncovered_words"], 1)
        self.assertFalse(verdict["accepted"])

    def test_a_closing_mismatch_refuses(self):
        verdict = golden_voice.acceptance_verdict(
            "alpha bravo charlie delta echo foxtrot",
            "alpha bravo charlie delta echo foxtrot golf",
            [11, EOT],
        )
        self.assertEqual(verdict["uncovered_words"], 0)
        self.assertEqual(verdict["insertions"], 1)
        self.assertFalse(verdict["closing_matches"])
        self.assertFalse(verdict["accepted"])

    def test_an_empty_decode_refuses(self):
        verdict = golden_voice.acceptance_verdict("alpha bravo charlie", "", [])
        self.assertFalse(verdict["accepted"])


class RequestJsonTests(unittest.TestCase):
    def test_the_request_is_the_pinned_five_keys_compact(self):
        request = json.loads(golden_voice.KOKORO_REQUEST_JSON)
        self.assertEqual(
            list(request), ["model", "input", "voice", "response_format", "speed"]
        )
        self.assertEqual(request["model"], "kokoro-fastapi/kokoro")
        self.assertEqual(request["input"], golden_voice.KOKORO_PASSAGE)
        self.assertEqual(request["voice"], "af_heart")
        self.assertEqual(request["response_format"], "wav")
        self.assertEqual(request["speed"], 1.0)
        self.assertEqual(
            golden_voice.KOKORO_REQUEST_JSON,
            json.dumps(request, separators=(",", ":")),
        )


class ProvenanceTests(unittest.TestCase):
    """Once a fixture's commit exists, its entry carries the design's fields."""

    def test_committed_fixtures_carry_the_designs_fields(self):
        provenance_path = CRATE / "golden" / "PROVENANCE.json"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        voice = provenance.get("voice", {})
        voice_dir = CRATE / "golden" / "voice"
        for name in sorted(voice):
            with self.subTest(fixture=name):
                self.assertIn(name, golden_voice.FIXTURES)
                fixture_dir = voice_dir / name
                self.assertTrue(fixture_dir.is_dir())
                entry = voice[name]
                spec = golden_voice.FIXTURES[name]
                expected = set(COMMON_FIELDS)
                expected |= HUMAN_FIELDS if spec["kind"] == "human" else SYNTHESIZED_FIELDS
                self.assertEqual(set(entry), expected)
                self.assertEqual(set(entry["acceptance"]), ACCEPTANCE_FIGURES)
                self.assertEqual(set(entry["sha256"]), set(golden_voice.inventory(name)))
                self.assertEqual(
                    set(entry["devices"]), set(golden_voice.inventory(name))
                )
                self.assertEqual(set(entry["devices"].values()), {"cpu"})
                self.assertTrue(entry["fp32_ends_with_eos"])
                self.assertTrue(entry["acceptance"]["accepted"])
                self.assertEqual(
                    entry["acceptance"]["covered_words"]
                    + entry["acceptance"]["uncovered_words"],
                    entry["acceptance"]["transcript_words"],
                )
                fixture_dir = voice_dir / name
                self.assertEqual(
                    entry["sha256"],
                    golden_voice.sha256_table(str(fixture_dir), name),
                )
                if spec["kind"] == "human":
                    self.assertEqual(
                        entry["audio_sha256"],
                        "3c2a567579ba2887aceba70a639f5ef78fbd75e896c4ee1f1af417697ceb9079",
                    )
                    self.assertEqual(
                        entry["archive_md5"], "32fa31d27d2e1cad72775fee3f4849a9"
                    )
                    self.assertEqual(entry["clip_id"], "1221-135767-0000")
                    self.assertEqual(entry["duration_seconds"], 24.85)
                    self.assertEqual(entry["sample_rate_hz"], 16000)
                else:
                    self.assertEqual(
                        entry["request_json_sha256"],
                        hashlib.sha256(
                            golden_voice.KOKORO_REQUEST_JSON.encode("utf-8")
                        ).hexdigest(),
                    )
                    self.assertEqual(entry["voice"], "af_heart")
                    self.assertEqual(entry["speed"], 1.0)
                    self.assertEqual(entry["model"], "kokoro-fastapi/kokoro")
                    self.assertEqual(entry["model_license"], "Apache-2.0")
                    self.assertEqual(entry["sample_rate_hz"], 24000)
                    self.assertEqual(
                        (fixture_dir / "transcript.txt").read_text(encoding="utf-8"),
                        golden_voice.KOKORO_PASSAGE + "\n",
                    )


if __name__ == "__main__":
    unittest.main()
