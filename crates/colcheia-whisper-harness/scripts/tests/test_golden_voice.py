import ast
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

TIMESTAMPED_FILES = {
    "decoder_timestamped_fp32.npy",
    "decoder_timestamped_segments.json",
    "decoder_timestamped_windows.json",
    "decoder_timestamped_windows_restored.json",
}
WINDOW_ONLY_FILES = {
    "waveform_f32.npy",
    "frontend_logmel_fp32.npy",
    "frontend_logmel_fp64.npy",
}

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
    "timestamped",
    "waveforms",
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


def write_npy(path, shape, descr, itemsize):
    """A little-endian .npy v1.0 file, written by hand (no numpy here)."""
    header = "{'descr': '%s', 'fortran_order': False, 'shape': %s, }" % (
        descr,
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
        handle.write(b"\x00" * (itemsize * elements))


def write_f16_npy(path, shape):
    """A little-endian F16 .npy v1.0 file."""
    write_npy(path, shape, "<f2", 2)


def read_i64_npy(path):
    """The int64 payload of a committed id array, read by hand."""
    raw = Path(path).read_bytes()
    if raw[:6] != b"\x93NUMPY":
        raise AssertionError(f"{path} is not a .npy file")
    header_length = struct.unpack("<H", raw[8:10])[0]
    payload = raw[10 + header_length:]
    if len(payload) % 8:
        raise AssertionError(f"{path} has a partial int64 payload")
    return list(struct.unpack("<%dq" % (len(payload) // 8), payload))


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
    for width in golden_voice.BEAM_COMMITTED_WIDTHS:
        ids_name, score_name = golden_voice.beam_file_names(width)
        (fixture_dir / ids_name).write_bytes(b"beam-ids")
        (fixture_dir / score_name).write_bytes(b"beam-score")
    (fixture_dir / "decoder_timestamped_fp32.npy").write_bytes(b"timestamped-ids")
    (fixture_dir / "decoder_timestamped_segments.json").write_text(
        '{"segments": []}\n', encoding="utf-8"
    )
    (fixture_dir / "decoder_timestamped_windows.json").write_text(
        '{"windows": []}\n', encoding="utf-8"
    )
    (fixture_dir / "decoder_timestamped_windows_restored.json").write_text(
        '{"windows": []}\n', encoding="utf-8"
    )
    if name == golden_voice.WINDOW_FIXTURE:
        write_npy(fixture_dir / "waveform_f32.npy", (1, 96000), "<f4", 4)
        write_npy(fixture_dir / "frontend_logmel_fp32.npy", (1, 128, 3000), "<f4", 4)
        write_npy(fixture_dir / "frontend_logmel_fp64.npy", (1, 128, 3000), "<f8", 8)
    (fixture_dir / "transcript.txt").write_text("a transcript\n", encoding="utf-8")
    return fixture_dir


def sample_timestamped(name="librispeech-scarlet-letter"):
    """A plausible timestamped provenance section for a fabricated entry."""
    windowing = golden_voice.WINDOWING_INPUTS[name]
    return {
        "prompt": [50258, 50259, 50360],
        "max_positions": 448,
        "generated_length": 6,
        "stop_reason": "eos",
        "ids_file": "decoder_timestamped_fp32.npy",
        "segments_file": "decoder_timestamped_segments.json",
        "windows": {
            "max_seconds": 30,
            "count": 1,
            "chunk_list": {
                "path": "crates/colcheia-speech-windowing/golden/chunks/human-clip.txt",
                "sha256": "1" * 64,
            },
            "input": {
                "path": "crates/colcheia-speech-windowing/golden/inputs/human-clip.f32",
                "sha256": windowing["sha256"],
                "samples": windowing["samples"],
            },
            "entries": [
                {
                    "index": 0,
                    "chunks": [[3328, 397600]],
                    "audio_length_samples": 394272,
                    "generated_length": 6,
                    "stop_reason": "eos",
                }
            ],
        },
        "restored_file": "decoder_timestamped_windows_restored.json",
        "images": {
            "reference": {
                "digest": "sha256:" + "2" * 64,
                "transformers": "4.57.3",
                "torch": "0.0.0",
                "numpy": "0.0.0",
            },
            "baseline": {
                "digest": golden_voice.BASELINE_IMAGE_DIGEST,
                "name": "faster-whisper",
                "version": "1.2.1",
                "pin": golden_voice.BASELINE_LIBRARY["pin"],
                "sources": dict(golden_voice.BASELINE_SOURCES),
            },
        },
    }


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
    windowing = golden_voice.WINDOWING_INPUTS[name]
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
        timestamped=sample_timestamped(name),
        waveforms={
            "voice_pipeline_samples": windowing["samples"],
            "library_samples": windowing["samples"],
            "bitwise_equal": True,
            "library_sha256": windowing["sha256"],
        },
    )


class InventoryTests(unittest.TestCase):
    def test_inventory_lists_the_committed_files_with_the_fixed_sizes(self):
        for name in golden_voice.FIXTURES:
            with self.subTest(fixture=name):
                files = golden_voice.inventory(name)
                expected = {
                    golden_voice.FIXTURES[name]["audio_file"],
                    "mel_input_f16.npy",
                    "decoder_greedy_fp32.npy",
                    "decoder_greedy_f16.npy",
                    "transcript.txt",
                }
                for width in golden_voice.BEAM_COMMITTED_WIDTHS:
                    expected.update(golden_voice.beam_file_names(width))
                expected |= TIMESTAMPED_FILES
                if name == golden_voice.WINDOW_FIXTURE:
                    expected |= WINDOW_ONLY_FILES
                self.assertEqual(set(files), expected)
                # 9 base files + the four timestamped files, and the window
                # set's three short-frontend inputs on top.
                self.assertEqual(len(files), 16 if name == golden_voice.WINDOW_FIXTURE else 13)
                self.assertEqual(files["mel_input_f16.npy"], 768128)
        self.assertEqual(
            golden_voice.inventory("librispeech-scarlet-letter")["1221-135767-0000.flac"],
            500040,
        )
        window = golden_voice.inventory(golden_voice.WINDOW_FIXTURE)
        self.assertEqual(window["waveform_f32.npy"], 384128)
        self.assertEqual(window["frontend_logmel_fp32.npy"], 1536128)
        self.assertEqual(window["frontend_logmel_fp64.npy"], 3072128)

    def test_inventory_check_passes_on_a_complete_fixture(self):
        for name in golden_voice.FIXTURES:
            with self.subTest(fixture=name):
                with tempfile.TemporaryDirectory() as root:
                    fixture_dir = make_fixture_dir(root, name)
                    # The hand-written mel is a real .npy of the design's
                    # fixed size, and so are the window set's arrays.
                    mel = fixture_dir / "mel_input_f16.npy"
                    self.assertEqual(mel.stat().st_size, 768128)
                    self.assertEqual(mel.read_bytes()[:6], b"\x93NUMPY")
                    golden_voice.check_inventory(str(fixture_dir), name)

    def test_the_restored_times_file_may_be_missing_until_it_is_produced(self):
        with tempfile.TemporaryDirectory() as root:
            fixture_dir = make_fixture_dir(root, "librispeech-scarlet-letter")
            restored = fixture_dir / "decoder_timestamped_windows_restored.json"
            restored.unlink()
            with self.assertRaises(SystemExit) as caught:
                golden_voice.check_inventory(str(fixture_dir), "librispeech-scarlet-letter")
            self.assertIn("decoder_timestamped_windows_restored.json", str(caught.exception))
            golden_voice.check_inventory(
                str(fixture_dir),
                "librispeech-scarlet-letter",
                allow_missing=("decoder_timestamped_windows_restored.json",),
            )
            table = golden_voice.sha256_table(
                str(fixture_dir),
                "librispeech-scarlet-letter",
                allow_missing=("decoder_timestamped_windows_restored.json",),
            )
            self.assertNotIn("decoder_timestamped_windows_restored.json", table)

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

    def test_an_altered_timestamped_figure_stops_and_names_it(self):
        recorded = sample_entry()
        regenerated = copy.deepcopy(recorded)
        regenerated["timestamped"]["windows"]["entries"][0]["stop_reason"] = "max_length"
        with self.assertRaises(SystemExit) as caught:
            golden_voice.assert_no_drift(recorded, regenerated)
        message = str(caught.exception)
        self.assertIn("regeneration changed", message)
        self.assertIn("timestamped.windows.entries", message)

    def test_a_missing_timestamped_section_stops(self):
        recorded = sample_entry()
        regenerated = copy.deepcopy(recorded)
        del regenerated["timestamped"]
        with self.assertRaises(SystemExit) as caught:
            golden_voice.assert_no_drift(recorded, regenerated)
        self.assertIn("timestamped", str(caught.exception))

    def test_an_unexpected_timestamped_field_stops(self):
        recorded = sample_entry()
        regenerated = copy.deepcopy(recorded)
        regenerated["timestamped"]["surprise"] = True
        with self.assertRaises(SystemExit) as caught:
            golden_voice.assert_no_drift(recorded, regenerated)
        self.assertIn("timestamped.surprise", str(caught.exception))

    def test_an_altered_waveform_fact_stops(self):
        recorded = sample_entry()
        regenerated = copy.deepcopy(recorded)
        regenerated["waveforms"]["bitwise_equal"] = False
        with self.assertRaises(SystemExit) as caught:
            golden_voice.assert_no_drift(recorded, regenerated)
        self.assertIn("waveforms.bitwise_equal", str(caught.exception))


class WindowingRecordParserTests(unittest.TestCase):
    """The windowing goldens' two text records, read without numpy."""

    def test_chunk_list_reads_the_sample_pairs(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "chunks.txt"
            path.write_text("3328 397600\n", encoding="utf-8")
            self.assertEqual(golden_voice.read_chunk_list(str(path)), [(3328, 397600)])
            path.write_text("3328 396544\n449280 843200\n", encoding="utf-8")
            self.assertEqual(
                golden_voice.read_chunk_list(str(path)),
                [(3328, 396544), (449280, 843200)],
            )
            path.write_text("", encoding="utf-8")
            self.assertEqual(golden_voice.read_chunk_list(str(path)), [])

    def test_window_records_read_the_columns_and_the_listed_segments(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "windows.txt"
            path.write_text(
                "# audio_length_samples offset_seconds duration_seconds segments\n"
                "394272 0.0 24.642 3328:397600\n"
                "393920 24.576 24.62 -\n"
                "100 0.0 0.006 0:50,60:100\n",
                encoding="utf-8",
            )
            windows = golden_voice.read_window_records(str(path))
        self.assertEqual(len(windows), 3)
        self.assertEqual(windows[0]["audio_length_samples"], 394272)
        self.assertEqual(windows[0]["offset_seconds"], 0.0)
        self.assertEqual(windows[0]["duration_seconds"], 24.642)
        self.assertEqual(windows[0]["segments"], [(3328, 397600)])
        self.assertEqual(windows[1]["segments"], [])
        self.assertEqual(windows[2]["segments"], [(0, 50), (60, 100)])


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
                if "window" in spec:
                    expected.add("window")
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
                self.assertEqual(entry["audio_sha256"], spec["audio_sha256"])
                self.assertEqual(entry["sample_rate_hz"], spec["sample_rate_hz"])
                self.assertEqual(entry["source_url"], spec["source_url"])
                self.assertEqual(entry["license_url"], spec["license_url"])
                self.assertEqual(entry["license_sentence"], spec["license_sentence"])
                self.assertEqual(entry["license_read"], spec["license_read"])
                if "window" in spec:
                    self.assertEqual(set(entry["window"]), set(spec["window"]))
                    for field, value in spec["window"].items():
                        self.assertEqual(entry["window"][field], value)
                else:
                    self.assertNotIn("window", entry)
                if spec["kind"] == "human":
                    self.assertEqual(entry["archive_md5"], spec["archive_md5"])
                    self.assertEqual(entry["clip_id"], spec["clip_id"])
                    self.assertEqual(entry["duration_seconds"], spec["duration_seconds"])
                else:
                    self.assertEqual(
                        entry["request_json_sha256"],
                        hashlib.sha256(
                            spec["request_json"].encode("utf-8")
                        ).hexdigest(),
                    )
                    self.assertEqual(entry["voice"], spec["voice"])
                    self.assertEqual(entry["speed"], spec["speed"])
                    self.assertEqual(entry["model"], spec["model"])
                    self.assertEqual(entry["model_card_url"], spec["model_card_url"])
                    self.assertEqual(entry["model_license"], spec["model_license"])
                    self.assertEqual(
                        (fixture_dir / "transcript.txt").read_text(encoding="utf-8"),
                        golden_voice.KOKORO_PASSAGE + "\n",
                    )


class TimestampedRecordTests(unittest.TestCase):
    """The committed timestamped references and their records, per set.

    Every committed file's exact bytes are held by the provenance's hash
    table; these checks read the records' own contents and hold them to the
    shape the next sub-tests read.
    """

    def test_every_set_carries_the_timestamped_references_and_its_records(self):
        provenance = json.loads(
            (CRATE / "golden" / "PROVENANCE.json").read_text(encoding="utf-8")
        )
        voice = provenance.get("voice", {})
        for name in sorted(voice):
            if name not in golden_voice.FIXTURES:
                continue
            with self.subTest(fixture=name):
                fixture_dir = CRATE / "golden" / "voice" / name
                section = voice[name]["timestamped"]
                self.assertEqual(section["prompt"], golden_voice.TIMESTAMPED_PROMPT)
                self.assertEqual(section["max_positions"], 448)
                self.assertEqual(section["ids_file"], "decoder_timestamped_fp32.npy")
                self.assertEqual(section["segments_file"], "decoder_timestamped_segments.json")

                ids = read_i64_npy(fixture_dir / "decoder_timestamped_fp32.npy")
                self.assertEqual(len(ids), section["generated_length"])
                self.assertLessEqual(len(ids) + 3, section["max_positions"])

                segments = json.loads(
                    (fixture_dir / "decoder_timestamped_segments.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(segments["fixture"], name)
                self.assertEqual(segments["prompt"], section["prompt"])
                self.assertEqual(segments["max_positions"], section["max_positions"])
                self.assertEqual(segments["generated_length"], len(ids))
                self.assertEqual(segments["stop_reason"], section["stop_reason"])
                self.assertIn(segments["stop_reason"], {"eos", "max_length", "other"})
                self.assertTrue(segments["segments"])
                for segment in segments["segments"]:
                    self.assertLessEqual(segment["start"], segment["end"])
                    self.assertTrue(segment["tokens"])
                    # The segment's tokens open on its timestamp token; its
                    # text is built with special tokens skipped.
                    self.assertGreaterEqual(segment["tokens"][0], 50258)
                    self.assertNotIn("<|", segment["text"])

                windows = json.loads(
                    (fixture_dir / "decoder_timestamped_windows.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(windows["fixture"], name)
                self.assertEqual(windows["window_max_seconds"], golden_voice.WINDOW_MAX_SECONDS)
                self.assertEqual(windows["prompt"], section["prompt"])
                self.assertEqual(
                    windows["chunk_list"]["sha256"],
                    section["windows"]["chunk_list"]["sha256"],
                )
                self.assertEqual(
                    windows["input"]["sha256"], section["windows"]["input"]["sha256"]
                )
                self.assertEqual(
                    windows["input"]["sha256"],
                    golden_voice.WINDOWING_INPUTS[name]["sha256"],
                )
                self.assertEqual(
                    windows["input"]["samples"], golden_voice.WINDOWING_INPUTS[name]["samples"]
                )
                self.assertEqual(len(windows["windows"]), section["windows"]["count"])
                self.assertGreaterEqual(len(windows["windows"]), 1)
                for index, window in enumerate(windows["windows"]):
                    recorded = section["windows"]["entries"][index]
                    self.assertEqual(window["index"], index)
                    self.assertEqual(recorded["index"], index)
                    self.assertEqual(recorded["chunks"], window["chunks"])
                    self.assertEqual(
                        sum(end - start for start, end in window["chunks"]),
                        window["audio_length_samples"],
                    )
                    self.assertEqual(len(window["ids"]), window["generated_length"])
                    self.assertEqual(window["generated_length"], recorded["generated_length"])
                    self.assertEqual(window["stop_reason"], recorded["stop_reason"])
                    self.assertEqual(
                        recorded["audio_length_samples"], window["audio_length_samples"]
                    )
                    self.assertIn(window["stop_reason"], {"eos", "max_length", "other"})
                    limit = window["audio_length_samples"] / 16000.0
                    for segment in window["segments"]:
                        self.assertLessEqual(segment["start"], segment["end"])
                        self.assertLessEqual(segment["end"], limit + 1e-9)
                        self.assertTrue(segment["tokens"])

                restored = json.loads(
                    (
                        fixture_dir / "decoder_timestamped_windows_restored.json"
                    ).read_text(encoding="utf-8")
                )
                self.assertEqual(restored["fixture"], name)
                self.assertEqual(restored["sampling_rate"], 16000)
                self.assertEqual(
                    restored["library"]["version"], golden_voice.BASELINE_LIBRARY["version"]
                )
                self.assertEqual(
                    restored["library"]["sources"], dict(golden_voice.BASELINE_SOURCES)
                )
                self.assertEqual(len(restored["windows"]), len(windows["windows"]))
                for index, window in enumerate(restored["windows"]):
                    self.assertEqual(window["index"], index)
                    paired = windows["windows"][index]["segments"]
                    self.assertEqual(len(window["segments"]), len(paired))
                    zero_offset = bool(windows["windows"][index]["chunks"]) and (
                        windows["windows"][index]["chunks"][0][0] == 0
                    )
                    for restored_segment, segment in zip(window["segments"], paired):
                        self.assertLessEqual(restored_segment["start"], restored_segment["end"])
                        self.assertGreaterEqual(restored_segment["start"], 0.0)
                        # The library rounds to two decimals.
                        self.assertEqual(round(restored_segment["start"], 2), restored_segment["start"])
                        self.assertEqual(round(restored_segment["end"], 2), restored_segment["end"])
                        self.assertEqual(restored_segment["text"], segment["text"])
                        if zero_offset:
                            # Nothing was dropped before this window's chunks,
                            # so recording time is the window time rounded.
                            self.assertEqual(
                                restored_segment["start"], round(segment["start"], 2)
                            )


class WindowTests(unittest.TestCase):
    def test_table_window_is_a_real_cut(self):
        windows = 0
        for name, spec in golden_voice.FIXTURES.items():
            if "window" not in spec:
                continue
            windows += 1
            with self.subTest(fixture=name):
                window = spec["window"]
                self.assertEqual(
                    set(window), {"parent", "start_seconds", "end_seconds", "change"}
                )
                parent_name = window["parent"]
                self.assertIn(parent_name, golden_voice.FIXTURES)
                parent = golden_voice.FIXTURES[parent_name]
                self.assertNotIn("window", parent)
                self.assertGreaterEqual(window["start_seconds"], 0)
                self.assertGreater(window["end_seconds"], window["start_seconds"])
                self.assertLessEqual(window["end_seconds"], parent["duration_seconds"])
                self.assertEqual(
                    spec["duration_seconds"],
                    window["end_seconds"] - window["start_seconds"],
                )
                self.assertEqual(spec["sample_rate_hz"], parent["sample_rate_hz"])
                self.assertEqual(spec["clip_id"], parent["clip_id"])
                self.assertEqual(spec["archive_md5"], parent["archive_md5"])
                self.assertTrue(window["change"].strip())
        self.assertGreaterEqual(windows, 1)

    def test_committed_window_transcript_is_a_contiguous_parent_span(self):
        voice_dir = CRATE / "golden" / "voice"
        for name, spec in golden_voice.FIXTURES.items():
            if "window" not in spec:
                continue
            with self.subTest(fixture=name):
                parent_text = (
                    voice_dir / spec["window"]["parent"] / "transcript.txt"
                ).read_text(encoding="utf-8")
                raw = (voice_dir / name / "transcript.txt").read_text(encoding="utf-8")
                self.assertTrue(raw.endswith("\n"))
                self.assertEqual(len(raw.splitlines()), 1)
                line = raw[:-1]
                self.assertEqual(line, line.upper())
                self.assertIn(f" {line} ", f" {parent_text.strip()} ")

    def test_an_altered_window_block_stops(self):
        recorded = sample_entry("librispeech-scarlet-letter-window")
        regenerated = copy.deepcopy(recorded)
        regenerated["window"]["end_seconds"] = 13
        with self.assertRaises(SystemExit) as caught:
            golden_voice.assert_no_drift(recorded, regenerated)
        self.assertIn("window", str(caught.exception))

    def test_an_unexpected_window_block_stops(self):
        recorded = sample_entry()
        regenerated = copy.deepcopy(recorded)
        regenerated["window"] = {
            "parent": "librispeech-scarlet-letter",
            "start_seconds": 0,
            "end_seconds": 6,
            "change": "cut",
        }
        with self.assertRaises(SystemExit) as caught:
            golden_voice.assert_no_drift(recorded, regenerated)
        self.assertIn("window", str(caught.exception))


class ProvenanceWriterTests(unittest.TestCase):
    def test_write_provenance_writes_the_sorted_form(self):
        payload = {
            "voice": {"second": {"5": 1, "2": 2}, "first": 3},
            "beam": {"input": {"5": 1, "2": 2}},
            "config_sha256": "abc",
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "PROVENANCE.json"
            golden_voice.write_provenance(str(path), payload)
            raw = path.read_text(encoding="utf-8")
            self.assertEqual(raw, json.dumps(payload, indent=2, sort_keys=True) + "\n")
            self.assertEqual(json.loads(raw), payload)

    def test_committed_record_reads_as_its_own_sorted_form(self):
        raw = (CRATE / "golden" / "PROVENANCE.json").read_text(encoding="utf-8")
        self.assertEqual(raw, json.dumps(json.loads(raw), indent=2, sort_keys=True) + "\n")

    def test_make_golden_routes_every_golden_record_write_through_one_writer(self):
        source = (SCRIPTS / "make_golden.py").read_text(encoding="utf-8")
        self.assertEqual(source.count("golden_voice.write_provenance(provenance_path,"), 4)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "open" and len(node.args) >= 2:
                    mode = node.args[1]
                    is_write = (
                        isinstance(mode, ast.Constant)
                        and isinstance(mode.value, str)
                        and any(flag in mode.value for flag in ("w", "a", "x", "+"))
                    )
                    if is_write:
                        self.assertNotEqual(
                            ast.dump(node.args[0]),
                            ast.dump(ast.Name(id="provenance_path", ctx=ast.Load())),
                        )


if __name__ == "__main__":
    unittest.main()
