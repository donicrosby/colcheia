"""The voice fixtures' pure parts: inventory, hashes, acceptance, provenance.

Standard library only, so the host tests load it as they load ``voice_text.py``.
``make_golden.py`` supplies what needs torch (the waveform read, the resample,
the frontend mel, the encoder runs and the greedy decodes); everything here is
rebuildable from the committed code and files.

The licence facts are constants here — what was read on the named pages, with
the date each was read — so a fixture's provenance entry is rebuilt from the
committed code on every regeneration and asserted against the recorded entry.
"""

import hashlib
import json
import os

import voice_text

EOT_ID = 50257

# The beam reference widths whose arrays are committed; the generator takes
# the width as a caller argument and these are its default.
BEAM_COMMITTED_WIDTHS = (5, 2)


def beam_file_names(width):
    """One width's committed beam reference files, ids then score."""
    return (f"decoder_beam_w{width}_fp32.npy", f"decoder_beam_w{width}_score_fp32.npy")

# 128 mel bins x 3000 frames x 2 bytes (F16) + the 128-byte .npy header.
MEL_NPY_SIZE = 768128

MEL_FILE = "mel_input_f16.npy"
GREEDY_FP32_FILE = "decoder_greedy_fp32.npy"
GREEDY_F16_FILE = "decoder_greedy_f16.npy"
TRANSCRIPT_FILE = "transcript.txt"

# The synthesized fixture's request, exactly as sent: five keys in this order,
# serialized compact. The audio made from it is an input (two calls with one
# request gave different bytes), so the request's sha256 is recorded and the
# audio is never re-synthesized.
KOKORO_PASSAGE = (
    "It is a truth universally acknowledged, that a single man in possession "
    "of a good fortune, must be in want of a wife. However little known the "
    "feelings or views of such a man may be on his first entering a "
    "neighbourhood, this truth is so well fixed in the minds of the "
    "surrounding families, that he is considered as the rightful property of "
    "some one or other of their daughters."
)
KOKORO_REQUEST_JSON = json.dumps(
    {
        "model": "kokoro-fastapi/kokoro",
        "input": KOKORO_PASSAGE,
        "voice": "af_heart",
        "response_format": "wav",
        "speed": 1.0,
    },
    separators=(",", ":"),
)

# What was read on the licence pages, each with the date it was read. The
# sentences are quoted as read; the dates are the reads for this fixture set.
LIBRISPEECH = {
    "kind": "human",
    "audio_file": "1221-135767-0000.flac",
    "audio_size": 500040,
    "audio_sha256": "3c2a567579ba2887aceba70a639f5ef78fbd75e896c4ee1f1af417697ceb9079",
    "source_url": "https://openslr.org/12",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "license_sentence": "License: CC BY 4.0",
    "license_read": "2026-12-09",
    "attribution": (
        "You must give appropriate credit, provide a link to the license, and "
        "indicate if changes were made"
    ),
    "librivox_public_domain_sentence": (
        "All texts in the LibriVox project are in the Public Domain. All "
        "LibriVox recordings will also be in the Public Domain."
    ),
    "librivox_us_limit_sentence": (
        "our files are free and public domain in the USA, but not necessarily "
        "everywhere in the world"
    ),
    "archive_md5": "32fa31d27d2e1cad72775fee3f4849a9",
    "clip_id": "1221-135767-0000",
    "duration_seconds": 24.85,
    "sample_rate_hz": 16000,
}

KOKORO = {
    "kind": "synthesized",
    "audio_file": "speech.wav",
    "source_url": "https://huggingface.co/hexgrad/Kokoro-82M",
    "model": "kokoro-fastapi/kokoro",
    "model_card_url": "https://huggingface.co/hexgrad/Kokoro-82M",
    "model_license": "Apache-2.0",
    "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
    "license_sentence": "license: apache-2.0",
    "license_read": "2026-12-09",
    "attribution": (
        "You must give any other recipients of the Work or Derivative Works "
        "a copy of this License; You must retain, in the Source form of any "
        "Derivative Works that You distribute, all copyright, patent, "
        "trademark, and attribution notices from the Source form of the Work"
    ),
    "voice": "af_heart",
    "speed": 1.0,
    "request_json": KOKORO_REQUEST_JSON,
    "sample_rate_hz": 24000,
    # Pinned when the audio was made (2026-12-09): the service image's digest
    # resolved at generation and the audio's sha256.
    "service_image_digest": "ghcr.io/remsky/kokoro-fastapi-cpu@sha256:f54c5960c2b9387f6349080a9944f8bc7e8cdb98a4ef9238cb0b0f9ff9795f44",
    "audio_sha256": "c487919cc88cfa5973a8c9e55d7c813b5c0ab21aa34ec833844ed35ce2e68478",
}

# Seconds 6 to 12 of the human clip above: a window on which the reference's
# beam decode differs from its greedy decode. The corpus and licence facts are
# the parent clip's; the audio is an input cut once from the parent's committed
# FLAC, with the change indicated as the licence asks.
LIBRISPEECH_WINDOW = {
    "kind": LIBRISPEECH["kind"],
    "audio_file": "1221-135767-0000-6s-12s.flac",
    "audio_size": 116163,
    "audio_sha256": "1bc8816f9b4f73c3c915193280f3905590cc01a20393924a37553d4057e17bbe",
    "source_url": LIBRISPEECH["source_url"],
    "license_url": LIBRISPEECH["license_url"],
    "license_sentence": LIBRISPEECH["license_sentence"],
    "license_read": LIBRISPEECH["license_read"],
    "attribution": LIBRISPEECH["attribution"],
    "librivox_public_domain_sentence": LIBRISPEECH["librivox_public_domain_sentence"],
    "librivox_us_limit_sentence": LIBRISPEECH["librivox_us_limit_sentence"],
    "archive_md5": LIBRISPEECH["archive_md5"],
    "clip_id": LIBRISPEECH["clip_id"],
    "duration_seconds": 6,
    "sample_rate_hz": 16000,
    "window": {
        "parent": "librispeech-scarlet-letter",
        "start_seconds": 6,
        "end_seconds": 12,
        "change": (
            "Audio cut from seconds 6 to 12 of the parent fixture "
            "librispeech-scarlet-letter (1221-135767-0000.flac); nothing else "
            "was changed."
        ),
    },
}

FIXTURES = {
    "librispeech-scarlet-letter": LIBRISPEECH,
    "kokoro-pride-and-prejudice": KOKORO,
    "librispeech-scarlet-letter-window": LIBRISPEECH_WINDOW,
}


def write_provenance(path, provenance):
    """The one writer of ``golden/PROVENANCE.json``: keys sorted, final newline.

    Every command of ``make_golden.py`` writes the golden record through here,
    so its key order never depends on which command wrote it last.
    """
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2, sort_keys=True)
        handle.write("\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(name):
    """The files one fixture commits, with the byte sizes the design fixes.

    A size of ``None`` means the design fixes no size for that file (the id
    arrays and the transcript vary; the synthesized audio is an input whose
    size is recorded, not fixed).
    """
    spec = FIXTURES[name]
    files = {
        spec["audio_file"]: spec.get("audio_size"),
        MEL_FILE: MEL_NPY_SIZE,
        GREEDY_FP32_FILE: None,
        GREEDY_F16_FILE: None,
        TRANSCRIPT_FILE: None,
    }
    for width in BEAM_COMMITTED_WIDTHS:
        for filename in beam_file_names(width):
            files[filename] = None
    return files


def check_inventory(fixture_dir, name):
    """Stop unless every committed file of the fixture is present at its size."""
    problems = []
    for filename, size in inventory(name).items():
        path = os.path.join(fixture_dir, filename)
        if not os.path.isfile(path):
            problems.append(f"missing {filename}")
        elif size is not None and os.path.getsize(path) != size:
            problems.append(
                f"{filename} is {os.path.getsize(path)} bytes, expected {size}"
            )
    if problems:
        raise SystemExit("voice fixture inventory: " + "; ".join(problems))


def sha256_table(fixture_dir, name):
    """The sha256 of every committed file of the fixture, by file name."""
    return {
        filename: sha256_file(os.path.join(fixture_dir, filename))
        for filename in inventory(name)
    }


def fp32_ends_with_eos(fp32_ids):
    """The fp32 reference decode ends with the end token by itself."""
    return bool(fp32_ids) and fp32_ids[-1] == EOT_ID


def acceptance_verdict(transcript, decoded_text, fp32_ids):
    """The fixture's acceptance figures under the design's names.

    ``covered`` is recorded as ``covered_words`` and ``uncovered`` as
    ``uncovered_words``, with ``insertions`` beside them; ``accepted`` is true
    only when the coverage rule accepts and the fp32 decode's last id is the
    end token.
    """
    result = voice_text.coverage_alignment(transcript, decoded_text)
    return {
        "transcript_words": result["transcript_words"],
        "decode_words": result["decode_words"],
        "covered_words": result["covered"],
        "uncovered_words": result["uncovered"],
        "substitutions": result["substitutions"],
        "exact_matches": result["exact_matches"],
        "insertions": result["insertions"],
        "closing_matches": result["closing_matches"],
        "accepted": result["accepted"] and fp32_ends_with_eos(fp32_ids),
    }


def assert_no_drift(recorded, regenerated):
    """Stop, naming the field that drifted, in make_golden.py's discipline.

    A fixture that fails the comparison is not named: the message names the
    drifted field — a committed file's hash or a recorded figure — never the
    fixture.
    """
    for key, old in recorded.items():
        if key not in regenerated:
            raise SystemExit(f"regeneration changed {key}: missing in the regenerated entry")
        new = regenerated[key]
        if key == "sha256":
            for filename, old_hash in old.items():
                new_hash = new.get(filename)
                if new_hash != old_hash:
                    raise SystemExit(
                        f"regeneration changed {filename}: {new_hash} != {old_hash}"
                    )
            for filename in new:
                if filename not in old:
                    raise SystemExit(f"regeneration changed {filename}: unexpected new hash")
        elif key == "acceptance":
            for figure, old_value in old.items():
                new_value = new.get(figure)
                if new_value != old_value:
                    raise SystemExit(
                        f"regeneration changed {figure}: {new_value!r} != {old_value!r}"
                    )
        elif new != old:
            raise SystemExit(f"regeneration changed {key}: {new!r} != {old!r}")
    for key in regenerated:
        if key not in recorded:
            raise SystemExit(f"regeneration changed {key}: unexpected new field")


def fixture_entry(name, *, sha256, devices, greedy_fp32_len, greedy_f16_len,
                  f16_matches_fp32, fp32_eos, acceptance, resample=None,
                  audio_read=None, audio_bytes=None):
    """Assemble one fixture's provenance ``voice`` entry.

    Every field is rebuilt from the committed code and files: the licence
    facts are the constants above, the hashes and figures are recomputed by
    the caller, and the resample method and version come from the run that
    made the mel (``None`` for the human fixture, whose audio is already at
    16000 Hz).
    """
    spec = FIXTURES[name]
    audio_file = spec["audio_file"]
    if spec.get("audio_sha256") is not None and sha256[audio_file] != spec["audio_sha256"]:
        raise SystemExit(
            f"{audio_file} sha256 {sha256[audio_file]} != the recorded input "
            f"{spec['audio_sha256']}"
        )
    entry = {
        "kind": spec["kind"],
        "audio_file": audio_file,
        "audio_sha256": sha256[audio_file],
        "source_url": spec["source_url"],
        "license_url": spec["license_url"],
        "license_sentence": spec["license_sentence"],
        "license_read": spec["license_read"],
        "attribution": spec["attribution"],
        "sample_rate_hz": spec["sample_rate_hz"],
        "sha256": sha256,
        "devices": devices,
        "greedy_fp32_len": greedy_fp32_len,
        "greedy_f16_len": greedy_f16_len,
        "fp32_ends_with_eos": fp32_eos,
        "f16_matches_fp32": f16_matches_fp32,
        "acceptance": acceptance,
    }
    if spec["kind"] == "human":
        entry.update(
            {
                "librivox_public_domain_sentence": spec["librivox_public_domain_sentence"],
                "librivox_us_limit_sentence": spec["librivox_us_limit_sentence"],
                "archive_md5": spec["archive_md5"],
                "clip_id": spec["clip_id"],
                "duration_seconds": spec["duration_seconds"],
            }
        )
    else:
        if spec.get("service_image_digest") is None:
            raise SystemExit(
                "the synthesized fixture's service image digest is not pinned"
            )
        entry.update(
            {
                "model": spec["model"],
                "model_card_url": spec["model_card_url"],
                "model_license": spec["model_license"],
                "service_image_digest": spec["service_image_digest"],
                "voice": spec["voice"],
                "speed": spec["speed"],
                "request_json_sha256": hashlib.sha256(
                    spec["request_json"].encode("utf-8")
                ).hexdigest(),
                "resample_method": resample["method"],
                "resample_version": resample["version"],
                "audio_read": audio_read,
                "audio_bytes": audio_bytes,
            }
        )
    if "window" in spec:
        entry["window"] = dict(spec["window"])
    return entry
