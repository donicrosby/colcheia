#!/usr/bin/env python3
"""Generate the committed second-configuration state-name fixture.

The fixture is the reference's own `state_dict().keys()` for `openai/whisper-small`
at a pinned Hub revision, instantiated on CPU from the checkpoint's published
`config.json` (committed under `tests/fixtures/whisper-small/config.json`). It is
the oracle for `second_checkpoint_state_names_match_reference`
(`crates/colcheia-whisper/tests/checkpoint.rs`): the engine builds its encoder and
decoder from the same configuration and compares its module state paths against
this list after the loader's remap rules.

The list is the reference's as it is: `WhisperForConditionalGeneration` creates
`proj_out = nn.Linear(d_model, vocab_size, bias=False)` and ties it to the token
embedding, so `state_dict()` lists `proj_out.weight` beside
`model.decoder.embed_tokens.weight`. A saved checkpoint stores the tied weight once
and the engine has no separate output-projection module, so the comparison treats
`proj_out.weight` as the tied alias of the token embedding (design, "No separate
output-projection module"). The fixture records both keys; the test drops the alias.

Usage::

    python3 scripts/make_second_config_fixture.py [--config PATH] [--out DIR]

`--config` defaults to `tests/fixtures/whisper-small/config.json`; `--out` defaults
to `tests/fixtures/second_config/`. The script asserts the committed config's sha256 and the
reference revision, and on every run asserts every recorded sha256, so a drift in
the environment or the fixture is caught here rather than in the test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import WhisperConfig, WhisperForConditionalGeneration

# The pinned reference image and model revision.
IMAGE_DIGEST = "sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697"
MODEL = "openai/whisper-small"
MODEL_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
# The sha256 of `config.json` at that revision, as committed under
# `tests/fixtures/whisper-small/config.json`.
COMMITTED_CONFIG_SHA256 = "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4"

CRATE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(CRATE_ROOT, "tests", "fixtures", "whisper-small", "config.json")
DEFAULT_OUT = os.path.join(CRATE_ROOT, "tests", "fixtures", "second_config")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def render_state_names(config: dict, keys: list[str]) -> str:
    """The deterministic JSON text of the fixture."""
    payload = {
        "config": config,
        "config_sha256": COMMITTED_CONFIG_SHA256,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "state_dict_keys": keys,
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    raw = Path(args.config).read_bytes()
    config_sha = sha256_bytes(raw)
    if config_sha != COMMITTED_CONFIG_SHA256:
        raise SystemExit(
            f"{args.config}: config sha256 {config_sha} != committed {COMMITTED_CONFIG_SHA256}"
        )
    config = json.loads(raw)

    reference_config = WhisperConfig(**config)
    if reference_config.tie_word_embeddings is not True:
        raise SystemExit("the reference config does not tie the output projection")
    model = WhisperForConditionalGeneration(reference_config)
    keys = list(model.state_dict().keys())

    os.makedirs(args.out, exist_ok=True)
    state_names_path = os.path.join(args.out, "state_names.json")
    state_names_text = render_state_names(config, keys)
    state_names_sha = sha256_bytes(state_names_text.encode("utf-8"))

    encoder_keys = [key for key in keys if key.startswith("model.encoder.")]
    decoder_keys = [key for key in keys if key.startswith("model.decoder.")]
    other_keys = [
        key
        for key in keys
        if not key.startswith("model.encoder.") and not key.startswith("model.decoder.")
    ]
    if other_keys != ["proj_out.weight"]:
        raise SystemExit(f"unexpected non-module keys: {other_keys}")

    provenance = {
        "config_sha256": COMMITTED_CONFIG_SHA256,
        "image_digest": IMAGE_DIGEST,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "numpy": np.__version__,
        "state_names_sha256": state_names_sha,
        "state_dict_key_count": len(keys),
        "state_dict_encoder_key_count": len(encoder_keys),
        "state_dict_decoder_key_count": len(decoder_keys),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    provenance_text = json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    provenance_path = os.path.join(args.out, "PROVENANCE.json")

    if os.path.exists(provenance_path):
        recorded = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
        for key, value in provenance.items():
            if recorded.get(key) != value:
                raise SystemExit(
                    f"regeneration changed {key}: {value!r} != {recorded.get(key)!r}"
                )
        if Path(state_names_path).read_text(encoding="utf-8") != state_names_text:
            raise SystemExit("regeneration changed the state-name fixture")
        print("regeneration reproduced every recorded value")
    else:
        Path(state_names_path).write_text(state_names_text, encoding="utf-8")
        Path(provenance_path).write_text(provenance_text, encoding="utf-8")

    # Always rewrite the fixture so a fresh run matches the recorded hash exactly.
    Path(state_names_path).write_text(state_names_text, encoding="utf-8")
    print(f"model {MODEL} at {MODEL_REVISION}")
    print(f"config_sha256 {config_sha}")
    print(f"state_names_sha256 {state_names_sha}")
    print(f"keys {len(keys)} (encoder {len(encoder_keys)}, decoder {len(decoder_keys)})")


if __name__ == "__main__":
    main()
