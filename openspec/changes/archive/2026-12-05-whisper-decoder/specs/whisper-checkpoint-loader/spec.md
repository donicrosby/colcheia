# whisper-checkpoint-loader Specification

## Purpose

Loads the decoder half of the Whisper `model.safetensors` checkpoint into the
decoder module so that every decoder tensor lands on exactly one module
parameter, no parameter is left at its initialization, and no checkpoint tensor
reaches the wrong path. The proof is bidirectional and header-only: the
safetensors header's decoder keys and the module's state paths must be the same
set after the remap, and the proof must fail on a renamed key, a renamed field
or a stray bias. Together with the encoder pass, the two passes account for
every tensor in the checkpoint.

## ADDED Requirements

### Requirement: Decoder keys are remapped by stripping the model prefix and renaming LayerNorm parameters

The decoder loader MUST strip `model.decoder.` from every source key and
rename the `weight` and `bias` of the four LayerNorm names (`layer_norm`,
`self_attn_layer_norm`, `encoder_attn_layer_norm`, `final_layer_norm`) to
`gamma` and `beta`; linear weights MUST be transposed by the store's PyTorch
adapter without a dtype change. The tied output projection MUST NOT be a
remap: `embed_tokens.weight` maps to `decoder.embed_tokens.weight` exactly
once.

#### Scenario: Remap covers the decoder header
- **WHEN** the 100 `model.decoder.*` keys of the checkpoint header pass through the decoder remapper
- **THEN** the 100 remapped names equal the decoder module's 100 state paths as a set
- Proved by: `tests/checkpoint.rs` `checkpoint_header_and_flex_load_cover_every_module_path` (`WHISPER_CHECKPOINT=<checkpoint dir> cargo test -p colcheia-whisper --test checkpoint -- --ignored`; the header helper is `scripts/print_decoder_keys.py`)

### Requirement: Every decoder source key maps to exactly one module path and every module path to exactly one source key

The key proof MUST hold in both directions: each `model.decoder.*` source key
maps to at least one module path under the decoder, each module path under the
decoder is the image of exactly one source key, and the two sets have equal
cardinality, 100 and 100.

#### Scenario: Bijection over the decoder
- **WHEN** the decoder is loaded on the host Flex backend and its state paths are collected
- **THEN** the remapped decoder keys and the module paths are equal as sorted sets of 100
- Proved by: `tests/checkpoint.rs` `checkpoint_header_and_flex_load_cover_every_module_path`; the GPU-free unit test `decoder_state_paths_match_every_checkpoint_key_once` builds the same 100 expected paths (`2 + 2 + 4 × 24`)

#### Scenario: A renamed source key fails the proof
- **WHEN** one source key (`embed_positions.weight`) is renamed in the header list
- **THEN** the bijection assertion fails
- Proved by: `tests/checkpoint.rs` (the renamed-source mutation inside the same test)

#### Scenario: A renamed module field fails the proof
- **WHEN** one module path (`embed_positions.weight`) is renamed in the collected names
- **THEN** the bijection assertion fails
- Proved by: `tests/checkpoint.rs` (the renamed-module mutation)

#### Scenario: A key-projection bias path fails the proof
- **WHEN** a `self_attn.k_proj.bias` path is injected into the module names, where the checkpoint has no such tensor
- **THEN** the bijection assertion fails
- Proved by: `tests/checkpoint.rs` (the synthetic-bias mutation)

### Requirement: The decoder load applies exactly the decoder tensors and leaves every encoder tensor unused

The decoder load MUST fail unless the store applied exactly 100 tensors, left
no parameter missing, raised no error, and left exactly 487 unused tensors all
prefixed `model.encoder.`; the device MUST be configured to F16 before the
modules are initialized so the F16 source tensors load without a conversion.

#### Scenario: Decoder pass counts
- **WHEN** the decoder is loaded from the full checkpoint
- **THEN** the reported counts are applied 100, missing 0, unused 487, every unused name under `model.encoder.`
- Proved by: `crates/colcheia-whisper/src/loader/decoder.rs` (`load_decoder_report`), exercised by every decoder sub-test's load

### Requirement: The two loader passes together leave no checkpoint tensor unused or missing

`whisper-conform loader --check-all-keys` MUST run the encoder pass and the
decoder pass on the same checkpoint, count as unused only those tensors
neither pass applied, and exit nonzero unless 587 tensors are applied with zero
unused and zero missing.

#### Scenario: Full checkpoint accounted
- **WHEN** `whisper-conform loader --check-all-keys` runs on the checkpoint
- **THEN** it prints applied 587, unused 0, missing 0 and `check_all_keys: true` and exits zero
- Proved by: `whisper-conform loader --check-all-keys` (`crates/colcheia-whisper/src/bin/conform.rs`, `loader_check`)
