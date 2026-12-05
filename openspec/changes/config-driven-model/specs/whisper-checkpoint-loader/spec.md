## MODIFIED Requirements

### Requirement: Every checkpoint tensor is accounted for or the load is refused

The loader SHALL refuse unless applied = `7 + config.encoder_layers × 15`,
unused = `4 + config.decoder_layers × 24` and every unused starts with
`model.decoder.`.

#### Scenario: The full checkpoint loads with the expected counts
- **WHEN** the encoder is loaded from the full checkpoint on the host backend or on the device, with `encoder_layers` 32
- **THEN** the load succeeds with applied 487 (7 + 32 × 15), missing 0 and unused 100 (4 + 4 × 24)
- Proved by: `checkpoint_header_and_flex_load_cover_every_module_path`
  (`crates/colcheia-whisper/tests/checkpoint.rs`) and
  `zero_mel_forward_produces_finite_encoder_output` (the device load succeeds)

#### Scenario: Any other accounting is refused
- **WHEN** an unused tensor does not start with `model.decoder.`, a parameter is missing, an apply error occurs, or either count differs
- **THEN** the loader returns a `ValidationFailed` error reading "checkpoint application mismatch: applied=…, missing=…, unused=…" and no encoder
- Proved by: nothing pins this; no test builds a mismatched checkpoint

### Requirement: The positional embedding is loaded from the checkpoint

The encoder's learned positional embedding SHALL be
`[config.max_source_positions, config.d_model]` at `embed_positions.weight`,
loaded from `model.encoder.embed_positions.weight`.

#### Scenario: The positional table is a visited parameter at the checkpoint path
- **WHEN** the encoder is constructed from the committed config and visited
- **THEN** `embed_positions.weight` is among the 487 state paths, shaped `[1500, 1280]` and zero until the load
- Proved by: `encoder_state_names_are_the_checkpoint_keys`
  (`crates/colcheia-whisper/src/encoder.rs`) and `WhisperEncoder::new`

#### Scenario: The loaded table drives a conformant forward
- **WHEN** the golden mel is encoded with the checkpoint-loaded table
- **THEN** the output passes the golden rule at 1.0492× the torch F16 baseline
- Proved by: `whisper-conform golden`
  (`crates/colcheia-whisper/results/conformance.md`, "Stem as F32 unfold +
  GEMM")

### Requirement: The module record exposes exactly the checkpoint's parameter paths

The encoder's module tree SHALL expose `7 + config.encoder_layers × 15`
parameter paths; self-attention key projection SHALL be `bias: false`.

#### Scenario: The production attention has a key weight and no key bias
- **WHEN** `SelfAttention::new` builds the production projections on any device and the result is visited
- **THEN** the state names include `k_proj.weight` and exclude `k_proj.bias`
- Proved by: `production_self_attention_has_no_k_projection_bias`
  (`crates/colcheia-whisper/src/encoder.rs`)

#### Scenario: A toy-width twin of the encoder carries the 487 paths
- **WHEN** a twin of `WhisperEncoder::new` with 4-wide dimensions and the production field names, subtree and 32-block range is visited
- **THEN** 487 state paths are found, none ending in `k_proj.bias`, and after the `gamma`/`beta` alias is undone they equal the expected checkpoint list
- Proved by: `encoder_state_names_are_the_checkpoint_keys`
  (`crates/colcheia-whisper/src/encoder.rs`)

### Requirement: The decoder load applies exactly the decoder tensors and leaves every encoder tensor unused

The decoder load MUST fail unless applied = `4 + config.decoder_layers × 24`,
missing 0, unused = `7 + config.encoder_layers × 15`, all unused prefixed
`model.encoder.`.

#### Scenario: Decoder pass counts
- **WHEN** the decoder is loaded from the full checkpoint with `decoder_layers` 4
- **THEN** the reported counts are applied 100 (4 + 4 × 24), missing 0, unused 487, every unused name under `model.encoder.`
- Proved by: `crates/colcheia-whisper/src/loader/decoder.rs`
  (`load_decoder_report`), exercised by every decoder sub-test's load

### Requirement: The two loader passes together leave no checkpoint tensor unused or missing

`whisper-conform loader --check-all-keys` MUST print applied 587, unused 0,
missing 0 and exit zero.

#### Scenario: Full checkpoint accounted
- **WHEN** `whisper-conform loader --check-all-keys` runs on the checkpoint
- **THEN** it prints applied 587, unused 0, missing 0 and `check_all_keys: true` and exits zero
- Proved by: `whisper-conform loader --check-all-keys`
  (`crates/colcheia-whisper/src/bin/conform.rs`, `loader_check`)

### Requirement: Checkpoint keys are remapped onto module state paths

The loader SHALL remap checkpoint keys to module state paths with four ordered
patterns, each applied to the previous result: strip the leading
`model.encoder.`, nest `conv1.` and `conv2.` under `stem.`, and spell
normalization `weight` and `bias` as `gamma` and `beta`. Every other field
name and layer index SHALL pass through unchanged (`layers.0.` through
`layers.N − 1.`), the checkpoint's own spelling.

#### Scenario: The remapped encoder keys equal the module state names
- **WHEN** the 487 encoder tensor names read from the safetensors header pass
  through the remapper and are compared with the state paths the module
  visitor collects from the constructed encoder
- **THEN** the two sets are equal: 487 keys in, 487 unique module paths out,
  every key remapped and nothing left over on either side
- Proved by: `checkpoint_header_and_flex_load_cover_every_module_path`
  (`crates/colcheia-whisper/tests/checkpoint.rs`; ignored by default, needs
  `WHISPER_CHECKPOINT`, runs on the host `flex` backend)

#### Scenario: Stem and normalization spellings are renamed in place
- **WHEN** `model.encoder.conv1.weight`, `model.encoder.layer_norm.bias` and
  `model.encoder.layers.3.final_layer_norm.weight` are remapped
- **THEN** the results are `stem.conv1.weight`, `layer_norm.beta` and
  `layers.3.final_layer_norm.gamma`, the layer index preserved
- Proved by: the four patterns in `key_remapper`
  (`crates/colcheia-whisper/src/loader.rs`) and the set equality in
  `encoder_state_names_are_the_checkpoint_keys`
  (`crates/colcheia-whisper/src/encoder.rs`); no test asserts the three
  strings on their own
