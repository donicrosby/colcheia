# whisper-checkpoint-loader delta: repository-structure

## MODIFIED Requirements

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
  (`crates/colcheia-whisper-harness/results/conformance.md`, "Stem as F32 unfold +
  GEMM")

### Requirement: The two loader passes together leave no checkpoint tensor unused or missing

`whisper-conform loader --check-all-keys` MUST print applied 587, unused 0,
missing 0 and exit zero.

#### Scenario: Full checkpoint accounted
- **WHEN** `whisper-conform loader --check-all-keys` runs on the checkpoint
- **THEN** it prints applied 587, unused 0, missing 0 and `check_all_keys: true` and exits zero
- Proved by: `whisper-conform loader --check-all-keys`
  (`crates/colcheia-whisper-harness/src/bin/conform.rs`, `loader_check`)
