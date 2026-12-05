## MODIFIED Requirements

### Requirement: The encoder maps a log-mel spectrogram to hidden states

The encoder SHALL accept `(batch, config.num_mel_bins, frames)` F16 log-mel
and return `(batch, frames / 2, config.d_model)` F16 hidden states through
stem, positional add, `config.encoder_layers` blocks and final LayerNorm.

#### Scenario: A short zero mel produces finite F16 hidden states
- **WHEN** a zero mel of shape `(1, 128, 200)` runs on the HIP device with the checkpoint loaded
- **THEN** the output has shape `(1, 100, 1280)`, dtype F16 and no NaN
- Proved by: `zero_mel_forward_produces_finite_encoder_output`
  (`crates/colcheia-whisper/tests/device_smoke.rs`)

#### Scenario: The golden mel produces conformant hidden states
- **WHEN** the committed `(1, 128, 3000)` mel runs through `whisper-conform golden`
- **THEN** the `(1, 1500, 1280)` candidate's per-row error is 1.0492× the torch F16 baseline's, inside the 2× line
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Stem as F32 unfold + GEMM"

### Requirement: The stem is two strided convolutions with GELU

The stem SHALL hold `conv1` (config.num_mel_bins → config.d_model, k3 s1 p1)
and `conv2` (config.d_model → config.d_model, k3 s2 p1), each followed by GELU
after narrowing to F16. `CONV2_STRIDE` 2 SHALL stay as an architecture
constant.

#### Scenario: The stem halves the frame count once
- **WHEN** the `(1, 128, 200)` smoke mel runs through the encoder
- **THEN** the output has 100 positions, the single stride-2 convolution's halving of the frame axis
- Proved by: `zero_mel_forward_produces_finite_encoder_output`
  (`crates/colcheia-whisper/tests/device_smoke.rs`) and `ConvStem::new`
  (`crates/colcheia-whisper/src/encoder/stem.rs`)

### Requirement: The positional embedding is added after the stem and the blocks follow

The encoder SHALL transpose to `(batch, length, config.d_model)`, add the
first `length` rows of the positional table, run `config.encoder_layers`
blocks, and normalize with a final LayerNorm.

#### Scenario: A shorter sequence takes a slice of the positional table
- **WHEN** the 100-position smoke mel runs
- **THEN** the first 100 rows of the table are added and the forward completes
- Proved by: `zero_mel_forward_produces_finite_encoder_output`
  (`crates/colcheia-whisper/tests/device_smoke.rs`)

#### Scenario: The layer observer sees the stem output and every block
- **WHEN** `whisper-conform golden --layers DIR` runs
- **THEN** observer index 0 is the stem output after the positional add, indices 1 to 32 are blocks 0 to 31, and 33 arrays are written
- Proved by: `crates/colcheia-whisper/src/bin/conform.rs` (`golden`) and `crates/colcheia-whisper/results/conformance.md`

### Requirement: Each block is pre-LN with two residual branches

A block SHALL hold norm, self-attention, norm, fc1, fc2 (config.d_model ↔
config.encoder_ffn_dim) and apply two residual branches with GELU on fc1.

#### Scenario: A block reports two branch boundaries in order
- **WHEN** a block runs with a branch observer
- **THEN** `Start` fires first, `Attention` after the first residual add and `Mlp` after the second
- Proved by: the `branch_times.len() != 2` check in `time_breakdown`
  (`crates/colcheia-whisper/src/bin/rtf.rs`)

#### Scenario: The block order reproduces the reference
- **WHEN** the golden mel runs through the 32 blocks
- **THEN** every layer's per-row error ratio against the torch F16 baseline is between 1.0003× and 1.1099×
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Stem as F32 unfold + GEMM"

### Requirement: Self-attention runs unmasked with the head layout restored

Self-attention SHALL project from `config.d_model`, reshape to `(batch, seq,
config.encoder_attention_heads, config.d_model / config.encoder_attention_heads)`,
swap axes 1↔2, call attention with no mask, swap back, and reshape.

#### Scenario: Without the inverse swap the output is uncorrelated with the reference
- **WHEN** the attention output was reshaped from `(batch, heads, seq, dim)` straight to `(batch, seq, 1280)`
- **THEN** the golden candidate's P50 per-row error was 1.2679 and the ratio 323.9
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Golden logits"

#### Scenario: With the inverse swap the output conforms
- **WHEN** the inverse swap is inserted before the reshape
- **THEN** the golden candidate's P50 fell to 0.009484 and the ratio to 2.423, and after the stem fix to 1.0492
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Golden logits"

### Requirement: The encoder exposes value-neutral timing boundaries

The encoder SHALL offer a timing-observer forward, built from
`&WhisperModelConfig` with no checkpoint-constant hardcoded.

#### Scenario: Every repetition yields the expected boundaries
- **WHEN** the timing observer runs with block 0 observed over five repetitions after ten instrumented warm-ups
- **THEN** each repetition yields three stage spans, two branch spans and `config.encoder_layers` non-zero block spans with block 0 first
- Proved by: the boundary checks in `time_breakdown`
  (`crates/colcheia-whisper/src/bin/rtf.rs`) and its unit tests

#### Scenario: The plain forward equals the observed forward
- **WHEN** `forward` runs
- **THEN** it delegates to the same computation with a no-op observer
- Proved by: `forward` and `forward_observed` (`crates/colcheia-whisper/src/encoder.rs`)
