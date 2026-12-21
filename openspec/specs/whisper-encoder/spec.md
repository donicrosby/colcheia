# whisper-encoder Specification

## Purpose

The Whisper-large-v3-turbo encoder module in Burn: an F16 log-mel spectrogram
in, F16 hidden states out, built so its module tree mirrors the checkpoint's
key hierarchy and computing in the checkpoint's F16 everywhere except the
stem's two convolutions, which run in F32 arithmetic and narrow back. The
module also exposes value-neutral timing boundaries so a harness can
instrument a forward without changing what it computes.

## Requirements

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
- **WHEN** the committed `(1, 128, 3000)` mel runs through `whisper-conform golden` on the direct-launch build
- **THEN** the `(1, 1500, 1280)` candidate's per-row error is inside the 2× line and below the fallback build's recorded ratio 1.0492, the record carrying the measured figure
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, the direct-launch section (planned); the fallback figure is "Stem as F32 unfold + GEMM"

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

### Requirement: Each stem convolution is an F32 unfold plus one matmul
The stem's forward SHALL NOT call the convolution kernel. For each `Conv1d` it
SHALL cast the input to F32, pad by the module's symmetric explicit padding,
take one `narrow` plus strided `slice` window per kernel tap, concatenate the
taps along the channel axis, transpose to
`(batch, output_length, kernel × channels)` and multiply once in F32 against
the weight transposed and reshaped to `(kernel × channels, outputs)`.

#### Scenario: The unfold and matmul reproduce a host convolution
- **WHEN** the construction runs on a batch-2, 2-channel, 3-output, length-5
  input with padding 1, at stride 1 and at stride 2, on the host backend
- **THEN** every element is within 1e-5 of a direct host-side convolution,
  bias included
- Proved by: `unfold_matmul_matches_host_values_at_stride_one` and
  `unfold_matmul_matches_host_values_at_stride_two`
  (`crates/colcheia-whisper/src/encoder/stem.rs`)

### Requirement: The stem narrows to the input dtype and rejects unsupported convolutions
After the matmul the stem SHALL transpose back, add the bias in F32 and narrow
to the input dtype, then apply GELU; `output_length` SHALL be
`(input_length + 2 × padding − kernel) / stride + 1`. The construction SHALL
serve symmetric explicit padding, `groups = 1` and `dilation = 1` only and
reject anything else with a clear message rather than mis-pad.

#### Scenario: The narrowed stem output is in the input dtype
- **WHEN** the stem runs on an F16 mel
- **THEN** each convolution's output is F16 before GELU and the encoder's
  output dtype is F16
- Proved by: `output.cast(input_dtype)` in `conv_f32_unfold_matmul`
  (`crates/colcheia-whisper/src/encoder/stem.rs`) and the F16 dtype assertion
  in `zero_mel_forward_produces_finite_encoder_output`
  (`crates/colcheia-whisper/tests/device_smoke.rs`)

#### Scenario: Asymmetric padding is rejected
- **WHEN** a `Conv1d` with `PaddingConfig1d::Explicit(0, 1)` is passed
- **THEN** the helper panics with "symmetric explicit padding"; a group count
  other than 1 or a dilation other than 1 is rejected by its own assertion
- Proved by: `unfold_matmul_rejects_non_symmetric_padding`
  (`crates/colcheia-whisper/src/encoder/stem.rs`); nothing pins the groups and
  dilation assertions

#### Scenario: The F32 stem matches the torch F16 baseline at the stem output
- **WHEN** `whisper-conform golden --layers` compares the stem output after
  the positional add, observer index 0
- **THEN** the candidate's per-row error against fp32 is 2.59630133e-4 against
  the torch F16 baseline's 2.59540669e-4, a ratio of 1.0003
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Stem as F32
  unfold + GEMM"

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
- Proved by: `crates/colcheia-whisper-harness/src/bin/conform.rs` (`golden`) and `crates/colcheia-whisper-harness/results/conformance.md`

### Requirement: Each block is pre-LN with two residual branches

A block SHALL hold norm, self-attention, norm, fc1, fc2 (config.d_model ↔
config.encoder_ffn_dim) and apply two residual branches with GELU on fc1.

#### Scenario: A block reports two branch boundaries in order
- **WHEN** a block runs with a branch observer
- **THEN** `Start` fires first, `Attention` after the first residual add and `Mlp` after the second
- Proved by: the `branch_times.len() != 2` check in `time_breakdown`
  (`crates/colcheia-whisper-harness/src/bin/rtf.rs`)

#### Scenario: The block order reproduces the reference
- **WHEN** the golden mel runs through the 32 blocks
- **THEN** every layer's per-row error ratio against the torch F16 baseline is between 1.0003× and 1.1099×
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Stem as F32 unfold + GEMM"

### Requirement: Self-attention runs unmasked with the head layout restored

Self-attention SHALL project from `config.d_model`, reshape to `(batch, seq,
config.encoder_attention_heads, config.d_model / config.encoder_attention_heads)`,
swap axes 1↔2, call attention with no mask, swap back, and reshape.

#### Scenario: Without the inverse swap the output is uncorrelated with the reference
- **WHEN** the attention output was reshaped from `(batch, heads, seq, dim)` straight to `(batch, seq, 1280)`
- **THEN** the golden candidate's P50 per-row error was 1.2679 and the ratio 323.9
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Golden logits"

#### Scenario: With the inverse swap the output conforms
- **WHEN** the inverse swap is inserted before the reshape
- **THEN** the golden candidate's P50 fell to 0.009484 and the ratio to 2.423, and after the stem fix to 1.0492
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Golden logits"

### Requirement: The encoder computes in the checkpoint's F16
The encoder SHALL compute in F16: parameters initialize as F16, the block loop
with its GELU, softmax and LayerNorm inputs runs on F16 tensors, and the stem's
convolutions are the only F32 arithmetic inside the encoder, each narrowed to
F16 before GELU. The frontend is the only f32 pipeline in the engine and casts
to F16 at its output; the encoder provides no bf16 path.

#### Scenario: The forward output is F16
- **WHEN** the smoke forward runs on the device
- **THEN** the output dtype is F16
- Proved by: `zero_mel_forward_produces_finite_encoder_output`
  (`crates/colcheia-whisper/tests/device_smoke.rs`)

#### Scenario: Casting the GELUs to F32 does not move the golden
- **WHEN** all three GELUs were cast to F32 and back in an A/B
- **THEN** the golden ratio moved only from 2.4232× to 2.4117×, so GELU stays
  in F16
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "A/B evidence"

### Requirement: The encoder exposes value-neutral timing boundaries

The encoder SHALL offer a timing-observer forward, built from
`&WhisperModelConfig` with no checkpoint-constant hardcoded.

#### Scenario: Every repetition yields the expected boundaries
- **WHEN** the timing observer runs with block 0 observed over five repetitions after ten instrumented warm-ups
- **THEN** each repetition yields three stage spans, two branch spans and `config.encoder_layers` non-zero block spans with block 0 first
- Proved by: the boundary checks in `time_breakdown`
  (`crates/colcheia-whisper-harness/src/bin/rtf.rs`) and its unit tests

#### Scenario: The plain forward equals the observed forward
- **WHEN** `forward` runs
- **THEN** it delegates to the same computation with a no-op observer
- Proved by: `forward` and `forward_observed` (`crates/colcheia-whisper/src/encoder.rs`)

### Requirement: The attention call launches the fused routine directly and declines to the fallback

Both attention call sites SHALL launch cubek's fused tile routine through the
selection's rule plan, with no tuner and no tune cache, on every build. The
crate's `autotune` feature SHALL keep forwarding to `burn/autotune` for the
other ops and SHALL NOT decide the attention path. When the inputs, the
selection or the launch decline, the call SHALL run burn's attention for that
call and count the decline where the harnesses read it; a decline SHALL NOT
panic.

#### Scenario: The rule plan launches without a tuner
- **WHEN** either call site runs on the device on the autotune-off build
- **THEN** the routine launches through `select` with the Tile heuristic and `Plan::launch`, no autotune feature on the resolved path and no tune key built
- Proved by: code reading of `crates/colcheia-whisper/src/attention_direct.rs`, the `cargo tree` readback recorded at the landing, and `crates/colcheia-whisper-harness/results/conformance.md`, the direct-launch section (planned)

#### Scenario: A decline runs the fallback and is counted
- **WHEN** the inputs, the selection or the launch decline
- **THEN** burn's attention runs for that call with every argument unchanged, the process-wide decline count increments by one, and the call returns without panicking
- Proved by: the host tests in `crates/colcheia-whisper/tests/attention_direct.rs` (planned)

#### Scenario: The autotune-off build compiles no fusion crate
- **WHEN** the crate is built with `--no-default-features`
- **THEN** `cargo tree --locked --no-default-features -e features -i burn-cubecl --depth 0 -f '{p} [{f}]'` reads `[fft,hip,persistence,std]`, the resolved package list carries one cubek at the pinned revision and no fusion crate
- Proved by: that command, re-run and recorded at the landing (the manifest gains the direct cubek edge)

#### Scenario: The timing summary names its build
- **WHEN** `whisper-rtf` writes its summary
- **THEN** the JSON carries `candidate_build: "Burn autotune-off"`
- Proved by: `Summary::json` (`crates/colcheia-whisper-harness/src/bin/rtf.rs`)

#### Scenario: The autotune-on path has no completed encoder figure
- **WHEN** the autotune-on build ran a full-length forward on this device
- **THEN** it did not complete: the 6 GiB budget aborted at 6.46 GB RSS, and the 12 GiB budget ran 43 and 45 minutes before being killed, so no autotune-on conformance or timing number exists
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Memory and run evidence", and `crates/colcheia-whisper-harness/results/rtf.md`, "Pre-tune (autotune on)"
