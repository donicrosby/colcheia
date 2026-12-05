# whisper-encoder Specification

## Purpose
The Whisper-large-v3-turbo encoder module in Burn: an F16 log-mel spectrogram
in, F16 hidden states out, built so its module tree mirrors the checkpoint's
key hierarchy and computing in the checkpoint's F16 everywhere except the
stem's two convolutions, which run in F32 arithmetic and narrow back. The
module also exposes value-neutral timing boundaries so a harness can
instrument a forward without changing what it computes.

## ADDED Requirements

### Requirement: The encoder maps a log-mel spectrogram to hidden states
The encoder SHALL accept an F16 log-mel of shape `(batch, 128, frames)` and
return F16 hidden states of shape `(batch, frames / 2, 1280)` —
`(batch, 1500, 1280)` for the 30-second, 3000-frame window — by running, in
order, the convolution stem, the positional-embedding add, 32 pre-LN blocks
and a final LayerNorm. It SHALL return the last hidden state only.

#### Scenario: A short zero mel produces finite F16 hidden states
- **WHEN** a zero mel of shape `(1, 128, 200)` runs on the HIP device with the
  checkpoint loaded
- **THEN** the output has shape `(1, 100, 1280)`, dtype F16 and no NaN
- Proved by: `zero_mel_forward_produces_finite_encoder_output`
  (`crates/colcheia-whisper/tests/device_smoke.rs`; ignored by default, runs in
  the container invocation the crate README documents)

#### Scenario: The golden mel produces conformant hidden states
- **WHEN** the committed `(1, 128, 3000)` mel runs through
  `whisper-conform golden`
- **THEN** the `(1, 1500, 1280)` candidate's per-row error against the fp32
  reference is 1.0492× the torch F16 baseline's, inside the 2× line
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Stem as F32
  unfold + GEMM"

### Requirement: The stem is two strided convolutions with GELU
The stem SHALL hold two type-erased `Conv1d` modules whose parameters keep the
state names `stem.conv1.*` and `stem.conv2.*`: `conv1` maps 128 channels to
1280 with kernel 3, stride 1 and explicit symmetric padding 1; `conv2` maps
1280 to 1280 with kernel 3, stride 2 and explicit symmetric padding 1. Each
convolution's result SHALL pass through GELU after it is narrowed back to F16,
so `(batch, 128, 3000)` becomes `(batch, 1280, 1500)`.

#### Scenario: The stem halves the frame count once
- **WHEN** the `(1, 128, 200)` smoke mel runs through the encoder
- **THEN** the output has 100 positions, the single stride-2 convolution's
  halving of the frame axis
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
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Stem as F32
  unfold + GEMM"

### Requirement: The positional embedding is added after the stem and the blocks follow
The encoder SHALL transpose the stem output to `(batch, length, 1280)`, slice
the positional table to the first `length` rows, add it broadcast over the
batch, apply the 32 blocks in order, and normalize the result with a final
LayerNorm over 1280 whose parameters sit at `layer_norm.gamma` and
`layer_norm.beta`. The forward SHALL NOT depend on the sequence being 1500
long.

#### Scenario: A shorter sequence takes a slice of the positional table
- **WHEN** the 100-position smoke mel runs
- **THEN** the first 100 rows of the table are added and the forward completes
- Proved by: `zero_mel_forward_produces_finite_encoder_output`
  (`crates/colcheia-whisper/tests/device_smoke.rs`) and the `narrow(0, 0,
  x.dims()[1])` in `forward_observed`
  (`crates/colcheia-whisper/src/encoder.rs`)

#### Scenario: The layer observer sees the stem output and every block
- **WHEN** `whisper-conform golden --layers DIR` runs
- **THEN** observer index 0 is the stem output after the positional add,
  indices 1 to 32 are the outputs of blocks 0 to 31, and 33 candidate arrays
  `candidate_00` to `candidate_32` are written under `DIR`
- Proved by: `crates/colcheia-whisper/src/bin/conform.rs` (`golden`) and the
  per-layer table in `crates/colcheia-whisper/results/conformance.md`

### Requirement: Each block is pre-LN with two residual branches
A block SHALL hold `self_attn_layer_norm`, `self_attn`, `final_layer_norm`,
`fc1` and `fc2`, and its forward SHALL apply, in order: save the residual,
LayerNorm, self-attention, add the residual; save the residual, LayerNorm,
`fc1` (1280 to 5120), GELU, `fc2` (5120 to 1280), add the residual. Norm
weights SHALL be `[1280]` and attention projection weights `[1280, 1280]`;
the key projection follows the loader capability's bias rule.

#### Scenario: A block reports two branch boundaries in order
- **WHEN** a block runs with a branch observer
- **THEN** `Start` fires first, `Attention` after the first residual add and
  `Mlp` after the second, exactly two spans per block
- Proved by: the `branch_times.len() != 2` check in `time_breakdown`
  (`crates/colcheia-whisper/src/bin/rtf.rs`)

#### Scenario: The block order reproduces the reference
- **WHEN** the golden mel runs through the 32 blocks
- **THEN** every layer's per-row error ratio against the torch F16 baseline
  is between 1.0003× and 1.1099×
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Stem as F32
  unfold + GEMM"

### Requirement: Self-attention runs unmasked with the head layout restored
Self-attention SHALL project query, key and value from
`(batch, seq, 1280)`, reshape each to `(batch, seq, 20, 64)` and swap axes 1
and 2 to `(batch, 20, seq, 64)`, call `burn::tensor::module::attention` with no
mask, no attention bias, no KV cache and `is_causal: false`, swap axes 1 and 2
back before reshaping to `(batch, seq, 1280)`, and apply the output projection.
The inverse swap MUST precede the reshape: a reshape alone reinterprets the
flat buffer and scrambles the head and sequence axes.

#### Scenario: Without the inverse swap the output is uncorrelated with the reference
- **WHEN** the attention output was reshaped from `(batch, heads, seq, dim)`
  straight to `(batch, seq, 1280)`
- **THEN** the golden candidate's P50 per-row error was 1.2679 and the ratio
  323.9, the flattened correlation 0.085 against the baseline's 0.99999
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Golden logits"

#### Scenario: With the inverse swap the output conforms
- **WHEN** the inverse swap is inserted before the reshape
- **THEN** the golden candidate's P50 fell to 0.009484 and the ratio to 2.423,
  and after the stem fix to 1.0492
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Golden logits"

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
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "A/B evidence"

### Requirement: The attention strategy follows the autotune feature
The crate's `autotune` feature SHALL forward to `burn/autotune` and be on by
default. With it on, the attention call dispatches through the autotune
strategy, which races the tile-DSL routines against a unit floor; with
`--no-default-features` the default strategy is the composed fallback that
materializes the scores (a matmul, a scalar multiply, a seven-kernel softmax
and a matmul). Every timing summary MUST name its build, and every landed
encoder figure is on the autotune-off build.

#### Scenario: The autotune-off build compiles no fusion crate
- **WHEN** the crate is built with `--no-default-features`
- **THEN** `cargo tree --locked --no-default-features -e features -i burn-cubecl --depth 0 -f '{p} [{f}]'`
  reads `[fft,hip,persistence,std]` and the resolved package list carries no
  fusion crate
- Proved by: that command as recorded in the build attribution of
  `openspec/changes/archive/2026-12-05-whisper-encoder/design.md`; not re-run for this change

#### Scenario: The timing summary names its build
- **WHEN** `whisper-rtf` writes its summary
- **THEN** the JSON carries `candidate_build: "Burn autotune-off"`
- Proved by: `Summary::json` (`crates/colcheia-whisper/src/bin/rtf.rs`)

#### Scenario: The autotune-on path has no completed encoder figure
- **WHEN** the autotune-on build ran a full-length forward on this device
- **THEN** it did not complete: the 6 GiB budget aborted at 6.46 GB RSS, and
  the 12 GiB budget ran 43 and 45 minutes before being killed, so no
  autotune-on conformance or timing number exists
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Memory and run
  evidence", and `crates/colcheia-whisper/results/rtf.md`, "Pre-tune (autotune
  on)"

### Requirement: The encoder exposes value-neutral timing boundaries
The encoder SHALL offer a timing-observer forward that emits the stage
boundaries `Start`, `StemComplete`, `BlockLoopStart`, `BlockLoopComplete` and
`FinalLayerNorm`, `BlockComplete(index)` for every block, `FirstBlockStart`,
and the branch boundaries of one observed block, without altering any value;
the plain forward SHALL emit nothing. A harness SHALL treat the instrumented
pass as a separate measurement from the plain forward.

#### Scenario: Every repetition yields the expected boundaries
- **WHEN** the timing observer runs with block 0 observed over five
  repetitions after ten instrumented warm-ups
- **THEN** each repetition yields three stage spans, two branch spans and 32
  non-zero block spans with block 0 first; any other count is an error
- Proved by: the boundary checks in `time_breakdown`
  (`crates/colcheia-whisper/src/bin/rtf.rs`) and its unit tests
  `stage_summary_uses_all_timed_repetitions` and
  `breakdown_records_the_instrumented_full_forward_separately`

#### Scenario: The plain forward equals the observed forward
- **WHEN** `forward` runs
- **THEN** it delegates to the same computation with a no-op observer, so the
  values are those of the observed forward
- Proved by: `forward` and `forward_observed`
  (`crates/colcheia-whisper/src/encoder.rs`); no test compares the two
