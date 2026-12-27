# whisper-decoder delta: repository-structure

## MODIFIED Requirements

### Requirement: Decoder forward sums token and learned position embeddings before the blocks

The decoder MUST look up each input token in the token embedding table
(`[config.vocab_size, config.d_model]`), add the learned position embedding
(`[config.max_target_positions, config.d_model]`, offset by the cache length),
run `config.decoder_layers` blocks and apply the final LayerNorm.

#### Scenario: Teacher-forced forward on the committed fixture
- **WHEN** the decoder runs over the committed 14-token input with the encoder output of the golden mel and no cache
- **THEN** the final hidden state projects to logits that meet the conformance rule against the torch reference
- Proved by: `whisper-conform decoder-golden` (record: `crates/colcheia-whisper-harness/results/conformance.md`, "Teacher-forced logits golden")

#### Scenario: Learned position table indexed at the cache offset
- **WHEN** an incremental forward runs with a cache that already holds `len` committed positions
- **THEN** the single input token receives the position embedding at row `len`
- Proved by: `crates/colcheia-whisper/src/decoder.rs` (`forward_observed` narrows `embed_positions.weight` at the offset); `whisper-conform decoder-cache-identity` compares the result with the batched forward

### Requirement: Each decoder block applies self-attention, cross-attention and a GELU feed-forward as pre-normalized residual branches

Every block MUST normalize its input before self-attention and add the result
to the input, normalize before cross-attention over the encoder output and add
again, then normalize before the feed-forward network (GELU after the first
linear) and add a third time. Blocks MUST NOT apply dropout.

#### Scenario: Block outputs track the reference layer by layer
- **WHEN** the layer observer captures the embedding output and each block output on the teacher-forced fixture
- **THEN** each observer's median per-row relative error sits at ratio 1.0000 (embedding) and between 1.076 and 1.113 (blocks 0 to 3) against the torch F16 baseline
- Proved by: `whisper-conform decoder-golden --layers <dir>` (record: `crates/colcheia-whisper-harness/results/conformance.md`, decoder per-layer table)

### Requirement: Decoder arithmetic stays in F16 with LayerNorm widened to F32

The decoder MUST keep its parameters and activations in F16 with no dtype
conversion at load; LayerNorm MUST widen to F32 internally, GELU and the softmax
MUST run at the tensor dtype, and every matmul MUST accumulate in F32 and round
once on write.

#### Scenario: F16 path meets the conformance rule
- **WHEN** the teacher-forced logits golden runs on the F16 decoder
- **THEN** the median per-row relative error is 6.21e-4 against the torch F16 baseline's 4.71e-4 on the same fp32 reference (ratio 1.32), with no NaN and no Inf
- Proved by: `whisper-conform decoder-golden` (record: `crates/colcheia-whisper-harness/results/conformance.md`)

#### Scenario: No explicit F32 cast in the block
- **WHEN** the block source is read
- **THEN** `gelu` and the attention call take the F16 tensor and only `LayerNorm` widens internally
- Proved by: code reading of `crates/colcheia-whisper/src/decoder/block.rs` and `crates/burn-nn/src/modules/norm/layer.rs` (`forward`) at burn `b4c723732`

### Requirement: The decoder attention launches the routine over the filled window and declines to the fallback

The decoder's attention call SHALL launch cubek's fused routine through the
selection's rule plan, its counts tensor built from the key and value tensors'
own sequence dimension — the filled window — so the routine reads no unfilled
slot. When the inputs, the selection or the launch decline, the call SHALL run
burn's attention for that call and count the decline; a decline SHALL NOT
panic.

#### Scenario: The counts are the filled window
- **WHEN** a one-position incremental step runs at cache length `len`
- **THEN** the counts tensor holds `len + 1`, read from the narrowed key and value tensors' own sequence dimension, and the routine attends exactly the filled window
- Proved by: code reading of `crates/colcheia-layers/src/attention_direct.rs` and
  `crates/colcheia-layers/src/cache.rs` (`write_self` narrows to `[0, len + 1)`); the poison protocol under the routine (`whisper-conform decoder-cache-identity`, planned re-run)

#### Scenario: A decline runs the fallback for that call
- **WHEN** the attempt declines, forced by construction in the host test
- **THEN** burn's attention produces the call's output, the process-wide count increments by one, and the forward returns without panicking
- Proved by: the host tests in `crates/colcheia-layers/tests/attention_direct.rs` (planned)

#### Scenario: The cache controls hold under the routine
- **WHEN** `whisper-conform decoder-cache-identity` runs on the direct-launch build
- **THEN** poison invariance and the one-position first step stay bitwise
- Proved by: `whisper-conform decoder-cache-identity` (record: `crates/colcheia-whisper-harness/results/conformance.md`; planned re-run)

### Requirement: The direct launch keeps the landed decoder numerics and widens no tolerance

Under the direct launch the transcript identity (444 generated tokens, the
record's sha256), the poison protocol, the one-position bitwise control and the
batched-against-incremental bound SHALL hold as landed. A bound that fails
SHALL be recorded with its per-layer trace and left standing; this change
SHALL NOT widen any tolerance, and a restatement SHALL ride a later change.

#### Scenario: Transcript identity under the routine
- **WHEN** `whisper-conform decoder-greedy` runs on the direct-launch build
- **THEN** the 444 generated tokens equal the reference and the transcript's sha256 equals `4b669c25e6122bc7c3f2d03937a6a35f295999f7d49e4af8761ccbe19811b377`
- Proved by: `whisper-conform decoder-greedy` (record: `crates/colcheia-whisper-harness/results/conformance.md`; planned re-run)

#### Scenario: A failing bound is recorded, not widened
- **WHEN** the batched-against-incremental bound fails under the routine
- **THEN** the record carries its per-layer trace, the bound stands as written, and no tolerance is widened; a restatement rides a later change
- Proved by: the record's deviations section (planned); nothing pins the failure branch until a run exercises it

### Requirement: Each decoder LayerNorm runs as one engine kernel launch with a counted decline

Each of the decoder's LayerNorm call sites SHALL run the engine's fused LayerNorm
kernel as one launch, reading F16 input, gamma and beta, widening to F32 inside the
kernel and writing F16, with no host-to-device copy on a steady-state generated step.
A declined backend, shape or launch SHALL run burn's composed LayerNorm for that call
and count the decline; a decline SHALL NOT panic.

#### Scenario: One launch and zero steady-state copies
- **WHEN** a generated step runs on the fused-kernel build
- **THEN** each of the thirteen LayerNorms is one kernel launch and the step's LayerNorm host-to-device copies are zero, the launches counted through the runtime's execution observer and the uploads through a trace
- Proved by: the trace's per-item sequence and the execution observer (planned)

#### Scenario: A decline runs the composed LayerNorm
- **WHEN** the attempt declines, forced by construction in the host test
- **THEN** burn's composed LayerNorm produces the call's output, the process-wide count increments by one, and the call returns without panicking
- Proved by: the host tests in `crates/colcheia-layers/tests/layernorm_direct.rs` (planned)

#### Scenario: One code path for every shape
- **WHEN** the prefix-prefill, batched and one-row incremental forwards run
- **THEN** one kernel source serves each, the extent (the module's gamma dimension) and the epsilon (the engine's constant, every served module built through the engine's constructor with it — the module's own epsilon is not readable at the pinned revision) comptime and the row count read from the input metadata, with no shape, vendor or runtime literal
- Proved by: code reading of `crates/colcheia-layers/src/layernorm_direct.rs`, the host tests, and `git grep -n 'LayerNormConfig' -- crates/colcheia-whisper/src/decoder.rs crates/colcheia-whisper/src/decoder/` printing nothing (planned)

### Requirement: The fused LayerNorm keeps the landed decoder numerics and widens no tolerance

Under the fused LayerNorm the transcript identity (444 generated tokens, the record's
sha256), the poison protocol, the one-position bitwise control, the
batched-against-incremental bound and the teacher-forced and incremental logits rules
SHALL hold as landed. A bound that fails SHALL be recorded with its per-layer trace and
left standing; this change SHALL NOT widen any tolerance, and a restatement SHALL ride
a later change.

#### Scenario: Transcript identity under the kernel
- **WHEN** `whisper-conform decoder-greedy` runs on the fused-kernel build
- **THEN** the 444 generated tokens equal the reference and the transcript's sha256 equals `4b669c25e6122bc7c3f2d03937a6a35f295999f7d49e4af8761ccbe19811b377`
- Proved by: `whisper-conform decoder-greedy` (record: `crates/colcheia-whisper-harness/results/conformance.md`; planned re-run)

#### Scenario: The logits rules hold at every percentile
- **WHEN** `whisper-conform decoder-golden` and `decoder-golden-incremental` run on the fused-kernel build
- **THEN** the candidate's per-row relative error is at most twice the torch F16 baseline's at every percentile, with no NaN and no Inf
- Proved by: those sub-tests (record: `crates/colcheia-whisper-harness/results/conformance.md`; planned re-run)

#### Scenario: A failing bound is recorded, not widened
- **WHEN** a landed bound fails under the kernel
- **THEN** the record carries its per-layer trace, the bound stands as written, and no tolerance is widened; a restatement rides a later change
- Proved by: the record's deviations section (planned); nothing pins the failure branch until a run exercises it

### Requirement: The attention counts tensors are hoisted out of the per-step loop

The direct attention's counts tensor SHALL be built once and reused: the
cross-attention counts once per decode, the self-attention counts once per cache length
and shared across the block loop. The reused tensor SHALL carry byte-identical lengths
to the per-call upload it replaces, and the routine SHALL read the same filled window;
a memo miss SHALL rebuild byte-identically.

#### Scenario: Cross counts built once per decode
- **WHEN** a decode runs many generated steps
- **THEN** the cross-attention counts tensor is uploaded once and reused, the routine given the same encoder extent at every step
- Proved by: the trace's upload count and code reading of `crates/colcheia-layers/src/attention_direct.rs` (planned)

#### Scenario: Self counts once per cache length
- **WHEN** a generated step runs its four self-attention calls
- **THEN** one counts upload serves all four at the value `len + 1`, the filled window
- Proved by: the trace's upload count and code reading (planned)

#### Scenario: Byte-identical to the per-call upload
- **WHEN** the reused counts are compared with `PlainTensor::of_u32s`'s output for the same batch and extent
- **THEN** the bytes are identical
- Proved by: the ignored device test `hoisted_counts_are_byte_identical`, run by the numerics guard (planned); the memo's logic is proven host-side by the injected-builder tests
