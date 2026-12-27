# whisper-decoder Specification

## Purpose

The Whisper decoder turns the encoder's output and a token prefix into
vocabulary logits: token and learned position embeddings, four pre-normalized
blocks with causal self-attention and cross-attention over the encoder output,
a final LayerNorm, and the output projection tied to the token embedding. It
owns the incremental key/value cache that lets one-token-per-step decoding
match a teacher-forced pass within the F16 regression bound, runs F16
arithmetic with LayerNorm widened to F32, and is built to the dimensions of
one checkpoint.

## Requirements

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

### Requirement: Decoder forwards reject empty input and positions beyond the cache capacity

The decoder MUST return an error rather than run when the input holds no
tokens, or when the cache length plus the input length exceeds the cache
capacity; without a cache the capacity is the maximum decoder positions.

#### Scenario: Empty input
- **WHEN** the input token tensor has zero positions
- **THEN** the forward returns `CacheError::InvalidSelfInput` without touching the cache
- Proved by: nothing pins this

#### Scenario: Input past the capacity
- **WHEN** a cache of capacity `c` holds `len` positions and the input would end beyond `c`
- **THEN** the forward returns `CacheError::CapacityExceeded { capacity: c }`
- Proved by: nothing pins this at the decoder; the cache's own `cache_advance_refuses_to_exceed_capacity` pins the same error on advance

### Requirement: Each decoder block applies self-attention, cross-attention and a GELU feed-forward as pre-normalized residual branches

Every block MUST normalize its input before self-attention and add the result
to the input, normalize before cross-attention over the encoder output and add
again, then normalize before the feed-forward network (GELU after the first
linear) and add a third time. Blocks MUST NOT apply dropout.

#### Scenario: Block outputs track the reference layer by layer
- **WHEN** the layer observer captures the embedding output and each block output on the teacher-forced fixture
- **THEN** each observer's median per-row relative error sits at ratio 1.0000 (embedding) and between 1.076 and 1.113 (blocks 0 to 3) against the torch F16 baseline
- Proved by: `whisper-conform decoder-golden --layers <dir>` (record: `crates/colcheia-whisper-harness/results/conformance.md`, decoder per-layer table)

### Requirement: Attention scales the query before the head split and disables the routine's own scale

The attention projection MUST multiply the query by head_dim to the power of
minus one half before reshaping into heads and MUST pass a unit scale to the
attention routine so it applies no second scaling; keys and values MUST be
reshaped into heads the same way, self-attention MUST be causal with
bottom-right alignment, cross-attention MUST be non-causal, and the output MUST
be merged back before the output projection.

#### Scenario: Scaled-query attention matches the reference
- **WHEN** the teacher-forced logits golden runs
- **THEN** the candidate's median per-row relative error is at most twice the torch F16 baseline's (measured ratio 1.3177)
- Proved by: `whisper-conform decoder-golden`

#### Scenario: Causal diagonal at the cache convention
- **WHEN** a one-position incremental query attends over the filled window under the bottom-right alignment
- **THEN** its hidden state is bitwise identical to a one-position teacher-forced query, and poisoned unfilled slots change nothing
- Proved by: `whisper-conform decoder-cache-identity` (`one_position_query_bitwise_equal: true`, `cache_length_invariant_bitwise: true`)

#### Scenario: Unit scale reaches the routine
- **WHEN** the attention call is built
- **THEN** `AttentionModuleOptions.scale` is `Some(1.0)` with `CausalAlignment::BottomRight`
- Proved by: code reading of `crates/colcheia-whisper/src/decoder/attention.rs` (VERIFIED at burn `b4c723732`: `crates/burn-std/src/ops.rs:626-651`, `crates/burn-backend/src/backend/ops/modules/attention.rs:38-43`)

### Requirement: Key projections carry no bias

Every self- and cross-attention key projection MUST be built without a bias,
matching the checkpoint, which has no `k_proj.bias` tensor for any of the
eight attention instances; the query, value and output projections MUST carry
one.

#### Scenario: Module tree exposes no key-projection bias
- **WHEN** the decoder's module state paths are collected
- **THEN** none ends with `k_proj.bias` and the 100 paths match the checkpoint keys one to one
- Proved by: unit test `decoder_state_paths_match_every_checkpoint_key_once` (`cargo test -p colcheia-whisper --lib decoder_state_paths`)

### Requirement: Cross-attention keys and values are computed once per layer and reused

The cross-attention key and value projections MUST be computed from the
encoder output the first time a layer runs with a cache and stored; every
later step MUST read the stored pair without recomputation. Without a cache the
pair MUST be projected on every forward.

#### Scenario: Second incremental step reads the stored cross tensors
- **WHEN** a layer's second incremental forward runs against the same cache
- **THEN** the attention reads the stored cross keys and values and projects nothing
- Proved by: code reading of `crates/colcheia-whisper/src/decoder/attention.rs` (`cache.cross(layer)` then `cache.store_cross`); no test counts the projections

### Requirement: Self-attention cache writes at the committed length and reads the filled window

The cache MUST hold one key and one value tensor per layer of shape (batch,
heads, capacity, head_dim), zero-filled at allocation. A cached forward MUST
write the new position at index `len`, attend over the window `[0, len + 1)` so
the freshly written position is included, and MUST NOT change `len`; `len` MUST
advance only through an explicit advance after the forward succeeds.

#### Scenario: Write then read
- **WHEN** one position is written into a cache whose length is `len`
- **THEN** the returned keys and values cover positions `[0, len + 1)`, earlier positions are unchanged, and the length still reads `len` until `advance` is called
- Proved by: unit test `cache_writes_at_len_and_narrow_includes_the_new_position` (`cargo test -p colcheia-whisper --lib cache_`)

#### Scenario: Advance refuses to pass capacity
- **WHEN** `advance` is called on a cache whose length equals its capacity
- **THEN** it returns `CacheError::CapacityExceeded` and leaves the length unchanged
- Proved by: unit test `cache_advance_refuses_to_exceed_capacity`

### Requirement: Incremental cache writes accept exactly one position

A cached self-attention forward MUST pass exactly one query position per step;
a multi-position key or value, or one whose batch, head or head-dimension does
not match the cache layout, MUST be rejected with `CacheError::InvalidSelfInput`
and leave the cache untouched.

#### Scenario: Two positions rejected
- **WHEN** a two-position key and value are written
- **THEN** the write fails with `InvalidSelfInput` and the cache length is unchanged
- Proved by: unit test `cache_write_rejects_multi_position_incremental_input`

### Requirement: Attention never reads unfilled cache slots

The attention read window MUST stop at the filled region, so overwriting every
unfilled self-attention slot with a non-zero value before each step cannot
change any observed layer output or the final hidden state.

#### Scenario: Poison protocol
- **WHEN** every unfilled self-attention slot is filled with 1.0 before each incremental step of the teacher-forced fixture
- **THEN** every observed layer and the final hidden state are bitwise identical to the clean incremental run
- Proved by: `whisper-conform decoder-cache-identity` (`cache_length_invariant_bitwise: true`)

### Requirement: Logits are the final hidden state times the transposed token embedding

The decoder MUST project to `(batch, positions, config.vocab_size)` logits via
the tied token embedding; `tie_word_embeddings` SHALL be true (false is
refused at config validation).

#### Scenario: One parameter path serves embedding and output projection
- **WHEN** the module state paths are collected
- **THEN** exactly one path ends with `embed_tokens.weight` and none starts with `proj_out`
- Proved by: unit test `decoder_state_paths_match_every_checkpoint_key_once`; `tests/checkpoint.rs` `checkpoint_header_and_flex_load_cover_every_module_path`

#### Scenario: Logits shape on the fixture
- **WHEN** the 14-position fixture is teacher-forced
- **THEN** the logits have shape (1, 14, 51866) and are compared against the committed reference
- Proved by: `whisper-conform decoder-golden`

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

### Requirement: Decoder construction uses every module dimension from the configuration

The decoder, its blocks, attention instances and cache SHALL be built from the
configuration record: every dimension from `config.decoder_layers`,
`config.vocab_size`, `config.max_target_positions`, `config.d_model`,
`config.decoder_attention_heads`, `config.decoder_ffn_dim`,
`config.decoder_start_token_id` and `config.eos_token_id`. No module SHALL
hardcode any of these.

#### Scenario: Decoder constants are absent from the source
- **WHEN** the crate source is searched for the old constants at the task's end
- **THEN** `N_DECODER_LAYERS`, `VOCAB_SIZE`, `MAX_TARGET_POSITIONS`, `SOT_TOKEN` and `EOS_TOKEN` are absent from `src/decoder.rs` and `src/lib.rs`'s re-exports
- Proved by: `git grep -c 'pub const N_DECODER_LAYERS' -- crates/colcheia-whisper/src` printing 0 on each; the smoke test passes with the committed checkpoint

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
