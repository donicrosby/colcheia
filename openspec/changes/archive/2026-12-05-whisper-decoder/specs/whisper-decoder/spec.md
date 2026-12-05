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

## ADDED Requirements

### Requirement: Decoder forward sums token and learned position embeddings before the blocks

The decoder MUST look up each input token in the token embedding table, add
the learned position embedding of its absolute position (offset by the cache
length when a cache is present), run the blocks in order and apply the final
LayerNorm. Positions MUST come from the checkpoint's learned table, never a
sinusoidal one, and MUST NOT be scaled by the square root of the model width.

#### Scenario: Teacher-forced forward on the committed fixture
- **WHEN** the decoder runs over the committed 14-token input with the encoder output of the golden mel and no cache
- **THEN** the final hidden state projects to logits that meet the conformance rule against the torch reference
- Proved by: `whisper-conform decoder-golden` (record: `crates/colcheia-whisper/results/conformance.md`, "Teacher-forced logits golden")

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
- Proved by: `whisper-conform decoder-golden --layers <dir>` (record: `results/conformance.md`, decoder per-layer table)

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

The decoder MUST project the normalized hidden state to vocabulary logits with
the token embedding table's transpose and reshape to (batch, positions,
vocabulary); it MUST NOT hold a separate output-projection parameter, and the
tied table carries no bias.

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
- Proved by: `whisper-conform decoder-golden` (record: `results/conformance.md`)

#### Scenario: No explicit F32 cast in the block
- **WHEN** the block source is read
- **THEN** `gelu` and the attention call take the F16 tensor and only `LayerNorm` widens internally
- Proved by: code reading of `crates/colcheia-whisper/src/decoder/block.rs` and `crates/burn-nn/src/modules/norm/layer.rs` (`forward`) at burn `b4c723732`

### Requirement: Decoder constants match the checkpoint's dimensions

The built decoder's layer count, vocabulary size, maximum positions, model
width, head count, head dimension and feed-forward width MUST equal the
checkpoint's: 4, 51866, 448, 1280, 20, 64 and 5120. The start-of-transcript
token MUST be 50258 and the end-of-sequence token, also used as pad, 50257.

#### Scenario: Constants against the checkpoint
- **WHEN** the constant test runs
- **THEN** `N_DECODER_LAYERS`, `HEAD_DIM`, `VOCAB_SIZE`, `MAX_TARGET_POSITIONS`, `D_MODEL`, `N_HEADS` and `FFN_DIM` read 4, 64, 51866, 448, 1280, 20 and 5120
- Proved by: unit test `production_decoder_constants_match_checkpoint_dimensions`; the Whisper-large-v3-turbo config loaded at the pinned reference image (transformers 4.57.3)
