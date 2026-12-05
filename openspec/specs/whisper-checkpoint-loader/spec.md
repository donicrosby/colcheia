# whisper-checkpoint-loader Specification

## Purpose

Loads the Whisper checkpoint's encoder tensors from a Hugging Face
`model.safetensors` file into the Burn encoder's module record. The loader
remaps checkpoint keys onto module state paths, keeps the checkpoint's F16
bytes uncast, proves the remap is a bijection against the real header, and
accounts for every tensor in the file, refusing any load that is not exactly
the 487 encoder tensors applied plus the 100 decoder tensors left unused.

## Requirements

### Requirement: Checkpoint keys are remapped onto module state paths
The loader SHALL remap checkpoint keys to module state paths with four ordered
patterns, each applied to the previous result: strip the leading
`model.encoder.`, nest `conv1.` and `conv2.` under `stem.`, and spell
normalization `weight` and `bias` as `gamma` and `beta`. Every other field
name and layer index SHALL pass through unchanged, so the 32 blocks need no
index rule: the visitor emits `layers.0.` through `layers.31.`, the
checkpoint's own spelling.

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

### Requirement: The positional embedding is loaded from the checkpoint
The encoder's learned positional embedding SHALL be a `[1500, 1280]` parameter
at state path `embed_positions.weight`, zero at construction, filled from
checkpoint tensor `model.encoder.embed_positions.weight` once the prefix is
stripped; the trained value MUST be loaded and never recomputed from
sinusoids. A bare tensor field would be invisible to the module visitor, which
forwards only fields that implement the module trait.

#### Scenario: The positional table is a visited parameter at the checkpoint path
- **WHEN** the encoder is constructed and visited
- **THEN** `embed_positions.weight` is among the 487 state paths, shaped
  `[1500, 1280]` and zero until the load
- Proved by: `encoder_state_names_are_the_checkpoint_keys`
  (`crates/colcheia-whisper/src/encoder.rs`) and `WhisperEncoder::new`, which
  builds the table from `Tensor::zeros([MAX_SOURCE_POSITIONS, D_MODEL])`

#### Scenario: The loaded table drives a conformant forward
- **WHEN** the golden mel is encoded with the checkpoint-loaded table
- **THEN** the output passes the golden rule at 1.0492× the torch F16 baseline
- Proved by: `whisper-conform golden`
  (`crates/colcheia-whisper/results/conformance.md`, "Stem as F32 unfold +
  GEMM")

### Requirement: The module record exposes exactly the checkpoint's parameter paths
The encoder's module tree SHALL expose 487 parameter paths: 7 at the top level
(the two stem convolutions' weight and bias, the positional embedding, the
final norm's scale and offset) and 15 per block over 32 blocks. The
self-attention key projection SHALL be constructed with `bias: false` because
the checkpoint carries no `k_proj.bias` tensor for any layer; every other
projection and every normalization SHALL keep its bias, and no path ending in
`k_proj.bias` SHALL exist anywhere in the tree.

#### Scenario: The production attention has a key weight and no key bias
- **WHEN** `SelfAttention::new` builds the production projections on any
  device and the result is visited
- **THEN** the state names include `k_proj.weight` and exclude `k_proj.bias`
- Proved by: `production_self_attention_has_no_k_projection_bias`
  (`crates/colcheia-whisper/src/encoder.rs`)

#### Scenario: A toy-width twin of the encoder carries the 487 paths
- **WHEN** a twin of `WhisperEncoder::new` with 4-wide dimensions and the
  production field names, subtree and 32-block range is visited
- **THEN** 487 state paths are found, none ending in `k_proj.bias`, and after
  the `gamma`/`beta` alias is undone they equal the expected checkpoint list
- Proved by: `encoder_state_names_are_the_checkpoint_keys`
  (`crates/colcheia-whisper/src/encoder.rs`)

### Requirement: The checkpoint's F16 bytes are loaded without a cast
The loader SHALL set the device's float dtype to F16 before the module is
initialized (and leave the device alone when it already defaults to F16), open
the F16 checkpoint through the store's default identity adapter, and let the
PyTorch adapter transpose linear weights without changing any tensor's dtype;
no tensor SHALL be cast at load.

#### Scenario: A loaded encoder produces F16 output on the device
- **WHEN** the encoder is loaded on the HIP device and run on a zero mel
- **THEN** the output dtype is F16
- Proved by: `zero_mel_forward_produces_finite_encoder_output`
  (`crates/colcheia-whisper/tests/device_smoke.rs`); the identity path is read
  at burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`
  (`crates/burn-store/src/safetensors/store.rs`, default adapter binding) and
  no round-trip test pins it

#### Scenario: A second load on the same device skips the dtype configuration
- **WHEN** the encoder is loaded and then the decoder is loaded on the same
  host device in one process
- **THEN** the second load finds the device already at F16 and does not
  reconfigure it
- Proved by: the `float_dtype != F16` branch in `load_encoder_report`
  (`crates/colcheia-whisper/src/loader.rs`), exercised by
  `checkpoint_header_and_flex_load_cover_every_module_path`, which loads both
  halves on one `flex` device

### Requirement: Every checkpoint tensor is accounted for or the load is refused
After one application pass the loader SHALL return the store's own applied,
missing and unused counts with the encoder, and SHALL refuse with a validation
error naming the counts unless there are no apply errors, no missing
parameters, exactly 487 applied tensors and exactly 100 unused, every unused
name starting with `model.decoder.`. The store SHALL be opened partial; the
path SHALL name `model.safetensors` itself.

#### Scenario: The full checkpoint loads with the expected counts
- **WHEN** the encoder is loaded from the full checkpoint on the host backend
  or on the device
- **THEN** the load succeeds with applied 487, missing 0 and unused 100
- Proved by: `checkpoint_header_and_flex_load_cover_every_module_path`
  (`crates/colcheia-whisper/tests/checkpoint.rs`; the header holds 487 encoder
  and 100 decoder keys, and `load_encoder` succeeds on `flex`) and
  `zero_mel_forward_produces_finite_encoder_output` (the device load succeeds)

#### Scenario: Any other accounting is refused
- **WHEN** an unused tensor does not start with `model.decoder.`, a parameter
  is missing, an apply error occurs, or either count differs
- **THEN** the loader returns a `ValidationFailed` error reading
  "checkpoint application mismatch: applied=…, missing=…, unused=…" and no
  encoder
- Proved by: nothing pins this; no test builds a mismatched checkpoint

### Requirement: The remapping is proven bijective against the real checkpoint header
The repository SHALL carry an integration test that reads the encoder tensor
names from the safetensors header, loads the encoder on the host backend with
the production loader and asserts the remap is a bijection: equal counts,
unique module paths, every source key remapped, remapped names equal to the
module paths. The same assertion MUST fail when a source key or a module path
is renamed. The test SHALL be ignored by default and run only with
`WHISPER_CHECKPOINT` set.

#### Scenario: The proof passes against the committed checkpoint
- **WHEN** the host command
  `cargo test --locked -p colcheia-whisper --no-default-features -- --ignored --skip zero_mel_forward_produces_finite_encoder_output`
  runs with `WHISPER_CHECKPOINT` set
- **THEN** the encoder bijection holds over 487 keys and the test passes
- Proved by: `checkpoint_header_and_flex_load_cover_every_module_path`
  (`crates/colcheia-whisper/tests/checkpoint.rs`); the command is in
  `crates/colcheia-whisper/README.md`

#### Scenario: A renamed path breaks the proof
- **WHEN** a source key or a module path in the proof is renamed
- **THEN** the bijection assertion fails
- Proved by: the test's `catch_unwind` controls, which rename
  `embed_positions.weight` on each side and add a synthetic `k_proj.bias`
  path; those controls run on the decoder half's names, and the encoder's
  bijection has no negative control of its own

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
