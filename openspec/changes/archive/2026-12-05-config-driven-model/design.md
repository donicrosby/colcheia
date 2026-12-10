# Design: config-driven-model

Pins at design time: burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`
(0.23.0-pre.3), cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`
(0.12.0-pre.2), cubek `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`
(0.4.0-pre.2), as recorded in `AGENTS.md`. Reference: transformers 4.57.3
(torch 2.10.0+rocm7.13) read from the pinned image
`sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`
(the invocation is in `crates/colcheia-whisper/README.md`).

Checkpoint under `WHISPER_CHECKPOINT`: `sha256:542566a4...` (the model
directory the crate README names).

Every claim below is marked VERIFIED at a tag or commit with file and line,
or ASSUMED with the action that would settle it.

## Context

Fourteen compile-time constants name this checkpoint's dimensions across four
source files, the harnesses and the crate's public surface; they are listed in
the proposal's inventory and re-derived against `main` at
`23978d61639b27482d43887b94fe904c0af20a51` (this change's base). The change
replaces each with a field of a configuration record, adds a validation step
that cross-checks the record against the safetensors header, and refuses
fields the engine does not build.

## Facts with sources

### Checkpoint files

- `config.json`: `d_model` 1280, `encoder_layers` 32, `decoder_layers` 4,
  `encoder_attention_heads` 20, `decoder_attention_heads` 20, `encoder_ffn_dim`
  5120, `decoder_ffn_dim` 5120, `vocab_size` 51866, `max_source_positions`
  1500, `max_target_positions` 448, `num_mel_bins` 128, `num_hidden_layers` 32,
  `scale_embedding` false, `activation_function` "gelu", `decoder_start_token_id`
  50258, `eos_token_id` 50257, `begin_suppress_tokens` [220, 50256],
  `is_encoder_decoder` true, `use_cache` true, `use_weighted_layer_sum` false.
  No `tie_word_embeddings` key. — VERIFIED, read from the checkpoint
  directory `WHISPER_CHECKPOINT` names.
- `generation_config.json`: `decoder_start_token_id` 50258, `eos_token_id`
  50257, `begin_suppress_tokens` [220, 50257], `forced_decoder_ids`
  [[1, null], [2, 50360]], `suppress_tokens` 88 ids, `no_timestamps_token_id`
  50364, `max_length` 448, `lang_to_id` 100 entries, `task_to_id`
  `{"transcribe": 50360, "translate": 50359}`. — VERIFIED, read from disk.
- `preprocessor_config.json`: `n_fft` 400, `hop_length` 160, `feature_size`
  128, `sampling_rate` 16000. — VERIFIED, read from disk.
- `config.json` and `generation_config.json` disagree on
  `begin_suppress_tokens`: config has [220, 50256], generation has [220,
  50257]. The engine's current constant is the generation file's value. —
  VERIFIED, read from both files on disk.

### Safetensors header

- 588 entries: 487 under `model.encoder.`, 100 under `model.decoder.`, one
  `__metadata__` entry. — VERIFIED, parsed by `struct.unpack('<Q', ...)` on
  disk.
- Encoder formula: 7 + 32 × 15 = 487. The seven top-level:
  `conv1.{weight,bias}` [1280,128,3] and [1280], `conv2.{weight,bias}`
  [1280,1280,3] and [1280], `embed_positions.weight` [1500,1280],
  `layer_norm.{weight,bias}` [1280]. Per layer (0–31): `self_attn.k_proj.weight`
  [1280,1280] no bias, `q_proj.{weight,bias}`, `v_proj.{weight,bias}`,
  `out_proj.{weight,bias}`, `self_attn_layer_norm.{weight,bias}`,
  `final_layer_norm.{weight,bias}`, `fc1.{weight,bias}` [5120,1280] & [5120],
  `fc2.{weight,bias}` [1280,5120] & [1280]. — VERIFIED, same parse.
- Decoder formula: 4 + 4 × 24 = 100. The four top-level:
  `embed_tokens.weight` [51866,1280], `embed_positions.weight` [448,1280],
  `layer_norm.{weight,bias}` [1280]. Per layer (0–3): 24 tensors — the
  encoder's 15 plus nine cross-attention tensors:
  `encoder_attn.{q_proj.{weight,bias}, k_proj.weight (no bias),
  v_proj.{weight,bias}, out_proj.{weight,bias}}`,
  `encoder_attn_layer_norm.{weight,bias}`. — VERIFIED, same parse.
- No `model.decoder.proj_out.weight` and no `k_proj.bias` for any
  encoder or decoder layer. `embed_tokens.weight` [51866,1280] is the tied
  output projection. — VERIFIED, same parse.

### Reference construction (transformers 4.57.3, CPU container)

- `WhisperConfig.__init__` parameters and defaults (VERIFIED,
  `inspect.getsource` in the pinned image): `vocab_size` 51865, `num_mel_bins`
  80, `encoder_layers` 4, `encoder_attention_heads` 6, `decoder_layers` 4,
  `decoder_attention_heads` 6, `decoder_ffn_dim` 1536, `encoder_ffn_dim` 1536,
  `d_model` 384, `scale_embedding` False, `max_source_positions` 1500,
  `max_target_positions` 448, `begin_suppress_tokens` [220, 50256], `bos/eos`
  50256, `use_weighted_layer_sum` False. `tie_word_embeddings` defaults to
  True (from `PretrainedConfig`), and it is NOT in the checkpoint's
  `config.json`, so it resolves to True. `num_hidden_layers` is set to
  `encoder_layers` at init and is not read separately from the config; the
  checkpoint has both as 32.
- `WhisperForConditionalGeneration.__init__` (VERIFIED, same source): creates
  `self.proj_out = nn.Linear(config.d_model, config.vocab_size, bias=False)`.
  The model inherits `_tie_or_clone_weights` from `PreTrainedModel`, which
  ties `proj_out.weight` to `model.decoder.embed_tokens.weight` when
  `tie_word_embeddings=True`. At save, tied weights are stored once, so the
  safetensors file holds `model.decoder.embed_tokens.weight` and no
  `proj_out.weight`. Functionally, `logits = hidden @ embed.weightᵀ` is
  identical to `proj_out(hidden)` when the weights are tied.
- `WhisperEncoder.__init__` (VERIFIED, same source): builds `conv1 = Conv1d(num_mel_bins, d_model, 3, …)` and `conv2 = Conv1d(d_model, d_model, 3, stride=2, …)`, `embed_positions = Embedding(max_source_positions, d_model)`, `layers = [WhisperEncoderLayer(config) for _ in range(encoder_layers)]`, `layer_norm = LayerNorm(d_model)`. The `self.embed_scale = math.sqrt(embed_dim) if scale_embedding else 1.0` is computed but NEVER applied in `forward` — the positional add is `inputs_embeds + self.embed_positions(all_positions)` with no scaling. VERIFIED in the same source.
- `WhisperAttention.__init__` (VERIFIED, same source): builds `k_proj = nn.Linear(embed_dim, embed_dim, bias=False)`, `v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)`, `q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)`, `out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)`. The `bias: bool = True` parameter means q_proj, v_proj and out_proj get bias by default; k_proj never does.
- `WhisperDecoder.__init__` (VERIFIED, same source): builds `embed_tokens = Embedding(vocab_size, d_model)`, `embed_positions = Embedding(max_target_positions, d_model)`, `layers = [WhisperDecoderLayer(config, ...) for _ in range(decoder_layers)]`, `layer_norm = LayerNorm(d_model)`. `self.embed_scale` is computed but never applied in forward.
- `GenerationConfig.from_pretrained('/checkpoint')` (VERIFIED, same source): resolves `begin_suppress_tokens` to [220, 50257] (the generation file's value) and `suppress_tokens` to the 88-token list from `generation_config.json`. The generation file's values win when the two disagree; this is the reference's precedence.
- `WhisperFeatureExtractor.__init__` parameters (VERIFIED, same source): `feature_size` 80 (default), `sampling_rate` 16000, `hop_length` 160, `chunk_length` 30, `n_fft` 400. All configurable per checkpoint; the mel filterbank is computed from audio parameters at init, not stored.

### What varies across the Whisper family (VERIFIED against published Hub configs at revisions: tiny `169d4a43`, base `e37978b9`, small `973afd24`, medium `abdf7c39`, large-v3 `06f233fe`, large-v3-turbo `41f01f3f`; all fetched 2026-12-04)

Read `WhisperConfig` defaults above. Published checkpoints differ on:
`d_model` (384 tiny, 512 base, 768 small, 1024 medium, 1280 large-v3),
`encoder_layers` (4 tiny, 6 base, 12 small, 24 medium, 32 large-v3),
`decoder_layers` (4 tiny, 6 base, 12 small, 24 medium, 32 large-v3, 4 large-v3-turbo),
`encoder_ffn_dim` and `decoder_ffn_dim` (4 × d_model on large-v3,
proportional on others), `encoder_attention_heads` (6 default, 16 medium,
20 large-v3), `vocab_size` (51865 default, 51866 large-v3), `num_mel_bins`
(80 default, 128 large-v3), `scale_embedding` (false on Whisper, true on some
backports). Invariant across the family: the 400-point STFT, `hop_length`
160, `conv` kernel 3 × stride 1/2, `max_target_positions` 448, the
byte-level tokenizer alphabet. The default `tie_word_embeddings` is True for
whisper-large-v3-turbo; a distil variant with a separate output head may have
it false.

### Burn at the pin

- `EmbeddingConfig`, `LinearConfig`, `LayerNormConfig`, `Conv1dConfig` and the
  attention module in `crates/burn-nn` and `crates/burn-cubecl` at
  `b4c723732` all take runtime values (no const generic carries a dimension);
  a module built from a record runs the same kernels. — VERIFIED by code
  reading of `crates/burn-nn/src/modules/{embedding,linear,norm}.rs` and
  `crates/burn-cubecl/src/ops/modules/{conv1d,attention}.rs` at
  `b4c723732`; expected shapes are scalars passed to `Tensor::zeros` and
  `Tensor::from_data`. A runtime value of the same magnitude leaves every
  kernel shape unchanged. (The existing code already builds Conv1d from
  runtime channels.)
- The attention strategy (`autotune` on vs off) dispatches the same
  irrespective of how the head count or width was arrived at. — VERIFIED,
  `crates/burn-cubecl/src/kernel/attention/base.rs` at `b4c723732`.

### Existing proofs

- `tests/checkpoint.rs` `checkpoint_header_and_flex_load_cover_every_module_path`:
  bidirectional key proof over 487 encoder + 100 decoder header keys against
  module state paths, host backend, `WHISPER_CHECKPOINT` set.
- `decoder_state_paths_match_every_checkpoint_key_once`: host-side unit test,
  `2 + 2 + N_DECODER_LAYERS × 24` = 100. Replaced by `2 + 2 + decoder_layers × 24`.
- `production_decoder_constants_match_checkpoint_dimensions`: asserts the
  constants. REMOVED — the configuration record replaces it.
- Conformance: `golden`, `frontend`, `property`, `decoder-golden`,
  `decoder-greedy`, `decoder-cache-identity`, `decoder-golden-incremental`,
  `decoder-batch-invariance`, `loader --check-all-keys`.
- Golden provenance: `golden/PROVENANCE.json` records the reference stack,
  model revision `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` and array hashes.

## Decisions with reasons

### One configuration record, serde-derived from config.json

The record is `WhisperModelConfig`, parsed from `config.json` beside
`model.safetensors` with `serde(rename_all = "snake_case")`. Required fields
with their checkpoint types: `d_model: u32`, `encoder_layers: u32`,
`decoder_layers: u32`, `encoder_attention_heads: u32`,
`decoder_attention_heads: u32`, `encoder_ffn_dim: u32`, `decoder_ffn_dim: u32`,
`vocab_size: u32`, `max_source_positions: u32`, `max_target_positions: u32`,
`num_mel_bins: u32`, `decoder_start_token_id: u32`, `eos_token_id: u32`.
Optional fields with the reference defaults at 4.57.3:
`scale_embedding: bool = false`, `tie_word_embeddings: bool = true`,
`activation_function: String = "gelu"`, `use_weighted_layer_sum: bool = false`.
`num_hidden_layers` is read but gated against `encoder_layers` (the reference
sets them equal; a file where they differ is refused). Unknown fields are
silently ignored (the checkpoint may carry `architectures`, `torch_dtype` and
others the engine does not consume).

Derived fields: `head_dim = d_model / encoder_attention_heads` (never
serialized, computed at construction).

Reason: `config.json` directly names the dimensions the modules need; the
generation file is only for token lists and prefix resolution. One record
with serde keeps the construction APIs clean and gives a compile-time
guarantee that every accessed field exists.

### Generation constants from generation_config.json, with precedence over config.json when they disagree

The engine reads `suppress_tokens`, `begin_suppress_tokens`,
`forced_decoder_ids`, `no_timestamps_token_id`, `max_length`, and the
language-to-id and task-to-id tables from `generation_config.json`. When a
field exists in both files and they disagree (`begin_suppress_tokens` is
[220, 50257] in generation and [220, 50256] in config), the generation file's
value is used — matching the reference's `GenerationConfig.from_pretrained`.
The `decoder_start_token_id` and `eos_token_id` are also read from the
generation config, cross-checked against the model config, and refused on
mismatch.

Reason: the reference's own effective config reads `generation_config.json`
and overrides the model config's values; matching this precedence avoids
silent drift. The two disagree in the committed checkpoint; using the
config.json value would suppress a different token set and alter the output.

### Architecture constants that stay

`CONV2_STRIDE = 2` stays because every Whisper checkpoint uses stride 2 for
the second stem convolution — it is a property of the architecture, not the
checkpoint. The 400-point STFT (`N_FFT = 400`, `HOP_LENGTH = 160`,
`WIN_LENGTH = 400`) stays because the preprocessor config records the same
values for every Whisper model, and the embedded Hann window and filterbank
are fixed-shape arrays. The committed `tokenizer.json` stays embedded. The FFT
is the architecture's; the engine builds no other size.

### Frontend: embedded arrays checked against the record

The committed Hann window [400] and mel filterbank [128, 201] stay embedded,
but construction refuses a configuration whose `num_mel_bins` is not 128
(shape mismatch with the embedded filterbank) or whose `n_fft` is not 400
(window shape mismatch). The `preprocessor_config.json` is read only for the
cross-check; the frontend does not regenerate the arrays.

Reason: regenerating the mel filterbank per checkpoint needs `torchaudio`
(mel-scale math with Slaney parameters), which is a non-goal. The embedded
arrays at `(128, 201)` and `(400,)` match exactly one mel-bin count and one
FFT size. A checkpoint with different frontend parameters is refused rather
than mis-fed.

### Fields this change refuses

The engine refuses with a structured error naming the field, the configured
value and the expected value:
- `scale_embedding: true` — the reference computes `embed_scale = √d_model`
  when `scale_embedding` is true (assigned at `modeling_whisper.py:606` and
  `:750`) but the forward code never applies it (the positional add at `:685`
  and `:890` is unscaled), so the forward with `scale_embedding: true` would
  produce identical reference output on this checkpoint; the refusal stays
  because the engine has no golden for a configuration where the flag is
  set, and untested numerics are the defect class the Pitfalls name.
- `tie_word_embeddings: false` — the safetensors header would need
  `proj_out.weight`; the engine uses the tied form and has no separate output
  projection module.
- `activation_function != "gelu"` — the engine's activation is GELU (exact
  erf form) and no other function has been tested.
- `use_weighted_layer_sum: true` — the reference can sum layer outputs with
  learned weights but the engine does not.
- `encoder_layers != num_hidden_layers` — the reference sets them equal; a
  case where they differ is a config defect.

The frontend-level refusals (`num_mel_bins != 128`, `n_fft != 400`) are
specified in the frontend delta — the configuration record carries the field
but the refusal is scoped to the frontend's construction.

Building any of these is a later change with its own golden. Each refusal is a
scenario in the delta.

### The loader's two counts become formulas

`encoder_tensor_count = 7 + encoder_layers × 15` and `decoder_tensor_count = 4
+ decoder_layers × 24`, proved against the header before any tensor moves. The
bidirectional key proof stays, over the record-built tree. The loader's report
names the actual and expected counts, the configured layer count and the
formula.

### No separate output-projection module

The engine keeps the transposed token embedding as the output projection. The
reference creates `proj_out = nn.Linear(d_model, vocab_size, bias=False)` and
ties it to `embed_tokens` through the inherited `_tie_or_clone_weights`. At
save, only the tied copy is stored, so the safetensors file has
`model.decoder.embed_tokens.weight` and no `proj_out.weight`. Both approaches
compute `logits = hidden_states @ embed_tokens.weightᵀ`; they are functionally
equivalent when `tie_word_embeddings=True`. A checkpoint with
`tie_word_embeddings=False` is refused (above), so no split output path is
needed.

### The production prefix resolved from the generation config

The production forced prefix (start, language, task, no timestamps) is
resolved from the generation config's tables: `decoder_start_token_id`,
`lang_to_id["<|en|>"]`, `task_to_id["transcribe"]`,
`no_timestamps_token_id`. This checkpoint reads [50258, 50259, 50360, 50364],
the same as the current constant. A second checkpoint may have different
language or task IDs; resolving from its own config makes the engine
configurable without changing the prefix logic.

### The golden provenance guards config drift

The harness reads its expected shapes from the configuration record but checks
that `config.json`'s sha256 matches a field in `golden/PROVENANCE.json`. A
checkpoint whose configuration disagrees with the golden generator's is
refused before any forward runs. The generator records
`config_sha256` beside the existing `model_revision` on its next regeneration
(procedural: add the field, re-run to populate it). Until then, the harness
asserts `config.json`'s sha256 matches the pinned value
`c5b526b3e3cd64cd8940dabb45e8ba726629e22d8ed389c29b552f9140daf04a` (read
from the committed checkpoint on disk) and the committed
`golden/PROVENANCE.json`'s `model_revision`
`41f01f3fe87f28c78e2fbf8b568835947dd65ed9`.

Reason: the shapes the harness asserts today (`(1, 128, 3000)`, `(1, 1500,
1280)`, `(1, 14, 51866)`) are hardcoded; reading them from the record makes
the harness configurable but only if the shapes still belong to the committed
fixture — the sha256 guard prevents the harness from silently comparing the
wrong arrays.

### Proof that construction generalizes (no GPU run on a second checkpoint)

(a) On the committed checkpoint, every sub-test of `whisper-conform` passes,
the bidirectional key proof holds over the record-built tree, and the
state-name count test is rewritten over the record's formulas. (b) On the host
backend, the encoder and decoder are built from the published `config.json` of
`openai/whisper-small` at Hub revision `973afd24965f72e36ca33b3055d56a652f456b4d` — `d_model` 768,
`encoder_layers` 12, `decoder_layers` 12, `encoder_attention_heads` 12,
`decoder_attention_heads` 12, `encoder_ffn_dim` 3072, `decoder_ffn_dim` 3072,
`vocab_size` 51865, `num_mel_bins` 80 (all nine listed fields differ from the
committed checkpoint: layer counts, head counts, vocabulary, `d_model`,
feed-forward dimensions and `num_mel_bins`). The module tree's state names are compared to the
reference's own: `WhisperForConditionalGeneration(WhisperConfig(...).
state_dict().keys()`, run on CPU in the pinned reference image, committed as a
fixture with its sha256. (c) The refusals, each with its text, are tested on
the host backend with a synthetic config. (a) is a pin against overreach and
runs on the HIP device; (b) and (c) do not touch the GPU.

### Tokenizer checked against the record's vocab_size

The committed `tokenizer.json` is parsed; its vocabulary size (the number of
entries under `model.vocab` in the JSON) is cross-checked against
`config.vocab_size` and the embedding table's row count. A mismatch is
refused. The byte-level alphabet and the special-token range stay as the
tokenizer's own constants.

## Alternatives discarded

- **Reading the module state names from the reference by hand**: rejected
  because a handwritten list drifts silently; the reference's own
  `state_dict().keys()` is the oracle.
- **A second checkpoint on the GPU in this change**: rejected because the GPU
  regression guard and the host-side construction proof together bound the
  change without a second expensive run.
- **`head_dim` from the config**: rejected because it is derived
  (`d_model / encoder_attention_heads`) and not a checkpoint field; storing it
  invites drift. Both the reference and the engine compute it.
- **Removing `num_hidden_layers`**: the field is in the checkpoint and is
  gated against `encoder_layers`; a checkpoint where they differ is a config
  defect and is refused.

## Risks

- **The config.json sha256 guard**: a matching model revision but a different
  config sha256 would mean the golden generator and the runner see different
  configurations; the guard catches it, but only after the runner starts. The
  risk is a confusing error message; the mitigation is the provenance field
  check.
- **A second Whisper checkpoint that omits a field this change declares
  required**: the reference's own defaults (above) fill every field the
  checkpoint may omit; the record applies them and a missing required field is
  a serde error with the field name.
- **The generation config's `forced_decoder_ids` carrying a null language**:
  `[1, null]` means "use the task token from generation config". The engine
  resolves this to the `lang_to_id` entry for the language it was asked to
  transcribe; the production prefix always starts with English.

## Open questions

- Whether `WhisperFeatureExtractor.__init__` reads `feature_size` from its own
  init parameter or from the config object at 4.57.3: the source shows it
  takes it as an init parameter, and the preprocessor config provides it. The
  frontend requirement states what the engine does and what it cross-checks.
- The exact `config_sha256` field name in `golden/PROVENANCE.json`: settled at
  implementation when the generator regenerates the fixture.
- Whether a non-Whisper checkpoint whose `config.json` carries different key
  names is diagnosed with a clear "unknown model type" message or a serde
  error on missing fields: the design opts for the latter (missing required
  field → serde error naming the field), which is explicit but not friendly.
  A `model_type` field check is cheap and more helpful; the implementation
  decides.

## What is not built

No code in this change: the deltas under `specs/` describe what must be, the
`tasks.md` lists implementation cards each ending in a gate, and none of them
are built here. No GPU run and no timed figure. The change is archived only
when the implementation lands.
