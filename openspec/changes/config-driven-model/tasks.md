# Tasks

Every box is open; nothing is built under this change. Tasks run in order, each
gated on the one before it.

## Configuration record and validation

- [x] Implement `WhisperModelConfig` in `crates/colcheia-whisper/src/config.rs`:
  serde-derived from `config.json` beside `model.safetensors`; required fields
  named in the design, optional fields with the reference's defaults at
  transformers 4.57.3, cross-check of `num_hidden_layers` against
  `encoder_layers` at construction, refusal of every field this change refuses
  (design § Fields this change refuses) with structured errors naming the
  field, the configured value and the expected value. Gate: a new `config`
  module builds on the host backend; a unit test `valid_config_is_parsed`
  round-trips the committed checkpoint's `config.json` and asserts every field
  against the values above; a separate test per refusal condition asserts the
  error text; `cargo test -p colcheia-whisper --lib config` passes.

- [x] Implement the safetensors header cross-check: read the header (8-byte
  length, then JSON, no tensor data), verify `7 + encoder_layers × 15`
  encoder keys and `4 + decoder_layers × 24` decoder keys, and assert the
  shape of every top-level tensor as a function of the config fields
  (`embed_tokens.weight` is `[vocab_size, d_model]`, `conv1.weight` is
  `[d_model, num_mel_bins, 3]`, `embed_positions.weight` is
  `[max_target_positions, d_model]` if its key has `decoder` prefix, etc.),
  refusing on mismatch with the field name, the configured value and the
  header's actual. Gate: host-side test
  `header_cross_check_passes_on_committed_checkpoint` with
  `WHISPER_CHECKPOINT` set; separate tests
  `header_mismatching_layer_count_is_refused` and
  `header_mismatching_embed_shape_is_refused` with synthetic headers;
  `cargo test -p colcheia-whisper --lib config` passes.

## Encoder from the record

- [x] Rewrite `WhisperEncoder::new`, `ConvStem::new`, `EncoderBlock::new` and
  `SelfAttention::new` to take `&WhisperModelConfig` instead of constants:
  `N_MELS`, `D_MODEL`, `N_HEADS`, `HEAD_DIM`, `FFN_DIM`,
  `MAX_SOURCE_POSITIONS` and `N_LAYERS` removed from `src/encoder.rs`;
  `conv1` channels become `(config.num_mel_bins, config.d_model)`, `conv2`
  becomes `(config.d_model, config.d_model)`, `CONV2_STRIDE` stays as an
  architecture constant; attention projections take
  `(config.d_model, config.d_model)`; the positional table is
  `[config.max_source_positions, config.d_model]`; the block loop ranges
  `0..config.encoder_layers`. Gate: the smoke test
  `zero_mel_forward_produces_finite_encoder_output` passes on the HIP device
  with the committed checkpoint; `encoder_state_names_are_the_checkpoint_keys`
  passes on the host backend with `WHISPER_CHECKPOINT` set;
  `whisper-conform golden` and `whisper-conform property` pass unchanged.

- [x] Rewrite the encoder's unit tests that name a constant directly: replace
  `D_MODEL`, `N_HEADS`, `N_LAYERS` etc. with values from a test config.
  Gate: `cargo test -p colcheia-whisper --lib encoder` passes on the host
  backend.

## Decoder, cache and generation from the record

- [x] Rewrite `WhisperDecoder::new`, `WhisperDecoderBlock::new`,
  `MultiHeadAttention::new` and `KVCache::new` to take
  `&WhisperModelConfig`: `N_DECODER_LAYERS`, `VOCAB_SIZE`,
  `MAX_TARGET_POSITIONS`, `SOT_TOKEN`, `EOS_TOKEN` removed from
  `src/decoder.rs` and `src/lib.rs`'s re-exports; the token embedding is
  `[config.vocab_size, config.d_model]`; the positional table
  `[config.max_target_positions, config.d_model]`; the FFN
  `(config.d_model, config.decoder_ffn_dim)`; the cache capacity is
  `config.max_target_positions`, its head count `config.decoder_attention_heads`.
  Gate: `decoder_state_paths_match_every_checkpoint_key_once` (rewritten over
  `config.decoder_layers`) passes on the host backend;
  `whisper-conform decoder-golden`, `decoder-greedy`, `decoder-cache-identity`,
  `decoder-golden-incremental` and `decoder-batch-invariance` pass unchanged.

- [x] Read `suppress_tokens`, `begin_suppress_tokens`, `forced_decoder_ids`,
  `no_timestamps_token_id` and `max_length` from `generation_config.json`,
  using the generation file's precedence over config.json when the two
  disagree. Resolve the production prefix from the generation config's
  language and task tables. Gate: `cargo test -p colcheia-whisper --lib
  generate` passes; the suppression lists read from the generation config on
  the committed checkpoint equal the current constants byte for byte.

- [x] Cross-check the committed `tokenizer.json`'s vocabulary size against
  `config.vocab_size` and the embedding table's row count at construction,
  both on host and device, refusing on mismatch. Gate:
  `cargo test -p colcheia-whisper --lib tokenizer` passes; a host-side test
  with a synthetic config whose `vocab_size` differs from the tokenizer's is
  refused.

## Loader from the record

- [x] Rewrite `load_encoder_report` and `load_decoder_report` to take
  the config and assert the applied, missing and unused counts against
  `7 + config.encoder_layers × 15` and `4 + config.decoder_layers × 24`.
  Gate: `checkpoint_header_and_flex_load_cover_every_module_path` passes on
  the host backend with `WHISPER_CHECKPOINT` set; `whisper-conform loader
  --check-all-keys` prints applied 587, unused 0, missing 0.

## Harnesses from the record

- [x] Rewrite `whisper-conform` and `whisper-rtf` to read their expected
  shapes from the configuration record: `VOCAB_SIZE`, `ENCODER_ROWS`,
  `ENCODER_COLS`, `FRONTEND_ROWS`, `FRONTEND_COLS`, `DECODER_COLS`, `FEATURES`
  removed from the binaries; every shape assertion reads from the config built
  from the checkpoint directory. Gate: every sub-test of `whisper-conform`
  passes; `whisper-rtf run` reports the same shapes as before.

- [ ] Guard the harness against config drift: assert that `config.json`'s
  sha256 matches a new field `config_sha256` in `golden/PROVENANCE.json`, or
  until the generator is re-run, assert `config.json`'s sha256 matches
  the pinned value `c5b526b3e3cd64cd8940dabb45e8ba726629e22d8ed389c29b552f9140daf04a`
  recorded in the design. Gate: the guard fires (refuses to
  run) on a checkpoint with a different config sha256; a host-side test pins
  it.

## Second-configuration state-name proof

- [ ] Build the encoder and decoder from the published `config.json` of
  `openai/whisper-small` at Hub revision `973afd24965f72e36ca33b3055d56a652f456b4d` (`d_model` 768,
  `encoder_layers` 12, `decoder_layers` 12, `encoder_attention_heads` 12,
  `decoder_attention_heads` 12, `encoder_ffn_dim` 3072, `decoder_ffn_dim`
  3072, `vocab_size` 51865, `num_mel_bins` 80 — differences: layer count,
  head count, vocabulary, `d_model`, `encoder_ffn_dim`), on the host
  backend, and compare the module tree's state names against the
  reference's: `WhisperForConditionalGeneration(WhisperConfig(...))
  .state_dict().keys()` run on CPU in the pinned reference image, committed
  as a fixture with its sha256. The tokenizer cross-check applies to the
  committed tokenizer's construction only (51866 entries) and must not
  refuse a 51865-vocabulary second configuration. Gate: the two sets are
  equal after remapping, and `cargo test -p colcheia-whisper -- --ignored
  second_checkpoint_state_names_match_reference` passes.

## GPU regression guard

- [ ] Run `whisper-conform` (every sub-test the crate README names) on the
  committed checkpoint in one session under the memory probe with autotune
  off, alone on the accelerator (no other GPU work during the session), and
  record the figures in `results/conformance.md` as a regression guard: the
  same golden ratios within the 2× line, the same property results, no NaN,
  no Inf. Gate: the record carries the full run table (sub-test, time,
  memory peak) and the config sha256; every figure agrees with the existing
  record within the golden rule.

## Close-out

- [ ] Run `scripts/openspec-validate.sh` and `uvx --from pre-commit pre-commit
  run --all-files`, then `tools/check-public-surface.sh repo main`. Gate:
  `openspec: OK`, every commit-time check passes, the public-surface check is
  clean over the landed range, and no open boxes remain.
