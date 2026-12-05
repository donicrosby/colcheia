## REMOVED Requirements

### Requirement: Decoder constants match the checkpoint's dimensions

## ADDED Requirements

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

## MODIFIED Requirements

### Requirement: Decoder forward sums token and learned position embeddings before the blocks

The decoder MUST look up each input token in the token embedding table
(`[config.vocab_size, config.d_model]`), add the learned position embedding
(`[config.max_target_positions, config.d_model]`, offset by the cache length),
run `config.decoder_layers` blocks and apply the final LayerNorm.

#### Scenario: Teacher-forced forward on the committed fixture
- **WHEN** the decoder runs over the committed 14-token input with the encoder output of the golden mel and no cache
- **THEN** the final hidden state projects to logits that meet the conformance rule against the torch reference
- Proved by: `whisper-conform decoder-golden` (record: `crates/colcheia-whisper/results/conformance.md`, "Teacher-forced logits golden")

#### Scenario: Learned position table indexed at the cache offset
- **WHEN** an incremental forward runs with a cache that already holds `len` committed positions
- **THEN** the single input token receives the position embedding at row `len`
- Proved by: `crates/colcheia-whisper/src/decoder.rs` (`forward_observed` narrows `embed_positions.weight` at the offset); `whisper-conform decoder-cache-identity` compares the result with the batched forward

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
