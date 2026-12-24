# model-configuration Specification

## Purpose

A configuration record built from the checkpoint directory's `config.json` and
`generation_config.json` drives every module, the loader and the harnesses, so
the engine loads any Whisper checkpoint whose dimensions those files name,
refusing unsupported settings. The record is validated against the safetensors
header before any tensor moves.

## Requirements

### Requirement: The configuration record carries every dimension the modules need

The engine SHALL build one `WhisperModelConfig` from `config.json` beside
`model.safetensors`, carrying every integer dimension the modules need. The
full field set with committed values is enumerated in the scenario.

#### Scenario: The committed checkpoint's config parses with every field matching
- **WHEN** the committed checkpoint's `config.json` is read through `serde`
- **THEN** `d_model` is 1280, `encoder_layers` 32, `decoder_layers` 4,
  `encoder_attention_heads` 20, `decoder_attention_heads` 20, `encoder_ffn_dim`
  5120, `decoder_ffn_dim` 5120, `vocab_size` 51866, `max_source_positions`
  1500, `max_target_positions` 448, `num_mel_bins` 128,
  `decoder_start_token_id` 50258, `eos_token_id` 50257,
  `scale_embedding` false, `tie_word_embeddings` true, `activation_function`
  "gelu"
- Proved by: unit test `valid_config_is_parsed` in `src/config.rs` on the host
  backend

#### Scenario: A missing required field is a serde error
- **WHEN** a config omits `d_model`
- **THEN** the parse fails with a serde error naming the missing field
- Proved by: unit test (host-side, synthetic config)

### Requirement: Derived fields are computed, never stored

The record SHALL expose `head_dim` = `d_model / encoder_attention_heads` and
`decoder_head_dim` = `d_model / decoder_attention_heads` as computed methods,
never as serialized fields, and SHALL assert exact division at construction.

#### Scenario: Head dim on the committed checkpoint
- **WHEN** the committed config is parsed
- **THEN** `head_dim()` is 64 (1280 / 20) and `decoder_head_dim()` is 64
- Proved by: `valid_config_is_parsed`

### Requirement: Generation config values override those from config.json when they disagree

The engine SHALL read `suppress_tokens`, `begin_suppress_tokens`,
`forced_decoder_ids`, `max_length`, and the language and task id tables from
`generation_config.json`, with the generation file winning on disagreement.

#### Scenario: Precedence on the committed checkpoint
- **WHEN** `begin_suppress_tokens` is read from `generation_config.json` [220, 50257] and from `config.json` [220, 50256]
- **THEN** the effective value is [220, 50257], the generation file's
- Proved by: unit test `generation_precedence_on_committed_checkpoint` reading both files

### Requirement: The safetensors header is cross-checked against the configuration

Before any tensor load, the engine SHALL verify: encoder key count =
`7 + encoder_layers × 15`, decoder key count = `4 + decoder_layers × 24`,
and every top-level tensor shape matches its configured dimension. A mismatch
SHALL be refused.

#### Scenario: Header cross-check passes on the committed checkpoint
- **WHEN** the header is read from the committed `model.safetensors`
- **THEN** 487 encoder and 100 decoder keys are verified against `7 + 32 × 15` and `4 + 4 × 24`, and `embed_tokens.weight` is `[51866, 1280]`
- Proved by: `header_cross_check_passes_on_committed_checkpoint` (host backend, `MODEL` set to the checkpoint directory)

#### Scenario: A mismatched layer count is refused
- **WHEN** `encoder_layers` is 32 but the header has 480 encoder keys (30 layers)
- **THEN** the load is refused with an error naming the field and the configured and actual counts
- Proved by: unit test `header_mismatching_layer_count_is_refused` (synthetic header)

### Requirement: Unsupported configuration values are refused

The engine SHALL refuse: `scale_embedding` true, `tie_word_embeddings` false,
`activation_function` not "gelu", `use_weighted_layer_sum` true, or
`encoder_layers` ≠ `num_hidden_layers`.

#### Scenario: scale_embedding true is refused
- **WHEN** the config carries `scale_embedding: true`
- **THEN** construction returns an error reading `"scale_embedding: expected false, got true"`
- Proved by: unit test `scale_embedding_true_is_refused` (host backend)

#### Scenario: tie_word_embeddings false is refused
- **WHEN** the config carries `tie_word_embeddings: false`
- **THEN** construction returns an error reading `"tie_word_embeddings: expected true, got false"`
- Proved by: unit test `tie_word_embeddings_false_is_refused` (host backend)

#### Scenario: activation_function other than gelu is refused
- **WHEN** the config carries `activation_function: "relu"`
- **THEN** construction returns an error naming the expected and configured values
- Proved by: unit test `activation_function_not_gelu_is_refused`

#### Scenario: use_weighted_layer_sum true is refused
- **WHEN** the config carries `use_weighted_layer_sum: true`
- **THEN** construction returns an error reading `"use_weighted_layer_sum: expected false, got true"`
- Proved by: unit test `use_weighted_layer_sum_true_is_refused`

#### Scenario: encoder_layers not equal to num_hidden_layers is refused
- **WHEN** `encoder_layers` is 32 but `num_hidden_layers` is 30
- **THEN** construction returns an error naming both values
- Proved by: unit test `encoder_layers_must_equal_num_hidden_layers`

### Requirement: The generation config carries the production prefix

The engine SHALL resolve the forced prefix as `[decoder_start_token_id,
lang_to_id["<|en|>"], task_to_id["transcribe"],
no_timestamps_token_id]` from the generation config.

#### Scenario: Prefix on the committed checkpoint
- **WHEN** the prefix is resolved from the committed generation config
- **THEN** it is `[50258, 50259, 50360, 50364]`, the same as the current constant
- Proved by: unit test `prefix_matches_committed_config`

### Requirement: The tokenizer's vocabulary size is cross-checked against the configuration

The engine SHALL parse the committed `tokenizer.json`, read its vocabulary
size, and refuse when it differs from `config.vocab_size` or from the embedding
table's row count.

#### Scenario: Vocab size match on the committed checkpoint
- **WHEN** the tokenizer is checked against the committed config
- **THEN** `vocab_size` is 51866, the vocabulary JSON has that many entries, and the embedding table has 51866 rows
- Proved by: unit test `tokenizer_vocab_matches_config`

#### Scenario: A mismatched vocab size is refused
- **WHEN** the config carries `vocab_size: 100` but the tokenizer has 51866 entries
- **THEN** construction returns an error naming both values
- Proved by: unit test `tokenizer_vocab_mismatch_is_refused`

### Requirement: The golden provenance guards against configuration drift

The conformance harness SHALL refuse to run when `config.json`'s sha256
differs from `config_sha256` recorded in `golden/PROVENANCE.json`, or until
that field is populated, when `config.json`'s sha256 differs from the pinned
value `c5b526b3e3cd64cd8940dabb45e8ba726629e22d8ed389c29b552f9140daf04a`
recorded in the design.

#### Scenario: A different config sha256 is refused
- **WHEN** the harness runs against a checkpoint whose `config.json` sha256 differs from the provenance record
- **THEN** it exits with a message naming both hashes and does not run any forward
- Proved by: the guard code in `whisper-conform`; a host-side test with a synthetically altered config
