# greedy-decoding Specification

## Purpose

Turns an encoder output into tokens and text. The production greedy loop
primes an incremental cache with the forced prefix, runs one decoder forward
and one device readback per step, suppresses the reference's token lists,
breaks ties toward the lowest token ID, and stops on the end-of-sequence token
or the total length cap; the generated token IDs are decoded with the
committed byte-level tokenizer, special tokens dropped, so the transcript is
byte-identical to the reference tokenizer's decode of the same IDs.

## Requirements

### Requirement: Greedy decoding consumes one token per incremental forward and returns the prefix followed by the generated tokens

`greedy_decode` MUST prime the cache by feeding the prefix tokens one at a
time, take the first generated token from the logits of the last prefix
token's forward, then feed each generated token back through one incremental
forward; the returned sequence MUST be the forced prefix followed by every
generated token, including the end-of-sequence token when it is emitted.

#### Scenario: Host-side loop with a stubbed scorer
- **WHEN** the prefix is `[100, 101]` and the scorer sees the inputs `101`, then `1`
- **THEN** the returned sequence is `[100, 101, 1, 3]` and the scorer was called exactly twice
- Proved by: unit test `greedy_generation_breaks_ties_by_lowest_token_id_and_stops_on_eos` (`cargo test -p colcheia-whisper --lib generate`)

### Requirement: Greedy decoding stops on the end-of-sequence token or when the total sequence reaches the length cap

The loop MUST stop after `config.eos_token_id` or at `max_length` (default
`config.max_length` from `generation_config.json`).

#### Scenario: Length cap
- **WHEN** the prefix is `[5, 6]`, `max_length` is 4 and the scorer never emits the end token
- **THEN** the sequence is `[5, 6, 3, 3]` with two generated tokens
- Proved by: unit test `greedy_generation_stops_at_total_sequence_length`

#### Scenario: Cap reached on the committed fixture
- **WHEN** the production loop decodes the golden mel with `max_length` 448
- **THEN** it stops at the cap with 444 generated tokens and no end-of-sequence token
- Proved by: `whisper-conform decoder-greedy` (record: `crates/colcheia-whisper/results/conformance.md`)

### Requirement: Greedy decoding applies the token suppression lists before argmax

The loop MUST suppress `config.suppress_tokens` every step and
`config.begin_suppress_tokens` at the first step, from `generation_config.json`.

#### Scenario: Begin-suppression at the first step only
- **WHEN** the first step's logits are `[10, 9, 9, 9]` with token 0 suppressed and token 2 begin-suppressed
- **THEN** the first pick is 1 and the second pick is 3
- Proved by: unit test `greedy_generation_breaks_ties_by_lowest_token_id_and_stops_on_eos`

#### Scenario: Config-derived lists match the reference's generate
- **WHEN** the reference's own `generate` is run for 32 new tokens on the golden mel and compared with the manual loop
- **THEN** the prefix and first 28 tokens agree (`generate_matches_manual_prefix: true`)
- Proved by: `scripts/make_golden.py` (`decoder_golden`) and `golden/PROVENANCE.json`

### Requirement: Greedy argmax breaks ties by the lowest token ID

When several unsuppressed finite logits are equal, the argmax MUST select the
lowest token ID; the selection MUST be computed on the host from the read-back
logits.

#### Scenario: Tie resolved to the lowest ID
- **WHEN** three unsuppressed tokens tie at 9.0
- **THEN** the lowest of them is chosen
- Proved by: unit test `greedy_generation_breaks_ties_by_lowest_token_id_and_stops_on_eos`

#### Scenario: Unusable requests rejected
- **WHEN** the prefix is empty, or every logit is suppressed
- **THEN** decoding returns an error
- Proved by: unit test `greedy_generation_rejects_empty_prefix_and_unusable_logits`

### Requirement: Greedy decoding validates the prefix and the requested length

`greedy_decode` MUST reject an empty prefix, a token above `config.vocab_size`,
or `max_length` outside `[prefix_len, config.max_target_positions]`.

#### Scenario: Empty prefix
- **WHEN** the prefix is empty
- **THEN** an error is returned before any forward runs
- Proved by: unit test `greedy_generation_rejects_empty_prefix_and_unusable_logits`

#### Scenario: Length outside the allowed range
- **WHEN** `max_length` exceeds `config.max_target_positions`, falls below the prefix length, or the prefix holds an out-of-vocabulary token
- **THEN** an error is returned
- Proved by: code path `validate_request` in `crates/colcheia-whisper/src/decoder/generate.rs`

### Requirement: Each generated step synchronizes with the device exactly once

A generation step MUST enqueue one incremental forward, advance the cache once
after the forward succeeds, project the logits, and perform one blocking
device-to-host readback of the full logits tensor; the loop MUST NOT
synchronize per layer or per operation.

#### Scenario: One readback per step
- **WHEN** a generated step runs
- **THEN** exactly one `try_to_vec_as::<f32>` readback follows the forward and the cache advance, and nothing in the block or attention path syncs
- Proved by: code reading of `crates/colcheia-whisper/src/decoder/generate.rs`, `decoder/attention.rs` and `decoder/block.rs`; no test counts synchronizations

### Requirement: The production prefix is the English transcription prefix without timestamps

The forced prefix SHALL be `[config.decoder_start_token_id,
lang_to_id["<|en|>"], task_to_id["transcribe"],
no_timestamps_token_id]` from the generation config.

#### Scenario: Prefix reproduces the reference output
- **WHEN** `whisper-conform decoder-greedy` runs with the resolved prefix on the committed checkpoint
- **THEN** the generated tokens equal the reference's 444 post-prefix tokens, and the prefix reads `[50258, 50259, 50360, 50364]`
- Proved by: `whisper-conform decoder-greedy` (record: `results/conformance.md`); `golden/PROVENANCE.json` `forced_prefix`

### Requirement: Token IDs decode to text through the committed byte-level tokenizer

The crate MUST parse the committed `tokenizer.json` with `serde_json` and no
tokenizer library dependency: a ByteLevel decoder MUST be present, the
vocabulary and added tokens MUST fill the ID-to-token table, special tokens
(including the timestamp range) MUST be dropped, byte-level characters MUST be
mapped back to bytes and decoded as UTF-8, and timestamp markers MUST be
removed from the text.

#### Scenario: Special tokens dropped and byte-level text decoded
- **WHEN** the committed tokenizer decodes `[50258, 50259, 50360, 50364, 15947, 1002, 0]`, the prefix alone, `[82, 50365, 1002]`, `[220, 13]` and `[82, 220, 297, 380]`
- **THEN** the texts are `Hello world!`, ``, `s world`, ` .` and `s  n't`
- Proved by: unit test `tokenizer_skips_special_tokens_and_decodes_byte_level_text` (expected strings VERIFIED against `WhisperTokenizer.decode(..., skip_special_tokens=True)` at transformers 4.57.3 in the pinned reference image)

#### Scenario: Multibyte character split across tokens
- **WHEN** `[4222, 247, 224]` is decoded
- **THEN** the text is `🙂`
- Proved by: unit test `tokenizer_reconstructs_multibyte_unicode_split_across_tokens`

#### Scenario: Invalid IDs and malformed vocabularies rejected
- **WHEN** token 51866 is decoded, or the JSON is `{}` or truncated
- **THEN** an error is returned
- Proved by: unit test `tokenizer_rejects_invalid_ids_and_malformed_vocabularies`

### Requirement: The decoded transcript is byte-identical to the reference tokenizer's decode

The production loop's transcript MUST equal
`WhisperTokenizer.decode(ids, skip_special_tokens=True)` on the same generated
token IDs; on the committed fixture the transcript is 1776 characters with
sha256 `4b669c25e6122bc7c3f2d03937a6a35f295999f7d49e4af8761ccbe19811b377`.

#### Scenario: Transcript identity on the golden mel
- **WHEN** `whisper-conform decoder-greedy` decodes the 444 generated tokens
- **THEN** `transcript.txt` is byte-identical to the reference decode of the same IDs (1776 chars, the sha256 above)
- Proved by: `whisper-conform decoder-greedy` (record: `results/conformance.md`, "End-to-end greedy transcription through the production loop"; VERIFIED at transformers 4.57.3)
