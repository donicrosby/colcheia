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
- Proved by: `whisper-conform decoder-greedy` (record: `crates/colcheia-whisper-harness/results/conformance.md`)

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
- Proved by: `crates/colcheia-whisper-harness/scripts/make_golden.py` (`decoder_golden`) and `crates/colcheia-whisper-harness/golden/PROVENANCE.json`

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
The engine SHALL refuse a greedy decode when the forced decoder prefix is empty, holds a token at or past the vocabulary size, or the requested maximum length cannot fit the prefix within the model's target positions.

#### Scenario: Empty prefix
- **WHEN** a greedy decode is requested with an empty forced prefix
- **THEN** the engine refuses before any forward runs
- Proved by: the host test `greedy_generation_rejects_empty_prefix_and_unusable_logits` in `crates/colcheia-executor/src/decode.rs`.

#### Scenario: Prefix outside the vocabulary
- **WHEN** the forced decoder prefix holds a token id at or past the model's vocabulary size
- **THEN** the engine refuses before any forward runs
- Proved by: code reading: the prefix is validated, and the length against the model's target positions, in `validate_request` (`crates/colcheia-executor/src/decode.rs`), which the whisper crate's entry points call before their first forward.

#### Scenario: Length outside the allowed range
- **WHEN** the requested maximum length is shorter than the prefix or longer than the model's target positions
- **THEN** the engine refuses before any forward runs
- Proved by: code reading: `validate_request` (`crates/colcheia-executor/src/decode.rs`) bounds the requested length by the prefix length and the model's `max_target_positions`.

### Requirement: Each generated step synchronizes with the device exactly once
Every step of the engine's greedy decode loops SHALL perform exactly one device-to-host readback — the blocking logits read after the step's forward and cache advance. No other tensor crosses the device boundary inside the loop: the KV cache advance, the suppression lists, the timestamp rules and the argmax all stay on the device or on values already read back. The observer bracketing around the step's readback is instrumentation and adds no synchronization.

#### Scenario: One readback per step
- **WHEN** a greedy decode runs N steps after the prefix
- **THEN** the decode performs exactly N device-to-host readbacks, one per step, and the step's other tensors (cache state, suppression and timestamp masks, top-logit work) never cross the device boundary
- Proved by: code reading of the one-readback loop's `crates/colcheia-executor/src/decode.rs` code (the `greedy_decode_with` seam and the whisper crate's forward-and-readback closures), `decoder/attention.rs` and `decoder/block.rs`.

### Requirement: The production prefix is the English transcription prefix without timestamps

The forced prefix SHALL be `[config.decoder_start_token_id,
lang_to_id["<|en|>"], task_to_id["transcribe"],
no_timestamps_token_id]` from the generation config.

#### Scenario: Prefix reproduces the reference output
- **WHEN** `whisper-conform decoder-greedy` runs with the resolved prefix on the committed checkpoint
- **THEN** the generated tokens equal the reference's 444 post-prefix tokens, and the prefix reads `[50258, 50259, 50360, 50364]`
- Proved by: `whisper-conform decoder-greedy` (record: `crates/colcheia-whisper-harness/results/conformance.md`); `crates/colcheia-whisper-harness/golden/PROVENANCE.json` `forced_prefix`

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
- Proved by: `whisper-conform decoder-greedy` (record: `crates/colcheia-whisper-harness/results/conformance.md`, "Decoder greedy, per input"; VERIFIED at transformers 4.57.3)

### Requirement: Timestamped greedy decoding forces the three-token prefix without the no-timestamps token

The timestamped greedy loop SHALL force the prefix
[decoder_start_token_id, lang_to_id["<|en|>"], task_to_id["transcribe"]]
from the generation config, without the no-timestamps token, and SHALL stop
on the end-of-sequence token or the total length cap; the production prefix
without timestamps is unchanged.

#### Scenario: The resolved timestamped prefix
- **WHEN** the timestamped entry point resolves its prefix from the committed checkpoint's generation record
- **THEN** the prefix reads [50258, 50259, 50360] and the production entry point's prefix still reads [50258, 50259, 50360, 50364]
- Proved by: the host test `resolved_timestamped_prefix_reads_from_the_committed_record`
  in `crates/colcheia-whisper/src/decoder/generate.rs`, on the committed
  generation record.

#### Scenario: The length cap counts the three-token prompt
- **WHEN** the timestamped loop decodes with the generation config's 448-position cap and the scorer never emits the end token
- **THEN** it stops at 448 total positions with at most 445 generated tokens
- Proved by: the host test `the_length_cap_counts_the_three_token_prompt` in
  `crates/colcheia-whisper/src/decoder/generate.rs`, with a stubbed scorer.

### Requirement: Timestamped greedy decoding applies the reference's timestamp rules before argmax

The timestamped loop SHALL apply the reference's six timestamp rules to the
logits before argmax, after the token suppression lists: no-timestamps
suppression, pair enforcement, non-decreasing timestamps, the
timestamp-first first position with its initial-timestamp bound, and the
timestamp-mass rule.

#### Scenario: The first generated token is a bounded timestamp
- **WHEN** the first generated step runs with the checkpoint's max_initial_timestamp_index 50
- **THEN** every non-timestamp token and every timestamp above 50415 is excluded from the argmax, and the no-timestamps token is excluded at every step
- Proved by: the host tests `the_first_generated_token_is_a_bounded_timestamp`
  in `crates/colcheia-whisper/src/decoder/generate.rs` and
  `the_no_timestamps_token_is_suppressed_at_every_step` in
  `crates/colcheia-executor/src/decode.rs`, with a stubbed scorer on
  the committed record and on the same record with the field absent.

#### Scenario: Timestamps pair and never decrease
- **WHEN** the generated sequence holds an opening timestamp, a closing timestamp, and text after a pair
- **THEN** after an opening timestamp the next pick is a non-timestamp, after a closing timestamp the next pick is a timestamp or the end token, a timestamp after a closing one may equal it, and in every other position a timestamp is strictly greater than the last
- Proved by: the host tests `a_timestamp_after_an_open_pair_is_suppressed`,
  `text_below_the_end_token_is_suppressed_after_a_closing_timestamp`,
  `a_timestamp_must_be_strictly_greater_before_a_pair_closes` and
  `a_timestamp_may_equal_the_closing_timestamp` in
  `crates/colcheia-executor/src/decode.rs`, each with a stubbed
  scorer.

#### Scenario: The timestamp mass beats every text token
- **WHEN** the log-sum-exp of the timestamp log-probabilities exceeds every individual non-timestamp token's log-probability at a step where a timestamp is allowed
- **THEN** all non-timestamp tokens are excluded from the argmax
- Proved by: the host test `the_timestamp_mass_beats_every_text_token` in
  `crates/colcheia-executor/src/decode.rs`, above and below the text
  maximum and with a language token carrying it.

#### Scenario: One readback per step is kept
- **WHEN** a timestamped generated step runs
- **THEN** the rules are applied on the host to the one read-back logits tensor, with exactly one device readback per step and the lowest-id tie-break unchanged
- Proved by: the host test `one_readback_per_step_is_kept` in
  `crates/colcheia-executor/src/decode.rs`, counting scorer calls and
  following four distinct read-backs.

### Requirement: Timestamp tokens pair into timed segments

The segment builder SHALL pair consecutive timestamp tokens into segments:
each pair-bounded slice carries its text and window-relative times
(token − timestamp_begin) × 0.02 in float64, a single trailing timestamp
closes at the decode's end, and a decode with no pair yields one segment
spanning the window.

#### Scenario: Consecutive pairs bound the segments
- **WHEN** a generated sequence holds two consecutive timestamp pairs around text
- **THEN** each slice's start and end are its first and last timestamp's (token − 50365) × 0.02 in float64 with no rounding, the slice's tokens include its timestamps, and its text excludes them
- Proved by: the host test `consecutive_pairs_bound_the_segments` in
  `crates/colcheia-whisper/src/decoder/generate.rs`, on a constructed id
  sequence through the committed tokenizer.

#### Scenario: A single trailing timestamp and the no-pair case
- **WHEN** the sequence ends with a lone timestamp after text, or holds no consecutive pair at all
- **THEN** the first yields a last segment closed at the decode's end, and the second yields one segment whose end is the last timestamp's position times 0.02, or the window's length in timestamp units when no usable timestamp exists
- Proved by: the host tests `a_single_trailing_timestamp_closes_the_last_segment`,
  `a_lone_opening_timestamp_spans_from_zero_to_its_position`,
  `no_timestamp_yields_the_window_length` and
  `a_lone_timestamp_begin_yields_the_window_length` in
  `crates/colcheia-whisper/src/decoder/generate.rs`.

#### Scenario: The reference's paired segments on the goldens
- **WHEN** the engine's segment builder runs on each voice fixture's timestamped reference ids
- **THEN** its segments' starts, ends and texts equal the reference's recorded paired segments
- Proved by: the decoder-timestamped conformance sub-test against each voice fixture set (record: crates/colcheia-whisper-harness/results/conformance.md, "Timestamped decoding")
