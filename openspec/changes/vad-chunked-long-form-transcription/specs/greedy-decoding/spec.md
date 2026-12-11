# greedy-decoding Delta

## ADDED Requirements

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
  and `the_no_timestamps_token_is_suppressed_at_every_step` in
  `crates/colcheia-whisper/src/decoder/generate.rs`, with a stubbed scorer on
  the committed record and on the same record with the field absent.

#### Scenario: Timestamps pair and never decrease
- **WHEN** the generated sequence holds an opening timestamp, a closing timestamp, and text after a pair
- **THEN** after an opening timestamp the next pick is a non-timestamp, after a closing timestamp the next pick is a timestamp or the end token, a timestamp after a closing one may equal it, and in every other position a timestamp is strictly greater than the last
- Proved by: the host tests `a_timestamp_after_an_open_pair_is_suppressed`,
  `text_below_the_end_token_is_suppressed_after_a_closing_timestamp`,
  `a_timestamp_must_be_strictly_greater_before_a_pair_closes` and
  `a_timestamp_may_equal_the_closing_timestamp` in
  `crates/colcheia-whisper/src/decoder/generate.rs`, each with a stubbed
  scorer.

#### Scenario: The timestamp mass beats every text token
- **WHEN** the log-sum-exp of the timestamp log-probabilities exceeds every individual non-timestamp token's log-probability at a step where a timestamp is allowed
- **THEN** all non-timestamp tokens are excluded from the argmax
- Proved by: the host test `the_timestamp_mass_beats_every_text_token` in
  `crates/colcheia-whisper/src/decoder/generate.rs`, above and below the text
  maximum and with a language token carrying it.

#### Scenario: One readback per step is kept
- **WHEN** a timestamped generated step runs
- **THEN** the rules are applied on the host to the one read-back logits tensor, with exactly one device readback per step and the lowest-id tie-break unchanged
- Proved by: the host test `one_readback_per_step_is_kept` in
  `crates/colcheia-whisper/src/decoder/generate.rs`, counting scorer calls and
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
- Proved by: the decoder-timestamped conformance sub-test against each voice fixture set (record: crates/colcheia-whisper/results/conformance.md, "Timestamped decode conformance, second run (2026-12-11)")
