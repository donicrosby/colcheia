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
- Proved by: a host test on the committed configuration record (planned; not built)

#### Scenario: The length cap counts the three-token prompt
- **WHEN** the timestamped loop decodes with the generation config's 448-position cap and the scorer never emits the end token
- **THEN** it stops at 448 total positions with at most 445 generated tokens
- Proved by: a host test with a stubbed scorer (planned; not built)

### Requirement: Timestamped greedy decoding applies the reference's timestamp rules before argmax

The timestamped loop SHALL apply the reference's six timestamp rules to the
logits before argmax, after the token suppression lists: no-timestamps
suppression, pair enforcement, non-decreasing timestamps, the
timestamp-first first position with its initial-timestamp bound, and the
timestamp-mass rule.

#### Scenario: The first generated token is a bounded timestamp
- **WHEN** the first generated step runs with the checkpoint's max_initial_timestamp_index 50
- **THEN** every non-timestamp token and every timestamp above 50415 is excluded from the argmax, and the no-timestamps token is excluded at every step
- Proved by: a host test with a stubbed scorer (planned; not built)

#### Scenario: Timestamps pair and never decrease
- **WHEN** the generated sequence holds an opening timestamp, a closing timestamp, and text after a pair
- **THEN** after an opening timestamp the next pick is a non-timestamp, after a closing timestamp the next pick is a timestamp or the end token, a timestamp after a closing one may equal it, and in every other position a timestamp is strictly greater than the last
- Proved by: host tests per rule with a stubbed scorer (planned; not built)

#### Scenario: The timestamp mass beats every text token
- **WHEN** the log-sum-exp of the timestamp log-probabilities exceeds every individual non-timestamp token's log-probability at a step where a timestamp is allowed
- **THEN** all non-timestamp tokens are excluded from the argmax
- Proved by: a host test with constructed logits (planned; not built)

#### Scenario: One readback per step is kept
- **WHEN** a timestamped generated step runs
- **THEN** the rules are applied on the host to the one read-back logits tensor, with exactly one device readback per step and the lowest-id tie-break unchanged
- Proved by: code reading of the timestamped loop and a host test counting scorer calls (planned; not built)

### Requirement: Timestamp tokens pair into timed segments

The segment builder SHALL pair consecutive timestamp tokens into segments:
each pair-bounded slice carries its text and window-relative times
(token − timestamp_begin) × 0.02 in float64, a single trailing timestamp
closes at the decode's end, and a decode with no pair yields one segment
spanning the window.

#### Scenario: Consecutive pairs bound the segments
- **WHEN** a generated sequence holds two consecutive timestamp pairs around text
- **THEN** each slice's start and end are its first and last timestamp's (token − 50365) × 0.02 in float64 with no rounding, the slice's tokens include its timestamps, and its text excludes them
- Proved by: a host test on constructed id sequences (planned; not built)

#### Scenario: A single trailing timestamp and the no-pair case
- **WHEN** the sequence ends with a lone timestamp after text, or holds no consecutive pair at all
- **THEN** the first yields a last segment closed at the decode's end, and the second yields one segment whose end is the last timestamp's position times 0.02, or the window's length in timestamp units when no usable timestamp exists
- Proved by: host tests on both constructed sequences (planned; not built)

#### Scenario: The reference's paired segments on the goldens
- **WHEN** the engine's segment builder runs on each voice fixture's timestamped reference ids
- **THEN** its segments' starts, ends and texts equal the reference's recorded paired segments
- Proved by: the decoder-timestamped conformance sub-test against each voice fixture set (planned; not built)
