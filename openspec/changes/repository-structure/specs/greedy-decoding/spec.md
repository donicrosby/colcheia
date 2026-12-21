# greedy-decoding delta: repository-structure

## MODIFIED Requirements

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

### Requirement: The production prefix is the English transcription prefix without timestamps

The forced prefix SHALL be `[config.decoder_start_token_id,
lang_to_id["<|en|>"], task_to_id["transcribe"],
no_timestamps_token_id]` from the generation config.

#### Scenario: Prefix reproduces the reference output
- **WHEN** `whisper-conform decoder-greedy` runs with the resolved prefix on the committed checkpoint
- **THEN** the generated tokens equal the reference's 444 post-prefix tokens, and the prefix reads `[50258, 50259, 50360, 50364]`
- Proved by: `whisper-conform decoder-greedy` (record: `crates/colcheia-whisper-harness/results/conformance.md`); `crates/colcheia-whisper-harness/golden/PROVENANCE.json` `forced_prefix`

### Requirement: The decoded transcript is byte-identical to the reference tokenizer's decode

The production loop's transcript MUST equal
`WhisperTokenizer.decode(ids, skip_special_tokens=True)` on the same generated
token IDs; on the committed fixture the transcript is 1776 characters with
sha256 `4b669c25e6122bc7c3f2d03937a6a35f295999f7d49e4af8761ccbe19811b377`.

#### Scenario: Transcript identity on the golden mel
- **WHEN** `whisper-conform decoder-greedy` decodes the 444 generated tokens
- **THEN** `transcript.txt` is byte-identical to the reference decode of the same IDs (1776 chars, the sha256 above)
- Proved by: `whisper-conform decoder-greedy` (record: `crates/colcheia-whisper-harness/results/conformance.md`, "End-to-end greedy transcription through the production loop"; VERIFIED at transformers 4.57.3)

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
- Proved by: the decoder-timestamped conformance sub-test against each voice fixture set (record: crates/colcheia-whisper-harness/results/conformance.md, "Timestamped decode conformance, second run")
