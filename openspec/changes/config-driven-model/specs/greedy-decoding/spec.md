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

### Requirement: The production prefix is the English transcription prefix without timestamps

The forced prefix SHALL be `[config.decoder_start_token_id,
lang_to_id["<|en|>"], task_to_id["transcribe"],
no_timestamps_token_id]` from the generation config.

#### Scenario: Prefix reproduces the reference output
- **WHEN** `whisper-conform decoder-greedy` runs with the resolved prefix on the committed checkpoint
- **THEN** the generated tokens equal the reference's 444 post-prefix tokens, and the prefix reads `[50258, 50259, 50360, 50364]`
- Proved by: `whisper-conform decoder-greedy` (record: `results/conformance.md`); `golden/PROVENANCE.json` `forced_prefix`
