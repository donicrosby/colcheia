# rtf-measurement Delta

## ADDED Requirements

### Requirement: The decoder line records each arm's token ids per repetition

The decoder line's raw SHALL record, per repetition and per arm, the generated
token ids after the forced prefix, their count, the last token id and the stop
reason (end token or length cap). The candidate's ids come from its decode
sample; the baseline's from its returned sequence, which carries the post-prefix
generated ids only.

#### Scenario: The raw carries the ids, not only the count
- **WHEN** a decoder-line repetition completes on either arm
- **THEN** its raw timing record carries `token_ids` (the post-prefix generated
  ids), `generated`, `last_token_id` and `stop`, beside the elapsed time
- Proved by: the baseline sample in `scripts/rtf_baseline.py` (`serve_decode`),
  the decode sample in `src/bin/rtf.rs`, and the timing records in
  `scripts/run_rtf_measurement.py` (`main_decode`); a host test pins the field set

#### Scenario: The baseline's returned sequence is the post-prefix generated ids
- **WHEN** the baseline's `sequences_ids[0]` is recorded
- **THEN** the raw carries it verbatim and the runner takes it as the post-prefix
  generated ids — nothing is stripped — and asserts the pinned layout: a sequence
  that begins with the prompt, or with the start token alone, is a different
  layout, and the runner refuses the session and names the first eight ids. The
  end token is already excluded by the library (`include_eos_in_hypotheses=false`,
  CTranslate2 v4.8.2 `src/models/whisper.cc:309`)
- Proved by: the layout assertion (`assert_baseline_layout`) and its host test in
  `scripts/run_rtf_measurement.py`; the layout observed on the synthetic fixture
  (the returned sequence carried the generated ids only, neither the prompt nor
  the start token leading it) before the identity function is written

### Requirement: The baseline's decode suppression is at parity with the reference and stated in every record

The baseline call SHALL receive the reference's every-step suppression list and
apply the reference's first-step list, and its ready record SHALL carry the length
and sha256 of each applied list. The runner SHALL refuse the session when an
applied list differs from the reference's. Whatever the library cannot express
SHALL be stated in the record.

#### Scenario: The applied lists are hashed and checked
- **WHEN** the baseline service reports ready
- **THEN** its line carries `suppress_tokens_len`, `suppress_tokens_sha256`,
  `begin_suppress_tokens_len` and `begin_suppress_tokens_sha256`, and the runner
  refuses the session unless they equal the reference's lists recorded in
  `golden/PROVENANCE.json`
- Proved by: `serve_decode` in `scripts/rtf_baseline.py` and the parity check in
  `main_decode` (`scripts/run_rtf_measurement.py`); a host test pins the refusal
  on a mismatched hash

#### Scenario: The library's expressive limit is stated
- **WHEN** the record names the baseline's suppression
- **THEN** it states that `Whisper.generate` at CTranslate2 4.8.2 exposes
  `suppress_tokens` and `suppress_blank` and no `suppress_sequences`, that the
  first-step list is the converted model's `suppress_ids_begin` applied through
  `suppress_blank` and asserted equal to the reference's `begin_suppress_tokens`,
  and that the reference applies only per-token suppression so nothing is missing
- Proved by: the `generate` signature read at faster-whisper 1.2.1 / CTranslate2
  4.8.2 and `src/models/whisper.cc:311–323` (tag v4.8.2); the record's
  decode-settings paragraph

### Requirement: The decoder line states the baseline's effective length bound beside each arm's count

The baseline arm SHALL keep `config.max_length` for its length cap, and every
decoder-line record SHALL state the baseline's effective generated bound — the
library's `min(max_length / 2, max_length - start_step)` — beside each arm's
generated count, so a length difference is read as the two systems' own bounds,
not a transcription disagreement.

#### Scenario: The half-length bound is stated
- **WHEN** a decoder-line record states its arms' generated counts
- **THEN** it states the baseline's effective bound (224 generated tokens after
  the prompt at `max_length` 448 and a four-token prompt) beside the engine's 444,
  and names the mechanism (`src/models/whisper.cc:303`, CTranslate2 v4.8.2)
- Proved by: the record's dated decoder-line subsection; the bound arithmetic in
  `scripts/run_rtf_measurement.py` and its host test

#### Scenario: The arm is not silently changed
- **WHEN** the baseline arm's length cap is set
- **THEN** it is `config.max_length`, as the interleaving requirement pins, and
  giving the baseline the engine's room is recorded as a discarded alternative
  that would restate the arm's definition, not a change made here
- Proved by: `greedy_decode` in `scripts/rtf_baseline.py` (`max_length=MAX_LENGTH`,
  `MAX_LENGTH` from the generation config); the design's decision list

### Requirement: The decoder line reads its fixture as an argument both arms consume

The runner SHALL take the fixture as an argument and pass the same mel path to
both arms; the conformance binary SHALL read the same fixture set from its
golden-directory variable. The default fixture SHALL remain the synthetic set at
the golden root.

#### Scenario: One mel feeds both arms
- **WHEN** the runner is given a voice fixture
- **THEN** it sets the candidate's and the baseline's mel input to that fixture's
  `mel_input_f16.npy` (the same path through `WHISPER_GOLDEN_INPUT`), and the
  conformance binary reads the same set through `CONFORM_GOLDEN_DIR`
- Proved by: the `--fixture` argument in `scripts/run_rtf_measurement.py`
  (`container_command`), `golden_path` in `src/bin/rtf.rs` and `golden_dir` in
  `src/bin/conform.rs`; a host test pins the resolved path for each fixture

#### Scenario: The default is unchanged
- **WHEN** no fixture argument is given
- **THEN** both arms read the synthetic `golden/mel_input_f16.npy` and every
  existing encoder-line and decoder-line behaviour is unchanged
- Proved by: the default branch of the fixture resolution and its host test

### Requirement: The decoder line records token identity between the arms

The record SHALL state identity, common leading count, first difference/ids
(null for a proper prefix), and each stop. Compare `transcription_ids`: candidate
post-prefix `token_ids` without trailing EOS when present; baseline aligned ids omit
EOS (VERIFIED: candidate `src/bin/rtf.rs:897`; CTranslate2 v4.8.2
`src/models/whisper.cc:309`). For proper prefixes, common length is
`identical_leading`, `first_difference` null, `identical` false. Cap stop SHALL not
imply disagreement.
#### Scenario: The end-token tail is not compared as transcription
- **WHEN** the candidate's sample `token_ids` ends with an end token and the
  baseline's aligned `token_ids` contain the same transcription tokens without it
- **THEN** `token_identity` derives the candidate's `transcription_ids` by
  stripping the trailing end token, reports the transcriptions identical, and
  preserves each arm's stop reason
- Proved by: the end-token-tail host test and the record's identity sentence

#### Scenario: Identity is computed from transcription tokens
- **WHEN** the runner has both arms' aligned post-prefix `token_ids` for a repetition
- **THEN** a pure function returns `identical`, `identical_leading`, the
  `first_difference` index and both ids (or null for a prefix pair), and each
  arm's `stop` from `transcription_ids` (candidate tail stripped, baseline ids
  already exclude it); the record's dated subsection states the result in one sentence
- Proved by: `token_identity` and its host test in
  `scripts/run_rtf_measurement.py`; the record's voice-fixture subsection

#### Scenario: One transcription is a proper prefix of the other
- **WHEN** the shorter transcription agrees with the corresponding prefix of the longer sequence
- **THEN** `identical_leading` is the common length, `first_difference` is null,
  and `identical` is false
- Proved by: the unequal-length prefix-pair host test

#### Scenario: A cap-cut decode is not a transcription disagreement
- **WHEN** one arm ends at its length cap and the other at the end token
- **THEN** the record reports each arm's stop reason and the identical leading
  count, and does not call the length difference a disagreement of transcription
- Proved by: the host test's cap-cut case and the record's stop-reason sentence

#### Scenario: The result on natural speech is stated
- **WHEN** the decoder line runs on a voice fixture
- **THEN** the record states whether the two implementations agree token for token
  on that speech, with the identical leading count and the first difference if any
- Proved by: the record's voice-fixture subsection; nothing pins the result until
  a device run produces it

### Requirement: The decoder line records each arm's text against the fixture transcript

For a voice fixture the record SHALL state each arm's decoded text against the
fixture's transcript as word-level agreement under the fixture acceptance rule's
shared normalization (case and punctuation folded, apostrophes included, numeral
and currency forms unified), a description of what the fixture holds and what each
arm made of it, not a benchmark score.

#### Scenario: The text agreement is described, not scored
- **WHEN** a voice-fixture decoder-line record is written
- **THEN** it states each arm's decoded text beside the fixture transcript and the
  word-level agreement under the stated normalization, and labels it a description
  of the fixture and the decodes, not a benchmark score
- Proved by: the word-agreement function and its host test in
  `scripts/run_rtf_measurement.py`; the record's voice-fixture subsection

### Requirement: An untimed diagnostic records the leading candidates at the first difference

After timed reps, the harness SHALL make one untimed call per arm to record
leading candidates and their gap around the first difference: engine read-back
logits; baseline post-suppression, pre-log-softmax per-step logits (VERIFIED:
CTranslate2 v4.8.2 `src/decoding.cc:866–877`, `:907`, the greedy search's step). Log-softmax subtracts one scalar
per step, preserving rankings and top-two gaps. The diagnostic SHALL NOT enter
timed reps or change engine suppression, cap or numerics.

#### Scenario: The diagnostic runs after the timed reps
- **WHEN** the arms' first differing index is known
- **THEN** one untimed call per arm records the top candidates and their gap at
  that index (and neighbours); the baseline uses `return_logits_vocab=True` and
  its raw, post-suppression, pre-log-softmax logits (`src/decoding.cc:866–877`, `:907`,
  CTranslate2 v4.8.2), while the engine uses its read-back logits. The per-step
  log-softmax shift preserves rankings and top-two gaps
- Proved by: the diagnostic mode in `src/bin/rtf.rs` and the baseline diagnostic
  call in `scripts/rtf_baseline.py`; the record's first-difference diagnostic

#### Scenario: The diagnostic never enters a timed window
- **WHEN** a timed repetition runs
- **THEN** no logits-vocab capture or diagnostic call is inside its sync brackets,
  and the timed arm's settings are unchanged
- Proved by: the runner's separation of the timed reps from the diagnostic call;
  a host test pins that the diagnostic is a distinct operation
