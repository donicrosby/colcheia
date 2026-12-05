# beam-search Specification

## Purpose

Beam search decoding over the Whisper decoder: keeps `num_beams` hypotheses
alive across the incremental cache, scores them by cumulative log-softmax, and
returns the top beam's token sequence, so a transcription can recover from a
locally-best-but-globally-worse token that greedy decoding would lock in. It
reuses the decoder, the KV cache and the greedy loop's prefix and suppression
rules, and conforms to the torch reference's beam output at the same width.

## ADDED Requirements

### Requirement: Beam search keeps num_beams hypotheses and returns the top beam

`beam_decode` MUST start from the forced prefix as a single beam, carry up to
`num_beams` active beams in the batch dimension of the decoder cache, and
return the finished hypothesis with the best normalized score; the width MUST
be a caller argument, with 5 the project's chosen width (the reference default
is greedy, `num_beams=1`).

#### Scenario: Five beams on the golden mel
- **WHEN** `beam_decode` runs with `num_beams=5`, the forced prefix and `max_length` 448 on the golden mel's encoder output
- **THEN** a transcription is produced from the top finished beam, with at most 5 active beams at every step
- Proved by: `whisper-conform decoder-beam` (planned; not built)

### Requirement: Beam search expands each step to the top num_beams times two candidates per beam

At every step `beam_decode` MUST take the top `num_beams × 2` next tokens for
each beam from the step's log-softmax scores, not just `num_beams`, and MUST
score every candidate during the search by its cumulative raw log-softmax sum.

#### Scenario: Expansion width and cumulative scoring
- **WHEN** a step expands five beams over a stubbed score vector
- **THEN** ten candidates per beam are formed and each candidate's score is its parent's cumulative sum plus its log-softmax
- Proved by: host-side unit test (planned; not built)

### Requirement: Beam search normalizes a finished beam's score by its generated length

At finalization only, each completed beam's score MUST be `sum_logprobs /
generated_len ** length_penalty`, with `length_penalty` 1.0 (the reference
default at transformers 4.57.3), as the reference's `BeamHypotheses.add`
computes it; the top beam MUST be chosen by this normalized score.

#### Scenario: Length normalization
- **WHEN** two finished beams have raw sums −10 over 4 generated tokens and −9 over 6 generated tokens with `length_penalty` 1.0
- **THEN** their normalized scores are −2.5 and −1.5 and the second is the top beam
- Proved by: host-side unit test (planned; not built)

### Requirement: Beam search prunes to num_beams and moves completed beams to a deduplicated finished set

After scoring, `beam_decode` MUST keep the `num_beams` candidates with the
highest cumulative log-softmax sum; a beam that emits the end-of-sequence token
MUST leave the active set and join the finished set, the active set MUST be
refilled from the remaining candidates, and a finished beam whose token sequence
equals an existing one MUST NOT be stored twice.

#### Scenario: Completion and deduplication
- **WHEN** two beams reach the same token sequence ending in the end-of-sequence token
- **THEN** the finished set holds that sequence once and the active set is refilled to `num_beams`
- Proved by: host-side unit test (planned; not built)

### Requirement: Beam search stops when every beam has completed or the length cap is reached

`beam_decode` MUST stop when all `num_beams` beams have completed or when the
total sequence length reaches `max_length` (448, prefix included), and MUST
return the best finished hypothesis, or the best active beam when none
finished.

#### Scenario: Length cap without a completion
- **WHEN** no beam emits the end-of-sequence token before the 448-position cap
- **THEN** decoding stops at the cap and the top beam is chosen among the capped hypotheses
- Proved by: host-side unit test (planned; not built)

#### Scenario: Stop rule against the reference
- **WHEN** the reference's `BeamSearchScorer.is_done` is read at transformers 4.57.3 before implementation
- **THEN** the landed stop rule is either the reference's or the difference is recorded in this change's design
- Proved by: the design record (planned; not built)

### Requirement: Beam search applies the greedy loop's per-token suppressions

The `suppress_tokens` list MUST be applied at every beam step and
`begin_suppress_tokens` at the first, exactly as in greedy decoding, before the
top candidates are taken.

#### Scenario: Suppression under beams
- **WHEN** a suppressed token carries the highest score in a beam's step
- **THEN** it is excluded from the candidates and the next best unsuppressed tokens fill the expansion
- Proved by: host-side unit test (planned; not built)

### Requirement: Beam re-ranking permutes the self-attention cache to the new beam order

After each pruning the cache MUST be reordered so that every surviving beam's
self-attention keys and values follow it: the `(num_beams, heads, len, dim)`
buffers MUST be permuted along the batch dimension with `Tensor::gather` from
the beam mapping, the committed length MUST be unchanged, and the
cross-attention keys and values MUST stay shared across beams.

#### Scenario: Cache follows the beams
- **WHEN** beams are re-ranked so that beam 3 survives in slot 0 and beam 0 in slot 1
- **THEN** slot 0's self-attention buffers hold beam 3's rows and slot 1's hold beam 0's, the committed length is unchanged, and the cross-attention tensors are untouched
- Proved by: host-side cache test (planned; not built)

#### Scenario: Cache controls still hold on the beam batch
- **WHEN** the landed cache-identity sub-tests run against a batch of five
- **THEN** poison invariance and the one-position first-step control stay bitwise and the batched-versus-incremental differences stay within one F16 ulp at magnitude 1
- Proved by: `whisper-conform decoder-cache-identity` extended to the beam batch (planned; not built)

### Requirement: Each beam step synchronizes with the device exactly once

A beam step MUST run one batched forward over the beams, advance the cache
once, compute one log-softmax over the `(num_beams, vocabulary)` scores and
perform one readback of that matrix; scoring, suppression and top-k MUST run on
the host, and the loop MUST NOT synchronize per beam.

#### Scenario: One readback per beam step
- **WHEN** a beam step runs
- **THEN** exactly one readback of the score matrix follows the forward and the cache advance
- Proved by: code reading of `crates/colcheia-whisper/src/decoder/generate.rs` (planned; not built)

### Requirement: The top beam's token sequence matches the torch reference's beam search

The beam search output at `num_beams=5` MUST match the reference's beam-5 top
beam token for token on the same mel with the same beam width, compared
position by position after the prefix with the first differing position
reported.

#### Scenario: Beam-5 token identity
- **WHEN** `whisper-conform decoder-beam` runs against the committed beam-5 reference
- **THEN** every generated token of the top beam equals the reference's top beam
- Proved by: `whisper-conform decoder-beam` and the golden generator's beam reference (planned; not built)

### Requirement: The top beam's normalized score agrees with the reference within 1e-3 per token

The final normalized score of the top beam MUST agree with the reference's beam
score within 1e-3 per token.

#### Scenario: Score agreement
- **WHEN** the candidate's top beam is the reference's top beam
- **THEN** the normalized scores differ by at most 1e-3 per token
- Proved by: `whisper-conform decoder-beam` (planned; not built)

### Requirement: Beam search with one beam is greedy decoding

With `num_beams=1`, `beam_decode` MUST produce a token sequence identical to
`greedy_decode` on the same encoder output, prefix and `max_length`.

#### Scenario: Degenerate case
- **WHEN** both loops run with `num_beams=1` on the golden mel
- **THEN** the sequences are identical (444 generated tokens, stop at the cap)
- Proved by: `whisper-conform decoder-beam` at `num_beams=1` reporting `matches_greedy: true` (planned; not built)
