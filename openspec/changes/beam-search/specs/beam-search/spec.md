# beam-search Specification

## Purpose

Beam search decoding over the Whisper decoder: keeps `num_beams` hypotheses
alive across the incremental cache, scores them by cumulative log-softmax, and
returns the top beam's token sequence, so a transcription can recover from a
locally-best-but-globally-worse token that greedy decoding would lock in. The
search algorithm is model-independent and lives in its own workspace crate,
`colcheia-beam-search`, which depends on no tensor library and names no model;
the Whisper decoder is its first consumer, running the step, reordering the
cache and owning the read-back. The width is a caller argument at every layer.
The search reuses the decoder, the KV cache and the greedy loop's prefix and
suppression rules, and conforms to the torch reference's beam output at each
committed width on the golden mel and both committed voice fixtures.

## ADDED Requirements

### Requirement: Beam search keeps num_beams hypotheses and returns the top beam

`beam_decode` MUST start from the forced prefix as a single beam, carry up to
`num_beams` active beams in the batch dimension of the decoder cache, and
return the finished hypothesis with the best normalized score.

#### Scenario: Five beams on the golden mel
- **WHEN** `beam_decode` runs with `num_beams=5`, the forced prefix and `max_length` 448 on the golden mel's encoder output
- **THEN** a transcription is produced from the top finished beam, with at most 5 active beams at every step
- Proved by: `whisper-conform decoder-beam 5` (record: crates/colcheia-whisper/results/conformance.md, "Beam conformance (2026-12-10)")

#### Scenario: Five beams on a voice fixture
- **WHEN** `beam_decode` runs with `num_beams=5` on either committed voice fixture's encoder output
- **THEN** a transcription is produced from the top finished beam and the stop reason is recorded
- Proved by: `whisper-conform decoder-beam 5` against the voice set (record: crates/colcheia-whisper/results/conformance.md, "Beam conformance (2026-12-10)")

### Requirement: Beam search expands each step over the vocabulary and keeps the best candidates across all beams

At every step the search MUST keep the top `2 * num_beams` candidates across
all beams together — one global selection, not a per-beam quota — each scored
by its parent's cumulative raw log-softmax sum plus the token's log-softmax;
the consumer MAY reduce each beam's vocabulary to its best `2 * num_beams`
candidates first, which keeps the same set. At the first generated step only
the prefix beam's candidates MAY compete.

#### Scenario: Expansion width and cumulative scoring
- **WHEN** a step expands five beams over synthetic per-beam candidate lists
- **THEN** ten candidates are kept across all beams together and each candidate's score is its parent's cumulative sum plus its log-softmax
- Proved by: the crate's host unit tests `width_2_selects_across_beams_by_cumulative_score`, `width_5_expands_and_prunes`, `completions_refill_from_ranks_up_to_twice_the_width` and `unfinished_rank_past_twice_the_width_is_cut`

#### Scenario: First step competes only the prefix beam
- **WHEN** the first generated step runs after the prefix
- **THEN** only the prefix beam's candidates are eligible, the other beams' scores initialized so they cannot win
- Proved by: the crate's host unit tests `first_step_only_prefix_beam_competes`

#### Scenario: The per-beam reduction keeps the global pool
- **WHEN** each beam's vocabulary is reduced to its best `2 * num_beams` candidates before the global selection
- **THEN** the kept set equals the global top `2 * num_beams` over the unreduced rows, since no candidate outside its own beam's best `2 * num_beams` can rank among the best `2 * num_beams` over all beams
- Proved by: the crate's host unit tests `per_beam_reduction_keeps_the_global_pool`, `completions_refill_from_ranks_up_to_twice_the_width` and `unfinished_rank_past_twice_the_width_is_cut`

### Requirement: Beam search normalizes a finished beam's score by its generated length

When a beam finishes, its score MUST be `sum_logprobs / generated_len **
length_penalty`, the generated length counting the generated tokens including
a terminating end token, with `length_penalty` 1.0 (the reference default at
transformers 4.57.3); the active set MUST be ranked by raw cumulative sums,
and the top beam MUST be chosen by the normalized score.

#### Scenario: Length normalization
- **WHEN** two finished beams have raw sums −10 over 4 generated tokens and −9 over 6 generated tokens with `length_penalty` 1.0
- **THEN** their normalized scores are −2.5 and −1.5 and the second is the top beam
- Proved by: the crate's host unit tests `length_normalization_divides_by_generated_length`

### Requirement: Beam search prunes to num_beams and moves completed beams to the finished set

After scoring, the search MUST refill the active set with the best `num_beams`
candidates that have not finished; a candidate that emits the end token or
reaches the length cap MUST leave the active set and, when it ranks in the
step's top `num_beams`, join the finished set at its normalized score; the
finished set MUST keep the best `num_beams` by normalized score, duplicate
token sequences included.

#### Scenario: Completion and refill
- **WHEN** two candidates emit the end token at one step
- **THEN** both leave the active set, the active set is refilled to `num_beams` from the remaining candidates, and each candidate ranked in the step's top `num_beams` joins the finished set
- Proved by: the crate's host unit tests `candidate_ending_early_leaves_the_active_set` and `refill_short_of_width_pads_dead_slots`

#### Scenario: Duplicate sequences are kept
- **WHEN** two beams converge to the same token sequence and both finish
- **THEN** the finished set holds both entries, as the reference's live beam path keeps them
- Proved by: the crate's host unit tests `finished_set_keeps_duplicates`

### Requirement: Beam search stops when no alive beam can improve the finished set or every candidate hits the cap

With `early_stopping=False`, the search MUST stop when the best alive beam's
raw cumulative sum divided by its generated length to the `length_penalty` no
longer exceeds the worst finished normalized score, or when every running
candidate reaches `max_length` (448, prefix included); while no hypothesis has
finished the search MUST continue, and the best finished hypothesis MUST be
returned, or the best active beam when none finished.

#### Scenario: Length cap without a completion
- **WHEN** no beam emits the end token before the 448-position cap
- **THEN** decoding stops at the cap and the top beam is chosen among the capped hypotheses
- Proved by: the crate's host unit tests `length_cap_without_completion_stops_at_the_cap`

#### Scenario: The stop heuristic fires with beams still alive
- **WHEN** at least one hypothesis has finished and the best alive beam's normalized bound is at or below the worst finished normalized score
- **THEN** the loop stops although alive beams remain
- Proved by: the crate's host unit tests `stop_heuristic_fires_with_beams_alive`

### Requirement: Beam search applies the greedy loop's per-token suppressions

The consumer MUST apply the `suppress_tokens` list at every beam step and
`begin_suppress_tokens` at the first generated step, exactly as in greedy
decoding and identically in every beam, before the per-beam top candidates are
taken; the search crate receives only already-suppressed scores.

#### Scenario: Suppression under beams
- **WHEN** a suppressed token carries the highest score in a beam's step
- **THEN** it is excluded from the candidates and the next best unsuppressed tokens fill the expansion
- Proved by: the consumer's host-side unit test `beam_step_excludes_suppressed_tokens`

#### Scenario: First-step suppression reaches every beam
- **WHEN** the first generated step runs with `num_beams=5`
- **THEN** `begin_suppress_tokens` is excluded in every beam row, and at later steps only `suppress_tokens` applies
- Proved by: the consumer's host-side unit test and the beam-5 identity run (record: crates/colcheia-whisper/results/conformance.md, "Beam conformance (2026-12-10)")

### Requirement: Beam re-ranking permutes the self-attention cache to the new beam order

After each pruning the cache MUST be reordered so that every surviving beam's
self-attention keys and values follow it: the `(num_beams, heads, len, dim)`
buffers MUST be permuted along the batch dimension with `Tensor::select` from
the beam mapping the search returns, the committed length MUST be unchanged,
and the cross-attention keys and values MUST stay shared across beams.

#### Scenario: Cache follows the beams
- **WHEN** beams are re-ranked so that beam 3 survives in slot 0 and beam 0 in slot 1
- **THEN** slot 0's self-attention buffers hold beam 3's rows and slot 1's hold beam 0's, the committed length is unchanged, and the cross-attention tensors are untouched
- Proved by: host-side cache test `reorder_beams_follows_the_mapping`

#### Scenario: Cache controls still hold on the beam batch
- **WHEN** the landed cache-identity sub-tests run against a batch of five
- **THEN** poison invariance and the one-position first-step control stay bitwise, and the batched-versus-incremental differences stay within the restated bound of 2^-8 (four F16 ulps at magnitude 1) at every observed layer, `max_ulp_ratio` at most 4
- Proved by: `whisper-conform decoder-cache-identity` extended to the beam batch (record: crates/colcheia-whisper/results/conformance.md, "Beam conformance (2026-12-10)")

### Requirement: Each beam step synchronizes with the device exactly once

A beam step MUST run one batched forward over the beams, advance the cache
once, compute the log-softmax, the suppressions and each beam's top
`2 * num_beams` candidates on the device, and perform one readback of the
compact candidate lists; the search's selection, scoring, bookkeeping and stop
rule MUST run on the host, and the loop MUST NOT synchronize per beam.

#### Scenario: One readback per beam step
- **WHEN** a beam step runs
- **THEN** exactly one readback of the compact candidate lists follows the forward and the cache advance, the vocabulary-wide log-softmax, suppression and per-beam top-k having run on the device
- Proved by: code reading of `crates/colcheia-whisper/src/decoder/generate.rs` and the beam step's launch accounting in the conformance record (record: crates/colcheia-whisper/results/conformance.md, "Beam conformance (2026-12-10)")

### Requirement: The top beam's token sequence matches the torch reference's beam search

The beam search output at each committed width — 5 and 2 — MUST match the
reference's top beam token for token on each committed input
(the golden mel and each voice fixture set) at the same width, compared
position by position after the prefix with the first differing position
reported.

#### Scenario: Beam-5 token identity
- **WHEN** `whisper-conform decoder-beam 5` runs against each committed beam-5 reference
- **THEN** every generated token of the top beam equals the reference's top beam on that input
- Proved by: `whisper-conform decoder-beam 5` and the golden generator's beam-5 references (record: crates/colcheia-whisper/results/conformance.md, "Beam conformance (2026-12-10)")

#### Scenario: Beam-2 token identity
- **WHEN** `whisper-conform decoder-beam 2` runs against each committed beam-2 reference
- **THEN** every generated token of the top beam equals the reference's top beam on that input at width 2
- Proved by: `whisper-conform decoder-beam 2` and the golden generator's beam-2 references (record: crates/colcheia-whisper/results/conformance.md, "Beam conformance (2026-12-10)")

### Requirement: The top beam's normalized score agrees with the reference within 1e-3 per token

The final normalized score of the top beam MUST agree with the reference's beam
score within 1e-3 per token, at each committed width.

#### Scenario: Score agreement
- **WHEN** the candidate's top beam is the reference's top beam
- **THEN** the normalized scores differ by at most 1e-3 per token
- Proved by: `whisper-conform decoder-beam` (record: crates/colcheia-whisper/results/conformance.md, "Beam conformance (2026-12-10)")

### Requirement: Beam search with one beam is greedy decoding

With `num_beams=1`, `beam_decode` MUST produce a token sequence identical to
`greedy_decode` on the same encoder output, prefix and `max_length`.

#### Scenario: Degenerate case on the golden mel
- **WHEN** both loops run with `num_beams=1` on the golden mel
- **THEN** the sequences are identical (444 generated tokens, stop at the cap — the landed greedy record)
- Proved by: `whisper-conform decoder-beam 1` reporting `matches_greedy: true` (record: crates/colcheia-whisper/results/conformance.md, "Beam conformance (2026-12-10)")

#### Scenario: Degenerate case on a voice fixture
- **WHEN** both loops run with `num_beams=1` on each voice fixture set
- **THEN** the sequences are identical and end at the end token (the landed greedy record: 83, 78 and 20 ids)
- Proved by: the same sub-test against the voice set (record: crates/colcheia-whisper/results/conformance.md, "Beam conformance (2026-12-10)")

### Requirement: The search crate works on any caller's scores without a model or a tensor library

The beam-search crate MUST take its per-step candidate scores from the caller
and return which beams continue, each one's next token and the beam it
continues; it MUST NOT depend on a tensor library, and its manifest, sources
and tests MUST NOT name a model.

#### Scenario: Host tests with synthetic scores
- **WHEN** the crate's host tests run at widths 1, 2, 5 and 8 with synthetic scores, no model and no device
- **THEN** they pass, `cargo tree -p colcheia-beam-search` lists no tensor library, and a source scan of the crate names no model
- Proved by: `cargo test -p colcheia-beam-search`, `cargo tree -p colcheia-beam-search` and the source scan in the pinned build image

### Requirement: The beam width is a caller argument at every layer

The search crate, `beam_decode`, the conformance beam sub-test and the golden
generator MUST each take the beam width as a caller argument, and the change
MUST conform at one width besides 1 and 5 against the reference.

#### Scenario: A second width conforms
- **WHEN** `whisper-conform decoder-beam 2` runs against the committed width-2 reference on each input
- **THEN** the top beam's tokens equal the reference's at width 2, proving the width is not a constant wired to the fixture
- Proved by: the width-2 conformance run (record: crates/colcheia-whisper/results/conformance.md, "Beam conformance (2026-12-10)")

#### Scenario: The generator takes the width
- **WHEN** the golden generator runs with width 5 and width 2
- **THEN** it produces each width's reference arrays, hashed per width in `golden/PROVENANCE.json`
- Proved by: `make_golden.py`'s width argument and the committed per-width arrays, hashed in the record
