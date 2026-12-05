# Design: `beam-search`

Beam search was designed with the decoder and never built. This file carries
that design: the facts with their sources, the decisions with their reasons,
the alternatives discarded, the risks, and the open questions the implementation
must close first. Requirements and scenarios live in the delta under `specs/`
in this change; none are restated here. Nothing in this file describes landed
code.

Pins at design time: burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`, cubek
`736edc96064e5a5e8ac3cd19d47dd41dfef842dd`, as recorded in `AGENTS.md`. The
reference is `transformers.generation` and
`transformers.models.whisper.modeling_whisper` at transformers 4.57.3 (torch
2.10.0+rocm7.13), read in a throwaway container from the pinned image
`sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`
(the invocation is in `crates/colcheia-whisper/README.md`).

## Context

The landed decoder, cache and greedy loop are recorded by the `whisper-decoder`
backfill (`openspec/changes/whisper-decoder/`). The greedy loop runs one beam:
an incremental forward per step, one readback, an argmax over the unsuppressed
logits. Beam search keeps `num_beams` hypotheses in the batch dimension of the
same cache, scores them by cumulative log-softmax, and returns the best
finished hypothesis. Everything it reuses — the module tree, the F16 policy,
the cache write-and-advance discipline, the prefix and suppression rules, the
conformance fixture — stays as the backfill records it.

## Facts with sources

- The reference's final score is `sum_logprobs / generated_len ** length_penalty`
  in `BeamHypotheses.add` — VERIFIED, source read at transformers 4.57.3 in the
  pinned image.
- The reference's `length_penalty` default is 1.0 — VERIFIED,
  `transformers.generation.configuration_utils` at 4.57.3.
- The reference's default is greedy, `num_beams=1`; `num_beams=5` is the
  project's chosen width — VERIFIED at the pinned image.
- `early_stopping=False` and `do_sample=False` are the reference defaults at
  the pin — VERIFIED at 4.57.3.
- That the reference's beam search runs with no early stopping, no diversity
  penalty, length penalty 1.0 and temperature 1.0 during
  `generate(task="transcribe", language="en", return_timestamps=False)` is
  ASSUMED: the config values are read, the effective `generate` parameters are
  not, and a differing value would amend this design. Beam search loads the
  config and reads these values before implementing.
- `Tensor::gather` reorders a tensor along a dimension from an index tensor —
  VERIFIED, `crates/burn-tensor/src/tensor/api/base.rs:1931` at `b4c723732`.
- The batched (multi-row) and one-position incremental F16 forwards differ by
  at most one F16 ulp at magnitude 1 (2⁻¹⁰) on every observed element, and the
  final LayerNorm by up to 2⁻⁴ on the committed fixture — VERIFIED by the
  `decoder-cache-identity` record in `crates/colcheia-whisper/results/conformance.md`
  (the landed property, see the backfill). A beam batch of five is a
  multi-row forward, so its logits sit within that bound of a one-beam forward
  of the same hypothesis.
- The reference expands each step over the top `num_beams × 2` next tokens per
  beam — the design's choice, to keep diversity through pruning; the exact
  candidate pool in `BeamSearchScorer.process` at the pin is to be read before
  implementing (ASSUMED until then).
- The per-token suppressions of the greedy loop (`suppress_tokens` every step,
  `begin_suppress_tokens` at the first) are the reference's for transcription
  without timestamps — VERIFIED by the backfill's `generate_matches_manual_prefix`
  cross-check for the first 28 tokens; their behaviour under
  `num_beams > 1` is ASSUMED identical until the beam conformance runs.

## Decisions with reasons

**Beam width 5, a caller argument.** The reference default is greedy, so the
width is a project choice, not a checkpoint fact. It is passed to
`beam_decode` and never read from the checkpoint; the degenerate `num_beams=1`
path must reduce to greedy, which the conformance requires.

**Cumulative raw log-softmax sums during search; normalization only at
finalization.** The reference tracks raw cumulative log-probabilities while
pruning and applies `sum_logprobs / generated_len ** length_penalty` only when a
hypothesis is added to the finished set. Pruning on normalized scores would
favour short hypotheses early and diverge from the reference's beam ordering;
the landed greedy loop's argmax is the `num_beams=1` limit of the same scores.

**Expansion to `num_beams × 2` candidates per beam.** Taking only `num_beams`
per beam can starve pruning when a beam's top candidates are dominated by one
token family; twice the width keeps diversity at the cost of one larger top-k
over the same `(num_beams, vocabulary)` score matrix.

**Completed beams leave the active set and are deduplicated.** A beam that
emits the end-of-sequence token cannot grow further; it moves to the finished
set, the active set is refilled from the remaining candidates, and a finished
hypothesis whose token sequence already exists is not stored twice (the
reference's `BeamHypotheses.add` ignores a duplicate sequence).

**Stop when all beams have completed or the length cap is reached.** The
length cap is the greedy loop's: the total sequence, prefix included, reaches
448. The design's stop rule is the simple one; the reference's
`early_stopping=False` semantics can stop earlier, when enough hypotheses are
finished and no alive beam could beat the worst finished one (see Open
questions).

**The batch dimension carries the beams.** Each beam owns its own
self-attention cache `(1, heads, 448, head_dim)`; a forward with `num_beams=5`
passes `(5, heads, seq, head_dim)` tensors whose rows are independent.
Cross-attention keys and values are shared across beams because every beam
attends over the same encoder output.

**Re-ranking permutes the cache with `Tensor::gather` on dim 0.** After each
pruning, a beam mapping names the parent of each surviving slot;
`gather(dim=0, indices=beam_mapping)` permutes the `(num_beams, heads, len,
dim)` self-attention buffers to the new ordering. The committed length is the
same for every beam at a step, so one `len` still serves the batch.

**One readback per beam step.** Each step runs one batched forward over the
beams, one cache advance, one log-softmax over the `(num_beams, vocabulary)`
scores and one readback of that matrix; the scoring, suppression and top-k run
on the host, as the greedy loop's do. No per-beam synchronization.

## Alternatives discarded

- Pruning on normalized scores: rejected because the reference prunes on raw
  cumulative sums and the beam ordering would differ.
- A separate beam cache type: rejected because the self-attention buffers, the
  write-and-advance discipline and the poison oracle are the landed cache's; a
  beam batch is that cache allocated at batch `num_beams`.
- Reading `num_beams` and `length_penalty` from the checkpoint: the checkpoint's
  generation config defaults to greedy; the width is the project's choice.
  `length_penalty` is read from the config and asserted to be 1.0 before the
  loop is implemented, so a differing default surfaces as an amendment.

## Cache layout and memory

The landed cache stores cross-attention keys and values with the batch
dimension of the context it was handed (`KVCache::store_cross` keeps the
projected `(B, heads, 1500, head_dim)` tensors). With a beam batch of five,
handing the expanded encoder output would store five copies (about 5 × 15.4 MB
= 77 MB at F16 against about 15.4 MB shared, by the backfill's budget
arithmetic). The design intent is a shared cross cache: the implementation
either broadcasts the `(1, heads, 1500, head_dim)` tensors across the beam
batch at the attention call or stores them once and indexes them, and the
conformance run records the whole-run peak so the choice is measured, not
assumed. The self-attention cache grows linearly with the width: 5 × about
4.6 MB at F16 for the 448-position buffers, by the same arithmetic.

## Conformance design

The reference beam-5 output on the golden mel is produced by the golden
generator at fp32 with `num_beams=5`, `language="en"`, `task="transcribe"`,
`return_timestamps=False` and scores returned; the top beam's post-prefix
tokens and its normalized score are committed with their hashes and the beam
parameters in `golden/PROVENANCE.json`. The conformance rule: exact token
identity of the top beam (compared position by position after the prefix, the
first differing position reported, as the greedy identity test does), and the
final normalized score within 1e-3 per token of the reference's. The
`num_beams=1` run must equal `greedy_decode` on the same encoder output. The
four cache assertions of the landed oracle must still pass on the beam batch,
and the record carries the co-tenant snapshot, the top beam's length and stop
reason, and the transcript hash beside the reference's decode.

## Risks

- F16 batch-width arithmetic: a beam batch of five differs from a one-beam
  forward by up to one F16 ulp at magnitude 1 per observed element, so
  near-tied beams may reorder against the fp32 reference. The exact top-beam
  identity test is the gate; a failure would need a scoring-precision decision
  (F32 log-softmax over the read-back scores is the first candidate) recorded
  as an amendment.
- The stop rule's simplification against `early_stopping=False` (below).
- Cross-cache duplication if the encoder output is expanded rather than
  broadcast; the peak record exposes it.
- Cache reorder correctness: a wrong mapping silently mixes beams' histories.
  The host-side cache test (identity, rotation, length unchanged) is the gate
  before any device run.
- The suppression lists' behaviour under `num_beams > 1` is assumed identical
  to greedy; the identity test covers it for the top beam.

## Open questions

- The reference's `BeamSearchScorer.is_done` at the pin with
  `early_stopping=False`: it stops when `num_beams` hypotheses are finished and
  no alive beam can beat the worst finished one under the highest length
  penalty. The design's rule (all beams completed, or the cap) can search
  longer than the reference; the top beam normally coincides, but a stop-time
  difference can change the finished set. Read `BeamSearchScorer.process` and
  `is_done` at the pin before implementing and either match the reference's
  rule or record the difference here.
- The candidate pool width in `BeamSearchScorer.process` (the design's
  `num_beams × 2`): confirm at the pin.
- Whether the reference applies `begin_suppress_tokens` identically under beam
  search: confirm by the top-beam identity test.

## What is not built

No beam search code exists in the crate: `generate.rs` holds the greedy loop
only, the cache has no beam batch or reorder, the golden generator produces no
beam reference, and the harness has no `decoder-beam` sub-test. No beam timing
number exists and none is to be taken before the conformance passes.
