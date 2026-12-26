# colcheia-beam-search

Beam search over candidate scores: the bookkeeping that keeps the
best-scoring hypotheses across a decode, independent of any model.

## What it does

A decoder scores candidate next tokens at every step; beam search keeps
the width highest-scoring partial hypotheses, extends them, and returns
the best finished one. The crate owns that bookkeeping: the active beams,
the finished set, length normalization, tie-breaking and the stop
conditions.

The search is deterministic: equal scores order by token id, then by pool
fill order, so a decode replays exactly. Contract violations are typed
errors, never panics: a non-finite score, too few candidate lists, a step
after the search stopped. The crate is plain arithmetic over scores — no
tensors, no device, no model.

## What lives here

- `BeamSearch` with its configuration (`BeamSearchConfig`): construct
  once per decode, step with per-beam `Candidate` lists, read the outcome
  (`StepOutcome`), then the result (`Hypothesis`).
- `BeamMapping`: the slot permutation a step produces; the decoder's
  per-beam state follows it before the next step is scored.

Belongs elsewhere: producing scores belongs to the decoder; applying the
mapping to a KV cache belongs to `colcheia-layers`; token and vocabulary
knowledge belongs to the model crate.

## Using it

Build `BeamSearch::new(config)` once per decode. The first step after the
prompt takes exactly one candidate list — the prefix beam's; every later
step takes one list per live beam, in the beams' current order, each list
carrying the beam's best candidates — the search consults at most twice
the width of them. When the outcome carries a mapping, apply it to the
decoder state before scoring the next step. Read `result` once the search
has stopped: the best finished hypothesis, or the best active beam when
none finished.

The configuration is validated at construction: the width, the length
penalty, and a length bound beyond the prompt are all checked there.

## What it does not do

It never computes a score and never samples. Ranking transcripts for
quality is the caller's; the search ranks by score alone.
