# Design: `decoder-line-generated-tokens`

The decoder line's condition was unstated. This file carries the facts with
their sources, the decisions with their reasons, the alternatives discarded and
the open questions. Requirements and scenarios live in the delta under
`specs/rtf-measurement/`; none are restated here. This change has no code: its
delta is the whole of it, and the first record to satisfy the delta is already on
`main`.

Engine facts are read at `main` `6d53bcfdc26a` (the change's base). The baseline
library facts are read at CTranslate2 4.8.2 in the baseline image the runner
uses. Stack paths below are cited by their crate-relative path, never by a local
clone. Raw captures are not published; every figure re-derived from them stands
here with its session's date and conditions.

## Context

The landed decoder line times the candidate's encoder plus production greedy
decode loop against the CTranslate2 greedy transcription of the same mel,
interleaved in one session. The spec's interleave requirement names the baseline
arm — `Whisper.generate`, greedy, the candidate's forced prefix, the length cap —
but no requirement says how many tokens each arm generates, and the candidate's
generated count is required only as the harness's per-rep report, not as a figure
the dated record must state for both arms. On the fixture the arms' greedy runs
diverge, so a record that states the ratio without the counts hides that the two
arms decoded different lengths.

## Facts with sources

### The divergence (re-derived from the three sessions' raw)

The sessions of 2026-12-05 and 2026-12-08: the release `whisper-rtf` binary
built `--no-default-features` (autotune off) in the pinned ROCm image, ten
warm-ups and five timed repetitions per arm interleaved with the same-session
CTranslate2 baseline, the quiet window awaited, a co-tenant snapshot before
every repetition, the memory watchdogs, each device run alone on the GPU. The
candidate is identical in tokens to the torch F16 reference (444/444) and runs
to the 448-position length cap because the fixture emits no end-of-text token —
the worst case for a 30-second window.

- **Session of 2026-12-04** (the composed-fallback decoder-line record): candidate
  generated **444 in every repetition**; baseline generated **224 in every
  repetition**. — VERIFIED, re-derived from the session's raw JSONL `timing`
  records' `generated` field (the raw is not published); the candidate and
  baseline repetition times match the record's table when rounded to its
  six-decimal precision.
- **Session of 2026-12-05** (the direct-launch attention record): candidate
  generated **444 in every repetition**; baseline generated **183, 224, 224, 151,
  224**. — VERIFIED, re-derived from the session's raw JSONL `timing` records'
  `generated` field (the raw is not published). The session's candidate and
  baseline repetition times match the record's direct-launch decoder-line table
  byte for byte.
- **Session of 2026-12-08** (the fused-LayerNorm record, engine commit
  `1e995d5bf52381b2e629ec3342267d90db03a465`): candidate generated **444 in every
  repetition**; baseline generated **221, 224, 224, 224, 224**. — VERIFIED,
  re-derived from the session's raw JSONL `timing` records' `generated` field
  (the raw is not published); the repetition times match the record's
  fused-LayerNorm decoder-line table byte for byte.
- The three decoder-line records and what they state: **5.276×** (composed
  fallback, "Decoder line (greedy, autotune off)") and **2.187×** (direct-launch
  attention) state the candidate's 444-token decode and **no baseline generated
  count**; **1.438×** (fused LayerNorm) states both arms' counts in its paragraph
  carrying the phrase "generated tokens, arm by arm". — VERIFIED, read in
  `crates/colcheia-whisper/results/rtf.md` at `main`.
- The 5.276× record's dated section states no baseline generated count. Its
  2026-12-04 session's raw `timing` records, read for this change, give baseline
  generated **224 in each of five repetitions**. — VERIFIED, re-derived above;
  the dated record's omission remains a fact, while the count is now grounded
  in the retained raw rather than inferred from a later session.

### The timing brackets (VERIFIED at main, file and line)

- **The candidate's decode is timed on its own.** The runner's decoder line reads
  the candidate sample's `encoder_seconds`, `decoder_seconds`, `total_seconds`
  and `generated` as separate fields
  (`crates/colcheia-whisper/scripts/run_rtf_measurement.py:569-570`,
  `main_decode`); the decode loop is bracketed apart from the encoder forward
  (the landed requirement "The encoder and decoder are timed apart inside one
  rep"). The candidate's per-step figure is therefore a **division of a timed
  quantity**: `decoder_seconds / generated`.
- **The baseline's call is one bracket around encode and decode.** The baseline
  service sync-brackets a single `greedy_decode` call
  (`crates/colcheia-whisper/scripts/rtf_baseline.py:167-170`, `serve_decode`),
  which is `model.model.generate(...)` with `beam_size=1`, `max_length=448`,
  `return_scores=False` (`rtf_baseline.py:78-85`); `generate` "Encodes the input
  features and generates from the given prompt" (the installed docstring). The
  sample's `elapsed_seconds` is that whole call; `generated` is
  `len(result[0].sequences_ids[0])` (`rtf_baseline.py:171`). A per-step figure for
  the baseline therefore **rests on a subtraction** — the call's wall less an
  estimate of its encoder part — and is an **estimate**.
- **No third timed case on the decoder line.** The runner's other decoder-line
  operation is `launchcount` (`run_rtf_measurement.py:592`), outside the timed
  reps, producing a launch count and no per-step time; the encoder line
  (`main_encoder`) has no decode. So the estimate rule has exactly the two cases
  above.

### The per-step figures as the record computes them (VERIFIED, re-derived)

- Candidate per-step, 2026-12-08: decoder median **1.240857 s** over **444**
  generated tokens = **2.795 ms** a step — a division of a timed quantity.
- Baseline per-step, 2026-12-08, labelled an estimate: each repetition's
  `generate` wall less the baseline's encoder-line figure of the same repetition,
  over the repetition's own generated count. The same session's baseline
  encoder-line repetitions are 0.223671, 0.220894, 0.221661, 0.222136, 0.221456 s;
  the decode walls are 1.070520, 0.993046, 1.079149, 0.992043, 0.946024 s over
  221, 224, 224, 224, 224 tokens, giving **3.83, 3.45, 3.83, 3.44, 3.23 ms** a
  step (range **3.23–3.83 ms**). — VERIFIED, re-derived from the session's raw;
  arithmetic on an estimate on the baseline side, exactly as the record labels it.
- Ratios re-derived: 2026-12-08 candidate/baseline **1.438×** by medians
  (1.492× by minima); 2026-12-05 **2.187×** by medians (2.685× by minima). The
  candidate's 2026-12-05 decoder median 1.874240 s over 444 tokens is 4.221 ms a
  step. — VERIFIED, re-derived from the raws.

### CTranslate2 4.8.2 `Whisper.generate` (VERIFIED, docstring read in the baseline image)

- `generate` "Encodes the input features and generates from the given prompt":
  one call brackets encode and decode. `beam_size: Beam size (1 for greedy
  search)`; `prompts` is a required argument; `max_length` (default 448) is the
  maximum generation length.
- Its `features` argument also accepts the **encoded features** returned by
  `Whisper.encode` (shape `[batch_size, chunk_length // 2, d_model]`) — a
  decode-only input path the installed signature offers.
- `sequences_ids` is described as "Generated sequences of token IDs". Whether
  that count includes the forced prefix is not stated by the docstring (see open
  questions); the requirement states the raw's `generated` value as recorded, so
  it does not turn on this.
- That passing encoded features makes the timed call decode-only (and so its
  per-step figure a division of a timed quantity) is a timing behaviour the
  docstring does not measure — ASSUMED, settled by a run (see open questions).

## Decisions with reasons

### Where the requirement lives — ADDED beside the interleave one

An **ADDED** requirement in the `rtf-measurement` capability, beside the
decoder-line requirements; every existing requirement stays byte-identical. The
interleave requirement's name and truth do not change — nothing it says becomes
false — so there is no MODIFIED to write: MODIFIED replaces a whole requirement
block and risks dropping its scenarios, and the config's rules call for a
requirement named by its behaviour, not for restating one that still holds. The
new requirement is named by its behaviour: "Every decoder-line record states
each arm's generated token count". The scratch fold (below) proves the merge
adds exactly this requirement and moves nothing else.

### What "states" means, operationally

Per repetition, both arms, from the raw's `generated` field, in the record's
dated decoder-line subsection. The candidate's count is the harness's generated
count; the baseline's is `len(sequences_ids[0])` as the baseline service records
it. When the counts differ, the sentence that follows is that the line compares
two transcriptions of the same audio, not the same decode. A session whose arms
generate equal counts still states both arms' counts per repetition — the
condition is recorded either way; equal counts are simply the case where the two
transcriptions happen to be the same length, and the record says so by stating
them.

### The estimate rule

The candidate's per-step figure is a division of its separately timed decode and
is not an estimate. Any per-step figure derived for an arm whose timed call
brackets encoder and decode together — the baseline, whose single `generate`
bracket is read above — rests on subtracting an encoder estimate and is labelled
an estimate. The rule is written as the two cases the runner has; there is no
third timed case on the decoder line.

### Older records are not amended

Dated sections describe their own sessions. The two earlier sessions' counts are
carried in this design as facts with their dates, re-derived from the raw, so the
history is not lost; the committed dated sections are not rewritten. The first
record to satisfy the requirement — the fused-LayerNorm paragraph of 2026-12-08 —
is already on `main`.

### The scenarios

The delta carries three: arms that end at different lengths (the record states
both counts per repetition and says what the line compares; the 2026-12-08
session's counts are its proving figures); equal counts (the record still states
them; no recorded session has equal counts, so nothing pins that branch until one
runs); and a per-step figure on a bracketed arm labelled an estimate. Each names
what proves it. The blocks live in the delta, not here.

## Alternatives discarded

- **A like-for-like line — both arms timed along one token path or at an equal
  count.** The installed CTranslate2 4.8.2 `Whisper.generate` offers two levers
  for it: its `features` argument accepts already-encoded features (a decode-only
  input), and `max_length` caps the generation length. Either would change the
  baseline's call or truncate one arm, and the baseline's call and prompt are a
  non-goal; forcing equal counts or a decode-only baseline would also change what
  the three records measured. Discarded as a redefinition of this line; kept as
  the open question of a second figure beside it.
- **Redefining the decoder line as a per-step cost.** A different line: it would
  change what the three records measured (end-to-end transcription time) into a
  per-step figure. The line stays end to end; the per-step arithmetic is reported
  beside it, labelled.
- **A fixture that emits its end-of-text token.** New goldens, and the cap-run is
  the worst case for a 30-second window and stays. The divergence is a condition
  to state, not a fixture defect to remove.
- **Amending the older dated sections.** They describe their own sessions; a
  dated record is appended, never written over. The history is carried here as
  facts with dates instead.

## Open questions

- **Whether the project wants a second, like-for-like decoder figure beside the
  line.** Both arms decode-only (the baseline fed `Whisper.encode`'s output
  through `generate`'s encoded-features input) or at an equal count would make
  the two arms do the same number of steps. Settled by an owner decision and a
  measurement; the decode-only timing behaviour of the encoded-features input is
  ASSUMED until a run confirms it. Such a figure would be a new line beside this
  one, not a restatement of it.
- **Whether the baseline's `sequences_ids` count includes the forced prefix.**
  The docstring calls it "Generated sequences of token IDs" without stating
  prompt-inclusion. Settled by a run comparing `len(sequences_ids[0])` against a
  known prompt. It does not affect the requirement, which states the raw's
  `generated` value as recorded.
- **Why the baseline's greedy run ends early while the engine, token-identical to
  the torch F16 reference, runs to the cap.** A decoding/numerics question this
  change does not settle; it is the divergence's cause, not its condition. Settled
  by a later lane comparing the two greedy paths on the fixture.

## What is not built

No code. The runner already writes both arms' `generated` field to the raw; the
gap was the spec not requiring the dated record to state it. The delta is the
whole change, and the first record to satisfy it is on `main`. Nothing is
archived until the archive stage runs.
