# Proposal: `decoder-line-generated-tokens`

## Why

The decoder line compares each system's own greedy transcription of the same
mel, end to end. On the engine's 30-second fixture the two arms' greedy runs
diverge. The engine, identical in tokens to the torch F16 reference, runs to the
length cap: 444 generated tokens in every repetition (a run to the 448-position
cap — the fixture emits no end-of-text token, so this is the worst case for a
30-second window, not a typical one). The CTranslate2 baseline's greedy run ends
early, and its length varies between repetitions:

- Session of 2026-12-04 (the composed-fallback decoder-line record): the
  baseline generated **224 in every repetition**, while the candidate generated
  444 in each.
- Session of 2026-12-05 (the direct-launch attention record, release
  `whisper-rtf`, autotune off, interleaved arms, ten warm-ups and five timed
  repetitions): the baseline generated **183, 224, 224, 151, 224** tokens across
  its five repetitions while the candidate generated 444 in each.
- Session of 2026-12-08 (the fused-LayerNorm record, same protocol): the baseline
  generated **221, 224, 224, 224, 224** tokens while the candidate generated 444
  in each.

Three decoder-line records — **5.276×** (the composed fallback), **2.187×** (the
direct-launch attention) and **1.438×** (the fused LayerNorm) — therefore each
compared a 444-token decode with one about half as long. The first two records
state no baseline generated count at all; the third states both arms'. A ratio
between two decoders that does not state each arm's generated tokens hides that
the two arms did different amounts of work: end to end, the engine stood against
a decode doing about half the steps.

The measurement spec requires the decoder line's baseline arm — CTranslate2
`Whisper.generate`, greedy search, the candidate's forced prefix, the length cap
— and says nothing about how many tokens each arm generates. The line as
specified stays what it is; what was missing is its condition.

## What Changes

- `rtf-measurement`: one ADDED requirement — every decoder-line record states,
  per repetition, each arm's generated token count as its raw records it; when
  the arms decode different lengths, says the line compares two transcriptions
  of the same audio and not the same decode; and labels as an estimate any
  per-step figure derived for an arm whose timed call brackets encoder and
  decode together. Every existing requirement of the capability stays
  byte-identical.

## Impact

- Touches the capability `rtf-measurement`
  (`openspec/specs/rtf-measurement/spec.md`): one ADDED requirement, no MODIFIED
  or REMOVED.
- The records to come: every future decoder-line dated subsection states both
  arms' generated counts per repetition. The latest record
  (`crates/colcheia-whisper/results/rtf.md`, "Decoder line with the fused
  LayerNorm (2026-12-08)") already carries its paragraph stating each arm's
  generated tokens, so it satisfies the requirement as landed.
- No code, no runner change, no device run: the runner already writes both arms'
  `generated` field to the raw, and the change is its documents.

## Non-goals

- The line's definition — each system's own greedy transcription of the same
  mel, end to end: unchanged.
- The baseline's call and prompt — `Whisper.generate`, greedy, the candidate's
  forced prefix, the length cap: unchanged.
- The fixture and its goldens: unchanged; the cap-run is the worst case and
  stays.
- The runner: unchanged.
- The decision rule — below 2× "worth building", at or above ASSESS: unchanged.
- Amending the older dated sections: they describe their own sessions.
