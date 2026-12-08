# Proposal: `decode-identity`

## Why

The decoder line compares the engine's greedy transcription with CTranslate2's of
the same mel, but the two have never been compared: the baseline records only a
token count, the candidate a count and transcript but no ids, and records compared
different-length decodes without saying why. The lengths differ: the baseline passes
`max_length=448`, and CTranslate2 4.8.2 caps generated steps at
`min(max_length/2, max_length - start_step)` (`src/models/whisper.cc:303`, v4.8.2)
— 224 after the prompt against the engine's 444. The suppression lists are already
equal. The only fixture is seeded noise decoding to 444 copies of `...`, ending at
the cap, so it cannot say whether the implementations agree on speech. This change
records token ids per arm, puts the baseline's suppression at parity and states its
length bound, and adds two voice fixtures — a public-domain human recording and a
synthesized passage — to report whether the implementations agree token for token
on natural speech.

## What Changes

- `rtf-measurement`: the raw records each arm's token ids, count, last token and
  stop reason per repetition; the baseline call receives the reference's
  every-step and first-step suppression and its applied lists are stated in every
  record; the baseline's effective length bound is stated beside each arm's
  count; the runner takes the fixture as an argument both arms read; the record
  carries token identity between the arms (identical or not, the identical leading
  count, the first differing index with both ids, each arm's stop reason) and each
  arm's decoded text against the fixture transcript; an untimed diagnostic after
  the timed repetitions records the leading candidates at the first difference.
- `conformance-harness`: two voice fixtures in the golden discipline — a
  public-domain human recording that carries its transcript and a passage
  synthesized by Kokoro through the local model proxy whose input text is its
  transcript — each carrying the audio, the frontend mel, the reference greedy
  decode at fp32 that ends with the end token by itself, the fp32/f16 agreement
  and the transcript with its sha256; provenance with the source, licence and
  every hash; a regeneration that asserts every hash and stops on drift; the
  `decoder-greedy` sub-test run against each voice set.
- `greedy-decoding`: unchanged. The design records the check that no requirement
  reads false after the change (the engine's suppression, length cap and numerics
  are not touched, and the synthetic fixture stays byte-identical).

## Impact

- Records to come: dated decoder-line subsections in
  `crates/colcheia-whisper/results/rtf.md` (one per voice fixture) carrying the
  token identity, the text agreement and the length-bound condition, and a
  voice-fixture section in `crates/colcheia-whisper/results/conformance.md`.
- Fixtures: `crates/colcheia-whisper/golden/voice/` gains two committed fixture
  sets (about 1.2 MiB and 1.5 MiB; the derivation is in the design). The synthetic
  set at the golden root is unchanged.
- Code: `scripts/rtf_baseline.py` (suppression parity, token ids, the ready
  record's list hashes), `scripts/run_rtf_measurement.py` (the fixture argument,
  the identity function and its host test, the parity check, the record fields),
  `src/bin/rtf.rs` (the decode sample's token ids and an untimed diagnostic),
  `scripts/make_golden.py` and `golden/PROVENANCE.json` (the voice fixtures).
  `src/bin/conform.rs` already reads its golden directory from `CONFORM_GOLDEN_DIR`.
- The active `beam-search` change is untouched: this change is greedy-only and
  edits none of the capabilities `beam-search` rests on.

## Non-goals

- Graph capture or replay (banned on this device).
- Any change to the engine's suppression, its length cap or its numerics made to
  force agreement between the arms.
- Widening any numerics bound.
- Committing raw run files: a record carries what the raw showed, never the raw.
- Beam search (its own active change).
- The synthetic fixture: it stays as it is, its run to the length cap included.
- Giving the baseline the engine's length room: the baseline arm keeps
  `config.max_length` and the library's own bound, as the measurement spec's
  interleaving requirement already pins; the design records the discarded
  alternative and why changing the arm is a project decision, not this change.
