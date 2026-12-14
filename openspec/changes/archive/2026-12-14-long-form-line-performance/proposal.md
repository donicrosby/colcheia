# Long-form line performance

## Why

The long-form path works and clears its oracle on the three committed voice
fixtures, but it is slower than the standard. The timing record's "Long-form
line on the voice fixtures (2026-12-12)"
(`crates/colcheia-whisper/results/rtf.md`) measures the engine's median against
the standard's own chunked transcription in one session per fixture: 1.3548× on
the human clip (0.809280 s against 0.597332 s), 1.1563× on the synthesized
passage (0.762565 s against 0.659511 s), 1.0349× on the six-second window cut
(0.355200 s against 0.343210 s). Every ratio is above 1.0. The record's "Not
measured (long-form line)" list names the gap: the encoder's and the decoder's
time separately inside the composition, the detector's device cost, and the
autotune-on line. A fix chosen before that breakdown is known is a guess. This
change measures first, then fixes what the numbers order, then re-measures once.

## What Changes

- `rtf-measurement` (ADDED): the long-form line's real-time factor and its
  same-session ratio to the standard; the long-form breakdown as a separate
  instrumented pass at the composition's own boundaries; the line timed autotune
  off and autotune on only after a bounded pre-tune; a change to the path
  measured beside the build it changes with the standard in one session; a
  long-form speed record that states what remains to parity and lists what lies
  beyond the stock levers.
- `rtf-measurement` (MODIFIED): the requirement "A changed service script is
  probed against the real library before the first device run" — its two proof
  lines cite an archive outside the repository; they are corrected to name only
  what the repository holds. The header, the requirement text and every scenario
  title and WHEN/THEN bullet are carried unchanged.
- `long-form-transcription` (ADDED): the rule the path's speed is judged by — a
  same-session ratio per committed fixture, the standard met at or below 1.0,
  faster than real time the floor, the multiple and the remainder stated while a
  ratio is above 1.0. No promise of parity.

## Impact

- The measurement binary (`crates/colcheia-whisper/src/bin/rtf.rs`): a
  `breakdown` operation on the long-form service and its reply, beside the
  existing `warmup`, `measure` and `stop`.
- The composition (`crates/colcheia-whisper/src/long_form.rs`) and the
  timestamped loop (`crates/colcheia-whisper/src/decoder/generate.rs`): an
  additive observer seam; the production entry points and their outputs are
  unchanged.
- The runner (`crates/colcheia-whisper/scripts/run_rtf_measurement.py`): a
  breakdown operation for the long-form line and its contract pins.
- The pre-tune tool (`crates/colcheia-whisper/scripts/pretune.py`): a long-form
  drive beside the encoder drive.
- The record (`crates/colcheia-whisper/results/rtf.md`): dated sections appended
  for the breakdown and the re-measure; the first record edit pays the owed
  correction to the first-attempt stop section by append.
- The engine's paths and outputs are unchanged until a fix stage lands; each fix
  stage proves its fixtures' ids, segments, texts and restored times unchanged
  under their oracles.

## Non-goals

- No promise of parity: the lane ends after one re-measure whatever the ratio
  is, and the serving stage's faster-than-real-time requirement is not
  pre-empted.
- Graph capture and replay (banned on this device after two host crashes), the
  fusion feature (measured and lost), a kernel written by hand and any mechanism
  the pins do not carry: listed with their numbers, not built.
- Any change to what the long-form path returns; batch decoding of windows, a
  seek loop, conditioning one window on another, beam search with timestamps,
  word-level timestamps, live input.
- The standard's settings, its image and its decode, and the baseline arm's
  definition.
- The measurement protocol — warm-ups, repetitions, the interleave, the
  watchdogs, the quiet window, the encoder's and the decoder line's decision
  rules.
- The performance gate, its shapes and its tokens; every other capability's
  spec; a new fixture in the golden discipline; any numeric change in the
  detector or the windowing machine.
- The audio endpoint lane and anything else on the functional roadmap.

Amendment (2026-12-13) — the quiet window's tenant: the rtf-measurement delta
gains a second MODIFIED block under "The measurement waits for a quiet window" —
an agent sandbox, a container running the image of the shell the runner itself
runs in, is recorded in every snapshot and never gates, its load being processor
work rather than a use of the accelerator. This restates the quiet window's
tenant definition, the one protocol rule the amendment touches; the rest of the
protocol stands. It follows the session's one-predicate amendment of the runner:
a measurement session already ran with the runner so amended, and its diff is
archived with that session's record. The rule's build in the runner, with one
host test per scenario, enters the tasks beside the amendment point.
