# Detector cost profiling

## Why

The long-form re-measure (`crates/colcheia-whisper/results/rtf.md`, "Long-form
re-measure (2026-12-14)") attributes the human clip's fixed session (24.85 s of
audio, 397,600 samples, 777 detector frames) as detector 0.508000643 s — 53.2%
of the candidate's wall clock — decode 0.270614030 s and encoder 0.164178418 s.
Encoder and decode together are the single-window path, which already beats the
standard (0.43 s against 0.51 s — the same file, "Decoder line on the voice
fixtures (2026-12-09)"). The long-form line sits at 1.5235x the
standard because the detector alone costs more than the whole gap to parity:
0.508 s against a gap of 0.321607597 s.

The detector's cost scales with the recording's frames, and the per-frame cost
rises with recording length: the same section records 0.090064559 s over 188
frames on the six-second window cut (0.479067 ms a frame), 0.407756445 s over
674 frames on the synthesized passage (0.604980 ms a frame) and 0.508000643 s
over 777 frames on the human clip (0.653797 ms a frame). The detector-fix
record ("The detector scores the whole recording in one upload (2026-12-13)")
removed the per-frame upload and readback — the recording is framed on the
host, uploaded once, the state stays on the device between frames, the
probabilities are read back once — and its fixed session measured the same
shape (window cut 0.094353429 s, passage 0.376661512 s, human clip
0.472479682 s). Its "Not measured (detector fix)" list names what is left
unobserved: "The host-to-device crossings inside the fixed `score_recording`:
not host-observable on this backend, and no figure for them is written."
Nothing in the repository says where the remaining per-frame time goes. This
change finds out.

## What Changes

- A kernel-and-HIP-API device profile of one detector pass on each of the three
  committed voice fixtures (`librispeech-scarlet-letter`,
  `kokoro-pride-and-prejudice`, `librispeech-scarlet-letter-window`), taken
  with `rocprofv3` in the pinned candidate image under the measurement
  session's container discipline. Per fixture the profile yields — the trace
  for every family except the bytes, which come from the instrumented build's
  copy log: kernel count and names; launches per frame; mean and p50 launch
  duration; GPU-busy fraction over the detector's span; HIP API call counts
  (launches, memcopies) and bytes copied per frame; the ten largest kernels by
  total time.
- A throwaway instrumented build (spike code in a scratch area, never landed)
  times the detector's own sub-stages — feature extraction, the convolutional
  stack, the recurrence, the head — per fixture, medians over passes, and logs
  every host–device copy it issues: the source of the bytes-per-frame figures.
- An optional host-side perf flamegraph, run only when the host's perf tools
  package is present and recorded as not run otherwise; an optional gdb
  session in a derived image only when a trace shows behaviour a trace cannot
  explain.
- The reduced summaries and an attribution table land as a dated record
  section under `crates/colcheia-whisper/results/`; the analysis waits on that
  record's examination (the ordering is in the task list).
- The analysis applies a decision rule written before the data (design
  section 4) and produces a verdict — dispatch-bound, compute-bound or
  copy-bound — with the lever options each verdict implies and each option's
  expected number from the profile's figures. The lever is chosen through a
  decision recorded before any implementation item runs; the implementation
  items are placeholders the decision fills.

## Impact

- Affected specs: `voice-activity-detection` (one ADDED requirement: the
  detector's cost is attributed by a device profile on the committed
  fixtures).
- Affected code: none in the profiling items. The profiling vehicle is spike
  code consuming an export of the engine crates at a named commit; the
  production detector path is not edited. The record section is the only
  repository artifact the profiling items add. Implementation items, once the
  decision fills them, are built as their own stages.
- Affected records: `crates/colcheia-whisper/results/rtf.md` gains the dated
  profile section.

## Non-goals

- No optimization lands in this change's profiling items: no kernel, fusion,
  copy removal or recurrence rewrite is built before the decision.
- The profiling items prove attribution, not speed: no timing figure is
  demanded of them beyond the trace's own descriptive figures. The speed
  condition stays with the long-form line's re-measure, and a lever's effect
  is measured by the implementation items the decision fills, never claimed
  here.
- No change to the windowing, the decode, the encoder or the baseline arm.
- No graph capture or replay: banned on this device.
- The profile does not re-open the detector's numeric contract: the
  frame-by-frame equality and the window-set conformance stand as recorded.
- No requirement demands one checkpoint, one vendor or one runtime: the
  attribution requirement is written on the committed fixtures and the
  detector's behaviour, and the profiling tool is the design's choice for the
  measurement host, not the requirement's.
