# colcheia-speech-windowing

From per-frame speech probabilities to speech chunks and bounded windows
for long-form transcription.

## What it does

Long audio is transcribed window by window, and where to cut is a policy
with hard edges: leading and trailing silence, chunks longer than the
window, boundaries that must land on speech. The crate holds that policy.
It turns a probability sequence into sample boundaries, pads the chunks
asymmetrically, joins whole chunks into windows, and maps window-relative
times back to recording time after the silence between chunks is dropped.

The policy is pure data in, decisions out: no audio, no device, no model.
The golden tests pin the boundary decisions against the reference.

## What lives here

- `boundary`: the boundary machine — `BoundaryOptions` with its
  thresholds and padding, the framing constants, and `speech_chunks`,
  which emits sample boundaries only.
- `collector`: the window assembly — `collect_windows` and
  `collect_window_cuts` join whole chunks up to a maximum.
- `map`: `ChunkTimeMap` answers which chunk a window-relative time
  belongs to and what that time was in the recording.
- `SpeechChunk`, the type every consumer passes, and `WindowingError`,
  the typed refusal.

Belongs elsewhere: producing the probabilities belongs to
`colcheia-voice-activity`; decoding the windows belongs to the model
crate; composing the two belongs to the executor's pipeline or the
model's long-form entry point.

## Using it

Feed per-frame probabilities in frame order under a `BoundaryOptions`;
consume the chunks, then assemble windows with `collect_windows`. A chunk
longer than the maximum is never split — it occupies a window of its own
that exceeds the maximum. Build a `ChunkTimeMap` when times must be
reported in recording time; it validates its input, and empty chunks, a
zero sampling rate or an inverted or unordered chunk are typed refusals,
never panics.

## What it does not do

It never sees audio: frames arrive as numbers. It emits no timestamps of
its own — it maps the times a decode reports back onto the recording.
