# Proposal: long-form transcription chunked by voice activity detection

## Why now

The engine transcribes one window of at most thirty seconds with timestamps
off: the production forced prefix ends with the no-timestamps token
(`crates/colcheia-whisper/src/config.rs:284`), and the tokenizer recognizes
timestamp tokens only to strip them from text
(`crates/colcheia-whisper/src/decoder/tokenizer.rs:180`, `:196`). Nothing in
the engine finds speech, cuts a recording into windows, or places text on a
timeline, so a recording longer than one window cannot be transcribed and a
transcript carries no times.

The references for the long-form path were read at their pins before this
change: the voice-activity detector's network operation by
operation, the speed baseline library's speech-boundary machine, its chunk
collection and its silence map, and the numeric reference's timestamped
decode. This change turns that record into requirements, a design whose every
external-behaviour claim is marked with its source, and tasks that later work
builds one at a time.

## What changes

- A voice-activity detector port in a new model-independent workspace crate:
  the detector network built on the pinned model framework, one speech
  probability per 512-sample frame of 16 kHz audio, streaming context and
  recurrent state carried across frames. Two weights files are supported,
  each with its declared input framing and cell-row order; the default is the
  speed baseline's bundled file, the detector the service the engine is
  measured against runs. Each file has its own numeric oracle and its own
  golden, proven on the processor path before any device run.
- A new model-independent workspace crate for the speech-windowing machine:
  the speed baseline library's speech-boundary rules with every option an
  explicit input, the collection of whole speech chunks into windows of at
  most a caller-supplied maximum (default thirty seconds), and the silence
  map that restores a window-relative segment time to recording time.
- A timestamped greedy decode in the transcription crate: the three-token
  forced prefix without the no-timestamps token, the numeric reference's six
  timestamp rules applied before argmax, and the pairing of timestamp tokens
  into timed segments. The production no-timestamps path is unchanged; beam
  search with timestamps is not built.
- Waveform padding in the frontend for audio shorter than the configured
  sample window, so a short window is fed what the numeric reference feeds,
  padding region included, and a conformance comparison that covers it.
- A long-form entry point composing the pieces: recording in, ordered
  segments out, each with its start, end and text in recording time.
- Conformance fixtures and sub-tests: each voice fixture set gains the
  reference's timestamped greedy decode at fp32 with its paired segments, and
  per-window timestamped references — the reference's decode of each speech
  window the windowing goldens cut for that fixture, with its segments'
  recording times restored by the library's silence map; a timestamped-decode
  sub-test runs against each set's whole-fixture reference; the long-form
  device comparison runs against the per-window references; a short-frontend
  sub-test compares the whole log-mel including the padding region.

## Capabilities touched

- `voice-activity-detection` — new capability (the detector port crate).
- `speech-windowing` — new capability (boundaries, windows, silence map).
- `long-form-transcription` — new capability (the composing entry point).
- `greedy-decoding` — ADDED requirements for the timestamped mode; the
  production requirements stand unchanged.
- `whisper-frontend` — ADDED requirement for short-audio waveform padding.
- `conformance-harness` — MODIFIED voice-fixture requirement (each set carries
  the timestamped reference and per-window timestamped references with their
  restored recording-time segments; the window set carries its waveform and
  frontend arrays) and ADDED sub-test requirements.

## Non-goals

Each names what is therefore not claimed:

- End-to-end equality with the speed baseline's service on a long recording.
  The engine's windows are whole speech chunks joined up to a maximum; the
  service concatenates all speech and slides thirty-second windows regardless
  of chunk boundaries, so the two need not produce the same windows, segments
  or transcript on the same recording. The service's temperature fallback,
  its three segment filters and its conditioning of one window on the
  previous text are not built; no claim is made about decodes those rules
  would change.
- The detector release's own boundary machine (its longest-recorded-silence
  cut at maximum speech). Not built; no claim is made about the chunking the
  release's defaults produce.
- Word-level timestamps. Not built; segments carry start and end only, and
  the restore's word-midpoint path is not claimed.
- The sliding-window seek loop of the service's decoder. Not built; one
  window is one decode, and no claim is made about seek or overlap behaviour.
- Live input and endpointing. Not built; the input is a complete recording,
  and no claim is made about incremental output.
- Batching windows. Not built; windows decode one at a time at batch one.
- Any timing record. No timing figure is taken for the long-form path; no
  claim is made about its speed.
- Decoding or resampling an audio file. The input is 16 kHz mono samples, as
  today; no claim is made about file formats.
- Beam search with timestamps on. Not built; the beam-search capability is
  untouched and no claim is made about timestamped beam output.
- Bundling detector weights or stating their licence. The weights are an
  operator-supplied input; the licence statements at the detector release's
  tag contradict one another and are unresolved, so no commercial-use
  assumption is made anywhere in this change.

## Impact

- New crates: a voice-activity detector crate and a speech-windowing crate,
  both workspace members that name no transcription model and depend on no
  model's crate. The transcription crate consumes them.
- Edited: the transcription crate's decode loop (additive timestamped entry
  points), tokenizer helpers, configuration parse (the generation record's
  initial-timestamp bound, the preprocessor record's sample window), frontend
  (waveform padding), conformance binary (two new sub-tests) and golden
  generator (timestamped references, the window set's frontend arrays).
- Fixtures: each voice fixture set gains timestamped reference arrays and
  per-window timestamped references with their restored recording-time
  segments; the detector and windowing crates carry their own golden inputs
  and oracle dumps. Every new fixture's bytes are measured when it is
  generated, never named before.
- This change is documents only: no Rust is written, nothing under `crates/`
  changes, nothing is built and no container runs until its tasks are cut
  into later work.
