# long-form-transcription Delta

## Purpose

The composing entry point in the transcription crate: a recording of any
length enters as 16 kHz mono samples, the detector scores it, the
speech-windowing machine cuts windows, each window decodes alone with the
timestamped greedy loop, and the silence map restores each segment's times
to the recording. The output is ordered segments with start, end and text in
recording time. The pieces are model-independent; the orchestration is the
transcription crate's.

## ADDED Requirements

### Requirement: Long-form transcription returns timestamped segments in recording time

The long-form entry point SHALL take 16 kHz mono samples of any length,
score them with the detector, cut speech windows, decode each window with
the timestamped greedy loop, map each segment's times back to recording
time through the silence map, and return the segments in recording order
with start, end and text.

#### Scenario: The composition on stubbed pieces
- **WHEN** the entry point runs on a constructed recording with a stubbed detector (fixed probabilities) and a stubbed decoder (fixed timestamped ids)
- **THEN** the windows fed to the decoder are the collector's windows, each segment's returned start and end are its window-relative times restored through the silence map of the chunks its window was built from, and the segments are in recording order
- Proved by: the host test `composition_on_stubbed_pieces` in
  `crates/colcheia-whisper/src/long_form.rs`, with a stubbed detector and
  decoder and the real frontend on the host backend.

#### Scenario: The device run on the committed voice fixtures
- **WHEN** the entry point runs on each committed voice fixture's audio in the documented device invocation after every piece's golden passes
- **THEN** for each window the windowing goldens commit for that fixture, the window's decode post-prefix tokens equal that window's timestamped reference ids token for token and its segments' texts equal that window reference's paired segment texts, and its restored start and end times equal that window reference's window-relative segment times carried through the silence map of the window's chunks — both sides applying the one map to equal window-relative times; a fixture yielding more than one window is compared window by window and its returned segments equal the per-window restored references concatenated in recording order; recorded in the conformance record
- Proved by: the device conformance record's long-form section against the set's `decoder_timestamped_windows.json` and `decoder_timestamped_windows_restored.json` (planned; not built)

### Requirement: The long-form path takes its options as explicit inputs

The long-form entry point SHALL take the boundary machine's options, the
window maximum and the decode length as explicit inputs; every default SHALL
be the library's except the maximum-speech cut, which SHALL be thirty seconds
because the engine builds no seek loop and the frontend refuses a window over
thirty seconds. It SHALL NOT condition one window's decode on another's text,
retry at other temperatures, or filter segments by confidence.

#### Scenario: An overridden option reaches the machine
- **WHEN** the entry point runs with a non-default minimum silence and window maximum
- **THEN** the chunks and windows follow the overrides, and the defaults are the library's (threshold 0.5, minimum silence 2000 ms, speech pad 400 ms, no minimum speech length, window maximum thirty seconds) except the maximum-speech cut, which is thirty seconds — the library's machine carries none, and the cut keeps an unbroken run under the frontend's thirty-second bound
- Proved by: the host test `an_overridden_option_reaches_the_machine` in
  `crates/colcheia-whisper/src/long_form.rs`, varying both overrides.

#### Scenario: Windows decode independently
- **WHEN** a multi-window recording is decoded with a stubbed scorer that records its prompts
- **THEN** every window's decode starts from its own three-token prefix, no window's prompt carries another's text, and one decode pass runs per window at the given temperature zero
- Proved by: the host test `windows_decode_independently` in
  `crates/colcheia-whisper/src/long_form.rs`, asserting the recorded prompts,
  their count and each window's own audio.

### Requirement: Each window is decoded alone at batch one

The long-form path SHALL decode windows one at a time at batch one through
the timestamped greedy loop, each from its own forced prefix, and SHALL
feed a window shorter than thirty seconds the waveform padding its oracle
feeds.

#### Scenario: A short window is padded before the encoder
- **WHEN** a window shorter than the configured sample window is fed to the frontend
- **THEN** the encoder receives the whole log-mel including the padding region, the padding region at the reference's content-tracking silence floor
- Proved by: the frontend-short conformance sub-test and a host composition test on a short window (record: crates/colcheia-whisper/results/conformance.md, "Timestamped decode conformance, second run (2026-12-11)")
