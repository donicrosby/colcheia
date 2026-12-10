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
- Proved by: the host composition test with stubbed detector and decoder (planned; not built)

#### Scenario: The device run on the committed voice fixtures
- **WHEN** the entry point runs on each committed voice fixture's audio in the documented device invocation after every piece's golden passes
- **THEN** its segments' texts equal the fixture's timestamped reference texts and its restored times equal the reference segments' times mapped through the library's silence map on the library's chunks, recorded in the conformance record
- Proved by: the device conformance record's long-form section (planned; not built)

### Requirement: The long-form path takes its options as explicit inputs

The long-form entry point SHALL take the boundary machine's options, the
window maximum and the decode length as explicit inputs with the library's
defaults, and SHALL NOT condition one window's decode on another's text,
retry at other temperatures, or filter segments by confidence.

#### Scenario: An overridden option reaches the machine
- **WHEN** the entry point runs with a non-default minimum silence and window maximum
- **THEN** the chunks and windows follow the overrides, and the defaults are the library's (threshold 0.5, minimum silence 2000 ms, speech pad 400 ms, no minimum speech length, window maximum thirty seconds)
- Proved by: a host test varying the options (planned; not built)

#### Scenario: Windows decode independently
- **WHEN** a multi-window recording is decoded with a stubbed scorer that records its prompts
- **THEN** every window's decode starts from its own three-token prefix, no window's prompt carries another's text, and one decode pass runs per window at the given temperature zero
- Proved by: a host test asserting the recorded prompts (planned; not built)

### Requirement: Each window is decoded alone at batch one

The long-form path SHALL decode windows one at a time at batch one through
the timestamped greedy loop, each from its own forced prefix, and SHALL
feed a window shorter than thirty seconds the waveform padding its oracle
feeds.

#### Scenario: A short window is padded before the encoder
- **WHEN** a window shorter than the configured sample window is fed to the frontend
- **THEN** the encoder receives the whole log-mel including the padding region, the padding region at the reference's content-tracking silence floor
- Proved by: the frontend-short conformance sub-test and a host composition test on a short window (planned; not built)
