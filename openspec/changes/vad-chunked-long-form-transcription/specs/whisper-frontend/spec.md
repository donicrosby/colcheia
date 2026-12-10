# whisper-frontend Delta

## ADDED Requirements

### Requirement: The frontend pads audio shorter than the configured sample window with zeros

The frontend SHALL zero-pad audio shorter than the preprocessor record's
n_samples on the right before the STFT, producing the whole log-mel
including the padding region, and SHALL reject audio longer than n_samples;
the padding region's log-mel SHALL be the reference's silence floor, which
tracks the content maximum.

#### Scenario: A six-second waveform yields the whole log-mel
- **WHEN** a 96 000-sample waveform runs through the frontend with the committed preprocessor record (n_samples 480 000)
- **THEN** the output is (1, 128, 3000) and its padding region is the constant silence floor the reference's extractor produces for that content, not zero
- Proved by: a host test on a constructed short waveform and the frontend-short conformance sub-test on the window fixture (planned; not built)

#### Scenario: The thirty-second path is unchanged
- **WHEN** the committed 480 000-sample waveform runs through the padded frontend
- **THEN** the output is byte-identical to the unpadded pipeline's output on the same input
- Proved by: a host test comparing both pipelines on the committed waveform (planned; not built)

#### Scenario: Audio longer than the sample window is refused
- **WHEN** a waveform longer than the preprocessor record's n_samples is fed to the frontend
- **THEN** an error naming the bound is returned before any STFT runs
- Proved by: a host test on an over-long constructed waveform (planned; not built)
