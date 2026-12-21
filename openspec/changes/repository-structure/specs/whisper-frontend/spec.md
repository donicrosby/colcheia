# whisper-frontend delta: repository-structure

## MODIFIED Requirements

### Requirement: Audio becomes an F16 log-mel computed in f32

The frontend SHALL accept `(batch, samples)` audio at 16 kHz and return
`(batch, config.num_mel_bins, frames)` log-mel in F16, computing in f32 and
casting at the output.

#### Scenario: The 30-second waveform yields 3000 frames
- **WHEN** `whisper-conform frontend` feeds the committed `(1, 480000)` waveform through `log_mel_f32`
- **THEN** the output is `(1, 128, 3000)` f32 and is compared band by band against the fp64 reference
- Proved by: `crates/colcheia-whisper-harness/src/bin/conform.rs` (`frontend`) and `crates/colcheia-whisper-harness/results/conformance.md`, "Frontend"

### Requirement: The STFT runs on burn-signal's native 400-point path
The frontend SHALL compute the STFT with `burn::signal::stft` and
`StftOptions { n_fft: 400, hop_length: 160, win_length: Some(400), center: true, onesided: true }`
over a 400-sample periodic Hann window. The non-power-of-two size routes
through burn-signal's Bluestein DFT on the device; the frontend SHALL NOT wrap
the fallback transform the spike kept for a failing native path, because the
native path passed the frontend tolerance rule.

#### Scenario: The native path passes the frontend rule
- **WHEN** `whisper-conform frontend` runs on the HIP device at the pin
- **THEN** the candidate's per-band P50 error is 7.1603e-8 against the fp64
  reference, the fp32 baseline's is 3.9539e-8, the ratio is 1.811 and the
  sub-test passes with no NaN or Inf
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Frontend"

### Requirement: Power drops the last frame and projects through the mel filterbank
The frontend SHALL form power as `re² + im²` from the STFT output's real and
imaginary parts, drop the last frame (`frames = n_frames − 1`), swap the frame
and frequency axes to `(batch, 201, frames)` and multiply once by the embedded
`(128, 201)` filterbank, yielding `(batch, 128, frames)`. With `center = true`
and hop 160, a 480 000-sample input produces 3001 frames before the drop and
3000 after it.

#### Scenario: The frame count is the STFT's minus one
- **WHEN** the 30-second waveform runs through the pipeline
- **THEN** the frontend output's frame axis is 3000, the STFT's 3001 less the
  dropped last frame
- Proved by: the `(1, 128, 3000)` shape check in `whisper-conform frontend`
  (`crates/colcheia-whisper-harness/src/bin/conform.rs`); the frame arithmetic is the
  `frames = spectrum.dims()[1] - 1` line in `log_mel_f32`
  (`crates/colcheia-whisper/src/frontend.rs`)

### Requirement: Log-mel floor, dynamic range and normalization follow the reference

The frontend SHALL clamp the mel at `1e-10`, take the natural log, reduce the
maximum over the whole natural-log tensor, scale by `1 / LN_10`, clamp at
`max / LN_10 − 8.0`, and normalize with `(x + 4.0) / 4.0` into `[0, 1]`. The
maximum SHALL be taken on the natural-log values before the division, as the
reference does; the `1e-10` floor is safe in f32, whose smallest subnormal is
about 1e-45.

#### Scenario: The normalized log-mel matches the fp64 reference within the rule
- **WHEN** the candidate's per-band errors are compared against the fp64
  reference with the fp32 extractor as the baseline
- **THEN** P50, P95, P99 and P100 read 7.1603e-8, 1.9474e-7, 1.0841e-6 and
  1.3887e-6 against the baseline's 3.9539e-8, 1.2334e-7, 3.2565e-7 and
  3.7797e-7, and the P50 ratio 1.811 passes the derived line (2.5×, and a P50
  under 1e-5)
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Frontend"

### Requirement: The frontend pads audio shorter than the configured sample window with zeros

The frontend SHALL zero-pad audio shorter than the preprocessor record's
n_samples on the right before the STFT, producing the whole log-mel
including the padding region, and SHALL reject audio longer than n_samples;
the padding region's log-mel SHALL be the reference's silence floor, which
tracks the content maximum.

#### Scenario: A six-second waveform yields the whole log-mel
- **WHEN** a 96 000-sample waveform runs through the frontend with the committed preprocessor record (n_samples 480 000)
- **THEN** the output is (1, 128, 3000) and its padding region is the constant silence floor the reference's extractor produces for that content, not zero
- Proved by: a host test on a constructed short waveform and the frontend-short conformance sub-test on the window fixture (record: crates/colcheia-whisper-harness/results/conformance.md, "Timestamped decode conformance, second run")

#### Scenario: The thirty-second path is unchanged
- **WHEN** the committed 480 000-sample waveform runs through the padded frontend
- **THEN** the output is byte-identical to the unpadded pipeline's output on the same input
- Proved by: the host test `the_thirty_second_path_is_byte_identical_to_the_unpadded_pipeline`
  in `crates/colcheia-whisper/src/frontend.rs`, pinning both output digests
  measured at the base commit in two runs of the pinned image.

#### Scenario: Audio longer than the sample window is refused
- **WHEN** a waveform longer than the preprocessor record's n_samples is fed to the frontend
- **THEN** an error naming the bound is returned before any STFT runs
- Proved by: the host test `audio_longer_than_the_sample_window_is_refused` in
  `crates/colcheia-whisper/src/frontend.rs`, on an over-long constructed
  waveform.
