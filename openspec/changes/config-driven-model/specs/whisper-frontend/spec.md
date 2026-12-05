## MODIFIED Requirements

### Requirement: Audio becomes an F16 log-mel computed in f32

The frontend SHALL accept `(batch, samples)` audio at 16 kHz and return
`(batch, config.num_mel_bins, frames)` log-mel in F16, computing in f32 and
casting at the output.

#### Scenario: The 30-second waveform yields 3000 frames
- **WHEN** `whisper-conform frontend` feeds the committed `(1, 480000)` waveform through `log_mel_f32`
- **THEN** the output is `(1, 128, 3000)` f32 and is compared band by band against the fp64 reference
- Proved by: `crates/colcheia-whisper/src/bin/conform.rs` (`frontend`) and `crates/colcheia-whisper/results/conformance.md`, "Frontend"

### Requirement: The window and filterbank are embedded constants

The frontend SHALL embed the 400-sample Hann window and the `(128, 201)` mel
filterbank from committed `.npy` files, and SHALL cross-check
`config.num_mel_bins` against the filterbank's first dimension and the
window's length against the committed `n_fft` (400) at construction.

#### Scenario: The committed constants have the specified shapes
- **WHEN** the frontend is constructed on any device
- **THEN** the window is `[400]` and the filterbank `[128, 201]`, both little-endian f32 in C order
- Proved by: `committed_constants_have_the_specified_shapes`
  (`crates/colcheia-whisper/src/frontend.rs`) and the shape assertion in `WhisperFrontend::new`

#### Scenario: A config with num_mel_bins other than 128 is refused
- **WHEN** the config carries `num_mel_bins: 80`
- **THEN** the frontend construction returns an error naming the embedded filterbank shape and the configured value
- Proved by: unit test (host backend, synthetic config)

#### Scenario: A config with n_fft other than 400 is refused
- **WHEN** the config carries a preprocessor `n_fft` of 512
- **THEN** the frontend construction returns an error naming the embedded window length and the configured value
- Proved by: unit test `n_fft_not_400_is_refused` (host backend, synthetic config)
