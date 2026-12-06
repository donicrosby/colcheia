## REMOVED Requirements

### Requirement: The attention strategy follows the autotune feature

The attention path no longer follows the feature, so the requirement's name is
false after the change; the restatement rides the ADDED requirement below,
carrying every still-true scenario forward.

## ADDED Requirements

### Requirement: The attention call launches the fused routine directly and declines to the fallback

Both attention call sites SHALL launch cubek's fused tile routine through the
selection's rule plan, with no tuner and no tune cache, on every build. The
crate's `autotune` feature SHALL keep forwarding to `burn/autotune` for the
other ops and SHALL NOT decide the attention path. When the inputs, the
selection or the launch decline, the call SHALL run burn's attention for that
call and count the decline where the harnesses read it; a decline SHALL NOT
panic.

#### Scenario: The rule plan launches without a tuner
- **WHEN** either call site runs on the device on the autotune-off build
- **THEN** the routine launches through `select` with the Tile heuristic and `Plan::launch`, no autotune feature on the resolved path and no tune key built
- Proved by: code reading of `crates/colcheia-whisper/src/attention_direct.rs`, the `cargo tree` readback recorded at the landing, and `crates/colcheia-whisper/results/conformance.md`, the direct-launch section (planned)

#### Scenario: A decline runs the fallback and is counted
- **WHEN** the inputs, the selection or the launch decline
- **THEN** burn's attention runs for that call with every argument unchanged, the process-wide decline count increments by one, and the call returns without panicking
- Proved by: the host tests in `crates/colcheia-whisper/tests/attention_direct.rs` (planned)

#### Scenario: The autotune-off build compiles no fusion crate
- **WHEN** the crate is built with `--no-default-features`
- **THEN** `cargo tree --locked --no-default-features -e features -i burn-cubecl --depth 0 -f '{p} [{f}]'` reads `[fft,hip,persistence,std]`, the resolved package list carries one cubek at the pinned revision and no fusion crate
- Proved by: that command, re-run and recorded at the landing (the manifest gains the direct cubek edge)

#### Scenario: The timing summary names its build
- **WHEN** `whisper-rtf` writes its summary
- **THEN** the JSON carries `candidate_build: "Burn autotune-off"`
- Proved by: `Summary::json` (`crates/colcheia-whisper/src/bin/rtf.rs`)

#### Scenario: The autotune-on path has no completed encoder figure
- **WHEN** the autotune-on build ran a full-length forward on this device
- **THEN** it did not complete: the 6 GiB budget aborted at 6.46 GB RSS, and the 12 GiB budget ran 43 and 45 minutes before being killed, so no autotune-on conformance or timing number exists
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Memory and run evidence", and `crates/colcheia-whisper/results/rtf.md`, "Pre-tune (autotune on)"

## MODIFIED Requirements

### Requirement: The encoder maps a log-mel spectrogram to hidden states

The encoder SHALL accept `(batch, config.num_mel_bins, frames)` F16 log-mel
and return `(batch, frames / 2, config.d_model)` F16 hidden states through
stem, positional add, `config.encoder_layers` blocks and final LayerNorm.

#### Scenario: A short zero mel produces finite F16 hidden states
- **WHEN** a zero mel of shape `(1, 128, 200)` runs on the HIP device with the checkpoint loaded
- **THEN** the output has shape `(1, 100, 1280)`, dtype F16 and no NaN
- Proved by: `zero_mel_forward_produces_finite_encoder_output`
  (`crates/colcheia-whisper/tests/device_smoke.rs`)

#### Scenario: The golden mel produces conformant hidden states
- **WHEN** the committed `(1, 128, 3000)` mel runs through `whisper-conform golden` on the direct-launch build
- **THEN** the `(1, 1500, 1280)` candidate's per-row error is inside the 2× line and below the fallback build's recorded ratio 1.0492, the record carrying the measured figure
- Proved by: `crates/colcheia-whisper/results/conformance.md`, the direct-launch section (planned); the fallback figure is "Stem as F32 unfold + GEMM"
