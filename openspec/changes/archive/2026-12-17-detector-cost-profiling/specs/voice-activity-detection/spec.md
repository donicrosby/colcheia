# voice-activity-detection delta

## ADDED Requirements

### Requirement: The detector's cost is attributed by a device profile on the committed fixtures

The detector's cost SHALL be attributed by a device profile of one detector
pass on each committed voice fixture — a kernel-and-API trace for the
dispatches and their durations, and an instrumented sub-stage build whose
copy log records the bytes moved — and the profile SHALL yield a verdict
under the design's decision rule naming the lever it implies. The lever
SHALL be chosen through a decision recorded before any implementation item
runs.

#### Scenario: A profile record exists with the figures for all three fixtures
- **WHEN** the profiling session completes
- **THEN** a dated record section under `crates/colcheia-whisper/results/` carries, for each of `librispeech-scarlet-letter`, `kokoro-pride-and-prejudice` and `librispeech-scarlet-letter-window`: the kernel count and names; launches per frame; mean and p50 launch duration; the GPU-busy fraction over the detector's span; HIP API call counts (launches, memcopies) and bytes copied per frame; and the ten largest kernels by total time — beside the sub-stage medians and the session's conditions
- Proved by: the record's detector cost profile section (`crates/colcheia-whisper/results/rtf.md`, "Detector cost profile (2026-12-15)", with the committed per-fixture JSON summaries under `crates/colcheia-whisper/results/detector-profile-2026-12-15/`)

#### Scenario: The verdict names its evidence
- **WHEN** the analysis applies the design's decision rule to the attribution table
- **THEN** the verdict — dispatch-bound, compute-bound or copy-bound — cites the per-fixture figures that satisfy the rule's conditions, and each lever option carries its expected number from the profile's figures
- Proved by: the record's verdict and lever-option lines (crates/colcheia-whisper/results/rtf.md, "Detector cost profile (2026-12-15)")

#### Scenario: The lever decision is recorded before any implementation item runs
- **WHEN** an implementation item of this change is wired
- **THEN** a decision selecting the lever is already recorded with the profile's figures, its outcome is written into the record section, and no implementation item runs before it
- Proved by: the record's lever-decision line and the task list's decision gate

### Requirement: The detector's per-frame dispatch count is bounded

The detector's recurrence SHALL launch at most one kernel per layer per frame, and the convolutional stack's launch count SHALL be independent of the frame count, so that scoring a longer recording does not multiply the per-frame dispatch cost.

#### Scenario: The recurrence launches at most one kernel per layer per frame
- **WHEN** a recording is scored frame by frame
- **THEN** the recurrent cell launches at most one kernel per layer per frame
- Proved by: the fused recurrent cell's host parity test (`crates/colcheia-voice-activity/src/recurrent.rs`, `the_fused_cell_matches_burn_s_step_within_bound`)
- Proved by: the task list's recurrence shape gate (item 3.1b — the accelerator step calls `fused::forward`, every production call of `forward_per_step` sits in the decline fallback or the portable branch, and `gate_product` stays in the portable expression) and the device run of 2026-12-15 on HIP (ROCm 7.13.0 / HIP 7.13.99004, the pinned reference image): both committed weights files loaded, the detector scored the golden waveforms end to end against the oracle with the fused cell in place, `device_default` and `device_f16` each 1 passed / 0 failed
- Proved by: the device re-measure's per-fixture launches-per-frame record (`crates/colcheia-whisper/results/rtf.md`, the `Measured (2026-12-16)` companions; `crates/colcheia-whisper/results/detector-profile-2026-12-16/`): the fused cell's kernel dispatched exactly once per frame on every fixture — 777, 674 and 188 dispatches for 777, 674 and 188 frames, one layer

#### Scenario: The convolutional stack's launch count is independent of the frame count
- **WHEN** recordings of different frame counts are scored
- **THEN** the convolutional stack's launch count is the same for both
- Proved by: the batched stack's host framing test (`crates/colcheia-voice-activity/tests/batched_encoder_framing.rs`, `the_batched_detector_reproduces_the_per_frame_framing`)
- Proved by: the same per-fixture launches-per-frame record: 36 dispatches were frame-independent on all three fixtures — the same 36 at 777, 674 and 188 frames — while the pass's total followed 3 × frames + 104

## MODIFIED Requirements

### Requirement: The detector is independent of the device's default float dtype

The detector SHALL load its weights and compute its probabilities in F32 on a device whatever default float dtype that device is configured with, so that it can share a device configured for another model.

#### Scenario: An F16-configured device scores as the default device does
- **WHEN** the detector is constructed on a device whose default float dtype was set to F16 before any tensor of the detector's existed
- **THEN** its weights load, its parameters are F32, and its per-frame probabilities equal the default-configured device's bit for bit on both committed inputs
- Proved by: the host tests `the_fused_cell_matches_burn_s_step_within_bound` (the fused recurrent step equals burn's own step within the stated max-abs-diff bound, `crates/colcheia-voice-activity/src/recurrent.rs`), `the_default_device_probabilities_are_recorded` (the default-configured device's arrays) and `the_detector_is_the_same_on_a_device_configured_for_f16` (the F16-configured device's arrays equal the default device's bit for bit); the device proof is the conformance record's "Detector on an F16-configured device" subsection (record: crates/colcheia-whisper/results/conformance.md, "Timestamped decode conformance, second run (2026-12-11)")
