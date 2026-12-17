## MODIFIED Requirements

### Requirement: The detector is independent of the device's default float dtype

The detector SHALL load its weights and compute its probabilities in F32 on a device whatever default float dtype that device is configured with, so that it can share a device configured for another model.

#### Scenario: An F16-configured device scores as the default device does
- **WHEN** the detector is constructed on a device whose default float dtype was set to F16 before any tensor of the detector's existed
- **THEN** its weights load, its parameters are F32, and its per-frame probabilities equal the default-configured device's bit for bit on both committed inputs
- Proved by: the tests on the selected runtime `the_fused_cell_matches_burn_s_step_within_bound` (the fused recurrent step equals burn's own step within the stated max-abs-diff bound, `crates/colcheia-voice-activity/src/recurrent.rs`), `the_default_device_probabilities_are_recorded` (the default-configured device's arrays) and `the_detector_is_the_same_on_a_device_configured_for_f16` (the F16-configured device's arrays equal the default device's bit for bit); the device proof is the conformance record's "Detector on an F16-configured device" subsection (record: crates/colcheia-whisper/results/conformance.md, "Timestamped decode conformance, second run (2026-12-11)")

### Requirement: The detector's per-frame dispatch count is bounded

The detector's recurrence SHALL launch at most one kernel per layer per frame, and the convolutional stack's launch count SHALL be independent of the frame count, so that scoring a longer recording does not multiply the per-frame dispatch cost.

#### Scenario: The recurrence launches at most one kernel per layer per frame
- **WHEN** a recording is scored frame by frame
- **THEN** the recurrent cell launches at most one kernel per layer per frame
- Proved by: the fused recurrent cell's parity test on the selected runtime (`crates/colcheia-voice-activity/src/recurrent.rs`, `the_fused_cell_matches_burn_s_step_within_bound`)
- Proved by: the recurrence shape gate (the accelerator step calls `fused::forward`, every production call of `forward_per_step` sits in the decline fallback or the portable branch, and `gate_product` stays in the portable expression)
- Proved by: the device re-measure's per-fixture launches-per-frame record (`crates/colcheia-whisper/results/rtf.md`, the `Measured (2026-12-16)` companions; `crates/colcheia-whisper/results/detector-profile-2026-12-16/`): the fused cell's kernel dispatched exactly once per frame on every fixture — 777, 674 and 188 dispatches for 777, 674 and 188 frames, one layer

#### Scenario: The convolutional stack's launch count is independent of the frame count
- **WHEN** recordings of different frame counts are scored
- **THEN** the convolutional stack's launch count is the same for both
- Proved by: the batched stack's framing test on the selected runtime (`crates/colcheia-voice-activity/tests/batched_encoder_framing.rs`, `the_batched_detector_reproduces_the_per_frame_framing`)
- Proved by: the same per-fixture launches-per-frame record: 36 dispatches were frame-independent on all three fixtures — the same 36 at 777, 674 and 188 frames — while the pass's total followed 3 × frames + 104
