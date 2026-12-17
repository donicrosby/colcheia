## MODIFIED Requirements

### Requirement: The detector is independent of the device's default float dtype

The detector SHALL load its weights and compute its probabilities in F32 on a device whatever default float dtype that device is configured with, so that it can share a device configured for another model.

#### Scenario: An F16-configured device scores as the default device does
- **WHEN** the detector is constructed on a device whose default float dtype was set to F16 before any tensor of the detector's existed
- **THEN** its weights load, its parameters are F32, and its per-frame probabilities equal the default-configured device's bit for bit on both committed inputs
- Proved by: the tests `the_fused_cell_matches_burn_s_step_within_bound_cpu` and `the_fused_cell_matches_burn_s_step_within_bound_rocm` (the fused recurrent step equals burn's own step within the stated max-abs-diff bound on each compiled-in cube runtime, `crates/colcheia-voice-activity/src/recurrent.rs`), `the_default_device_probabilities_are_recorded_flex`, `the_default_device_probabilities_are_recorded_cpu` and `the_default_device_probabilities_are_recorded_rocm` (the default-configured device's arrays, on each declared backend) and `the_detector_is_the_same_on_a_device_configured_for_f16_flex`, `the_detector_is_the_same_on_a_device_configured_for_f16_cpu` and `the_detector_is_the_same_on_a_device_configured_for_f16_rocm` (the F16-configured device's arrays equal the default device's bit for bit, on each declared backend); the device proof is the conformance record's "Detector on an F16-configured device" subsection (record: crates/colcheia-whisper/results/conformance.md, "Timestamped decode conformance, second run (2026-12-11)")

### Requirement: The detector's per-frame dispatch count is bounded

The detector's recurrence SHALL launch at most one kernel per layer per frame, and the convolutional stack's launch count SHALL be independent of the frame count, so that scoring a longer recording does not multiply the per-frame dispatch cost.

#### Scenario: The recurrence launches at most one kernel per layer per frame
- **WHEN** a recording is scored frame by frame
- **THEN** the recurrent cell launches at most one kernel per layer per frame
- Proved by: the fused recurrent cell's per-runtime parity tests (`crates/colcheia-voice-activity/src/recurrent.rs`, `the_fused_cell_matches_burn_s_step_within_bound_cpu` and `the_fused_cell_matches_burn_s_step_within_bound_rocm`)
- Proved by: the task list's recurrence shape gate (item 3.1b — the accelerator step calls `fused::forward`, every production call of `forward_per_step` sits in the decline fallback or the portable branch, and `gate_product` stays in the portable expression) and the device run of 2026-12-15 on HIP (ROCm 7.13.0 / HIP 7.13.99004, the pinned reference image): both committed weights files loaded, the detector scored the golden waveforms end to end against the oracle with the fused cell in place, `device_default` and `device_f16` each 1 passed / 0 failed
- Proved by: the device re-measure's per-fixture launches-per-frame record (planned; not built)

#### Scenario: The convolutional stack's launch count is independent of the frame count
- **WHEN** recordings of different frame counts are scored
- **THEN** the convolutional stack's launch count is the same for both
- Proved by: the batched stack's per-backend framing tests (`crates/colcheia-voice-activity/tests/batched_encoder_framing.rs`, `the_batched_detector_reproduces_the_per_frame_framing_flex`, `the_batched_detector_reproduces_the_per_frame_framing_cpu` and `the_batched_detector_reproduces_the_per_frame_framing_rocm`)
- Proved by: the device re-measure's per-fixture launches-per-frame record (planned; not built)
