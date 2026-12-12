# voice-activity-detection Specification

## Purpose

A model-independent voice-activity detector: the ported detector network
scores each 512-sample frame of 16 kHz audio with one speech probability,
carrying streaming context and recurrent state across frames. The port lives
in its own workspace crate on the pinned model framework, takes its weights
as an operator-supplied file with a declared framing, and proves its numerics
on the processor path against each file's own oracle before any device run.

## Requirements

### Requirement: The detector scores each audio frame with the ported network

The detector SHALL compute one speech probability per 512-sample frame of
16 kHz audio by the ported network: a spectral convolution over 64 samples
of context and 512 new samples, a magnitude step, four convolutions with
their activations, a recurrent cell carrying its state across frames, and a
projection.

#### Scenario: Per-frame probabilities match the oracle on the committed input
- **WHEN** the port runs on the processor path over the committed human-clip input with the release weights file
- **THEN** it produces one probability per 512-sample frame (777 frames for the 397 600-sample clip), each within the numeric rule of the release export's recorded dump, with no NaN or Inf
- Proved by: the host test `release_file_matches_export_probabilities`, which scores both committed waveforms through the release file and compares every frame, the padded tail included, with `golden/probabilities_release_*.f32` under the numeric rule

#### Scenario: The operation order is the release form's
- **WHEN** the port's forward is read against the detector release's committed tinygrad form at tag v6.3 (commit 63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01, `src/silero_vad/tinygrad_model.py:27-71`)
- **THEN** the spectral convolution, the magnitude (square root of the sum of squares, not a power), the four convolutions with their strides, pads and ReLUs, the recurrent step and the projection appear in that order, with the reflect pad on the right of the 576-sample input for the release framing
- Proved by: the host test `the_release_forward_is_the_release_operation_order_with_its_shapes` for the operation list and shapes, and `release_file_matches_export_probabilities` for the numerics on the committed inputs

### Requirement: The detector crate is model-independent

The detector MUST live in its own workspace crate that names no
transcription model and depends on no model's crate, so every model can use
it; its weights are an operator-supplied input and the repository bundles
none.

#### Scenario: The crate's dependency tree and sources name no model
- **WHEN** the detector crate's manifest, sources and tests are scanned and its dependency tree listed
- **THEN** no transcription model is named, no model's crate is depended on, and no weights file is committed under the crate
- Proved by: the host test `sources_and_manifest_name_no_model` (a workspace crate named in the manifest fails it), `cargo tree --locked -p colcheia-voice-activity` listing no model's crate, and `git grep -n -i -F 'whisper' -- crates/colcheia-voice-activity` printing nothing in the pinned build image

### Requirement: The port loads a weights file with its declared framing

The port SHALL accept two weights files, each with its declared input
framing and recurrent cell-row order; the default SHALL be the file the
speed baseline's service runs, and the choice SHALL be one line of
configuration.

#### Scenario: Both files load with bidirectional key equality
- **WHEN** the loader reads the detector release's safetensors file at tag v6.3 (commit 63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01; sha256 64cf7fecff23d5f1c4053940a94290b21959efae78b32b6e535f69758591797d, cell rows input/forget/candidate/output) and the speed baseline's bundled ONNX file (sha256 4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2, from the baseline image sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e, cell rows input/output/forget/candidate, fused bias of 1024)
- **THEN** every source tensor lands on exactly one module parameter and every parameter is the image of exactly one source tensor, proven header-only before any tensor loads; a partial or renamed key set is refused
- Proved by: the host test `the_real_files_load_and_prove_their_keys` for both real files, and the loader's missing-key and renamed-key refusal tests

#### Scenario: The default is the baseline's file and the choice is one line
- **WHEN** the detector is constructed with no file choice, and then with the release file named in configuration
- **THEN** the first loads the baseline's bundled file and the second the release's, with no other change
- Proved by: the host tests `the_default_file_construction_loads_the_baseline_and_the_release` and `the_default_file_is_the_baseline_and_the_choice_is_one_line`

### Requirement: The detector carries streaming state and resets it on a new recording

The detector SHALL prefix each frame with the trailing 64 samples of the
previous frame's new samples (zeros for the first), carry the recurrent
state across frames, pad a partial last frame with zeros to a whole frame,
and reset context and state on a new recording.

#### Scenario: Context and state carry across frames
- **WHEN** a recording is scored frame by frame and then scored again in one call over the whole recording
- **THEN** the per-frame probabilities are identical, the context after each frame is the trailing 64 samples of that frame's new samples, and the first frame's context is zeros
- Proved by: the host test `context_and_state_carry_across_frames` on a constructed waveform

#### Scenario: A new recording starts from zero state
- **WHEN** a second recording is scored after a first without an explicit reset
- **THEN** the second recording's probabilities equal its probabilities scored from a fresh detector
- Proved by: the host test `a_new_recording_starts_from_zero_state`, scoring two recordings in sequence

### Requirement: The detector's numerics are proven on the processor path before any device run

Each supported weights file SHALL have its own numeric golden on the
processor path against that file's own oracle; the baseline file's framing
SHALL be settled by that golden, and no device run SHALL precede the
processor-path proof.

#### Scenario: Each file conforms to its own oracle
- **WHEN** the port's per-frame probabilities on the committed inputs are compared with the release's own TorchScript export at tag v6.3 (commit 63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01) run on CPU in the pinned reference image (sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697) for the release file, and with the installed detector in the speed baseline's image (sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e) for the baseline file
- **THEN** the chunk list derived from each file's probabilities equals the
  oracle's on every committed fixture, and the maximum absolute difference is
  at most 1e-4 with no NaN or Inf for each file — fourteen times the largest
  difference measured on the processor path (7.25e-6, the release file's
  constructed input) and half the nearest any committed fixture's probability
  comes to either threshold (2.016e-4) — with the measured value written into
  the record and never backfilled
- Proved by: the host tests `release_file_matches_export_probabilities` and `baseline_file_matches_installed_detector_probabilities`, with the dumps regenerated by `crates/colcheia-voice-activity/scripts/generate_golden.py` in the two oracle images and the measured differences recorded in `golden/PROVENANCE.json`

#### Scenario: The baseline file's framing is settled by the golden
- **WHEN** the baseline file's candidate framings are run against the installed detector's per-frame probabilities
- **THEN** exactly the framing that reproduces the oracle within the numeric rule is recorded as the file's declared framing; if none does, the finding returns to the design with its measured differences before any device stage
- Proved by: the host test `baseline_file_framing_is_settled_by_the_golden`, whose per-candidate differences the golden's provenance records with the matched framing

### Requirement: The detector runs on the device through the model framework

After its processor-path proof, the detector SHALL run on the device
through the pinned model framework; its first device run waits for a
witnessed window and runs alone on the GPU under the memory probe.

#### Scenario: The device run reproduces the processor-path probabilities
- **WHEN** the detector's device forward runs on the committed input after the processor-path goldens pass, in the documented container invocation with autotune off
- **THEN** its per-frame probabilities stay within the numeric rule of the same oracle dumps, and the run's summary and memory-probe record are written
- Proved by: the device conformance record's detector section (record: crates/colcheia-whisper/results/conformance.md, "Timestamped decode conformance (2026-12-11)")

### Requirement: The detector is independent of the device's default float dtype

The detector SHALL load its weights and compute its probabilities in F32 on a device whatever default float dtype that device is configured with, so that it can share a device configured for another model.

#### Scenario: An F16-configured device scores as the default device does
- **WHEN** the detector is constructed on a device whose default float dtype was set to F16 before any tensor of the detector's existed
- **THEN** its weights load, its parameters are F32, and its per-frame probabilities equal the default-configured device's bit for bit on both committed inputs
- Proved by: the host tests `the_recurrence_is_burn_s_step_bit_for_bit` (the recurrent step equals burn's own forward bit for bit), `the_default_device_probabilities_are_recorded` (the default-configured device's arrays) and `the_detector_is_the_same_on_a_device_configured_for_f16` (the F16-configured device's arrays equal the default device's bit for bit); the device proof is the conformance record's "Detector on an F16-configured device" subsection (record: crates/colcheia-whisper/results/conformance.md, "Timestamped decode conformance, second run (2026-12-11)")
