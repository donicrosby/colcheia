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
- Proved by: the record's lever-decision line and the task list's decision gate (planned; not built)
