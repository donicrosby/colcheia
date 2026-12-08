## ADDED Requirements

### Requirement: Every summary names the LayerNorm path and carries its decline count

Every `whisper-rtf` summary and every `whisper-conform` sub-test summary SHALL name
the LayerNorm path — the engine kernel or the composed fallback — and carry the
process-wide LayerNorm decline count beside the attention decline count. Each timed
repetition SHALL carry its own LayerNorm decline count, the difference of the
process-wide count across the repetition.

#### Scenario: The timing summary carries the path and the count
- **WHEN** `whisper-rtf run` completes on the fused-kernel build
- **THEN** `summary.json` carries the LayerNorm path and the LayerNorm decline count beside the attention path and count
- Proved by: `Summary::json` (`crates/colcheia-whisper/src/bin/rtf.rs`) and its unit tests (planned)

#### Scenario: The conformance summary carries the count
- **WHEN** a `whisper-conform` sub-test writes its summary
- **THEN** the JSON carries the LayerNorm decline count read at summary time
- Proved by: the sub-test summaries (`crates/colcheia-whisper/src/bin/conform.rs`, planned)

#### Scenario: Each repetition carries its own count
- **WHEN** a timed repetition runs
- **THEN** its sample records the difference of the process-wide LayerNorm decline count across the repetition
- Proved by: the decode sample JSON (`crates/colcheia-whisper/src/bin/rtf.rs`, planned)

### Requirement: The fewer-launch record carries the step's launch and upload counts and zero-decline repetitions

The record SHALL carry the per-step kernel-launch count through the runtime's
execution observer and the host-to-device upload count through a trace, outside the
timed reps, beside the landed 288 launches and 35 uploads. The kernel's timing figures
SHALL come only from repetitions whose LayerNorm and attention decline counts are zero;
a repetition with a decline SHALL be recorded with its count and excluded from those
figures.

#### Scenario: Launch and upload accounting
- **WHEN** one production decode runs with the execution observer and a trace, after the warm-up and outside the timed reps
- **THEN** the record carries the new per-forward launch count and the per-step upload count beside the landed 288 and 35, the per-launch cost labelled arithmetic
- Proved by: `whisper-rtf decode --launch-count` and the trace (record: `crates/colcheia-whisper/results/rtf.md`, planned)

#### Scenario: Zero declines in every timed repetition
- **WHEN** the session runs its five timed repetitions per arm
- **THEN** each repetition's recorded LayerNorm and attention decline counts are zero and the record states it
- Proved by: the record's fewer-launch section (planned)

#### Scenario: A repetition with a decline is not a kernel figure
- **WHEN** a timed repetition records a nonzero decline count
- **THEN** its time is recorded with the count and excluded from the kernel's min and median
- Proved by: the runner's summary logic (planned); nothing pins the branch until a run exercises it
