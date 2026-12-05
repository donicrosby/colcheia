## ADDED Requirements

### Requirement: Every measurement summary names its build and attention path and carries the decline count

Every `whisper-rtf` summary and every `whisper-conform` sub-test summary SHALL
name its build and its attention path — the direct launch or the fallback —
and carry the process-wide decline count read from the attention module. Each
timed repetition SHALL carry its own decline count, the difference of the
process-wide count across the repetition.

#### Scenario: The timing summary carries the path and the count
- **WHEN** `whisper-rtf run` completes on the direct-launch build
- **THEN** `summary.json` carries `candidate_build`, the attention path and the decline count
- Proved by: `Summary::json` (`crates/colcheia-whisper/src/bin/rtf.rs`) and its unit tests (planned)

#### Scenario: The conformance summary carries the count
- **WHEN** a `whisper-conform` sub-test writes its summary
- **THEN** the JSON carries the decline count read at summary time
- Proved by: the sub-test summaries (`crates/colcheia-whisper/src/bin/conform.rs`, planned)

#### Scenario: Each repetition carries its own count
- **WHEN** a timed repetition runs
- **THEN** its sample records the difference of the process-wide decline count across the repetition
- Proved by: the decode sample JSON (`crates/colcheia-whisper/src/bin/rtf.rs`, planned)

### Requirement: The direct-launch record carries zero-decline repetitions and the routine's launch count

The routine's timing figures SHALL come only from repetitions whose recorded
decline count is zero; a repetition with a decline SHALL be recorded with its
count and excluded from those figures. The launch accounting SHALL record the
routine's dispatch count per forward beside the fallback's, through the
execution observer outside the timed reps.

#### Scenario: Zero declines in every timed repetition
- **WHEN** the direct-launch session runs its five timed repetitions per arm
- **THEN** each repetition's recorded decline count is zero and the record states it
- Proved by: `crates/colcheia-whisper/results/rtf.md`, the direct-launch section (planned)

#### Scenario: A repetition with a decline is not a routine figure
- **WHEN** a timed repetition records a nonzero decline count
- **THEN** its time is recorded with the count and excluded from the routine's min and median
- Proved by: the runner's summary logic (planned); nothing pins the branch until a run exercises it

#### Scenario: The routine's launch count
- **WHEN** one production decode runs with the execution observer installed on the direct-launch build, after the warm-up and outside the timed reps
- **THEN** the record carries the total dispatches and the per-forward mean beside the fallback's 169 877 and 380.0, the per-launch cost labelled arithmetic
- Proved by: `whisper-rtf decode --launch-count` (record: `crates/colcheia-whisper/results/rtf.md`, planned)
