# rtf-measurement Delta

## ADDED Requirements

### Requirement: A service that exits or stays silent is reported with its cause

When a service process exits before reporting ready, or during an operation,
the runner SHALL report the exit with its code and the elapsed time, and when
no line arrives before the deadline it SHALL report the deadline — never one
message for both. Every such error SHALL carry the service's last stderr
lines.

#### Scenario: A service that dies before ready is reported with its traceback
- **WHEN** a stub process exits with a traceback on stderr before any stdout line
- **THEN** the runner's error names the exit code, the elapsed seconds and the traceback's last lines, and does not claim a ten-minute wait
- Proved by: the host test driving the runner's service class against a real stub process (`scripts/tests/test_service_failure.py`); no container, no device

#### Scenario: A silent service is reported against the deadline
- **WHEN** a stub process stays alive and silent past an injected short deadline
- **THEN** the error names the deadline and the still-running process, not an exit
- Proved by: the same host test's silent stub

#### Scenario: A service that exits during an operation is not a timeout
- **WHEN** a stub process reports ready and then exits during a call
- **THEN** the error names the exit code, the elapsed time and the operation, not a timeout, and carries the stderr tail
- Proved by: the same host test's mid-operation exit stub

#### Scenario: A ready service starts as before
- **WHEN** a stub process reports a ready line
- **THEN** the service parses its metadata and starts, with the production deadlines and container path unchanged
- Proved by: the same host test's ready stub

### Requirement: A changed service script is probed against the real library before the first device run

A device session whose baseline service script differs from the last archived
probe's script SHALL run the committed CPU-only probe to the service's own
ready record before its first device run, archiving its output with the
session's evidence. The probe SHALL load the converted model on the CPU in
the pinned baseline image by digest — models volume read-only, no device
flags, a memory limit — and fail when any field the runner reads is missing
from a ready record.

#### Scenario: The probe reaches the real ready record
- **WHEN** the committed probe runs in the pinned baseline image, CPU-only
- **THEN** it prints the baseline script's own ready record on both lines, checks every field the runner reads is present, prints the service script's sha256 and its own peak RSS and wall time, and exits nonzero on any missing field or raised error
- Proved by: the committed probe (`scripts/ready_probe.py`) and its documented invocation; the preflight probe's archived output — the AttributeError reproduction and the repaired ready record (2026-12-09)

#### Scenario: A changed script makes the probe due
- **WHEN** a device session's service script sha256 differs from the script the last archived probe verified, or no probe is archived
- **THEN** the probe runs to a ready record before the session's first device run, its output is archived with the session's evidence, and the session's record names the probe's result
- Proved by: the session procedure and its archived probe output; nothing pins the ordering until a session runs it

### Requirement: Every reply field the runner reads is pinned by a contract test

Every field the runner reads from a service reply SHALL be pinned by a
contract test: the writer's serialization asserted against a committed sample
the reader's test also consumes, or the harness's own emit code driven into
its own read code. A new reply field SHALL arrive with its pin.

#### Scenario: The candidate's replies are pinned at the writer
- **WHEN** the measurement binary's writer unit tests run
- **THEN** the encoder measure sample, the breakdown reply, the ready line and the diagnostic each serialize byte-identical to their committed sample under `scripts/tests/`, and the diagnostic's serialization-failure fallback is asserted
- Proved by: the writer tests in `src/bin/rtf.rs` and the committed samples (`candidate_encoder_sample.json`, `candidate_breakdown_reply.json`, `candidate_ready.json`, `candidate_diagnostic.json`), beside the existing `candidate_decode_sample.json`

#### Scenario: The runner's reads are pinned at the reader
- **WHEN** the host tests run
- **THEN** each committed candidate sample fed to the runner's read produces the recorded fields — including the decode sample's `encoder_seconds`, `decoder_seconds` and `total_seconds` — and the baseline's real serve code, driven with the suite's fake library objects, emits every field the runner reads from its measure and `not_measured` replies, the owed key set asserted
- Proved by: the host tests under `scripts/tests/`

#### Scenario: The baseline's real-library ready shape is pinned
- **WHEN** the probe captures the baseline's ready records on both lines
- **THEN** the committed CPU-captured samples carry every field the runner reads, and the host tests feed them to the runner's contract checks — the input shape and dtype, the decode line, the suppression parity against `golden/PROVENANCE.json`, the effective bound
- Proved by: the probe-captured samples (`baseline_ready_decode.json`, `baseline_ready_encoder.json`) and their host tests; the probe's owed-key-set check is the writer-side pin at session time

### Requirement: The harness's host tests restore what they replace

The measurement harness's host tests SHALL remove every sys.modules entry
and sys.path entry they add, and no test's truth SHALL depend on the
worktree's results state: the import test SHALL prove the import creates
nothing by comparing the tree before and after, with the raw directory both
absent and present.

#### Scenario: Modules and paths are restored
- **WHEN** the host suite finishes, and each test that loads a module finishes
- **THEN** sys.modules and sys.path carry no entry the tests added — the module-level loads restored at module teardown, the test-local loads through cleanup
- Proved by: the restoration host test (a sentinel load removed; the module-level state after the suite equals the state before it)

#### Scenario: The import test holds in any tree
- **WHEN** the raw directory is absent and the runner module is freshly loaded
- **THEN** nothing is created; and when the directory exists with a sentinel file, the fresh load leaves it untouched and the test removes its sentinel
- Proved by: the rewritten import test, run in both states

### Requirement: The record's build facts are read from the run, not typed

The candidate's userspace version — the HIP runtime the candidate process loads, read from the toolkit its loader path points into — SHALL be read inside the container it ran
in and recorded in every result record, never typed as a literal; a failed
read SHALL refuse the session. The ROCm loader path the candidate containers
export SHALL be one named constant shared by every script that exports it,
with the image layout it names cited at the pinned digest.

#### Scenario: The version is read and recorded
- **WHEN** a candidate service starts
- **THEN** the runner reads the userspace version from its container and both result records carry that value, while the raw stream carries the container's whole reported line in a record of its own; a stubbed read's value appears in the summary, and a failed read refuses the session
- Proved by: the host test with a stubbed read; the grep gate (the typed literal gone from the runner), and a host test asserting the read addresses that toolkit's program by path

#### Scenario: One loader constant
- **WHEN** the scripts are searched for the ROCm core lib path
- **THEN** exactly the shared constant module carries the literal, and every exporting script's container command carries the constant's value
- Proved by: the grep gate and the host test asserting each script's command against the imported constant

## MODIFIED Requirements

### Requirement: Raw evidence is kept apart from the measured record

The runner SHALL write each run's raw per-rep evidence to its own
run-id-named file under `crates/colcheia-whisper/results/raw/rtf-host/`, never
appending across runs, beside its timing summaries; the directory is
git-ignored and never committed. The harness's summaries go under
`results/raw/rtf/<run-id>/`. The measured record SHALL be markdown at
`crates/colcheia-whisper/results/rtf.md` carrying min and median, every
repetition, both arms' versions, the build profile and the co-tenant ranges.

#### Scenario: The raw directory is ignored and the record is committed
- **WHEN** the runner finishes
- **THEN** the raw files exist under `results/raw/rtf-host/` and the crate's
  `.gitignore` excludes `results/raw/`, while `results/rtf.md` is tracked
- Proved by: `RAW = CRATE / "results" / "raw" / "rtf-host"` in
  `crates/colcheia-whisper/scripts/run_rtf_measurement.py`,
  `crates/colcheia-whisper/.gitignore`, and
  `crates/colcheia-whisper/results/rtf.md`

#### Scenario: Each run's raw file is its own
- **WHEN** two runs execute in one tree
- **THEN** each writes its own run-id-named file holding only its own records, nothing is appended across runs, and a reused run id refuses rather than appends
- Proved by: the host test driving two run starts and the append path in one tree; the crate's `.gitignore` unchanged
