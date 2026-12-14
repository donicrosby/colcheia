# rtf-measurement delta

## ADDED Requirements

### Requirement: Long-form RTF is the composition's wall clock over the recording's audio seconds

The long-form line SHALL report RTF as the composition's wall clock over the
recording's audio seconds, and its ratio SHALL be the candidate's time over the
standard's own chunked transcription measured in the same session on the same
recording. The standard SHALL be `WhisperModel.transcribe` with the library's
voice-activity filter; no token identity is claimed between the arms.

#### Scenario: The factor is computed from the waveform's sample count
- **WHEN** the long-form session summarizes
- **THEN** each arm's RTF is its elapsed seconds over the recording's audio seconds (the waveform's sample count over the sample rate), and the ratio is the candidate median over the baseline median from the same session
- Proved by: `main_long_form` in the interleaved measurement runner (`rtf_min`, `rtf_median`, `ratio_candidate_over_baseline`, `ratio_by_minima`), the measurement host's own tooling, and the record's long-form section

#### Scenario: Both arms read the same recording
- **WHEN** the long-form session runs
- **THEN** both arms read the fixture's waveform — the baseline image's own reader decodes the committed audio, and the window set's committed waveform is asserted byte for byte — and the standard's call is `WhisperModel.transcribe` with language `en` and the voice-activity filter
- Proved by: `main_long_form`'s waveform decode and committed-sha check in the interleaved measurement runner, and `serve_long_form` in the CTranslate2 baseline service script, both in the measurement host's own tooling

### Requirement: The long-form breakdown is a separate instrumented pass at the composition's boundaries

The long-form breakdown SHALL be measured in its own pass with `client.sync()`
at every boundary, ten instrumented warm-ups and five repetitions, reporting
each stage's minimum and median with its share of the instrumented total. The
instrumented total SHALL be marked `instrumented: true` and reported beside the
uninstrumented median; the RTF figures SHALL stay the uninstrumented ones. The
instrument SHALL be a seam that does nothing when it is not installed.

#### Scenario: The boundaries are the composition's own
- **WHEN** the instrumented pass runs
- **THEN** it spans the per-call setup, the detector, the windowing, and per window the cut and upload, the frontend, the encoder, the timestamped decode (the cache, the prefix prefill, each step's forward with its readback, and the host's suppression, timestamp rules and argmax), the segment pairing and text, and the silence map; the encoder and the decode loop are told apart inside the one closure
- Proved by: the instrumented composition (`crates/colcheia-whisper/src/long_form.rs`) and the host boundary test `long_form::tests::the_instrumented_path_pins_its_boundaries`

#### Scenario: The boundary count and order are pinned on the host
- **WHEN** the host boundary test runs the instrumented composition with stubbed pieces
- **THEN** it pins every boundary's count and order, and an unexpected count is an error; a mutation that drops a boundary event fails the test
- Proved by: the host boundary test `long_form::tests::the_instrumented_path_pins_its_boundaries`, whose expected sequence covers every boundary and fails when one step span's emission is dropped

#### Scenario: The uninstrumented reply is byte-identical
- **WHEN** the instrument lands
- **THEN** the uninstrumented `measure` reply and its committed sample line are byte-identical before and after
- Proved by: `long_form_sample_pins_its_committed_wire_line` in `crates/colcheia-whisper/src/bin/rtf.rs` and `crates/colcheia-whisper/scripts/tests/candidate_long_form_sample.json`

#### Scenario: The per-window overhead is reported and the multiplication is not measured
- **WHEN** the breakdown is recorded on the committed fixtures
- **THEN** the window-independent part of the per-window stages is reported as the per-window overhead, the six-second cut showing the fixed part against the near-thirty-second clip, and the multiplication across windows is written as not measured
- Proved by: the breakdown record (record: `crates/colcheia-whisper/results/rtf.md`, "Long-form breakdown on the voice fixtures (2026-12-13)")

### Requirement: The long-form line runs autotune off and is timed autotune on only after a bounded pre-tune

Every timed long-form repetition SHALL run the autotune-off build inside the
cgroup with the runner's memory watchdogs. The autotune-on line SHALL be timed
only after a bounded pre-tune completes for the line's shapes; while the
pre-tune does not complete the autotune-on line SHALL be listed as not measured
with the pre-tune's own record of where it stopped.

#### Scenario: The pre-tune drives the long-form warm-up under its bounds
- **WHEN** the pre-tune runs the long-form line
- **THEN** it drives the long-form service's warm-up under the wall cap, the RSS abort, the GTT-delta abort and the host floor, recording cache size before and after, kernels compiled, peaks and where the log stopped
- Proved by: the long-form drive in the bounded pre-tune driver (`--line long-form`, the measurement host's own tooling) and its host tests there (`test_the_long_form_drive_warms_one_session_per_committed_fixture`, `test_a_long_form_session_records_the_bounds_cache_and_log_stop`)

#### Scenario: Both pre-tune outcomes are written
- **WHEN** a fixture's pre-tune completes
- **THEN** its autotune-on line is timed; and when a fixture's pre-tune does not complete, its autotune-on line is listed as not measured with the pre-tune's stop record
- Proved by: the pre-tune record and the timing record (record: `crates/colcheia-whisper/results/rtf.md`, "Long-form breakdown on the voice fixtures (2026-12-13)")

#### Scenario: The autotune-off build is the measured one
- **WHEN** the long-form line is timed
- **THEN** the build is autotune off, the path every conformance number uses
- Proved by: the record's long-form section ("batch 1, autotune off")

### Requirement: A change to the long-form path is measured beside the build it changes with the standard in one session

A fix to the long-form path SHALL be measured with its base build, its fixed
build and the standard in one session, so drift hits all three, and the record
SHALL carry the before and after against the standard. Where one session cannot
hold all three, the alternative SHALL carry both sessions' ids and both
userspace versions.

#### Scenario: Three arms in one session
- **WHEN** a fix stage measures
- **THEN** the base build, the fixed build and the standard run in one session and the record states the before and after ratios against the standard
- Proved by: the fix stage's dated record section (record: `crates/colcheia-whisper/results/rtf.md`, "The detector scores the whole recording in one upload (2026-12-13)"); and the tokenizer stage's dated record section (same record, "The tokenizer is parsed once per process (2026-12-14)")

#### Scenario: After every fix the outputs are unchanged
- **WHEN** a fix lands
- **THEN** each fixture's ids, segments, texts and restored times equal what the path returned before it under its oracles
- Proved by: the fix stage's conformance guard (record: `crates/colcheia-whisper/results/rtf.md`, "The detector scores the whole recording in one upload (2026-12-13)"); and the tokenizer stage's conformance guard (record: `crates/colcheia-whisper/results/rtf.md`, "The tokenizer is parsed once per process (2026-12-14)")

### Requirement: A long-form speed record states what remains to parity and lists what lies beyond the stock levers

The long-form re-measure record SHALL state, per fixture, the ratio and the
seconds remaining to parity, and SHALL list what lies beyond the stock levers,
each with its number. The lane SHALL end after one re-measure whatever the ratio
is; nothing in the record queues an item from that list or decides a gate's
token.

#### Scenario: The remainder is stated per fixture
- **WHEN** the re-measure record is written
- **THEN** each fixture's ratio and the seconds remaining to parity are stated
- Proved by: the dated section "Long-form re-measure" of `crates/colcheia-whisper/results/rtf.md` (2026-12-14)

#### Scenario: The beyond-stock list carries numbers
- **WHEN** the record lists what lies beyond the stock levers
- **THEN** each entry carries its number, measured or labelled arithmetic
- Proved by: the dated section "Long-form re-measure" of `crates/colcheia-whisper/results/rtf.md` (2026-12-14)

## MODIFIED Requirements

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
- Proved by: the committed CPU-only ready probe in the measurement host's own tooling, its documented invocation (the crate README's ready-probe paragraph) and the probe-captured committed samples (`baseline_ready_decode.json`, `baseline_ready_encoder.json`) with the host tests that feed them to the runner's contract checks

#### Scenario: A changed script makes the probe due
- **WHEN** a device session's service script sha256 differs from the script the last archived probe verified, or no probe is archived
- **THEN** the probe runs to a ready record before the session's first device run, its output is archived with the session's evidence, and the session's record names the probe's result
- Proved by: the README's ready-probe procedure and the probe-captured samples' host tests; nothing pins the ordering until a session runs it

### Requirement: The measurement waits for a quiet window
The runner SHALL gate the measurement on no GPU-device-holding container other than the arm's own and other than an agent sandbox exceeding 10 % CPU, retrying every 2 s for up to 180 s and refusing otherwise. An agent sandbox — a container running the image of the shell the runner itself runs in — SHALL be recorded in every snapshot and never gate. `gpu_busy_percent` SHALL be recorded and never gated, because an idle resident context can hold it at its maximum while the clock idles.

#### Scenario: A busy co-tenant blocks the measurement
- **WHEN** a GPU-device-holding container other than the arm's own, not an agent sandbox, reads above
  10 % CPU for the whole 180 s wait
- **THEN** the runner writes a `snapshot_refused` record and raises
  "quiet-window gate refused measurement"
- Proved by: `snapshot` and `_snapshot_once`
  (the interleaved measurement runner in the measurement host's own tooling); every rep in the
  record passed (`co_tenant_cpu_violations` empty)

#### Scenario: A busy agent sandbox does not block the measurement
- **WHEN** a container running the runner's own image reads above 10 % CPU for the whole 180 s wait and
  every other GPU-device-holding container other than the arm's own is at or below 10 % CPU
- **THEN** every snapshot record is `quiet`, the measurement proceeds, and each record carries the
  sandbox's CPU under `agent_sandbox_cpu` with `co_tenant_cpu_violations` empty
- Proved by: `agent_sandbox_names` and `_snapshot_once`
  (the interleaved measurement runner in the measurement host's own tooling);
  the quiet-window gate host test `test_a_busy_sandbox_does_not_block_the_measurement` there

#### Scenario: An unreadable own image leaves the gate as it was
- **WHEN** the image of the container the runner runs in cannot be read
- **THEN** no container is an agent sandbox, `agent_sandbox_cpu` is empty in every record, and a busy
  device-holding container is a violation as in the first scenario
- Proved by: `agent_sandbox_names`
  (the interleaved measurement runner in the measurement host's own tooling);
  the quiet-window gate host test `test_an_unreadable_own_image_leaves_the_gate_as_it_was` there
