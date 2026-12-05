# rtf-measurement Specification

## Purpose
Measures the encoder line's real-time factor against the CTranslate2 baseline
on the local HIP device: a ten-call warm-up, five timed repetitions at batch 1
and batch 16 between device syncs, an interleaved same-session baseline, a
co-tenant snapshot before every repetition, memory guards on every candidate
call, a separate instrumented breakdown, and a decision rule read from the
same-session ratio. Raw evidence lands under `results/raw/` and is never
committed; the measured record is markdown under `results/`.

## ADDED Requirements

### Requirement: The timing protocol is ten warm-ups, five timed repetitions, min and median
`whisper-rtf` SHALL time a full encoder forward on the committed mel at batch 1
and batch 16 with a ten-call warm-up and five timed repetitions per batch, each
between `client.sync()` barriers, and report every repetition, the minimum,
the median and RTF = elapsed seconds / 30.0. In `serve` mode it SHALL take
`warmup`, `measure`, `breakdown` and `stop` commands as JSON lines on stdin and
refuse any batch other than 1 and 16.

#### Scenario: The summary carries the repetitions and their statistics
- **WHEN** `whisper-rtf run` completes
- **THEN** `summary.json` carries per batch `elapsed_seconds.min`,
  `.median`, every repetition, `rtf.min`, `rtf.median`, `warmup_calls: 10` and
  `timed_repetitions: 5`
- Proved by: `Summary::json` (`crates/colcheia-whisper/src/bin/rtf.rs`) and its
  unit tests `timing_statistics_report_minimum_and_middle_sample` and
  `even_sample_median_averages_the_two_middle_values`

#### Scenario: A timed forward is bracketed by syncs
- **WHEN** one forward is timed
- **THEN** the clock starts after a sync and stops at the next sync, so every
  enqueued kernel is complete inside the window
- Proved by: `time_one_forward` and `time_forward`
  (`crates/colcheia-whisper/src/bin/rtf.rs`); the protocol line in
  `crates/colcheia-whisper/results/rtf.md`

### Requirement: The baseline is CTranslate2 encode at float16 on one unbatched mel
The baseline SHALL be `WhisperModel.encode` from CTranslate2 4.8.2 at
`compute_type="float16"` in its own throwaway container, fed one unbatched
`(128, 3000)` float32 mel (encode adds the batch dimension itself), timed by
wall clock between `torch.cuda.synchronize()` brackets with the same ten-call
warm-up and five repetitions.

#### Scenario: The baseline service names its versions and contract
- **WHEN** the baseline service reports ready
- **THEN** its line carries the CTranslate2, faster-whisper, torch and HIP
  versions, the input shape `[128, 3000]`, dtype `float32` and the model
  snapshot, and the runner refuses to proceed on any mismatch
- Proved by: `serve_encoder` in `crates/colcheia-whisper/scripts/rtf_baseline.py`
  and the contract check in `main_encoder`
  (`crates/colcheia-whisper/scripts/run_rtf_measurement.py`)

#### Scenario: The recorded baseline versions
- **WHEN** the recorded sessions ran
- **THEN** the baseline was CTranslate2 4.8.2, faster-whisper 1.2.1, torch
  2.14.0+rocm10.1.0, HIP 7.16.26385, on the faster-whisper-large-v3-turbo
  snapshot with the models volume mounted read-only
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Protocol"

### Requirement: The ratio is same-session and the baseline's batch 16 is not measured
Both arms SHALL consume the same committed mel, and the ratio SHALL be
candidate median over baseline median from the same session; the two
userspace stacks are comparable only because they share one kernel driver and
one GPU, with both versions named in the record. The baseline's batch 16 SHALL
be reported as not measured, because `encode` takes one unbatched mel.

#### Scenario: Batch 16 is not measured for the baseline
- **WHEN** the baseline service receives a batch other than 1
- **THEN** it emits `not_measured` with the reason and the summary records the
  baseline's batch 16 as not measured
- Proved by: `serve_encoder` (`scripts/rtf_baseline.py`) and
  `baseline_batch16` in `main_encoder` (`run_rtf_measurement.py`)

#### Scenario: Both arms consume the same mel bytes
- **WHEN** the candidate and baseline load their input
- **THEN** both read `golden/mel_input_f16.npy`, the candidate as F16 bytes
  and the baseline as the same array cast to float32 and unbatched
- Proved by: `WHISPER_GOLDEN_INPUT` in `container_command`
  (`run_rtf_measurement.py`) and `load_model` in `rtf_baseline.py`

### Requirement: Arms interleave within one session
The runner SHALL start the candidate and baseline services, warm both, then
alternate candidate and baseline per repetition so drift hits both, with the
baseline's version metadata captured before it closes; batch 16 SHALL re-run
the candidate in a larger cgroup after the baseline has closed. Each arm SHALL
run in its own throwaway container with the GPU devices, no network and no
swap.

#### Scenario: The session alternates the arms
- **WHEN** the encoder-line session runs
- **THEN** the raw JSONL holds a candidate timing and a baseline timing per
  repetition, each with its own snapshot, five of each
- Proved by: the `timing` records written in `main_encoder`
  (`crates/colcheia-whisper/scripts/run_rtf_measurement.py`) and
  `crates/colcheia-whisper/results/rtf.md`, "Protocol"

### Requirement: The decision rule reads the batch-1 ratio
The runner SHALL label the batch-1 ratio of candidate median to baseline
median `worth building` when it is below 2× and `ASSESS` otherwise. RTF below
1.0 is the aspirational floor: it is reported, never gated.

#### Scenario: The stock stem measured ASSESS
- **WHEN** the stock-`conv1d` stem (F32 arithmetic) ran in one session
- **THEN** candidate median 0.622206 s against baseline 0.219122 s gave 2.840×
  by medians (2.819× by minima), RTF 0.020740 against 0.007304, decision
  ASSESS
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "RTF, batch 1"

#### Scenario: The unfold + GEMM stem measured worth building
- **WHEN** the F32 unfold + GEMM stem ran in one session
- **THEN** candidate median 0.326819 s against baseline 0.224673 s gave 1.455×
  by medians (1.460× by minima), RTF 0.010894 against 0.007489, decision
  worth building
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Stem as unfold + GEMM
  (autotune off)"

### Requirement: Every repetition records a co-tenant snapshot
Before every timed repetition the runner SHALL record `docker stats
--no-stream` for every running container granted the GPU device nodes plus the
named tenants, `mem_info_vram_used`, `mem_info_gtt_used` and `gpu_busy_percent`
from the amdgpu sysfs directory, the active `pp_dpm_sclk` level and hwmon
frequency, the host load average and `MemAvailable`, and the DRM fdinfo GTT of
each GPU-holding container.

#### Scenario: The snapshot fields are recorded per repetition
- **WHEN** the unfold + GEMM session ran
- **THEN** the batch-1 snapshots carried `gpu_busy_percent` 100, the clock at
  2725–2893 MHz, `mem_info_gtt_used` 23 884 107 776 to 52 501 291 008 bytes,
  `mem_info_vram_used` 328 441 856 to 499 458 048 bytes, host `MemAvailable`
  62.8–92.4 GB and load 4.47–5.49; the batch-16 snapshots 100, 2885–2897 MHz,
  55 487 037 440 bytes, 502 091 776 bytes, 61.7–61.9 GB and 7.30–8.12
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Co-tenant snapshots
  per rep"

#### Scenario: A co-tenant's GTT growth appears in the aggregate
- **WHEN** a co-tenant grew GTT between the fourth and fifth batch-1
  repetitions with no bench of ours in between
- **THEN** the batch-1 aggregate GTT figures are a range and the runner's own
  per-rep GTT-delta watchdog read zero against its per-call baseline
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Co-tenant snapshots
  per rep"

### Requirement: The measurement waits for a quiet window
The runner SHALL gate the measurement on no GPU-device-holding container other
than the arm's own exceeding 10 % CPU, retrying every 2 s for up to 180 s and
refusing otherwise. `gpu_busy_percent` SHALL be recorded and never gated,
because a resident HIP context holds it at 100 on this device while the clock
idles.

#### Scenario: A busy co-tenant blocks the measurement
- **WHEN** a GPU-device-holding container other than the arm's own reads above
  10 % CPU for the whole 180 s wait
- **THEN** the runner writes a `snapshot_refused` record and raises
  "quiet-window gate refused measurement"
- Proved by: `snapshot` and `_snapshot_once`
  (`crates/colcheia-whisper/scripts/run_rtf_measurement.py`); every rep in the
  record passed (`co_tenant_cpu_violations` empty)

### Requirement: Every candidate call runs under a memory watchdog
During every candidate call the runner SHALL sample each second the
container's RSS (the process status where the host PID is reachable, else
`docker stats`) and the GTT delta against the call's baseline, track both
peaks, kill the container when either exceeds its budget, and fail the call
with "memory watchdog: …".

#### Scenario: The watchdog peaks are attached to each call
- **WHEN** a call completes under a budget
- **THEN** its result carries `watchdog_peak` with the RSS and GTT-delta peaks
- Proved by: `Service.call` and `_watch_memory`
  (`crates/colcheia-whisper/scripts/run_rtf_measurement.py`); the batch-16
  run's 0.467 GB per-rep RSS peak in `crates/colcheia-whisper/results/rtf.md`,
  "Peaks"

#### Scenario: A breach kills the container and fails the call
- **WHEN** RSS or the GTT delta exceeds the call's budget
- **THEN** the watchdog appends the reason, runs `docker kill` on the
  container, and the call raises "memory watchdog: …"
- Proved by: `_watch_memory` (`run_rtf_measurement.py`); no abort occurred in
  the recorded encoder-line runs at either batch

### Requirement: Watchdog budgets are set per batch
The budgets SHALL be 10 GiB RSS and 6 GiB GTT delta at batch 1 in a 12 GiB
cgroup, and 34 GiB RSS and 32 GiB GTT delta at batch 16 in a 36 GiB cgroup,
both with no swap; the recorded batch-1 run used a 3 GiB RSS budget.

#### Scenario: Both batches completed under their budgets
- **WHEN** the recorded session ran batch 1 under the 12 GiB cgroup and batch
  16 under the 36 GiB cgroup with its 34 GiB / 32 GiB budgets
- **THEN** no watchdog abort occurred at either batch
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Protocol"

### Requirement: The breakdown is a separate instrumented pass
The harness SHALL measure the breakdown in its own pass with `client.sync()`
at every observer boundary, ten instrumented warm-ups and five repetitions,
reporting the instrumented total beside the stem plus positional embedding,
the block loop, the final LayerNorm, each of the 32 blocks with the slowest by
median, the block-loop sync overhead and one observed block's attention and
MLP split. The instrumented total SHALL be marked `instrumented: true`.

#### Scenario: The breakdown reports stages, blocks and one block's split
- **WHEN** `breakdown` runs at batch 1 with the unfold + GEMM stem
- **THEN** the instrumented total is 0.348891 s median against the
  uninstrumented 0.326819 s (6.8 % sync overhead); stem plus positional
  0.011649 s (3.34 %), block loop 0.336018 s (96.31 %), final norm 0.000380 s
  (0.11 %); block 0 attention 81.4 % and MLP 18.6 % of the sampled block
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Breakdown", and the
  unit test `breakdown_records_the_instrumented_full_forward_separately`

#### Scenario: An unexpected boundary count is an error
- **WHEN** an instrumented repetition yields other than three stage spans,
  two branch spans and 32 non-zero block spans with block 0 first
- **THEN** the harness returns an error instead of a breakdown
- Proved by: the checks in `time_breakdown`
  (`crates/colcheia-whisper/src/bin/rtf.rs`)

### Requirement: The uninstrumented timings remain the RTF figures
The instrumented total MUST NOT be reported as RTF; the RTF figures SHALL be
the min and median of the uninstrumented timed forwards, and the instrumented
total is reported only beside the stage shares so its sync overhead is
visible.

#### Scenario: The record keeps the two apart
- **WHEN** the unfold + GEMM session's batch-1 figures were recorded
- **THEN** RTF came from the uninstrumented median 0.326819 s (0.010894) while
  the instrumented total 0.348891 s carried the shares, 6.8 % overhead
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Stem as unfold + GEMM
  (autotune off)" and "Breakdown"

### Requirement: Raw evidence is kept apart from the measured record
The runner SHALL write its raw per-rep evidence — `raw.jsonl`,
`timing-summary.json` and `timing-summary.md` — under
`crates/colcheia-whisper/results/raw/rtf-host/`, which is ignored by git and
never committed; the harness's own summaries go under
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

### Requirement: The autotune-on cache is warmed by a bounded pre-tune
`scripts/pretune.py` SHALL warm the autotune-on build's persistent CubeCL
cache per batch inside a throwaway container with the CubeCL debug log on,
driving the harness's warm-up path; each session SHALL be bounded by a wall
cap (default 5400 s), a 10 GiB RSS abort, a 6 GiB GTT-delta abort and a 40 GiB
host `MemAvailable` floor, and SHALL record cache size before and after,
kernels compiled, peaks, co-tenant samples and where the log stopped. The
autotune-off build needs no pre-tune.

#### Scenario: The pre-tune did not complete for batch 1
- **WHEN** the pre-tune ran at batch 1 under the 12 GiB cgroup
- **THEN** attempt 1 stopped after 1100.3 s with 79 kernels compiled while its
  first attention candidate compiled, and attempt 2 ran to its 5400 s cap
  with 37 compiled and the attention tune still undecided, so no autotune-on
  RTF exists
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Pre-tune (autotune
  on)"

#### Scenario: A committed tune is reused by a fresh container
- **WHEN** a fresh container ran against the warmed cache
- **THEN** every committed tune was a `Hit`, nothing compiled, and the cache
  stayed at 9 378 668 bytes; only the attention key was a `Miss`
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Cache stability"
