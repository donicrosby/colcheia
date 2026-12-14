# rtf-measurement Specification

## Purpose

Measures the encoder line's real-time factor against the CTranslate2 baseline
on the local HIP device: a ten-call warm-up, five timed repetitions at batch 1
and batch 16 between device syncs, an interleaved same-session baseline, a
co-tenant snapshot before every repetition, memory guards on every candidate
call, a separate instrumented breakdown, and a decision rule read from the
same-session ratio. Raw evidence lands under `results/raw/` and is never
committed; the measured record is markdown under `results/`.

## Requirements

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
`compute_type="float16"` in its own throwaway container, fed one unbatched mel
of shape `(config.num_mel_bins, config.max_source_positions × hop_length /
sampling_rate)` as float32 (encode adds the batch dimension itself), timed by
wall clock between `torch.cuda.synchronize()` brackets with the same ten-call
warm-up and five repetitions.

#### Scenario: The baseline service names its versions and contract
- **WHEN** the baseline service reports ready
- **THEN** its line carries the CTranslate2, faster-whisper, torch and HIP versions, the input shape `[128, 3000]`, dtype `float32` and the model snapshot, and the runner refuses to proceed on any mismatch
- Proved by: `serve_encoder` in `crates/colcheia-whisper/scripts/rtf_baseline.py` and the contract check in `main_encoder` (`crates/colcheia-whisper/scripts/run_rtf_measurement.py`)

#### Scenario: The recorded baseline versions
- **WHEN** the recorded sessions ran
- **THEN** the baseline was CTranslate2 4.8.2, faster-whisper 1.2.1, torch 2.14.0+rocm10.1.0, HIP 7.16.26385, on the faster-whisper-large-v3-turbo snapshot with the models volume mounted read-only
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
the block loop, the final LayerNorm, each of `config.encoder_layers` blocks
with the slowest by median, the block-loop sync overhead and one observed
block's attention and MLP split. The instrumented total SHALL be marked
`instrumented: true`.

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

### Requirement: Decoder-line RTF is the encoder plus decoder wall clock over the 30-second window

The decoder line MUST report `RTF = (encoder_time + decoder_time) / 30.0`,
where the encoder time is the full encoder forward and the decoder time the
production greedy loop's wall clock, each bracketed by a device sync inside
one rep, on the committed golden mel at batch 1 with the production prefix and
`max_length` from `config.max_length` (generation config).

#### Scenario: End-to-end RTF
- **WHEN** the interleaved decoder-line session runs its five timed reps per arm
- **THEN** the candidate's end-to-end median is 5.993635 s (min 5.822075), RTF 0.199788, over the fixture's 444 generated tokens
- Proved by: `scripts/run_rtf_measurement.py --line decode` driving `whisper-rtf decode-serve` (record: `crates/colcheia-whisper/results/rtf.md`, "Decoder line (greedy, autotune off)")

### Requirement: The decoder line interleaves the candidate with the CTranslate2 greedy baseline in one session

The baseline arm MUST be CTranslate2 4.8.2 `Whisper.generate` with greedy
search, using `config.max_length` for the length cap and the candidate's
forced prefix for prompts. Arms MUST alternate candidate and baseline so drift
hits both.

#### Scenario: Baseline and ratio
- **WHEN** the baseline's five reps are interleaved with the candidate's
- **THEN** the baseline median is 1.136068 s (min 1.101261), RTF 0.037869, and the candidate/baseline ratio is 5.276× by medians (5.287× by minima)
- Proved by: `scripts/rtf_baseline.py serve --decode greedy` and the runner (record: `results/rtf.md`, decoder-line table)

### Requirement: The decoder line is assessed against twice the baseline

The decision rule MUST label a candidate/baseline ratio below 2× "worth
building" and a ratio at or above 2× ASSESS, with RTF below 1.0 the
aspirational floor; the rule MUST be applied to the same-session ratio, never
to a number from another session.

#### Scenario: Measured ratio
- **WHEN** the measured 5.276× is assessed
- **THEN** the record states ASSESS
- Proved by: the runner's `decision_rule` field and `results/rtf.md`, decoder-line table

### Requirement: The encoder and decoder are timed apart inside one rep

Each candidate rep MUST time the encoder forward and the decode loop
separately between sync brackets and report both, the generated token count,
the per-step mean (decoder time over generated tokens) and tokens per second;
the encoder re-measure MUST be compared with the encoder line's recorded median
from the same build and binary.

#### Scenario: Breakdown
- **WHEN** the five candidate reps are summarized
- **THEN** the encoder median is 0.342473 s (min 0.336733; 1.048× the encoder line's 0.326819 s), the decoder median 5.655289 s (min 5.455924) over 444 generated tokens, the per-step mean 12.737 ms and the rate 78.51 tokens per second; the decoder is 94.4 % and the encoder 5.7 % of the end-to-end median
- Proved by: the `whisper-rtf decode` sample JSON (`encoder_seconds`, `decoder_seconds`, `per_step_seconds`, `tokens_per_second`); record: `results/rtf.md`, "Breakdown"

### Requirement: Kernel launches per step are counted through the runtime's execution observer outside the timed reps

Launch counts MUST come from one production decode observed through
`burn::cubecl::logging` (`ExecutionKind::Kernel`) after the warm-up and outside
the timed reps, reported as total dispatches over the prefix-prefill plus
generated forwards and as the per-forward mean; the per-launch cost MUST be
labelled arithmetic (step time over launch count), never a timed figure, and
the debug log MUST NOT be the source because it sets compilation and autotune
levels only.

#### Scenario: Launch accounting
- **WHEN** one production decode runs with the observer installed
- **THEN** 447 forwards (3 prefix-prefill plus 444 generated) issue 169 877 kernel dispatches, 380.0 per forward, and the 12.737 ms step is 33.5 µs per launch (arithmetic); by op family: elemwise binary 54 538; cast 23 244; matmul 21 908; reduce 18 774; elemwise-scalar 14 751; unary-float 11 175; comparison 8 940; mask-fill 8 940; slice-assign 3 576; copy 3 576; select 447; fill 8
- Proved by: `whisper-rtf decode --launch-count` or the runner's `launchcount` operation (record: `results/rtf.md`, "Launch accounting")

### Requirement: A decoder step time names the warm conditions that produced it

Every reported step time MUST name the build profile, whether the kernel
compilation cache was cold, partially populated or warm, the number of timed
repetitions, and whether a monitor polled inside the timed window; the
harness-arm figure and the standalone-conform figure MUST be reported as
different conditions whose gap is not yet explained.

#### Scenario: Harness-arm warm step time
- **WHEN** the RTF harness's decode arm times five reps of the release build after ten warm-up decodes, with the integrated runner polling the candidate's cgroup memory through `docker stats` inside every timed rep
- **THEN** the step time is 12.737 ms per step (decoder median 5.655289 s over 444 steps)
- Proved by: `results/rtf.md`, "The step against the conformance record"

#### Scenario: Standalone-conform warm step time
- **WHEN** the standalone release `whisper-conform decoder-greedy` runs once under the external `/proc`-and-sysfs probe against the compilation cache it had just written (2 092 904 bytes, 3 files, byte-identical after the run)
- **THEN** the decode measures 3.318 s, 7.472 ms per step, 444/444 tokens identical
- Proved by: the standalone pair's recorded outputs and cache JSON — one warm run recording its decode wall, its 444/444 token identity and the cache's byte and file counts; the raw files are not published (record: `results/rtf.md`, "First contact with a compilation cache")

#### Scenario: First contact with a cold compilation cache
- **WHEN** the same release binary runs once against an empty compilation cache
- **THEN** the decode measures 11.226 s, 25.284 ms per step, 444/444 identical, and grows the cache from 0 bytes / 0 files to 2 092 904 bytes / 3 files; the kernels compile inside the run's own wall time
- Proved by: the same pair's cold-run output and cache JSON, recording the decode wall and the cache growth; the raw files are not published (same record)

#### Scenario: The conformance record's step time is a different build profile
- **WHEN** the conformance record's single un-timed run of the debug-profile `whisper-conform` binary is read
- **THEN** its 117.8 ms per step (52.285 s for 444 steps) is labelled an unoptimized-binary figure against the release harness's 12.737 ms, the same quantity 9.2× apart, and the harness-versus-conform warm gap is attributed in the record: measured 2026-12-05 in one session and one build, no named practice moves the step by more than 0.14 ms, and the remainder — 4.4-4.6 ms a step between a fresh process and a long-lived one — is not explained
- Proved by: `results/rtf.md`, "The step against the conformance record"; `results/conformance.md`, "End-to-end greedy transcription through the production loop"

### Requirement: A decoder-line repetition runs alone on the accelerator

Each timed decoder-line repetition MUST run with no other work on the
accelerator, after a ten-call warm-up of each arm, under the measurement
protocol's rules for repetitions, the co-tenant snapshot and the quiet window.

#### Scenario: Co-tenant record for the decoder line
- **WHEN** the five candidate and five baseline reps are snapshotted
- **THEN** every rep passes the quiet-window gate (`co_tenant_cpu_violations` empty), `gpu_busy_percent` reads 99–100, the clock 2866–2900 MHz, GTT used 82 726 907 904 bytes constant, VRAM used 533 168 128–533 172 224 bytes, host `MemAvailable` 16.2–17.2 GB
- Proved by: each of the ten reps' recorded snapshot — `docker stats` for the GPU-holding containers, the amdgpu sysfs counters, the active clock level and the host memory and load figures per rep; the raw JSONL is not published (record: `results/rtf.md`, "Co-tenant snapshots per rep", decoder line)

### Requirement: The decoder line runs autotune off and records its memory peaks

Every timed decoder-line rep MUST run the `--no-default-features` (autotune
off) build, the path every conformance number was taken on, inside the 12 GiB
cgroup with the runner's RSS and GTT-delta watchdogs; the whole-run peak MUST be
recorded by the external probe under the documented budgets, and the
autotune-on decoder line MUST be listed as not measured while the pre-tune does
not complete.

#### Scenario: Peaks
- **WHEN** the external probe runs the decode line under the 12 GiB cgroup with the 3 GiB RSS / 6 GiB GTT-delta budgets
- **THEN** the process-tree RSS peak is 1.084 GiB (1.164 GB) and the GTT-delta peak 1.930 GiB (2.072 GB), with the model loaded at service start so the runner's per-call GTT delta reads 0
- Proved by: the external probe's record of the one guarded decode-line run — its process-tree RSS and GTT-delta peaks and its return code; the raw probe JSONL is not published (record: `results/rtf.md`, "Peaks", decoder line)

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

### Requirement: Every decoder-line record states each arm's generated token count

Every decoder-line record SHALL state, per repetition, each arm's generated token count as its raw records it. When the arms decode different lengths, the record SHALL say the line compares two transcriptions of the same audio, not the same decode. Any per-step figure derived for an arm whose timed call brackets encoder and decode together SHALL be labelled an estimate.

#### Scenario: Arms that end at different lengths
- **WHEN** a decoder-line session's arms generate different token counts in a repetition
- **THEN** the record's dated subsection states both arms' generated counts for that repetition from the raw's `generated` field and says the line compares two transcriptions of the same audio, not the same decode; in the session of 2026-12-08 the candidate generated 444 in every repetition and the baseline 221 in its first repetition and 224 in each of the other four
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Decoder line with the fused LayerNorm (2026-12-08)", the paragraph stating each arm's generated tokens; the session's raw JSONL is not published

#### Scenario: Equal counts are still stated
- **WHEN** a decoder-line session's arms generate equal token counts in every repetition
- **THEN** the record's dated subsection still states both arms' generated counts per repetition
- Proved by: the record's dated decoder-line subsection; no recorded session has equal counts, so nothing pins this branch until one runs

#### Scenario: A per-step figure on a bracketed arm is an estimate
- **WHEN** a per-step figure is derived for an arm whose timed call brackets encoder and decode together
- **THEN** the record labels it an estimate — arithmetic over an estimated decode time — distinct from the candidate's per-step figure, which is a division of its separately timed decode
- Proved by: the baseline's single sync bracket around `Whisper.generate` (`crates/colcheia-whisper/scripts/rtf_baseline.py`, `serve_decode`) and the runner's separate candidate decode timing (`crates/colcheia-whisper/scripts/run_rtf_measurement.py`, `main_decode`); record: `crates/colcheia-whisper/results/rtf.md`, the fused-LayerNorm paragraph labelling the baseline per-step an estimate

### Requirement: The decoder line records each arm's token ids per repetition

The decoder line's raw SHALL record, per repetition and per arm, the generated
token ids after the forced prefix, their count, the last token id and the stop
reason (end token or length cap). The candidate's ids come from its decode
sample; the baseline's from its returned sequence, which carries the post-prefix
generated ids only.

#### Scenario: The raw carries the ids, not only the count
- **WHEN** a decoder-line repetition completes on either arm
- **THEN** its raw timing record carries `token_ids` (the post-prefix generated
  ids), `generated`, `last_token_id` and `stop`, beside the elapsed time
- Proved by: the baseline sample in `scripts/rtf_baseline.py` (`serve_decode`),
  the decode sample in `src/bin/rtf.rs`, and the timing records in
  `scripts/run_rtf_measurement.py` (`main_decode`); a host test pins the field set

#### Scenario: The baseline's returned sequence is the post-prefix generated ids
- **WHEN** the baseline's `sequences_ids[0]` is recorded
- **THEN** the raw carries it verbatim and the runner takes it as the post-prefix
  generated ids — nothing is stripped — and asserts the pinned layout: a sequence
  that begins with the prompt, or with the start token alone, is a different
  layout, and the runner refuses the session and names the first eight ids. The
  end token is already excluded by the library (`include_eos_in_hypotheses=false`,
  CTranslate2 v4.8.2 `src/models/whisper.cc:309`)
- Proved by: the layout assertion (`assert_baseline_layout`) and its host test in
  `scripts/run_rtf_measurement.py`; the layout observed on the synthetic fixture
  (the returned sequence carried the generated ids only, neither the prompt nor
  the start token leading it) before the identity function is written

### Requirement: The baseline's decode suppression is at parity with the reference and stated in every record

The baseline call SHALL receive the reference's every-step suppression list and
apply the reference's first-step list, and its ready record SHALL carry the length
and sha256 of each applied list. The runner SHALL refuse the session when an
applied list differs from the reference's. Whatever the library cannot express
SHALL be stated in the record.

#### Scenario: The applied lists are hashed and checked
- **WHEN** the baseline service reports ready
- **THEN** its line carries `suppress_tokens_len`, `suppress_tokens_sha256`,
  `begin_suppress_tokens_len` and `begin_suppress_tokens_sha256`, and the runner
  refuses the session unless they equal the reference's lists recorded in
  `golden/PROVENANCE.json`
- Proved by: `serve_decode` in `scripts/rtf_baseline.py` and the parity check in
  `main_decode` (`scripts/run_rtf_measurement.py`); a host test pins the refusal
  on a mismatched hash

#### Scenario: The library's expressive limit is stated
- **WHEN** the record names the baseline's suppression
- **THEN** it states that `Whisper.generate` at CTranslate2 4.8.2 exposes
  `suppress_tokens` and `suppress_blank` and no `suppress_sequences`, that the
  first-step list is the converted model's `suppress_ids_begin` applied through
  `suppress_blank` and asserted equal to the reference's `begin_suppress_tokens`,
  and that the reference applies only per-token suppression so nothing is missing
- Proved by: the `generate` signature read at faster-whisper 1.2.1 / CTranslate2
  4.8.2 and `src/models/whisper.cc:311–323` (tag v4.8.2); the record's
  decode-settings paragraph

### Requirement: The decoder line states the baseline's effective length bound beside each arm's count

The baseline arm SHALL keep `config.max_length` for its length cap, and every
decoder-line record SHALL state the baseline's effective generated bound — the
library's `min(max_length / 2, max_length - start_step)` — beside each arm's
generated count, so a length difference is read as the two systems' own bounds,
not a transcription disagreement.

#### Scenario: The half-length bound is stated
- **WHEN** a decoder-line record states its arms' generated counts
- **THEN** it states the baseline's effective bound (224 generated tokens after
  the prompt at `max_length` 448 and a four-token prompt) beside the engine's 444,
  and names the mechanism (`src/models/whisper.cc:303`, CTranslate2 v4.8.2)
- Proved by: the record's dated decoder-line subsection; the bound arithmetic in
  `scripts/run_rtf_measurement.py` and its host test

#### Scenario: The arm is not silently changed
- **WHEN** the baseline arm's length cap is set
- **THEN** it is `config.max_length`, as the interleaving requirement pins, and
  giving the baseline the engine's room is recorded as a discarded alternative
  that would restate the arm's definition, not a change made here
- Proved by: `greedy_decode` in `scripts/rtf_baseline.py` (`max_length=MAX_LENGTH`,
  `MAX_LENGTH` from the generation config); the design's decision list

### Requirement: The decoder line reads its fixture as an argument both arms consume

The runner SHALL take the fixture as an argument and pass the same mel path to
both arms; the conformance binary SHALL read the same fixture set from its
golden-directory variable. The default fixture SHALL remain the synthetic set at
the golden root.

#### Scenario: One mel feeds both arms
- **WHEN** the runner is given a voice fixture
- **THEN** it sets the candidate's and the baseline's mel input to that fixture's
  `mel_input_f16.npy` (the same path through `WHISPER_GOLDEN_INPUT`), and the
  conformance binary reads the same set through `CONFORM_GOLDEN_DIR`
- Proved by: the `--fixture` argument in `scripts/run_rtf_measurement.py`
  (`container_command`), `golden_path` in `src/bin/rtf.rs` and `golden_dir` in
  `src/bin/conform.rs`; a host test pins the resolved path for each fixture

#### Scenario: The default is unchanged
- **WHEN** no fixture argument is given
- **THEN** both arms read the synthetic `golden/mel_input_f16.npy` and every
  existing encoder-line and decoder-line behaviour is unchanged
- Proved by: the default branch of the fixture resolution and its host test

### Requirement: The decoder line records token identity between the arms

The record SHALL state identity, common leading count, first difference/ids
(null for a proper prefix), and each stop. Compare `transcription_ids`: candidate
post-prefix `token_ids` without trailing EOS when present; baseline aligned ids omit
EOS (VERIFIED: candidate `src/bin/rtf.rs:897`; CTranslate2 v4.8.2
`src/models/whisper.cc:309`). For proper prefixes, common length is
`identical_leading`, `first_difference` null, `identical` false. Cap stop SHALL not
imply disagreement.
#### Scenario: The end-token tail is not compared as transcription
- **WHEN** the candidate's sample `token_ids` ends with an end token and the
  baseline's aligned `token_ids` contain the same transcription tokens without it
- **THEN** `token_identity` derives the candidate's `transcription_ids` by
  stripping the trailing end token, reports the transcriptions identical, and
  preserves each arm's stop reason
- Proved by: the end-token-tail host test and the record's identity sentence

#### Scenario: Identity is computed from transcription tokens
- **WHEN** the runner has both arms' aligned post-prefix `token_ids` for a repetition
- **THEN** a pure function returns `identical`, `identical_leading`, the
  `first_difference` index and both ids (or null for a prefix pair), and each
  arm's `stop` from `transcription_ids` (candidate tail stripped, baseline ids
  already exclude it); the record's dated subsection states the result in one sentence
- Proved by: `token_identity` and its host test in
  `scripts/run_rtf_measurement.py`; the record's voice-fixture subsection

#### Scenario: One transcription is a proper prefix of the other
- **WHEN** the shorter transcription agrees with the corresponding prefix of the longer sequence
- **THEN** `identical_leading` is the common length, `first_difference` is null,
  and `identical` is false
- Proved by: the unequal-length prefix-pair host test

#### Scenario: A cap-cut decode is not a transcription disagreement
- **WHEN** one arm ends at its length cap and the other at the end token
- **THEN** the record reports each arm's stop reason and the identical leading
  count, and does not call the length difference a disagreement of transcription
- Proved by: the host test's cap-cut case and the record's stop-reason sentence

#### Scenario: The result on natural speech is stated
- **WHEN** the decoder line runs on a voice fixture
- **THEN** the record states whether the two implementations agree token for token
  on that speech, with the identical leading count and the first difference if any
- Proved by: the record's voice-fixture subsection; nothing pins the result until
  a device run produces it

### Requirement: The decoder line records each arm's text against the fixture transcript

For a voice fixture the record SHALL state each arm's decoded text against the
fixture's transcript as word-level agreement under the fixture acceptance rule's
shared normalization (case and punctuation folded, apostrophes included, numeral
and currency forms unified), a description of what the fixture holds and what each
arm made of it, not a benchmark score.

#### Scenario: The text agreement is described, not scored
- **WHEN** a voice-fixture decoder-line record is written
- **THEN** it states each arm's decoded text beside the fixture transcript and the
  word-level agreement under the stated normalization, and labels it a description
  of the fixture and the decodes, not a benchmark score
- Proved by: the word-agreement function and its host test in
  `scripts/run_rtf_measurement.py`; the record's voice-fixture subsection

### Requirement: An untimed diagnostic records the leading candidates at the first difference

After timed reps, the harness SHALL make one untimed call per arm to record
leading candidates and their gap around the first difference: engine read-back
logits; baseline post-suppression, pre-log-softmax per-step logits (VERIFIED:
CTranslate2 v4.8.2 `src/decoding.cc:866–877`, `:907`, the greedy search's step). Log-softmax subtracts one scalar
per step, preserving rankings and top-two gaps. The diagnostic SHALL NOT enter
timed reps or change engine suppression, cap or numerics.

#### Scenario: The diagnostic runs after the timed reps
- **WHEN** the arms' first differing index is known
- **THEN** one untimed call per arm records the top candidates and their gap at
  that index (and neighbours); the baseline uses `return_logits_vocab=True` and
  its raw, post-suppression, pre-log-softmax logits (`src/decoding.cc:866–877`, `:907`,
  CTranslate2 v4.8.2), while the engine uses its read-back logits. The per-step
  log-softmax shift preserves rankings and top-two gaps
- Proved by: the diagnostic mode in `src/bin/rtf.rs` and the baseline diagnostic
  call in `scripts/rtf_baseline.py`; the record's first-difference diagnostic

#### Scenario: The diagnostic never enters a timed window
- **WHEN** a timed repetition runs
- **THEN** no logits-vocab capture or diagnostic call is inside its sync brackets,
  and the timed arm's settings are unchanged
- Proved by: the runner's separation of the timed reps from the diagnostic call;
  a host test pins that the diagnostic is a distinct operation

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
- Proved by: the committed CPU-only ready probe in the measurement host's own tooling, its documented invocation (the crate README's ready-probe paragraph) and the probe-captured committed samples (`baseline_ready_decode.json`, `baseline_ready_encoder.json`) with the host tests that feed them to the runner's contract checks

#### Scenario: A changed script makes the probe due
- **WHEN** a device session's service script sha256 differs from the script the last archived probe verified, or no probe is archived
- **THEN** the probe runs to a ready record before the session's first device run, its output is archived with the session's evidence, and the session's record names the probe's result
- Proved by: the README's ready-probe procedure and the probe-captured samples' host tests; nothing pins the ordering until a session runs it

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
