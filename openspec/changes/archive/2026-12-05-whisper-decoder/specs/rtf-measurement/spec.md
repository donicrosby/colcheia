# rtf-measurement Specification

## Purpose

Measures the decoder line — the encoder forward plus the production greedy
decode of a 30-second window — as a real-time factor against the CTranslate2
greedy transcription of the same mel, in one interleaved session on one GPU
under the benchmark rules: a ten-call warm-up, five timed repetitions, min and
median, a co-tenant snapshot per rep. It records the encoder/decoder split, the
per-step and per-dispatch figures, the memory peaks, and the warm conditions
(build profile, kernel cache state, monitor polling inside the timed window)
every step time must name, because two warm runs of the same loop measured
different step times.

## ADDED Requirements

### Requirement: Decoder-line RTF is the encoder plus decoder wall clock over the 30-second window

The decoder line MUST report `RTF = (encoder_time + decoder_time) / 30.0`, where
the encoder time is the full encoder forward and the decoder time the
production greedy loop's wall clock, each bracketed by a device sync inside one
rep, on the committed golden mel at batch 1 with the production prefix and
`max_length` 448.

#### Scenario: End-to-end RTF
- **WHEN** the interleaved decoder-line session runs its five timed reps per arm
- **THEN** the candidate's end-to-end median is 5.993635 s (min 5.822075), RTF 0.199788, over the fixture's 444 generated tokens
- Proved by: `scripts/run_rtf_measurement.py --line decode` driving `whisper-rtf decode-serve` (record: `crates/colcheia-whisper/results/rtf.md`, "Decoder line (greedy, autotune off)")

### Requirement: The decoder line interleaves the candidate with the CTranslate2 greedy baseline in one session

The baseline arm MUST be CTranslate2 4.8.2 `Whisper.generate` with
`beam_size=1` (greedy search), `max_length=448`, `return_scores=False` and
`prompts` set to the candidate's forced prefix, timed between
`torch.cuda.synchronize()` brackets around the whole encode-plus-decode call on
the same `(1, 128, 3000)` mel. Arms MUST alternate candidate and baseline so
drift hits both; the record MUST state that the two userspace stacks compare
only because they share one kernel driver and one GPU.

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
- **THEN** its 117.8 ms per step (52.285 s for 444 steps) is labelled an unoptimized-binary figure against the release harness's 12.737 ms, the same quantity 9.2× apart, and the cause of the harness-versus-conform warm gap is listed as not measured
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
