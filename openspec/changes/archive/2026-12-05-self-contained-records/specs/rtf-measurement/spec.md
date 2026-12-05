## MODIFIED Requirements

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
