# performance-gate delta: repository-structure

## MODIFIED Requirements

### Requirement: Both sides of a comparison are timed by one method
Baseline and candidate SHALL be timed by the same method: the wall clock around one call, bracketed by a synchronisation barrier immediately before and after. Methods MUST NOT be mixed across sides, because GPU events on one side and the wall clock on the other are not comparable. A benchmark harness replaces the hand-written loop only when it is used on every candidate shape.

#### Scenario: Same loop on both sides of the gate
- **WHEN** the gate timed a cell
- **THEN** the baseline bracketed `torch.matmul` with `torch.cuda.synchronize()` and read `time.perf_counter()`, and the candidate bracketed the launch with `client.sync()` and read `Instant::now()`
- Proved by: the GEMM parity spike's baseline script and candidate harness, which record one timing method on both sides: `timing_method: wall clock + torch.cuda.synchronize (identical on both sides)`

#### Scenario: One method on the encoder line
- **WHEN** the encoder line ran
- **THEN** the baseline bracketed `encode()` with `torch.cuda.synchronize()` and the candidate bracketed the forward with `client.sync()`
- Proved by: the CTranslate2 baseline service script (the measurement host's own tooling) and `crates/colcheia-whisper-harness/src/bin/rtf.rs`

### Requirement: Every measurement takes five timed repetitions after ten untimed warm-up calls
Each shape × batch cell SHALL run ten untimed warm-up calls, which settle autotuning and compilation, before five timed repetitions. The warm-up MUST NOT be counted. Autotune state SHALL persist between repetitions, with no parameter reset. Min and median SHALL be reported, never a single run.

#### Scenario: Five repetitions after ten warm-ups in every record
- **WHEN** a record lists an arm's times
- **THEN** it lists five repetitions taken after ten warm-up calls, with their min and median
- Proved by: `crates/colcheia-whisper-harness/results/rtf.md` (the repetition column of every table), `crates/colcheia-whisper-harness/src/bin/rtf.rs` (`WARMUPS: usize = 10`), the interleaved measurement runner (the measurement host's own tooling; `warmups: 10`, `timed_repetitions: 5`), and the GEMM parity spike's baseline script (`WARMUP = 10`, `REPS = 5`)

#### Scenario: The tuned configuration serves the timed repetitions
- **WHEN** the candidate was tuned and warmed at the original pins
- **THEN** the strategy selected before the warm-up served the ten warm-up calls and the five timed repetitions without a reset
- Proved by: the GEMM parity spike's candidate harness: the tune pass precedes the warm-up and the timed repetitions with no parameter reset, and its record names the selected candidate kernel per cell (`ml_double_tilewise_cmma` won all twelve)

### Requirement: A record names what produced every figure
Every measured figure SHALL name what produced it: the device, the driver and runtime versions of each container's userspace, the build profile, whether autotuning was on or off, the timing method and the kernel configuration the candidate selected. When baseline and candidate ran in different containers the record SHALL state why they compare — one kernel driver, one GPU — and name both userspace stacks.

#### Scenario: Conditions beside the encoder-line figures
- **WHEN** the encoder-line record states a figure
- **THEN** the device, both images' versions, the release build, the autotune-off state and the interleaved session are stated beside it
- Proved by: `crates/colcheia-whisper-harness/results/rtf.md`, "Protocol"

#### Scenario: Kernel configuration recorded per cell
- **WHEN** the gate ran at the bumped pins
- **THEN** each gated cell recorded the tuner's selected routine (`cube-staged-matmul`)
- Proved by: the pin-bump spike's record, its picked-kernel table: each gated cell recorded the tuner's selected routine, `cube-staged-matmul` on all six; the GEMM parity spike's record named its selected candidate kernel per cell at the original pins

### Requirement: Every measurement carries the co-tenant state before and after it
Before and after each shape × batch measurement the record SHALL capture a co-tenant snapshot: `docker stats --no-stream` of the GPU-using containers plus `mem_info_vram_used`, `mem_info_gtt_used` and `gpu_busy_percent` from the amdgpu sysfs directory. A missing container or an unreadable file SHALL be recorded as `not_measured`, never filled in.

#### Scenario: Snapshot per gate cell
- **WHEN** a gate cell was measured
- **THEN** its raw object carried `co_tenants_before` and `co_tenants_after`
- Proved by: the GEMM parity spike's record, its co-tenant section: each cell's raw object carried `co_tenants_before` and `co_tenants_after` — per-cell VRAM, GTT and GPU busy before and after the measurement

#### Scenario: Snapshot per repetition on the encoder line
- **WHEN** the encoder line was measured
- **THEN** every timed repetition carried its own snapshot, and the ranges across the repetitions were tabulated
- Proved by: `crates/colcheia-whisper-harness/results/rtf.md`, "Co-tenant snapshots per rep"; the interleaved measurement runner (the measurement host's own tooling; `snapshot()` before every timed call)

### Requirement: Encoder-line baseline is the CTranslate2 encoder-only forward

The encoder-line baseline SHALL be `WhisperModel.encode` from
faster-whisper on CTranslate2 with `compute_type="float16"`, fed one
unbatched mel of shape determined by the configuration record.

#### Scenario: Baseline input contract enforced
- **WHEN** the baseline service receives its mel
- **THEN** it refuses any array that is not `(128, 3000)` and passes it to `encode()` unbatched
- Proved by: the CTranslate2 baseline service script (the measurement host's own tooling; `encode input must be (128, 3000)`)

#### Scenario: Encoder-only window
- **WHEN** the baseline was timed
- **THEN** the window was the `encode()` call and its return on an already prepared mel
- Proved by: the CTranslate2 baseline service script (the measurement host's own tooling; the `measure` operation); `crates/colcheia-whisper-harness/results/rtf.md`, "Protocol"

### Requirement: Encoder-line candidate is the checkpoint-built Burn encoder timed by a synchronised forward

The encoder-line candidate SHALL be the Burn `WhisperEncoder` at the pinned
revisions in F16, the checkpoint's dtype, with the trained positional
embedding loaded from the checkpoint and never recomputed.

#### Scenario: Positional embedding from the checkpoint
- **WHEN** the encoder is built and its weights loaded
- **THEN** `embed_positions.weight` is the checkpoint tensor, and a renamed source key breaks the key proof
- Proved by: `crates/colcheia-whisper/src/encoder.rs` (`EmbedPositions`) and `crates/colcheia-whisper/tests/checkpoint.rs`

#### Scenario: Forward timed between syncs
- **WHEN** the candidate measured one forward
- **THEN** it synced, read the clock around the forward, synced again, and reported min and median over five repetitions
- Proved by: `crates/colcheia-whisper-harness/src/bin/rtf.rs` (the `measure` operation); `crates/colcheia-whisper-harness/results/rtf.md`, "Protocol"

### Requirement: Encoder-line decision is worth building below twice the baseline
The real-time factor SHALL be the elapsed seconds over the 30-second window. The encoder line has no hard gate: its real-time factor is recorded against the baseline measured in the same session. Below 1.0 is the aspirational floor; below 2 × the baseline is worth building; at or above 2 × the decision SHALL be ASSESS, with the bottlenecks surfaced and the plan re-planned before the backend is committed further.

#### Scenario: Above twice the baseline
- **WHEN** the encoder line measured 0.020740 against the baseline's 0.007304, 2.840× by medians
- **THEN** the decision was ASSESS and a performance lane preceded the decoder
- Proved by: `crates/colcheia-whisper-harness/results/rtf.md`, "RTF, batch 1"; the interleaved measurement runner (the measurement host's own tooling; `decision_rule`)

#### Scenario: Below twice the baseline
- **WHEN** the encoder line measured 0.010894 against the baseline's 0.007489, 1.455× by medians
- **THEN** the decision was worth building
- Proved by: `crates/colcheia-whisper-harness/results/rtf.md`, "Stem as unfold + GEMM (autotune off)"

### Requirement: Measurements run in throwaway containers with the candidate built inside the measuring container
Every baseline and candidate SHALL run in a throwaway container started through the host docker socket with the GPU devices passed through; a live service container MUST NOT host a measurement or be stopped, restarted or reconfigured. The candidate SHALL be built inside the ROCm container that measures it, with the image's HIP library directory on the loader path; any library fix is applied inside the throwaway container only.

#### Scenario: Throwaway containers per arm
- **WHEN** the encoder line ran
- **THEN** each arm started its own throwaway container, named for the run, and closed it afterwards
- Proved by: the interleaved measurement runner (the measurement host's own tooling; `CANDIDATE_NAME`, `BASELINE_NAME`, `Service`); `crates/colcheia-whisper-harness/results/rtf.md`, "Protocol"

#### Scenario: Candidate built inside the measuring image
- **WHEN** the candidate binary was built
- **THEN** it was built as a release build with `--no-default-features` inside the pinned ROCm image
- Proved by: `crates/colcheia-whisper/README.md`, "Encoder-line RTF"
