# performance-gate Specification

## Purpose

Defines the performance gate that decides whether the speech engine is built on the CubeCL HIP kernels: the GEMM shapes, sides and arithmetic it compares, what a closed gate stops, the measurement protocol every performance comparison follows (one timing method, fixed warm-up and repetition counts, records that name their conditions and co-tenant state, a baseline-relative numerics rule, raw records before any verdict), the kernel comparisons that run without a threshold, and the encoder line whose real-time factor decides whether the backend is worth building further. The measurements, their conditions and what each of them decided are recorded in the design of the change that added this capability and in the records under `crates/colcheia-whisper/results/`.

## Requirements

### Requirement: GEMM gate measures the three encoder shapes one GEMM at a time

The GEMM gate SHALL time C = A × B in bf16 on the three encoder shapes read
from the configuration record — projection, MLP up and MLP down — each alone
and never stacked inside an encoder layer.

#### Scenario: Twelve cells at the original pins
- **WHEN** the gate runs over the three shapes at batch 1, 4, 8 and 16
- **THEN** the shapes are projection (K = config.d_model 1280, N = 1280), MLP up (K = 1280, N = config.encoder_ffn_dim 5120) and MLP down (K = 5120, N = 1280), with M = batch × config.max_source_positions 1500, each cell counted as 2 × M × K × N operations (4.915 GFLOPs for the projection shape at batch 1, 314.573 GFLOPs for each MLP shape at batch 16), batches 4 and 16 gated
- Proved by: the GEMM parity spike's record, measured 2026-11-27 on the Strix Halo gfx1151 (baseline torch 2.10.0+rocm7.13.0a20260513 on HIP 7.13.26183; candidate cubecl 0.11.4, cubek 0.3.1, Rust 1.98.1): twelve rows, one per shape × batch, each cell's operations counted as 2 × M × K × N by its harness

#### Scenario: Six gated cells at the bumped pins
- **WHEN** the gate was re-run at the bumped pins
- **THEN** the three shapes were timed at batch 4 and batch 16 for the verdict, and batch 1 and 8 were recorded without being gated
- Proved by: the pin-bump spike's record, measured 2026-12-01 on the same box and image at the bumped pins: its perf gate table times the three shapes at batch 4 and 16, and its not-measured note records batch 1 and 8 as recorded but ungated

### Requirement: GEMM gate compares rocBLAS through torch.matmul with the CubeCL HIP matmul
The gate's baseline SHALL be `torch.matmul` on bf16 tensors on the HIP device, served by rocBLAS. The candidate SHALL be the bf16 matmul of the CubeCL HIP backend through CubeK, launched on a CubeCL client. Each side SHALL run in its own throwaway container, and the record SHALL name both userspace stacks.

#### Scenario: Both stacks named in the record
- **WHEN** the gate record was written at the original pins
- **THEN** it named the baseline's torch and HIP versions and the candidate's cubecl, cubek and Rust versions
- Proved by: the GEMM parity spike's record, its containers section (measured 2026-11-27): the baseline named torch 2.10.0+rocm7.13.0a20260513 and HIP 7.13.26183, the candidate cubecl 0.11.4, cubek 0.3.1 and Rust 1.98.1

#### Scenario: Candidate launched through CubeK
- **WHEN** the candidate ran at the original pins
- **THEN** it called `cubek-matmul` `launch_ref` on a CubeCL HIP client, the entry Burn's matmul op also calls
- Proved by: the GEMM parity spike's declared deviations (2026-11-27): the candidate called `cubek-matmul` `launch_ref`, the identical entry burn-cubecl 0.22.1's matmul op calls at `src/kernel/matmul/base.rs:202` of that rev

### Requirement: Gate verdict is the worst-shape ratio of medians at batch 4 and batch 16
For each shape the ratio SHALL be the median candidate TFLOPS over the median baseline TFLOPS of the same shape and batch, never the median of per-repetition ratios. Per gated batch the verdict SHALL take the minimum over the three shapes. The gate SHALL open only when that minimum is at least 0.75 at batch 4 and at batch 16 and every gated shape passes numerics; a shape that fails numerics MUST NOT be dropped from the minimum.

#### Scenario: Both batches at or above the line
- **WHEN** the worst-shape ratio of medians is at least 0.75 at batch 4 and at batch 16 and every gated shape passes numerics
- **THEN** the gate is open
- Proved by: the pin-bump spike's record (measured 2026-12-01): the minimum ratio of medians was 0.903 at batch 4 and 0.903 at batch 16 with every gated shape passing numerics, and its aggregated results carry `gate.open = true`

#### Scenario: Either batch below the line
- **WHEN** the worst-shape ratio of medians is below 0.75 at batch 4 or at batch 16
- **THEN** the gate is closed
- Proved by: the GEMM parity spike's gate summary (measured 2026-11-27): 0.784 at batch 4, 0.704 at batch 16, GATE CLOSED; its driver computes `min_ratio` and `gate_open` by this rule

#### Scenario: A gated shape fails numerics
- **WHEN** any gated shape fails numerics
- **THEN** the gate is closed even when every ratio passes
- Proved by: the GEMM parity spike's driver (2026-11-27): `numerics_ok` over the gated cells is a conjunct of `gate_open`, and an errored cell is recorded with `numerics_pass: false` and `ratio_median: 0.0`; no record exercised this branch

### Requirement: A closed gate stops the encoder line and re-plans before engine code
When the gate is closed the encoder-line measurement MUST NOT run, the kernel comparisons outside the gate SHALL still run, a consolidated verdict SHALL be written, and the roadmap SHALL be re-planned before any engine code is written.

#### Scenario: Gate closed at the original pins
- **WHEN** the gate closed at the original pins
- **THEN** the encoder line was marked not run, the kernel comparisons were recorded, the decision was RE-PLAN and the roadmap was re-planned before engine code
- Proved by: the consolidated perf-gate verdict (2026-11-27, rendered from the committed per-cell results and the gate summary): the encoder line marked not run, the kernel comparisons recorded, the decision RE-PLAN; `notes/roadmap-replan.md` is the re-plan

### Requirement: Both sides of a comparison are timed by one method
Baseline and candidate SHALL be timed by the same method: the wall clock around one call, bracketed by a synchronisation barrier immediately before and after. Methods MUST NOT be mixed across sides, because GPU events on one side and the wall clock on the other are not comparable. A benchmark harness replaces the hand-written loop only when it is used on every candidate shape.

#### Scenario: Same loop on both sides of the gate
- **WHEN** the gate timed a cell
- **THEN** the baseline bracketed `torch.matmul` with `torch.cuda.synchronize()` and read `time.perf_counter()`, and the candidate bracketed the launch with `client.sync()` and read `Instant::now()`
- Proved by: the GEMM parity spike's baseline script and candidate harness (measured 2026-11-27), which record one timing method on both sides: `timing_method: wall clock + torch.cuda.synchronize (identical on both sides)`

#### Scenario: One method on the encoder line
- **WHEN** the encoder line ran
- **THEN** the baseline bracketed `encode()` with `torch.cuda.synchronize()` and the candidate bracketed the forward with `client.sync()`
- Proved by: the CTranslate2 baseline service script (the measurement host's own tooling) and `crates/colcheia-whisper/src/bin/rtf.rs`

### Requirement: Every measurement takes five timed repetitions after ten untimed warm-up calls
Each shape × batch cell SHALL run ten untimed warm-up calls, which settle autotuning and compilation, before five timed repetitions. The warm-up MUST NOT be counted. Autotune state SHALL persist between repetitions, with no parameter reset. Min and median SHALL be reported, never a single run.

#### Scenario: Five repetitions after ten warm-ups in every record
- **WHEN** a record lists an arm's times
- **THEN** it lists five repetitions taken after ten warm-up calls, with their min and median
- Proved by: `crates/colcheia-whisper/results/rtf.md` (the repetition column of every table), `crates/colcheia-whisper/src/bin/rtf.rs` (`WARMUPS: usize = 10`), the interleaved measurement runner (the measurement host's own tooling; `warmups: 10`, `timed_repetitions: 5`), and the GEMM parity spike's baseline script (measured 2026-11-27: `WARMUP = 10`, `REPS = 5`)

#### Scenario: The tuned configuration serves the timed repetitions
- **WHEN** the candidate was tuned and warmed at the original pins
- **THEN** the strategy selected before the warm-up served the ten warm-up calls and the five timed repetitions without a reset
- Proved by: the GEMM parity spike's candidate harness (measured 2026-11-27): the tune pass precedes the warm-up and the timed repetitions with no parameter reset, and its record names the selected candidate kernel per cell (`ml_double_tilewise_cmma` won all twelve)

### Requirement: A record names what produced every figure
Every measured figure SHALL name what produced it: the device, the driver and runtime versions of each container's userspace, the build profile, whether autotuning was on or off, the timing method and the kernel configuration the candidate selected. When baseline and candidate ran in different containers the record SHALL state why they compare — one kernel driver, one GPU — and name both userspace stacks.

#### Scenario: Conditions beside the encoder-line figures
- **WHEN** the encoder-line record states a figure
- **THEN** the device, both images' versions, the release build, the autotune-off state and the interleaved session are stated beside it
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Protocol"

#### Scenario: Kernel configuration recorded per cell
- **WHEN** the gate ran at the bumped pins
- **THEN** each gated cell recorded the tuner's selected routine (`cube-staged-matmul`)
- Proved by: the pin-bump spike's record (measured 2026-12-01), its picked-kernel table: each gated cell recorded the tuner's selected routine, `cube-staged-matmul` on all six; the GEMM parity spike's record named its selected candidate kernel per cell at the original pins (2026-11-27)

### Requirement: Every measurement carries the co-tenant state before and after it
Before and after each shape × batch measurement the record SHALL capture a co-tenant snapshot: `docker stats --no-stream` of the GPU-using containers plus `mem_info_vram_used`, `mem_info_gtt_used` and `gpu_busy_percent` from the amdgpu sysfs directory. A missing container or an unreadable file SHALL be recorded as `not_measured`, never filled in.

#### Scenario: Snapshot per gate cell
- **WHEN** a gate cell was measured
- **THEN** its raw object carried `co_tenants_before` and `co_tenants_after`
- Proved by: the GEMM parity spike's record (measured 2026-11-27), its co-tenant section: each cell's raw object carried `co_tenants_before` and `co_tenants_after` — per-cell VRAM, GTT and GPU busy before and after the measurement

#### Scenario: Snapshot per repetition on the encoder line
- **WHEN** the encoder line was measured
- **THEN** every timed repetition carried its own snapshot, and the ranges across the repetitions were tabulated
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Co-tenant snapshots per rep"; the interleaved measurement runner (the measurement host's own tooling; `snapshot()` before every timed call)

### Requirement: Numerics reference is fp32 torch shared by both sides under a content hash
Every performance measurement SHALL record numerics against an fp32 torch reference: the same operation in fp32 for GEMM, attention, conv1d, STFT or the encoder forward. The baseline script SHALL write the reference into the mounted results directory, the candidate SHALL load it from there, and the file SHALL record shape, dtype and a content hash so the two sides cannot drift.

#### Scenario: Reference manifest
- **WHEN** the gate's references were generated at the original pins
- **THEN** each reference file's shape, dtype and SHA-256 were recorded and the candidate verified the hash at load
- Proved by: the GEMM parity spike's declared deviations (2026-11-27): its reference manifest recorded each reference file's shape, dtype and SHA-256 and the candidate verified the hash at load; the kernel-comparison spike's merged cells carry their reference's `payload_sha256` the same way (2026-11-27)

### Requirement: Numerics error is the per-row relative Frobenius error against the fp32 reference
The error metric SHALL be the per-row relative Frobenius error of each side against the fp32 reference, `||row − ref_row|| / (||ref_row|| + 1e-8)`, summarised as the median over rows, with the P50, P95, P99 and P100 quantiles of the per-row error recorded in the raw result for the baseline and the candidate alike. Absolute-error statistics MUST NOT be a pass criterion.

#### Scenario: Quantiles per cell
- **WHEN** a gate cell's raw object was written
- **THEN** it carried the per-row error quantiles and the median error for the baseline and for the candidate, beside the reference's content hash
- Proved by: the GEMM parity spike's committed projection batch-4 cell (measured 2026-11-27): it carries `rfe_row_quantiles_baseline`, `rfe_row_quantiles_candidate`, `rfe_median_baseline`, `rfe_median_candidate` and `ref_payload_sha256`

### Requirement: Numerics pass is twice the baseline error with no non-finite value
A candidate SHALL pass a shape only when its median per-row error is at most 2 × the baseline's on the same shape and inputs and its output holds no NaN or Inf; a missing reference or a single NaN or Inf MUST fail the shape. A baseline that misses the reference SHALL be recorded as a measurement problem, not a candidate failure.

#### Scenario: Identical rounding at the original pins
- **WHEN** the gate judged numerics on the twelve cells
- **THEN** candidate and baseline median errors were 0.001662 on every cell with zero non-finite values, so every cell passed
- Proved by: the GEMM parity spike's record (measured 2026-11-27), its numerics table: candidate and baseline median errors were 0.001662 on every cell (0.001661 on two) with zero non-finite values, so every cell passed

#### Scenario: The rule as the gate computes it
- **WHEN** a cell's numerics are judged
- **THEN** it passes when the candidate's `rfe_median` is at most 2.0 × the baseline's and `nonfinite_count` is 0
- Proved by: the GEMM parity spike's driver (2026-11-27), its merge step: a cell passes when the candidate's `rfe_median` is at most 2.0 × the baseline's and `nonfinite_count` is 0

### Requirement: Kernel comparisons outside the gate always run and record ratios only

Attention, conv1d, STFT and decode-shaped GEMM SHALL be compared with their
torch or MIOpen baselines whether or not the gate opens, recording ratios with
no threshold, and the verdict SHALL carry one line per kernel type. The gate's
timing and repetition discipline SHALL apply.

#### Scenario: Stem conv1d cases and decode shapes
- **WHEN** conv1d and decode-shaped GEMM are compared
- **THEN** conv1d covers the two stem cases (config.num_mel_bins → config.d_model, kernel 3, stride 1; config.d_model → config.d_model, kernel 3, stride 2), and the forty decode-shaped GEMM cells use M = tokens per sequence × batch over the four decoder shapes
- Proved by: the kernel-comparison spike's record (measured 2026-11-27 on the same box): the two stem conv1d cases at batch 8 and the forty decode-shaped GEMM cells over the four decoder shapes

#### Scenario: Four kernel types recorded at the original pins
- **WHEN** the kernel comparisons ran at the original pins
- **THEN** attention, conv1d, STFT and decode-shaped GEMM each recorded ratios with no threshold, and the verdict carried one line per type
- Proved by: the consolidated perf-gate verdict and the kernel-comparison spike's record (2026-11-27): attention, conv1d, STFT and decode-shaped GEMM each recorded a median ratio with no threshold — 0.80, 0.02, 0.89 and 0.73 — and the verdict carried one line per type

#### Scenario: Forty decode-shaped cells
- **WHEN** the decode-shaped GEMMs ran
- **THEN** forty cells covered tokens per sequence {1, 2, 4, 8, 16} × batch {1, 4} over the four decoder shapes
- Proved by: the kernel-comparison spike's record (measured 2026-11-27), its forty-row GEMM table: tokens per sequence {1, 2, 4, 8, 16} × batch {1, 4} over the four decoder shapes

### Requirement: Attention comparison records both strategies and takes the faster median

The attention comparison SHALL benchmark the `Unit` and the
`BlackboxAccelerated` strategies as separate variants on Q, K and V of shape
(batch, config.encoder_attention_heads, config.max_source_positions,
config.d_model / config.encoder_attention_heads) in bf16 without a mask, at
batch 4 and batch 16. The faster median SHALL be the candidate line; both
variants, the attention autotune key and the device plane size SHALL be
recorded, an unavailable variant with its error.

#### Scenario: One strategy launchable
- **WHEN** attention was compared at batch 4 and batch 16
- **THEN** `Unit` ran at 0.809 and 0.785 of torch SDPA, `BlackboxAccelerated` was recorded as unavailable with its error, and the plane size was 32
- Proved by: the kernel-comparison spike's record (measured 2026-11-27), its strategy-variant tables: `Unit` ran at 0.809 of torch SDPA at batch 4 and 0.785 at batch 16, `BlackboxAccelerated` was recorded as unavailable with its error ("Stage seq_q must divide problem seq_q"), the attention autotune key was recorded, and the device plane size was 32

### Requirement: STFT comparison takes a waveform in both window configurations
The STFT comparison SHALL take a raw waveform, never a mel spectrogram, in two configurations measured separately: the Whisper frontend (n_fft 400, hop 160, window 400, Hann, centred, 16 kHz, 480 000 samples) and the codec frontend (n_fft 1024, hop 256, window 1024, Hann, 24 kHz, 720 000 samples). Both sides SHALL run bf16; where `torch.stft` rejects it, the record SHALL state the fp32 fallback as a deviation.

#### Scenario: Codec configuration measured, Whisper configuration rejected
- **WHEN** the STFT cells ran
- **THEN** the codec cell ran fp32 on both sides at 0.890 of `torch.stft`, and the Whisper cell was recorded as an error, not backfilled
- Proved by: the kernel-comparison spike's record (measured 2026-11-27): the codec cell ran fp32 on both sides at 0.890 of `torch.stft` (15.3414 → 17.2408 ms median), and the Whisper cell was recorded as an error — the power-of-two assertion rejects `n_fft` 400 — not backfilled; the spike's declared deviations record the fp32 fallback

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
- Proved by: the CTranslate2 baseline service script (the measurement host's own tooling; the `measure` operation); `crates/colcheia-whisper/results/rtf.md`, "Protocol"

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
- Proved by: `crates/colcheia-whisper/src/bin/rtf.rs` (the `measure` operation); `crates/colcheia-whisper/results/rtf.md`, "Protocol"

### Requirement: Encoder-line decision is worth building below twice the baseline
The real-time factor SHALL be the elapsed seconds over the 30-second window. The encoder line has no hard gate: its real-time factor is recorded against the baseline measured in the same session. Below 1.0 is the aspirational floor; below 2 × the baseline is worth building; at or above 2 × the decision SHALL be ASSESS, with the bottlenecks surfaced and the plan re-planned before the backend is committed further.

#### Scenario: Above twice the baseline
- **WHEN** the encoder line measured 0.020740 against the baseline's 0.007304, 2.840× by medians
- **THEN** the decision was ASSESS and a performance lane preceded the decoder
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "RTF, batch 1"; the interleaved measurement runner (the measurement host's own tooling; `decision_rule`)

#### Scenario: Below twice the baseline
- **WHEN** the encoder line measured 0.010894 against the baseline's 0.007489, 1.455× by medians
- **THEN** the decision was worth building
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Stem as unfold + GEMM (autotune off)"

### Requirement: A consolidated verdict is written only after the raw records it cites exist
A performance programme SHALL end in one markdown verdict carrying one row per measurement — its status and key finding — and one decision: BUILD, RE-PLAN or ASSESS. The verdict SHALL be written only after every raw result object exists, and each row SHALL cite the raw files it summarises.

#### Scenario: Verdict rendered from the committed records
- **WHEN** the consolidated verdict was written at the original pins
- **THEN** it was rendered from the committed per-cell JSON and the gate summary, and each row cited them
- Proved by: the consolidated perf-gate verdict (2026-11-27): rendered by the evidence repository's generator from the committed per-cell results and the gate summary after every raw result object existed, each row citing them

### Requirement: Measurements run in throwaway containers with the candidate built inside the measuring container
Every baseline and candidate SHALL run in a throwaway container started through the host docker socket with the GPU devices passed through; a live service container MUST NOT host a measurement or be stopped, restarted or reconfigured. The candidate SHALL be built inside the ROCm container that measures it, with the image's HIP library directory on the loader path; any library fix is applied inside the throwaway container only.

#### Scenario: Throwaway containers per arm
- **WHEN** the encoder line ran
- **THEN** each arm started its own throwaway container, named for the run, and closed it afterwards
- Proved by: the interleaved measurement runner (the measurement host's own tooling; `CANDIDATE_NAME`, `BASELINE_NAME`, `Service`); `crates/colcheia-whisper/results/rtf.md`, "Protocol"

#### Scenario: Candidate built inside the measuring image
- **WHEN** the candidate binary was built
- **THEN** it was built as a release build with `--no-default-features` inside the pinned ROCm image
- Proved by: `crates/colcheia-whisper/README.md`, "Encoder-line RTF"
