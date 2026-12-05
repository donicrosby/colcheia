# Design: performance-gate

## Context

Colcheia builds its kernels on CubeCL and its model code on Burn. Before any
engine code, one question had to be answered on the real hardware: are the
CubeCL HIP kernels fast enough on the Strix Halo (gfx1151) to build a speech
inference engine on them. The answer is a gate on bf16 GEMM against rocBLAS,
a measurement protocol every later performance comparison follows, and two
lines measured against CTranslate2: the Whisper encoder line and the decoder
line.

The protocol was written as prose (`spec/perf-gate.md`, version 1.0 of
2026-11-27, amended on 2026-12-01, its consolidated entry filled on
2026-12-03 and two addenda added on 2026-12-04). This change moves it into
the OpenSpec store. The binding rules and their scenarios live in the delta
`openspec/changes/performance-gate/specs/performance-gate/spec.md`; this
document carries the facts with their sources, the decisions with their
reasons, every measured record with the conditions it was taken under and what
it decided, the history, the risks and the known gaps.

Where the evidence lives:

- The gate and the kernel comparisons were run in the evidence repository
  (`colcheia-spikes`, at the commit named in `README.md`). This repository's
  documents cite it as `spikes/<rest>`; at that commit the directories sit at
  the repository root, so `spikes/001-gemm-parity/results/gate.json` is
  `001-gemm-parity/results/gate.json` there.
- The encoder-line and decoder-line records are markdown under
  `crates/colcheia-whisper/results/` (`rtf.md` for every figure quoted below,
  `conformance.md` for the numerics). Their raw per-rep captures are
  regenerable, live under `results/raw/` and are not committed.
- The roadmap re-plan the first gate closing forced is `notes/roadmap-replan.md`.

Claims about external behaviour are marked VERIFIED (source named, read at a
tag or commit) or ASSUMED (needs a run to confirm). Figures are quoted exactly
as the records carry them, with their conditions.

## Facts

### The model's shapes

Every shape derives from `openai/whisper-large-v3-turbo` `config.json`, read at
Hugging Face commit `f1baaf0c070fd03fc67d773bebeff75023422b6d` (2024-10-01).
VERIFIED, read 2026-11-27:

| Field | Value |
|---|---|
| `d_model` | 1280 |
| `encoder_attention_heads` | 20 |
| `encoder_ffn_dim` | 5120 |
| `encoder_layers` | 32 |
| `decoder_attention_heads` | 20 |
| `decoder_ffn_dim` | 5120 |
| `decoder_layers` | 4 |
| `max_source_positions` | 1500 |
| `num_mel_bins` | 128 |
| `torch_dtype` | `"float32"` (VERIFIED at the pinned commit, 2026-11-27) |
| `attention_dropout` | 0.0 |
| `dropout` | 0.0 |
| `activation_function` | `"gelu"` |

The encoder is a pre-LN transformer. Per block, the critical sub-layers are
(VERIFIED, Hugging Face `transformers` `src/transformers/models/whisper/modeling_whisper.py`,
class `WhisperEncoderLayer`, read on the main branch on 2026-11-27, not at a
tag):

- Self-attention Q projection: `Linear(d_model, d_model)`, weight `(1280, 1280)`, bias `(1280,)`.
- Self-attention K projection: weight `(1280, 1280)`, no bias.
- Self-attention V projection: weight `(1280, 1280)`, bias `(1280,)`.
- Self-attention output projection: weight `(1280, 1280)`, bias `(1280,)`.
- MLP fc1 (up): `Linear(d_model, encoder_ffn_dim)`, weight `(5120, 1280)`, bias `(5120,)`.
- MLP fc2 (down): `Linear(encoder_ffn_dim, d_model)`, weight `(1280, 5120)`, bias `(1280,)`.

The stem has two conv1d layers (same source, class `WhisperEncoder`): conv1
`Conv1d(128, 1280, kernel_size=3, stride=1, padding=1)` then GELU, and conv2
`Conv1d(1280, 1280, kernel_size=3, stride=2, padding=1)` then GELU. The mel
spectrogram is `(batch, 128, 3000)`; conv2 halves the time axis to 1500
positions. The head dimension is `d_model / encoder_attention_heads = 1280 / 20
= 64`. The decoder is a 4-layer cross-attention transformer with the same
weight dimensions; it runs one token at a time, so its GEMMs have a small M.

The gate's GEMM shapes, all `C = A × B` in bf16 with M = batch × 1500:

| Shape | A (M×K) | B (K×N) | C (M×N) | GFLOPs, batch 1 | GFLOPs, batch 4 | GFLOPs, batch 8 | GFLOPs, batch 16 |
|---|---|---|---|---|---|---|---|
| Projection (Q, K, V, output) | M×1280 | 1280×1280 | M×1280 | 4.915 | 19.661 | 39.322 | 78.643 |
| MLP up (fc1) | M×1280 | 1280×5120 | M×5120 | 19.661 | 78.643 | 157.286 | 314.573 |
| MLP down (fc2) | M×5120 | 5120×1280 | M×1280 | 19.661 | 78.643 | 157.286 | 314.573 |

FLOPs per GEMM are `2 × M × K × N`. The 5120-wide hidden activations are the K
dimension of the down projection. The Q projection weight is stored as
`(1280, 1280)`; the GEMM call is `torch.matmul(x, weight.T)`, equivalently
`F.linear(x, weight)`. The evidence repository's gate records carry these
three shapes in this order, projection, MLP up, MLP down.

### Stack pins at each measurement

The gate and the kernel comparisons (2026-11-27) ran on the original pins:

- Gate candidate: `cubecl = { version = "0.11.4", features = ["hip"] }`,
  `cubek = { version = "0.3.1", features = ["matmul"] }`; `cubecl-hip 0.11.4`
  pulls `cubecl-hip-sys` ≥ 7.14.6085002 (resolved from `^7.14.6085001`;
  VERIFIED, the `cubecl-hip` 0.11.4 dependency list on crates.io).
- Encoder candidate as the prose first wrote it: `burn 0.22.1`,
  `burn-cubecl = { version = "0.22.1", features = ["hip"] }`,
  `cubek = { version = "0.3.1", features = ["matmul", "attention", "convolution", "reduce"] }`,
  `burn-signal 0.22.1`. `burn 0.22.1` has no backend features and backend
  selection lives on the backend crates; `burn = { features = ["cubecl-hip"] }`
  does not exist (VERIFIED, crates.io sparse index, 2026-11-27). The kernel
  parity run added what `Device::rocm` and the FFT kernels need:
  `burn = { features = ["rocm", "signal"] }`, `burn-cubecl = { features = ["hip", "fft"] }`,
  `burn-signal = { features = ["rocm"] }` (recorded deviation).
- Rust 1.98.1 (`rust-toolchain.toml`).

The encoder line and the re-gate (from 2026-12-01) ran on the bumped pins
named in `AGENTS.md`, with the dependency block of
`spikes/013-pin-bump/harness/Cargo.toml`:

- burn `0.23.0-pre.3` at `b4c723732f2819c5952df1a54b9f587b6a3e477a`
  (`features = ["rocm", "signal"]`), `burn-cubecl` at the same rev
  (`features = ["hip", "fft"]`), `burn-signal` at the same rev
  (`features = ["rocm"]`).
- cubecl `0.12.0-pre.2` at `1f933c32852973c052e2eac3ae08eb62235aa725` and
  cubek `0.4.0-pre.2` at `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`. VERIFIED
  at those revs: burn's workspace pins both, cubek pins the same cubecl, and
  the harness lock resolves exactly one cubecl and one cubek.

### Containers and libraries

- ROCm image for the torch baselines and the Rust candidates:
  `ghcr.io/beecave-homelab/insanely-fast-whisper-rocm:main`, running
  `torch 2.10.0+rocm7.13.0a20260513` and `HIP 7.13.26183` (VERIFIED, docker
  ps and inspect on the live container, 2026-11-27). The encoder-line record
  pins it by digest `sha256:f1c38750…b3f697`. It carries the HIP 7.13 runtime
  under its `core-7.13/lib` directory as unversioned `libamdhip64.so` and
  `libhiprtc.so` beside the `.so.7` files (VERIFIED, docker exec in the live
  image, 2026-11-27); that directory is not in `ldconfig` and the image leaves
  `LD_LIBRARY_PATH` empty, so the export is required, and the symlink step the
  prose describes is a no-op in this image.
- CTranslate2 image for the encoder-line baseline:
  `ghcr.io/donicrosby/speakeasy:rocm`. VERIFIED: it ships CTranslate2 4.8.2
  built from source against ROCm 10.1 (its `Dockerfile.rocm`, lines 75–90,
  read 2026-11-27), and its venv holds `torch 2.14.0+rocm10.1.0` whose
  `import torch` succeeds with `torch.cuda.is_available() == True` (the
  system `python3` has no torch). The record names faster-whisper 1.2.1 and
  HIP 7.16.26385. The models volume `speakeasy_speakeasy_models` is mounted
  at `/models` and is mounted read-only into the throwaway container
  (VERIFIED, docker inspect, 2026-11-27).
- The device is one Strix Halo (gfx1151) behind one kernel driver. Baseline and
  candidate in different containers compare only because they share that
  driver and that GPU; every record names both userspace stacks.
- Containers are started through the host docker socket with
  `--device /dev/kfd --device /dev/dri` and run with `--rm`; a writable results
  directory is mounted, because anything written to the container filesystem
  is lost.

HIP library loading. `cubecl-hip-sys` loads HIP at runtime through
`libloading`; on Linux `library_names()` probes `lib{name}.so`,
`lib{name}.so.1` and `lib{name}.so.0` for `amdhip64` and `hiprtc`, never
`.so.7` (VERIFIED, `cubecl-hip-sys/src/dynamic.rs` at tag
`v7.14.6085002`). A container whose HIP libraries are versioned only makes
`is_available()` return false, silently, as "no devices". Partial copies of
the ROCm `lib` directory fail on transitive dependencies (notably
`librocm_kpack`), so the whole directory must be present and on the loader
path.

HIP version selection at build. VERIFIED at `v7.14.6085002`
(`crates/cubecl-hip-sys/src/hipconfig.rs` lines 6–7, `build.rs` lines 34–64):
the override `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE` is validated and used
first; then `hipconfig --version`, whose patch is parsed and set without
validation; then `CUBECL_HIP_SYS_HIP_VERSION_DEFAULT`, validated; then the
latest `hip_*` cargo feature with a warning. The image's HIP 7.13 reports
patch `26183`, which is not in the supported set `{41134, 42131, 42133, 42134,
43482, 43483, 43484, 51831, 52802, 53211, 60850}`, so the hipconfig path would
set feature `26183` and break the build silently. The workflow is to set
`CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850`, the highest supported patch, and
to verify the probe; a `hip_*` cargo feature is never set by hand, because
`set_hip_feature` panics on that path. The re-gate built this way and its
candidate reported `cubecl_hip_sys_version` 7.14.6085002 (record).

### Entry points and limits read at a tag or commit

- `faster-whisper` at commit `bced5f04c09967b91ced5d2d605e4c9853b2479e`,
  `faster_whisper/transcribe.py` line 819:
  `def encode(self, features: np.ndarray) -> ctranslate2.StorageView`. It adds
  the batch dimension itself through `np.expand_dims(features, 0)` (line 826),
  so the caller passes a `(128, 3000)` float32 mel, never a pre-batched
  `(1, 128, 3000)` array (VERIFIED).
- `cubek-attention 0.3.1`: `launch_attention(client, query, key, value, mask,
  out, global_dtypes, strategy, attention_options)` with `Routine`,
  `BlueprintStrategy`, `Strategy`, `TensorArgs` and `AttentionAutotuneKey`
  importable from its `forward` modules (VERIFIED, docs.rs, 2026-11-27). The
  `Unit` routine needs a device plane size of at least 2
  (`AttentionAvailabilityError::PlaneOpsUnavailable` below it); the measured
  plane size is 32.
- `burn-signal 0.22.1`: `stft(signal, window, StftOptions { n_fft, hop_length,
  win_length, center, onesided })` returning `[..., n_frames, n_freqs, 2]`;
  there is no `pad_mode` field (VERIFIED, docs.rs). It asserts a power-of-two
  `n_fft` (`src/functions/stft.rs:46`), so Whisper's 400 panics at runtime
  (VERIFIED by the recorded panic). With `center=True`, 480 000 samples yield
  3001 frames, not 3000; torch and burn agree, and the comparison is
  like-for-like.
- `burn-cubecl 0.22.1`: `kernel::conv::conv_forward` with a `ConvStrategy`
  (VERIFIED, module structure); the conv path runs `ConvStrategy::Autotune`
  (`src/ops/module.rs:22`). Its matmul op calls the same
  `cubek-matmul::launch::launch_ref` the gate candidate calls
  (`src/kernel/matmul/base.rs:202`; VERIFIED by the parity run).
- `cubek-matmul 0.3.1` exposes `tune_key::MatmulAutotuneKey` (VERIFIED) but has
  no autotuner of its own: the autotune on first launch comes from
  `burn-cubecl`. The prose's statement that "cubek matmul autotunes on first
  launch" is ASSUMED and was corrected by the gate record, whose harness
  autotunes over the strategies available on the device and records the winner
  under `kernel_config_candidate`.
- gfx1151 has WMMA but no async barrier instructions (VERIFIED by the runs):
  every cubek `async`/`specialized` strategy is rejected with "Async barrier
  instructions are not available on the current device", `SimpleUnit` exceeds
  the 64 KiB shared-memory budget, and `BlackboxAccelerated` attention with
  `{ num_planes: 1, seq_q: 1, seq_kv: 1 }` fails with "Stage seq_q must divide
  problem seq_q" at batch 4 and 16.
- `torch.matmul` on HIP rocm 7.13 dispatching to rocBLAS through
  hipBLASLt or MIOpen heuristics is ASSUMED; it was not confirmed with
  `TORCH_BLAS_PREFER_HIPBLASLT=1` and a profiler, and the re-gate took
  rocBLAS as `torch.matmul` on the `hip` device without a separate hipBLASLt
  path.
- `torch.stft` returns a complex dtype only for float32 and float64, so the
  STFT cells run fp32 on both sides (recorded deviation).
- `AttentionAutotuneKey` stores anchored values: `seq_q` and `seq_kv` are
  bucketed up from 1500 to 2048, so the key in a record is the anchor, not
  the literal shape (record).
- `model.encoder.embed_positions.weight`, size 1500×1280, is present in the
  safetensors header at the pinned commit (VERIFIED, 2026-11-27). It is
  initialised from sinusoids in the Hugging Face source and then trained, so
  the checkpoint value is loaded, never recomputed; sinusoids are only the
  initialisation fallback if the tensor were absent.

### Code in this repository that runs the protocol

- `crates/colcheia-whisper/src/bin/rtf.rs` (`whisper-rtf`): the candidate
  side of the encoder line and the decoder line. It serves `warmup` (ten
  calls), `measure` (one forward between `client.sync()` calls, read with
  `Instant::now()`), `breakdown` (an observer-bracketed instrumented run),
  the decode line and a launch count through the runtime's execution observer.
- `crates/colcheia-whisper/scripts/run_rtf_measurement.py`: the host runner.
  It starts one throwaway candidate container and one throwaway baseline
  container per run, interleaves the arms (candidate, baseline, candidate,
  baseline …), takes a co-tenant snapshot before every timed call and refuses
  to time while a GPU-device-holding co-tenant other than the arm's own is
  above 10 % CPU, applies the memory watchdog, and writes `raw.jsonl` plus a
  summary under `results/raw/rtf-host/`. It computes the ratio of medians and
  the decision: below 2.0× is "worth building", otherwise ASSESS.
- `crates/colcheia-whisper/scripts/rtf_baseline.py`: the CTranslate2 service
  in the speakeasy image, `compute_type="float16"`, `encode()` for the encoder
  line and `Whisper.generate` with `beam_size=1` for the decoder line.
- `crates/colcheia-whisper/scripts/pretune.py` and
  `scripts/autotune_characterization.py`: the bounded autotune-on warm-up and
  its characterisation; `scripts/whisper_memory_probe.py`: the RSS and GTT
  watchdog; `scripts/run_conform_decoder_greedy_pair.py`: the cold-versus-warm
  cache pair for the greedy decode.
- `crates/colcheia-whisper/src/encoder/stem.rs`: the stem as an F32 unfold plus
  one matmul per convolution, the construction the second encoder-line record
  measured (the design and its VERIFIED line in the encoder backfill's `design.md`).
- The gate arithmetic itself is computed by the evidence repository's harness
  (`spikes/001-gemm-parity/run_spike.py`); nothing in this repository computes
  the GEMM gate.

## Decisions

**A hard gate before engine code.** The gate is CubeCL HIP bf16 GEMM at or
above 75 percent of rocBLAS TFLOPS on the encoder GEMM shapes at batch 4 and
batch 16, taking the minimum over shapes of the median ratios. Reason
(`README.md`): if the kernels do not clear it, the speech-to-text story is
portability, streaming and no-Python rather than throughput, and the roadmap
is re-planned before a line of engine code is written. Below the line the
encoder line does not run; the kernel comparisons always run, so the record
is complete whichever way the gate goes.

**The worst shape decides, at both batches.** A stack that wins one shape and
loses another does not pass. The roadmap re-plan later judged batch 16
informational for a first release, with batch 4 as the throughput target
(`notes/roadmap-replan.md`, the batch-16 decision and its reversal
condition); the gate's definition keeps both batches.

**Ratio of medians, pinned.** "Minimum over shapes of median ratios" is
implemented as the ratio of median candidate TFLOPS to median baseline TFLOPS
per shape. With five repetitions of one fixed shape this equals the median of
the per-repetition ratios up to measurement noise, and the protocol pins the
ratio-of-medians reading so no run has to choose.

**Numerics is a conjunct of the gate.** A shape that fails numerics is never
dropped from the minimum and a numerics failure overrides passing ratios: the
engine cannot be built on wrong math. The judgement is baseline-relative
because the rocBLAS bf16 baseline embodies the achievable error on this
hardware — a correct CubeCL kernel lands near it, while a wrong kernel
(transposed operands, wrong accumulation, bad tiling) blows past 2×. The fp16
encoder line uses the same rule against the same fp32 reference on both sides.

**Per-row relative error, never absolute error.** With randn inputs and
K = 5120 the outputs have magnitude ≈ 72, and bf16's eight-bit mantissa puts
the absolute rounding error of a correct kernel around 0.1–1.0 on the largest
elements, so any absolute-error bar tight enough to catch wrong kernels also
fails correct ones. Quantiles of the per-row error (P50, P95, P99, P100) go to
the raw JSON; absolute-error statistics may be reported beside them but are
not a pass criterion.

**One timing method on both sides.** Wall clock around one call, bracketed by
a synchronisation barrier, on the baseline (`torch.cuda.synchronize()` around
`torch.matmul` or `encode()`) and on the candidate (`client.sync()` around the
launch). GPU events on one side and the wall clock on the other are not
comparable, and the wall clock keeps the launch overhead inside the
measurement on both sides, which the decode-shaped regime needs. CubeCL's
`Benchmark` helper (present at 0.11.4, VERIFIED on docs.rs) is an acceptable
replacement only if it is used on every candidate shape.

**Ten untimed warm-up calls, then five timed repetitions.** rocBLAS and
hipBLASLt autotune on the first call, and the candidate's first call triggers
autotune and compilation; ten calls settle both, the same count on both sides,
and no parameter is reset between repetitions. Min and median are reported,
never a single run, and the warm-up counts in neither.

**The encoder line is judged on a real-time factor over a 30-second window.**
RTF is elapsed seconds divided by 30.0 (a 30-second window processed in 0.5
seconds has RTF 0.0167). There is no hard gate: RTF below 1.0 is the
aspirational floor, below 2 × the baseline is "worth building", and at or
above 2 × the decision is ASSESS, which surfaces the bottlenecks and re-plans
before the backend is committed further. A closed gate is RE-PLAN.

**The baseline is CTranslate2's encoder-only forward, the candidate the
checkpoint-built Burn encoder.** What is timed on the baseline is the full
encoder forward (conv1 → conv2 → positional embed → 32 pre-LN blocks → final
layer norm) from the `encode()` call to its return, with the NumPy copy in,
the forward and the copy back all inside; mel extraction from raw audio is
outside the window. The candidate is timed from `module.forward(input)` to
its return with `client.sync()` before and after.

**Amendment of 2026-12-01: the encoder line runs at the bumped pins in F16.**
The re-run uses the pins from the pin bump, not the original pins. The
candidate dtype is F16, the checkpoint's own dtype; bf16 is named as a
comparison arm. The encoder takes `(batch, 128, 3000)` and returns
`(batch, 1500, 1280)`. The CTranslate2 baseline is unchanged: the same image
and `compute_type="float16"`.

**The same image serves baseline and candidate.** The ROCm image provides the
HIP runtime CubeCL needs at runtime, and two throwaway containers from one
image behind one driver on one GPU are comparable. A live service container is
never used, stopped, restarted or reconfigured; the models volume is mounted
read-only; the HIP library fix, where a container needs it, is applied inside
the throwaway container only.

**The candidate is built inside the container that measures it.** A binary
built in the sandbox must then run against the container's glibc, and nothing
in the protocol checks that ABI assumption. The worktree is bind-mounted with
persistent cargo-registry and target volumes, never the shared checkout. The
fallback, only if the in-container build is impossible, is to build in the
sandbox and copy the binary in after verifying that `rustc --version` runs
inside the container against the bind-mounted toolchain; the sandbox's Rust
1.98.1 being ABI-compatible with the container's libc is an ASSUMED property
to be checked explicitly, and if it fails, Rust 1.98.1 is installed in the
container at startup.

**What is committed.** The evidence repository commits one JSON object per
shape × batch and the gate summary next to each spike's code, and generates
the consolidated verdict from them. The fp32 reference payloads are not
committed (about 2 GB for the gate, about 1.6 GB for the kernel comparisons);
a manifest records each file's shape, dtype and SHA-256, and the candidate
verifies the hash at load. In this repository the markdown record under
`crates/colcheia-whisper/results/` is the committed artefact and the raw
per-rep JSON under `results/raw/` is ignored.

The raw object per shape × batch carries the measurement's name, shape and
batch; M, K and N; both dtypes; `co_tenants_before` and `co_tenants_after`;
both container strings with their versions; the candidate's kernel
configuration; `warm_up_iters`, `reps`, `timing_unit` and `timing_method`; the
per-repetition, min and median times of both sides; the per-repetition TFLOPS
of both sides; `ratio_median`; the per-row error quantiles and medians of both
sides; `numerics_pass`; and the reference's content hash (the committed
`spikes/001-gemm-parity/results/S1_b4.json` is the shape of it). Results are
tabulated per cell with shape, batch, baseline min and median, candidate min
and median, the ratio of medians and the numerics verdict. Each evidence
directory ends with a README carrying its verdict, VALIDATED, PARTIAL or
INVALIDATED, the convention of the evidence repository.

**The quiet-window predicate, as the encoder-line record settled it.** The
driver's `gpu_busy_percent` is not a quiet signal on this box: it reads 100
for any resident HIP context while the clock idles and drops to 0 only when
the process exits (measured: a candidate container idle at 0.55 % CPU held it
at 100 %). It is recorded per repetition and never gated on. The gate is: no
GPU-device-holding container other than the arm's own above 10 % CPU, and no
other bench or build running.

## Measurements and what each decided

Every figure below is min and median over five timed repetitions after a
ten-call warm-up, taken on the Strix Halo (gfx1151) behind one kernel driver,
with the GPU shared with live services. Each record carries its own co-tenant
snapshot; the ranges quoted here are the record's.

### GEMM gate at the original pins: GATE CLOSED, decision RE-PLAN (2026-11-27)

Conditions. bf16 on both sides. Baseline: `torch.matmul` in a throwaway
container from the ROCm image (`torch 2.10.0+rocm7.13.0a20260513`,
`HIP 7.13.26183`). Candidate: `cubecl 0.11.4, cubek 0.3.1, Rust 1.98.1` in a
second throwaway container from the same image, `cubek-matmul` `launch_ref`
on a CubeCL HIP client, release build, autotuned over the strategies available
on the device; `ml_double_tilewise_cmma` won all twelve cells and beat
`Strategy::Auto` (`SimpleCyclicCmma`) by 20–25 % on every cell. Wall clock
between synchronisation barriers on both sides. Co-tenants were live: the
resident LLM server went from 36.91 % CPU at the start of the sweep to 88.88 %
at the end, GTT sat at about 8.4 GB for the early cells and about 20 GB with
GPU busy up to 8 % from the MLP-up cells on. Record: `spikes/001-gemm-parity/RESULTS.md`.

| Shape | Batch | Baseline min (ms) | Baseline median (ms) | Candidate min (ms) | Candidate median (ms) | Ratio median | Numerics |
|---|---|---|---|---|---|---|---|
| Projection | 1 | 0.180 | 0.200 | 0.180 | 0.192 | 1.044 | PASS |
| Projection | 4 | 0.727 | 0.739 | 0.916 | 0.917 | 0.806 | PASS |
| Projection | 8 | 1.431 | 1.475 | 1.805 | 1.938 | 0.761 | PASS |
| Projection | 16 | 2.580 | 2.643 | 3.626 | 3.757 | 0.704 | PASS |
| MLP up | 1 | 0.620 | 0.726 | 0.902 | 0.917 | 0.792 | PASS |
| MLP up | 4 | 2.146 | 2.408 | 3.015 | 3.072 | 0.784 | PASS |
| MLP up | 8 | 5.003 | 5.191 | 6.654 | 6.687 | 0.776 | PASS |
| MLP up | 16 | 9.307 | 9.510 | 13.283 | 13.387 | 0.710 | PASS |
| MLP down | 1 | 0.715 | 0.721 | 0.907 | 0.916 | 0.787 | PASS |
| MLP down | 4 | 3.150 | 3.228 | 3.540 | 3.586 | 0.900 | PASS |
| MLP down | 8 | 6.974 | 7.225 | 7.192 | 7.235 | 0.999 | PASS |
| MLP down | 16 | 14.734 | 15.088 | 13.840 | 13.963 | 1.081 | PASS |

Gate: `min_ratio_b4 = 0.784` (MLP up), `min_ratio_b16 = 0.704` (projection),
numerics PASS on every gated shape (candidate and baseline median per-row
error 0.001662 on every cell, 0.001661 on two, zero non-finite values). Below
0.75 at batch 16, so GATE CLOSED. Repeat runs: a busier window gave 0.723 at
batch 4 and 0.769 at batch 16, closed as well; a heavily contended repeat was
excluded as contaminated (a projection batch-16 candidate median of about
29 ms against about 3.5 ms in the quiet window, `gpu_busy_percent` 100 with
about 51 GB of GTT in use). The batch-16 shortfall on the projection and
MLP-up shapes is systematic, a consistent ~1.40–1.43× the baseline time by
both the median and the min-of-reps statistic; the deep-K MLP-down shape is
competitive to better than rocBLAS (0.787, 0.900, 0.999, 1.081 at batch 1, 4,
8, 16). Host-side launch cost inside `launch_ref` is ~7–20 µs per call,
negligible against the 0.7–15 ms GEMMs. Record:
`spikes/001-gemm-parity/results/gate.json`.

What it decided. The encoder line did not run. The consolidated verdict was
RE-PLAN (`spikes/perf-gate-results.md`), and `notes/roadmap-replan.md`
re-planned the roadmap before engine code: fix the AMD lowering upstream and
re-measure, keep an owned kernel as the fallback and a vendor-library route as
the hard reversal; replace the convolution stem; give the Whisper frontend a
different STFT; treat batch 16 as informational for a first release.

### Kernel comparisons outside the gate: COMPLETED, verdict PARTIAL (2026-11-27)

Conditions. The same ROCm image and the same two-container discipline;
candidate `burn 0.22.1` + `burn-cubecl 0.22.1 [hip]` + `burn-signal 0.22.1` +
`cubecl 0.11.4 [hip]` + `cubek 0.3.1`, release build. bf16 except the STFT
cells, which ran fp32 on both sides. Attention: Q, K, V `(batch, 20, 1500, 64)`
bf16, no mask, both strategies as separate variants. Conv1d: the two stem
cases at batch 8. STFT: waveform input, 16 × 480 000 samples at 16 kHz
(Whisper configuration) and 16 × 720 000 samples at 24 kHz (codec
configuration). Decode-shaped GEMM: four decoder shapes over tokens {1, 2, 4,
8, 16} × batch {1, 4}. The representative snapshot shows `gpu_busy_percent`
98 with one co-tenant at 102.27 % CPU, VRAM 203 894 784 bytes, GTT
31 546 966 016 bytes. Record: `spikes/002-attention-conv-stft-parity/RESULTS.md`.

| Kernel | Cells | Min ratio | Median ratio | Numerics | Note |
|---|---|---|---|---|---|
| Attention (`Unit`) | 2 | 0.785 | 0.797 | PASS | 0.809 at batch 4 (59.4599 → 73.5163 ms median), 0.785 at batch 16 (236.6286 → 301.5978 ms) |
| Conv1d | 4 | 0.002 | 0.020 | PASS | conv1 bf16 0.014, conv1 f32 0.055, conv2 bf16 0.002, conv2 f32 0.025: 0.2–5.5 % of MIOpen |
| STFT (codec configuration) | 1 | 0.890 | 0.890 | PASS | 15.3414 → 17.2408 ms median |
| STFT (Whisper configuration) | 1 | error | error | FAIL | `n_fft` 400 panics: power-of-two assertion |
| Decode-shaped GEMM | 40 | 0.058 | 0.727 | PASS | launch-overhead regime, spread 0.06–67.9 across cells |

`BlackboxAccelerated` was recorded as unavailable at both batches with its
error; the plane size was 32; `AttentionAutotuneKey` recorded `seq_q` and
`seq_kv` 2048, the anchor of 1500. Seven decode-shaped cells have a median
over min above 3× on one side and were recorded as measured, not re-run to a
quiet window. The conv1d winner inside Burn's autotune was not instrumented;
the attribution to the unavailable accelerated implicit-GEMM routines is
ASSUMED.

What it decided. Attention is usable; the convolution stem must be replaced
before encoder work (the largest single finding of the whole programme); the
STFT serves the codec frontend only; the decode-shaped GEMMs need no dedicated
kernel. The consolidated verdict carries one line per kernel type
(`spikes/perf-gate-results.md`).

### GEMM gate at the bumped pins: GATE OPEN (2026-12-01)

Conditions. burn `b4c723732`, cubecl `1f933c3285`, cubek `736edc96064`; the
Burn matmul op on the `hip` device, bf16, tuner decision read from
`CUBECL_DEBUG_LOG`; the same ROCm image (`torch 2.10.0+rocm7.13.0a20260513`,
`HIP 7.13.26183`), both sides in the same container window; candidate
`cubecl_hip_sys_version` 7.14.6085002 with the override `60850` at build;
Rust 1.98.1; ten warm-ups after the tuning call, five repetitions, host wall
time around one synchronised launch. Co-tenants: the image-generation server
held 10.96 GiB before and 1.97 GiB after, the CTranslate2 server 1.72 → 1.71
GiB, the resident LLM server 3.01 GiB → 331 MiB; `mem_info_vram_used`
423 739 392 → 226 566 144 bytes, `mem_info_gtt_used` 17 598 988 288 →
7 109 533 696 bytes, `gpu_busy_percent` 0 at both snapshots. Record:
`spikes/013-pin-bump/README.md`.

| Shape | Batch | Burn min / median (ms) | rocBLAS min / median (ms) | Ratio of medians | Ratio of minima |
|---|---|---|---|---|---|
| Projection | 4 | 0.710 / 0.734 | 0.670 / 0.691 | 0.941 | 0.944 |
| MLP up | 4 | 2.606 / 2.655 | 1.970 / 2.398 | 0.903 | 0.756 |
| MLP down | 4 | 2.399 / 2.491 | 2.864 / 2.962 | 1.189 | 1.194 |
| Projection | 16 | 2.738 / 2.786 | 2.377 / 2.514 | 0.903 | 0.868 |
| MLP up | 16 | 8.981 / 9.005 | 8.570 / 8.862 | 0.984 | 0.954 |
| MLP down | 16 | 9.540 / 9.819 | 15.445 / 15.783 | 1.607 | 1.619 |

Minimum ratio 0.903 at batch 4 (MLP up) and 0.903 at batch 16 (projection);
on the stricter ratio of minima the closest cell is 0.756. Numerics 21/21
cases pass with zero non-finite outputs (the twelve GEMM cells at 1.662e-03
against 1.662e-03, plus attention, conv1d, STFT and the padded STFT at the
old tolerances). Every gate cell decided for the tile-DSL staged matmul
(`cube-staged-matmul units=4x4x1 planes=2x4`, three cells with
`cubes=m-strips-4`). `results/aggregated.json` carries `gate.open = true`.

What it decided. The gate opened; the three revs became the project pins
(`AGENTS.md`); the encoder line could run. For context the record sets the
same twelve-cell grid at the previously pinned stack against it: it closed
the gate at 0.784 / 0.704.

### Encoder line with the stock convolution stem: decision ASSESS (2026-12-03)

Conditions. Candidate: `whisper-rtf` built `--release --no-default-features`
(autotune off) from the ROCm image pinned by digest, torch
`2.10.0+rocm7.13.0a20260513`, HIP `7.13.26183`; F16; the stem on Burn's stock
`conv1d`. Baseline: `WhisperModel.encode` in a throwaway container from the
speakeasy ROCm image (CTranslate2 4.8.2, faster-whisper 1.2.1, torch
`2.14.0+rocm10.1.0`, HIP `7.16.26385`), `compute_type="float16"`, the
`mobiuslabsgmbh/faster-whisper-large-v3-turbo` snapshot, models volume
read-only. One interleaved session, both arms on the same committed mel
(`golden/mel_input_f16.npy`), ten-call warm-up per arm, five timed
repetitions, `client.sync()` and `torch.cuda.synchronize()` brackets, a
co-tenant snapshot on every repetition, the quiet-window predicate passing on
all of them. Memory: a 12 GiB cgroup at batch 1 with a 3 GiB RSS / 6 GiB
GTT-delta watchdog, a 36 GiB cgroup with 34 GiB RSS / 32 GiB GTT budgets at
batch 16, no watchdog abort. Device clock 2882–2900 MHz at batch 1 and
2884–2897 MHz at batch 16; `mem_info_gtt_used` 13 262 794 752 bytes at batch 1
and 9 373 519 872 bytes at batch 16; `mem_info_vram_used` 259 203 072 and
255 463 424 bytes; host `MemAvailable` 101.2–101.5 GB and 100.9–101.0 GB.
Record: `crates/colcheia-whisper/results/rtf.md`, "RTF, batch 1" and "RTF,
batch 16".

| Arm | Batch | Min (s) | Median (s) | RTF (median) = median / 30 |
|---|---|---|---|---|
| Burn encoder, autotune off, F16, stock stem | 1 | 0.614467 | 0.622206 | 0.020740 |
| CTranslate2 4.8.2, float16 | 1 | 0.217995 | 0.219122 | 0.007304 |
| Burn encoder, autotune off, F16, stock stem | 16 | 9.355627 | 9.368637 | 0.312288 |
| CTranslate2 4.8.2, float16 | 16 | not measured | not measured | not measured |

Ratio 2.840× by medians (2.819× by minima). Per window, batch 16 costs
0.585540 s against batch 1's 0.622206 s, 0.941×, a 5.9 % batching gain. The
batch-16 baseline is not measured because `WhisperModel.encode` accepts one
unbatched `(128, 3000)` mel and adds batch size 1 itself. The instrumented
breakdown at batch 1 (instrumented total 0.625925 s median, 0.6 % sync
overhead): stem plus positional embedding 0.305493 s (48.80 % of the forward,
1.018 % of the 30 s window), block loop 0.319931 s (51.11 %, 1.066 %), final
layer norm 0.000359 s; block 0 attention 0.008801 s (82.0 % of the sampled
block), MLP 0.001934 s (18.0 %). At batch 16 (instrumented total 9.374683 s):
stem 4.389749 s (46.83 %, 14.63 %), block loop 4.988264 s (53.21 %, 16.63 %),
final layer norm 0.008856 s; block 0 attention 0.122374 s (78.3 %), MLP
0.033943 s (21.7 %).

What it decided. Above 2×: ASSESS. The consolidated entry in the prose was
filled with this record; a performance lane was ordered ahead of the decoder
because the stem sat at about half the forward, which crossed the stem
materiality line of 1.0 % of the 30-second window (300 ms) at batch 1 by
1.8 % and at batch 16 by a factor of 14.6 (`notes/roadmap-replan.md`).

### Encoder line with the stem as F32 unfold + GEMM: decision BUILD (2026-12-04)

Conditions. The same protocol, binary flags and session discipline as above,
after the stem moved from Burn's stock `conv1d` to an F32 unfold plus one
matmul per convolution: one interleaved session, ten-call warm-up per arm,
five timed repetitions with `client.sync()` before and after every forward,
the CTranslate2 baseline re-measured in the same session, a co-tenant
snapshot on every repetition, F16, autotune off, release build, the same two
images and versions. The quiet-window predicate passed on all ten batch-1 and
all five batch-16 repetitions; the device clock read 2725–2893 MHz at batch 1
and 2885–2897 MHz at batch 16; `mem_info_gtt_used` ranged 23 884 107 776 –
52 501 291 008 bytes at batch 1 (a co-tenant grew GTT between repetitions 4
and 5) and sat at 55 487 037 440 bytes at batch 16; `mem_info_vram_used`
328 441 856 – 499 458 048 bytes and 502 091 776 bytes; host `MemAvailable`
62.8–92.4 GB and 61.7–61.9 GB; host load average 4.47–5.49 and 7.30–8.12.
Peaks: batch 1, 1.646 GB process-tree RSS and 1.804 GB GTT delta under the
12 GiB cgroup; at batch 16 the integrated runner's per-rep RSS peak was
0.467 GB and the exact peak GTT delta is not measured. Record:
`crates/colcheia-whisper/results/rtf.md`, "Stem as unfold + GEMM (autotune
off)".

| Arm | Batch | Min (s) | Median (s) | RTF (median) = median / 30 |
|---|---|---|---|---|
| Burn encoder, autotune off, F16, stem as unfold + GEMM | 1 | 0.321252 | 0.326819 | 0.010894 |
| CTranslate2 4.8.2, float16 | 1 | 0.220058 | 0.224673 | 0.007489 |
| Burn encoder, autotune off, F16, stem as unfold + GEMM | 16 | 5.780469 | 5.813290 | 0.193776 |
| CTranslate2 4.8.2, float16 | 16 | not measured | not measured | not measured |

Ratio 1.455× by medians (1.460× by minima): 0.512× the previous record's
ratio, the new median 0.525× the previous candidate median. Batch 16 is 0.620×
the previous batch-16 median; per window it costs 0.363331 s against batch
1's 0.326819 s, 1.112×, an 11.2 % batching penalty, so the batching gain the
stock stem showed does not survive the stem's removal. The instrumented
breakdown (batch 1 instrumented total 0.348891 s median, 6.8 % sync
overhead): stem plus positional embedding 0.011649 s (3.34 % of the forward,
0.039 % of the 30 s window), block loop 0.336018 s (96.31 %, 1.120 %), final
layer norm 0.000380 s (0.11 %, 0.001 %); block 0 attention 0.008992 s (81.4 %
of the sampled block), MLP 0.002052 s (18.6 %). Batch 16 (instrumented total
7.427062 s median, 27.8 % overhead, spread 5.819770 s to 10.814936 s, so the
shares are what it is reported for): stem 0.293782 s (3.96 %, 0.979 %), block
loop 7.124782 s (95.93 %, 23.75 %), final layer norm 0.010186 s (0.14 %,
0.034 %); block 0 attention 0.156239 s (80.4 %), MLP 0.038201 s (19.6 %).

What it decided. Below 2×: BUILD (worth building) rather than ASSESS. The
bottleneck the earlier decision surfaced, the stem at about half the forward,
is closed; the block loop is now essentially the whole forward, and inside a
block the attention branch is about four fifths. Every attention figure in
both breakdowns is the composed fallback's: with the autotune feature off the
default attention strategy is `Fallback`, which materializes the scores, not
the fused tile-DSL routine (`openspec/specs/whisper-encoder/spec.md`, build attribution).

### Decoder line: decision ASSESS for the decoder (2026-12-04)

Conditions. The encoder-line protocol with the encoder forward and the
production `greedy_decode` loop timed apart, autotune off, F16, release
build, the same two images and versions, one interleaved session, five timed
repetitions after a ten-call warm-up, a co-tenant snapshot on every
repetition, the quiet-window predicate passing on every repetition; device
clock 2866–2900 MHz; `mem_info_gtt_used` 82 726 907 904 bytes (constant),
`mem_info_vram_used` 533 168 128–533 172 224 bytes; host `MemAvailable`
16.2–17.2 GB; host load average 6.38–7.79. The fixture emits no end-of-text
token, so the loop runs 444 generated steps to the 448-position cap, the worst
case for a 30-second window. Baseline: `Whisper.generate` with `beam_size=1`
(greedy, VERIFIED from the installed 4.8.2 docstring), `prompts` the
tokenizer's `sot_sequence` plus `no_timestamps`, `max_length=448`, on the same
mel. Memory: 12 GiB cgroup, the probe's 3 GiB RSS / 6 GiB GTT-delta budgets.
Record: `crates/colcheia-whisper/results/rtf.md`, "Decoder line (greedy,
autotune off)".

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 |
|---|---|---|---|
| Burn encoder + greedy decoder (444 tokens, autotune off) | 5.822075 | 5.993635 | 0.199788 |
| CTranslate2 4.8.2, greedy (`beam_size=1`) | 1.101261 | 1.136068 | 0.037869 |

Ratio 5.276× by medians (5.287× by minima): ASSESS. The decoder is the whole
window, 94.4 % of the end-to-end median (5.655289 s for 444 steps, 12.737 ms
per step, 78.51 tokens per second); the encoder is 5.7 % (0.342473 s median,
1.048× the encoder line's recorded 0.326819 s in the same session). The
runtime's execution observer counted 169 877 kernel dispatches over 447
forwards, 380.0 per step, against the design estimate of about 80 per step
(4.75× low): the attention op is Burn's composed fallback and each LayerNorm
is nine composed kernels. The step is launch-bound at 33.5 µs per launch, a
figure derived by arithmetic over an un-timed logging run. The conformance
record's 117.8 ms per step for the same loop is a single un-timed run of the
dev-profile binary; the profile and first-contact kernel compilation account
for the difference (see below). Peaks: 1.084 GiB (1.164 GB) process-tree RSS
and 1.930 GiB (2.072 GB) GTT delta.

What it decided. ASSESS for the decoder: the decode step is launch-bound, and
under the rule the bottlenecks are surfaced and the plan is re-planned before
the backend is committed further. The cold-versus-warm pair for the same
release binary: a first run against a fresh compilation
cache measured 11.226 s of decode wall (25.284 ms per step), the same binary
against the cache it had just written 3.318 s (7.472 ms per step); the cache
grew from 0 bytes / 0 files to 2 092 904 bytes / 3 files and stayed
byte-identical on the warm run. Why the warmed loop yields 12.737 ms per step
under the integrated runner and 7.472 ms per step under the standalone probe
is not measured; the runner polls the candidate's cgroup memory with
`docker stats` inside every timed rep, which is the candidate explanation, not
an established cause.

### Autotune-on encoder line: not produced

The autotuner is a default feature of the crate; the measurement build is
autotune off. The tuned number does not exist because the pre-tune that fills
the kernel cache did not complete under its budget: attempt 1 stopped after
1100.3 s (~18.3 minutes) while its first attention candidate compiled (79
kernels compiled, cache 0 → 3 213 564 bytes, peak RSS 5.71 GB, GTT delta
1.89 GB); attempt 2 ran to its 5400 s (90-minute) wall cap with the attention
autotune still compiling (37 kernels, cache 9 378 668 bytes, peak RSS 5.87 GB,
GTT delta 1.84 GB). Both were batch 1 under the 12 GiB cgroup and the 6 GiB
GTT-delta watchdog. The first attention candidate held the process for about
16.5 minutes of in-process compilation and wrote a 182 442-line IR dump; once
the store had warmed, candidates took roughly 2.4 minutes each. Attempt 2's
window was not perfectly quiet: 8 of 303 samples recorded a live GPU-holding
co-tenant above the 10 % CPU predicate, and no attention tune committed a
winner. A fresh container against the warmed cache reused every committed tune
as a `Hit` with its stored checksum and compiled nothing; `AttentionKey`
remained a `Miss` because no attention tune reached a decision. Only batch 1
was pre-tuned. Record: `crates/colcheia-whisper/results/rtf.md`, "Pre-tune
(autotune on)" and "Cache stability".

What it decided. Nothing was selected. Every autotune-on figure, at either
batch and on the decoder line, is written not measured.

### Consolidated verdict

| Measurement | Status | Key finding | Decision |
|---|---|---|---|
| GEMM gate, original pins | GATE CLOSED | min ratio 0.784 (batch 4), 0.704 (batch 16); numerics PASS | RE-PLAN |
| Kernel comparisons | COMPLETED | GEMM 73 % of rocBLAS, attention 80 % of SDPA, conv1d 2 % of MIOpen, STFT 89 % of `torch.stft` (codec configuration) | recorded |
| GEMM gate, bumped pins | GATE OPEN | min ratio 0.903 (batch 4), 0.903 (batch 16); 21/21 numerics | gate opened |
| Encoder line, stock stem | RUNS | RTF batch 1: 0.020740 against 0.007304, 2.840× | ASSESS |
| Encoder line, stem as unfold + GEMM | RUNS | RTF batch 1: 0.010894 against 0.007489, 1.455×; batch 16: 0.193776, baseline not measured | BUILD |
| Decoder line | RUNS | RTF batch 1: 0.199788 against 0.037869, 5.276× | ASSESS |

The first three rows are `spikes/perf-gate-results.md` (generated from the
committed per-cell JSON and the gate summary) and `notes/roadmap-replan.md`;
the last three are the records in this document (the gate's addenda) and the
sections of
`crates/colcheia-whisper/results/rtf.md` cited above.

## History

- 2026-11-27. The protocol was written as version 1.0. The gate ran and
  closed (0.784 at batch 4, 0.704 at batch 16); the kernel comparisons ran;
  the encoder line was marked not run; the decision was RE-PLAN and the
  roadmap was re-planned before engine code. An earlier draft's feature
  `burn = { features = ["cubecl-hip"] }` was corrected after the crates.io
  index showed it does not exist.
- 2026-12-01. The stack was re-pinned (burn `b4c723732`, cubecl
  `1f933c3285`, cubek `736edc96064`). The re-gate opened the gate (0.903 and
  0.903). The spec was amended: the encoder line uses the bumped pins, the
  candidate is F16 and bf16 is a comparison arm.
- 2026-12-03. The encoder line with the stock stem measured 2.840× at batch
  1; the consolidated entry was filled with ASSESS; the stem crossed its
  materiality line; a performance lane was ordered ahead of the decoder.
- 2026-12-04. The stem became an F32 unfold plus GEMM and the encoder line
  re-measured at 1.455×: BUILD (worth building). The decoder line measured
  5.276×: ASSESS for the decoder. The attribution of every attention figure to
  the composed fallback was recorded.
- This change. The rules moved into the delta; the narrative moved here.

## Risks

| Risk | Resolution | State |
|---|---|---|
| `cubecl-hip-sys` bindings may be ABI-incompatible with the HIP 7.13 runtime in the candidate image. | Build with `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850`, commit the lock that resolves `cubecl-hip-sys` ≥ 7.14.6085002, record the resolved version in every results file, never set a `hip_*` cargo feature by hand. | VERIFIED at `v7.14.6085002`; the re-gate built this way and reported 7.14.6085002. |
| The unversioned `libamdhip64.so` may be missing in the candidate container. | Inside the throwaway container, symlink the versioned library to the unversioned and `.so.1` names, put the whole `lib` directory on `LD_LIBRARY_PATH`, verify with `cubecl::Device::default()`; if it fails, record the actual library names and the symlink that was needed. | VERIFIED a no-op in the ROCm image (the unversioned names exist); the export is required. |
| Burn's CubeCL backend may not route `Linear` to the CubeK matmul in all cases. | Instrument the candidate to log the kernel selected at runtime; if a shape falls back to a generic path, record both paths' ratios. | VERIFIED for 0.22.1 (`launch_ref` at `base.rs:202`); every re-gate cell decided for the staged matmul. |
| CubeK attention may not support unmasked self-attention at batch 16 (sequence 1500, 20 heads, head dimension 64). | Test with decreasing batch; if batch 16 fails, record batch 8 as the top end. | Ran at batch 16 (0.785); `BlackboxAccelerated` unavailable at these shapes. |
| The CTranslate2 baseline may not match the live server's configuration (`intra_threads`, `inter_threads`). | Match the live server's `WhisperModel` constructor arguments, read from its environment or process arguments. | ASSUMED: the record does not state the match. |
| The encoder weights may not be cached locally. | Fetch `openai/whisper-large-v3-turbo` from the Hugging Face Hub; the Burn encoder needs the safetensors checkpoint, not only the CTranslate2 conversion. | Done: the loader reads the checkpoint and the key-proof test covers the encoder tensors. |
| The GPU may be memory-constrained with co-tenants, especially at batch 16. | `docker stats --no-stream` before each batch size; cgroup limits and an RSS / GTT-delta watchdog; on an allocation failure, record the OOM and continue with smaller batches. | Recorded budgets and peaks; no watchdog abort at either batch. |
| `torch.cuda.synchronize()` may be unavailable in the speakeasy container. | Fall back to `hipDeviceSynchronize()` through ctypes on `libamdhip64.so`, or count on CTranslate2's own synchrony. | VERIFIED available: the venv's torch `2.14.0+rocm10.1.0` imports with CUDA available. |
| Autotune state may drift between repetitions. | Log the selected configuration for every repetition; if it changes, record the sequence and use the median of the last three settled repetitions. | The tuner decision is read from `CUBECL_DEBUG_LOG` at the bumped pins; committed tunes are cache hits; attention has no committed tune. |
| `conv_forward` may support only 2D convolution. | If 1D is rejected, reshape to `(1, C_in, L)` and verify the dispatch. | Burn's `conv1d` ran at both pin sets; the stem now runs as unfold plus GEMM. |
| MIOpen conv1d in bf16 may be unsupported on gfx1151. | Run the comparison in fp32 on both sides and record the deviation. | The conv cells ran bf16 and f32; the historical matrix's MIOpen version and dispatch are unrecorded (ASSUMED attribution). |

## Known gaps

- No autotune-on figure exists for the encoder line or the decoder line at
  either batch: the pre-tune does not complete, so no tuned-versus-untuned
  ratio exists.
- The bf16 comparison arm the amendment names is not measured.
- The batch-16 baseline is not measured: `WhisperModel.encode` takes one
  unbatched mel and no batch-16 entry point is invoked.
- The decoder line stands at 5.276× (ASSESS). The step is launch-bound at 380
  launches per step; the 33.5 µs per-launch figure is arithmetic, and an
  isolated per-launch floor is not measured.
- The harness-versus-conformance warm gap (12.737 ms per step under the
  integrated runner, 7.472 ms per step under the standalone release binary)
  is unexplained. The runner polls `docker stats` inside every timed
  repetition for its watchdog, which the benchmark rules keep out of a timed
  window; it is the candidate explanation, not a cause. The dev-profile
  binary's warm figure and the device clock of the 52.285 s run are not
  measured.
- The batch-16 exact peak GTT delta of the unfold-plus-GEMM forward is not
  measured: a single forward aborted the probe at a GTT delta of 18.758 GB
  with the limit raised to 18 GB, and the integrated run completed under the
  32 GiB budget.
- The GEMM gate is computed only by the evidence repository's harness; no code
  in this repository computes it. The re-gate at the bumped pins was measured
  once, inside the pin bump, and on the ratio of minima its closest cell is
  0.756, a thin margin above the line.
- The numerics rule degenerates when the fp32 baseline is exact against the
  fp32 reference (twice zero). Those cells used a recorded absolute floor of
  1e-5 (`spikes/002-attention-conv-stft-parity/README.md`, the conv1d fp32
  deviation; `spikes/013-pin-bump/README.md`). The floor is a recorded
  substitution, not part of the rule.
- No record has exercised the branch in which a gated shape fails numerics
  while every ratio passes.
- `torch.matmul` dispatching to rocBLAS through hipBLASLt remains ASSUMED; no
  profiler confirmed it, and no separate hipBLASLt path was measured.
- The historical conv1d timing matrix did not record its MIOpen version,
  image digest or dispatch; its attribution to MIOpen is ASSUMED.
- Seven decode-shaped cells have a median over min above 3× on one side and
  were not re-run to a quiet window.
- At the original pins the gate's margin moved between runs: 0.784 / 0.704 in
  the quiet window, 0.723 / 0.769 in a busier one. The batch-16 shortfall is
  systematic; the batch-4 minimum is close enough to the line that co-tenant
  load moved it across.
- The raw-result object the prose describes (one JSON per shape × batch,
  committed next to the code) is the evidence repository's practice. In this
  repository the raw per-rep JSON is ignored and the markdown record is the
  committed artefact.
- The Whisper STFT configuration (`n_fft` 400) could not be measured at the
  original pins and the `BlackboxAccelerated` attention variant is not
  launchable at these shapes; both are recorded as errors, not backfilled.
- The CTranslate2 baseline's constructor arguments against the live server's
  are not recorded as matched (ASSUMED).
- The frontend (audio to mel) is outside every timed window.
- Cache stability rests on one fresh-container run; the pre-tune window was
  not perfectly quiet (8 of 303 samples above the co-tenant predicate).
- The prose's deliverables list marked the encoder-line baseline harness and
  the Burn encoder candidate "not produced" at the original pins, and its
  run-command section kept the CTranslate2 baseline as a future-run template
  only. Both were produced later in this repository
  (`crates/colcheia-whisper/scripts/rtf_baseline.py`, `whisper-rtf`); those
  two passages of the prose are stale.
