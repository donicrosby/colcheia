# Perf Gate Protocol — Colcheia

Version 1.0, 2026-11-27.

Three spikes answer whether CubeCL's HIP kernels are fast enough on the Strix Halo
(gfx1151) to build a speech inference engine on them. This document is the
protocol: every shape, every dtype, every measurement step, every threshold.
A coder executes it without making decisions; a reviewer falsifies it point by
point.

The gate is **CubeCL HIP bf16 GEMM at or above 75 percent of rocBLAS TFLOPS**
on the Whisper-large-v3-turbo encoder GEMM shapes, at batch 4 and batch 16
windows, taking **the minimum over shapes of the median ratios** (card ruling).
Below that, spike 003 does not run and the roadmap is re-planned before any
engine code.

Spike 001 runs first. Spike 002 always runs. Spike 003 runs only when 001
opens the gate.

---

## 1. Architecture Reference

Every shape in this spec is derived from `openai/whisper-large-v3-turbo`
`config.json`, read at Hugging Face commit
`f1baaf0c070fd03fc67d773bebeff75023422b6d` (2024-10-01).

VERIFIED — source read at
<https://huggingface.co/openai/whisper-large-v3-turbo/raw/f1baaf0c070fd03fc67d773bebeff75023422b6d/config.json>:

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
| `torch_dtype` | `"float16"` |
| `attention_dropout` | 0.0 |
| `dropout` | 0.0 |
| `activation_function` | `"gelu"` |

The encoder is a pre-LN transformer with these critical sub-layers per block
(VERIFIED — Hugging Face `transformers` source at
`src/transformers/models/whisper/modeling_whisper.py`, main branch, class
`WhisperEncoderLayer`):

- **Self-attention Q projection**: `Linear(d_model, d_model)` — weight `(1280, 1280)`, bias `(1280,)`
- **Self-attention K projection**: `Linear(d_model, d_model)` — weight `(1280, 1280)`, no bias
- **Self-attention V projection**: `Linear(d_model, d_model)` — weight `(1280, 1280)`, bias `(1280,)`
- **Self-attention output projection**: `Linear(d_model, d_model)` — weight `(1280, 1280)`, bias `(1280,)`
- **MLP fc1 (up)**: `Linear(d_model, encoder_ffn_dim)` — weight `(5120, 1280)`, bias `(5120,)`
- **MLP fc2 (down)**: `Linear(encoder_ffn_dim, d_model)` — weight `(1280, 5120)`, bias `(1280,)`

The encoder stem has two conv1d layers (VERIFIED — same source, class `WhisperEncoder`):

- **conv1**: `Conv1d(128, 1280, kernel_size=3, stride=1, padding=1)` → GELU
- **conv2**: `Conv1d(1280, 1280, kernel_size=3, stride=2, padding=1)` → GELU

Input mel spectrogram shape: `(batch, 128, 3000)`. After conv2, the time axis
is halved to 1500 positions.

The decoder is a 4-layer cross-attention transformer. Decode shapes are
mathematically identical to encoder shapes in weight dimensions (both share
`d_model=1280`, `decoder_ffn_dim=5120`) but differ in M: decode runs one token
at a time.

### 1.1. Attention head dimension

```
d_k = d_model / encoder_attention_heads = 1280 / 20 = 64
```

## 2. Spike 001: GEMM Parity

**Question:** Does CubeCL HIP bf16 GEMM reach at least 75 percent of rocBLAS
TFLOPS on Whisper-large-v3-turbo encoder GEMM shapes?

**Gate threshold (card ruling):** minimum over shapes of median ratio of
candiddate to baseline TFLOPS ≥ 0.75, at batch=4 and batch=16 separately.

### 2.1. GEMM Shapes

All matmul operations are `C = A × B` in bf16. M = batch × 1500.

Batch values: 1, 4, 8, 16.

| Shape ID | Description | A (M×K) | B (K×N) | C (M×N) |
|---|---|---|---|---|---|
| S1 | Q/K/V/output projection | M×1280 | 1280×1280 | M×1280 |
| S2 | MLP up (fc1) | M×1280 | 1280×5120 | M×5120 |
| S3 | MLP down (fc2) | M×5120 | 5120×1280 | M×1280 |

K is always 1280 and varies with the weight-matrix orientation. The Q projection
weight in PyTorch is stored as `(1280, 1280)`; the GEMM call is
`torch.matmul(x, weight.T)` or equivalently `F.linear(x, weight)`.

Flop count per GEMM, for TFLOPS computation:

```
FLOPs = 2 × M × K × N
```

| Shape ID | M | K | N | GFLOPs (batch=1) | GFLOPs (batch=4) | GFLOPs (batch=8) | GFLOPs (batch=16) |
|---|---|---|---|---|---|---|---|
| S1 (Q,K,V,out) | batch×1500 | 1280 | 1280 | 4.915 | 19.661 | 39.322 | 78.643 |
| S2 (MLP up) | batch×1500 | 1280 | 5120 | 19.661 | 78.643 | 157.286 | 314.573 |
| S3 (MLP down) | batch×1500 | 5120 | 1280 | 19.661 | 78.643 | 157.286 | 314.573 |

Per GEMM shape × batch, five repetitions after one warm-up. Measured independently
(not stacked inside one encoder layer — we time one GEMM at a time).

### 2.2. Baseline: rocBLAS via torch.matmul

**Container:** throwaway container from `ghcr.io/nousresearch/insanely-fast-whisper-rocm`
image (VERIFIED — the live `insanely-fast-whisper-rocm` container runs
`torch 2.10.0+rocm7.13.0a20260513, HIP 7.13.26183`).

ASSIMED — the image name must be confirmed by `docker inspect` on the live container.

**Dtype:** `torch.bfloat16` for A, B, and output.

**Device:** `"cuda"` (HIP maps to cuda device index 0).

**Timing:** HIP events (`torch.cuda.Event`).

```
start = torch.cuda.Event(enable_timing=True)
end   = torch.cuda.Event(enable_timing=True)

A = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
B = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")

# warm-up
for _ in range(10): torch.matmul(A, B)
torch.cuda.synchronize()

# timed iterations (5 reps, each preceded by sync)
for run in range(5):
    torch.cuda.synchronize()
    start.record()
    C = torch.matmul(A, B)
    end.record()
    torch.cuda.synchronize()
    elapsed_ms = start.elapsed_time(end)
    tflops = (2 * M * K * N) / (elapsed_ms / 1000) / 1e12
```

**Autotune and cache state:** rocBLAS hipBLASLt autotunes on first call.
The ten warm-up calls settle the autotune cache. No parameters are reset between
repetitions; autotune state is allowed to persist.

ASSIMED — `torch.matmul` on HIP rocm 7.13 dispatches to rocBLAS via
hipBLASLt/MIOPen heuristics. The exact backend can be confirmed by setting
`TORCH_BLAS_PREFER_HIPBLASLT=1` and verifying absence of MIOpen GEMM in the
rocm profiler.

### 2.3. Candidate: CubeCL HIP bf16 via cubek matmul

**Crate and feature:** `cubecl = { version = "0.11.4", features = ["hip"] }`,
`cubek = { version = "0.3.1", features = ["matmul"] }`. The matmul path is
reached through Burn's CubeCL backend, which routes `Module.forward` `Linear`
ops to `cubek-matmul` (ASSIMED — scoping notes state Burn 0.22.1 pins cubek
0.3.x for GEMM; the exact routing dispatch is in `burn-cubecl` source. The spike
code confirms it by logging the kernel selection).

**Dtype:** bf16 (`half::bf16` in Rust, `Elem::BF16` in CubeCL).

**Autotune:** cubek matmul autotunes on first launch. The coder calls each
shape once for autotune warm-up before the five timed runs. The selected
configuration is logged: `MatmulAutotuneKey` (VERIFIED — `cubek-matmul` 0.3.1
exposes `tune_key::MatmulAutotuneKey`).

**Timing:** `cubecl::benchmark::Benchmark` or raw `Instant::now()` bracketing
the `client.execute()` call with a preceding `sync()`. Five repetitions after
one warm-up per shape+batch combination.

```
use std::time::Instant;

// warm-up
client.execute(workoad); // one autotune + compilation
client.sync();

// timed
for run in 0..5 {
    client.sync();
    let start = Instant::now();
    client.execute(workoad);
    client.sync();
    let elapsed = start.elapsed();
    // record
}
```

**Kernel-configuration logging:** after each shape's first successful launch,
write the `MatmulAutotuneKey` to the results JSON. The key encodes tile sizes,
stage count, strategy, and accumulation type.

### 2.4. Pass / Fail

For batch=4:
```
min_ratio_b4 = min(median(candidate_TFLOPS_b4_s1) / median(baseline_TFLOPS_b4_s1),
                   median(candidate_TFLOPS_b4_s2) / median(baseline_TFLOPS_b4_s2),
                   median(candidate_TFLOPS_b4_s3) / median(baseline_TFLOPS_b4_s3))
```
For batch=16: same formula.

Gate opens when `min_ratio_b4 ≥ 0.75` AND `min_ratio_b16 ≥ 0.75`.

If either fails, spike 001 **FAILS**. Spike 002 still runs (shapes recorded, no
gate). Spike 003 is marked NOT RUN. A consolidated verdict table is written.

## 3. Spike 002: Attention, Conv1d, and STFT Parity

**Question:** How do cubek attention, burn-cubecl conv1d, and burn-signal stft
compare with torch SDPA, MIOpen conv1d, and torch.stft? Ratios recorded, no
hard gate.

### 3.1. Attention

**Baseline:** `torch.nn.functional.scaled_dot_product_attention` on the same QKV
shapes as 001. bf16. Five reps after one warm-up.

**Candidate:** cubek attention via Burn's CubeCL backend. bf16. Feature flag
`cubek = { features = ["attention"] }`. cubek 0.3.1 ships FlashAttention forward
pass (VERIFIED — docs.rs shows `cubek_attention::forward` module, `mma`, `unit`,
`multi-rows` variants).

Q, K, V tensors: shape `(M, 20, 64)` in bf16. M = batch × 1500. No attenntion
mask (Whisper encoder is unmasked). Five reps after one warm-up.

### 3.2. Conv1d

**Baseline:** `torch.nn.functional.conv1d` with `padding=1`. Two cases matching
the Whisper encoder stem:

| Case | Input (N,C_in,L) | Weight (C_out,C_in,kernel) | Stride | Output (N,C_out,L_out) |
|---|---|---|---|---|
| conv1 | (batch,128,3000) | (1280,128,3) | 1 | (batch,1280,3000) |
| conv2 | (batch,1280,3000) | (1280,1280,3) | 2 | (batch,1280,1500) |

bf16. Five reps after one warm-up.

**Candidate:** `burn-cubecl` `conv_forward` (VERIFIED — burn-cubecl 0.22.1
`kernel::conv::conv_forward`). bf16. Five reps after one warm-up.

### 3.3. STFT

**Baseline:** `torch.stft(input, n_fft=1024, hop_length=256, win_length=1024,
window=torch.hann_window(1024, device="cuda"), center=True, return_complex=True,
onesided=True)` (VERIFIED — PyTorch 2.7 docs at
<https://pytorch.org/docs/stable/generated/torch.stft.html>). Input: mel
spectrogram tensor of shape `(1, 3000)` to stand in for pre-conv stem audio,
or a raw waveform tensor `(1, 480000)` at 16 kHHz. bf16. Five reps after one
warm-up.

**Candidate:** `burn_signal::stft(signal, window, StftOptions { n_fft: 1024,
hop_length: 256, center: true, pad_mode: "reflect", ... })`. bf16. Five reps
after one autotune warm-up (VERIFIED — burn-signal 0.22.0 docs.rs: `stft` returns
`[batch, n_frames, n_freqs, 2]`).

### 3.4. Decode-Shaped Small GEMMs (Launch-Overhead Regime)

These simulate autoregressive TTS decoders where M is small (1–16 tokens) and
kernel launch overhead dominates.

| Shape ID | A (M×K) | B (K×N) | M values |
|---|---|---|---|
| D1 (decoder self-attn Q/K/V) | M×1280 | 1280×1280 | 1, 2, 4, 8, 16 × batch_{1,4} |
| D2 (decoder cross-attn Q) | M×1280 | 1280×1280 | 1, 2, 4, 8, 16 × batch_{1,4} |
| D3 (decoder MLP up) | M×1280 | 1280×5120 | 1, 2, 4, 8, 16 × batch_{1,4} |
| D4 (decoder MLP down) | M×5120 | 5120×1280 | 1, 2, 4, 8, 16 × batch_{1,4} |

Same baseline and candidate timing discipline as 001. No gate; ratios recorded.

### 3.5. Output

Ratios in markdown table. No gate threshold. Findings inform roadmap: which
kernels need replacement before building the engine.

## 4. Spike 003: Whisper Encoder Line

**Runs only if 001 opens the gate** (card ruling).

**Question:** Whisper-large-v3-turbo encoder forward in Burn on HIP versus
faster-whisper (CTranslate2) on the same box: RTF.

### 4.1. Baseline: faster-whisper on CTranslate2

**Container:** throwaway container from `ghcr.io/donicrosby/speakeasy:rocm`
image, with models volume mounted read-only:
`- v speakeasy_speakeasy_models:/models:ro` (card ruling: never inside the
live container).

VERIFIED — the speakeasy image ships CTranslate2 4.8.2 built from source
against ROCm 10.1 (read from `/work/workspace/speakeasy/Dockerfile.rocm`,
lines 75–90).

**Entry point:** `WhisperModel.encode(features)` — encoder-only forward pass.
VERIFIED — `faster-whisper` source at commit
`bced5f04c09967b91ced5d2d605e4c9853b2479e`, method `encode()` at
<https://github.com/SYSTRAN/faster-whisper/blob/bced5f04/faster_whisper/transcribe.py>.
Returns `ctranslate2.StorageView`. Takes mel spectrogram features `(1, 128, 3000)`.

**Timing:** wall clock from `encode()` call to return. The method copies
the NumPy array to CTranslate2 storage, runs the encoder, and copies the
output back. All latency is included.

```python
import time, numpy as np
import faster_whisper

model = faster_whisper.WhisperModel(
    "/models/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo",
    device="cuda",
    compute_type="float16",
    local_files_only=True,
)

mel = np.random.randn(1, 128, 3000).astype(np.float16)  # or load real audio

# warm-up
_ = model.encode(mel)

# timed
for run in range(5):
    t0 = time.per_counter()
    output = model.encode(mel)
    torch.cuda.synchronize()  # if torch is importable
    elapsed = time.per_counter() - t0
    # record
```

ASSIMED — `torch.cuda.synchronize()` works in the speakeasy container because
it ships `torch 2.14.0+rocm10.1.0` (Dockerfile line 8). If import fails,
use `cudaDeviceSynchronize()` through ctypes on `libamdhip64.so`.

**What is timed:** the full encoder forward pass (conv1 → conv2 → positional
embed → 32 pre-LN blocks → final layer norm). The mel extraction from raw audio
is NOT included — this is encoder-only.

**RTF (Real-Time Factor):** RTF = elapsed_seconds / 30.0. A 30-second window
processed in 0.5 seconds has RTF = 0.0167.

### 4.2. Candidate: Burn Whisper Encoder on HIP

Kernels deployed through CubeCL HIP. Feature flags:

```toml
cubecl = { version = "0.11.4", features = ["hip"] }
burn = { version = "0.22.1", features = ["cubecl-hip"] }
cubek = { version = "0.3.1", features = ["matmul", "attention", "convolution", "reduce"] }
burn-signal = { version = "0.22.1" }
```

The Burn Whisper encoder module must:

1. Port the conv1d stem (conv1 + GELU + conv2 + GELU).
2. Port the positional embedding (sinusoidal, size 1500×1280, not trained).
3. Implement 32 pre-LN blocks: self-attention + MLP, each as a residual branch.
4. Apply final LayerNorm.
5. Take input `(1, 128, 3000)` in bf16 and return `(1, 1500, 1280)` in bf16.

ASSIMED — Burn's CubeCL backend routes `Linear` ops to cubek matmul, conv1d
ops to `burn-cubecl` `kernel::conv::conv_forward`, and the attention ops
to cubek attention. The spike code confirms the kernel path by logging the
selected kernel at runtime.

**Timing:** wall clock from `module.forward(input)` call to return, with
`client.sync()` before and after. Five repetitions after one autotune warm-up.

### 4.3. Pass / Fail

No hard gate. RTF recorded and compared. Findings inform feasibility: RTF
below 1.0 (faster than real-time) is the aspirational floor; RTF below
baseline RTF × 2 is the "worth building" ceiling.

## 5. Baseline Definitions

### 5.1. rocBLAS (Spike 001)

- **API:** `torch.matmul(A, B)` with A, B in `torch.bfloat16` on `device="cuda"`.
- **Warm-up:** 10 untimed calls per shape.
- **Timing:** `torch.cuda.Event` record/elapsed_time, with `torch.cuda.synchronize()`
  barriers bracketing. Five repetitions.
- **Cache:** rocBLAS autotune heap persists between repetitions.

### 5.2. torch SDPA (Spike 002)

- **API:** `torch.nn.functional.scaled_dot_product_attention(query, key, value,
  attn_mask=None, dropout_p=0.0, is_causal=False)`. bf16.
- **Warm-up:** 10 untimed calls. Five reps.

### 5.3. torch conv1d (Spike 002)

- **API:** `torch.nn.functional.conv1d(input, weight, bias, stride, padding=1)`.
  bf16. Five reps after 10 warm-ups.

### 5.4. torch.stft (Spike 002)

- **API:** `torch.stft(...)`. bf16 complex-valued input (or real with `return_complex=True`).
  Five reps after 10 warm-ups.

### 5.5. CTranslate2 Encoder (Spike 003)

- **API:** `model.encode(features)` as described in §4.1.
- **Warm-up:** one call. Five reps. Wall clock + GPU sync.

## 6. Candidate Definitions

### 6.1. CubeCL GEMM (Spike 001)

- **Crate:** `cubecl = { version = "0.11.4", features = ["hip"] }`.
- **Backend:** HIP via `cubecl-hip 0.11.0` → `cubecl-hip-sys 7.14.6085001`
  (VERIFIED — `cubecl-hip` 0.11.0 dependency list at <https://crates.io/crates/cubecl-hip>).
- **Matmul path:** cubek matmul reached through Burn's CubeCL backend.
  ASSIMED — explicit routing confirmed by spike code logging.
- **Warm-up:** one call per shape+batch (triggers autotune + compilation).
- **Timing:** `Instant::now()` bracketing `client.execute()` with `client.sync()`
  bars. Five reps.
- **Kernel config:** logged per shape. Field `matmul_autotune_key` in results.

### 6.2. cubek Attention (Spike 002)

- **Crate:** `cubek = { features = ["attention"] }`.
- **Path:** FlashAttention forward pass, qkv in bf16, no mask.
  VERIFIED — `cubek-attention 0.3.1` `forward` module.

### 6.3. Burn Conv1d (Spike 002)

- **Crate:** `burn-cubecl = { version = "0.22.1" }`.
- **Path:** `kernel::conv::conv_forward` with `ConvStrrategy` enum.
  VERIFIED — burn-cubecl 0.22.1 module structure.

### 6.4. burn-signal STFT (Spike 002)

- **Crate:** `burn-signal = { version = "0.22.1" }`.
- **API:** `burn_signal::stft(signal, window, options)` → `[batch, n_frames, n_freqs, 2]`.
  VERIFIED — burn-signal 0.22.0 docs.rs. bf16.

## 7. Numerics

Every spike records numerics alongside performance. The reference is fp32 torch.

**Reference generation:**
1. For GEMM: `C_ref = torch.matmul(A.to(torch.float32), B.to(torch.float32))`.
2. For attention: SDPA in fp32.
3. For conv1d: fp32 conv1d.
4. For STFT: fp32 stft.
5. For encoder line: fp32 encoder forward (torch, same weights).

**Error metric:** maximum absolute error (MAE) and mean relative error (MRE)
per output element. Quantiles: P50, P95, P99, P100.

```
MAE = max(|candidate_f32 - ref_f32|)
MRE = mean(|candidate_f32 - ref_f32| / (|ref_f32| + 1e-8))
```

**Tolerances per dtype:**
- bf16: MAE ≤ 1e-2, MRE ≤ 1e-3. Any element exceeding MAE of 0.1 is a numerics failure.
- fp16: MAE ≤ 1e-3, MRE ≤ 1e-4 (for CTranslate2 baseline in 003; encoder is
  fp16 not bf16).

**What counts as numerics failure:** more than 0.01 percent of output elements
exceeding MAE = 0.1 for bf16, or more than 0.001 percent for fp16. A single
NaN or Inf is a numerics failure regardless of count.

If a shape fails numerics, it is recorded but does NOT gate perf. The perf gate
only uses bf16 shapes that pass numerics. If all shapes of one dtype fail
numerics, spike 001 FAILS regardless of perf — we cannot build on wrong math.

## 8. Measurement Discipline

### 8.1. Repetitions

Five repetitions after one warm-up. Report **min** and **median**, never a
single run. The warm-up is not counted in either.

### 8.2. Co-Tenant Snapshot

Before the first run and after the last run, record:

```bash
docker stats --no-stream --format "{{.Name}},{{.CPUPerc}},{{. MemUsage}},{{.MemPerc}}" \
  $(docker ps --filter "name=speakeasy" --filter "name=insanely-fast" \
     --filter "name=lemonade-server" -q)
```

And the GPU state:

```bash
cat /sys/class/drm/card1/device/mem_info_vram_used
cat /sys/class/drm/card1/device/mem_info_gtt_used
cat /sys/class/drm/card1/device/gpu_busy_percent
```

The snapshot is embedded in the raw results JSON. If any co-tenant container is
missing or a sysfs file is unreadable, record `"not_measured"`.

### 8.3. Raw Result JSON Schema

```json
{
  "spike": "001",
  "shape_id": "S1",
  "batch": 4,
  "M": 6000,
  "K": 1280,
  "N": 1280,
  "dtype_baseline": "bf16",
  "dtype_candidate": "bf16",
  "co_tenants_before": { "docker_stats": "...", "mem_info_vram_used": 12345, ... },
  "co_tenants_after": { ... },
  "container_baseline": "insanely-fast-whisper-rocm: torch 2.10.0+rocm7.13, HIP 7.13.26183",
  "container_candidate": "insanely-fast-whisper-rocm: cubecl 0.11.4, cubek 0.3.1, Rust 1.98.1",
  "kernel_config_candidate": { "matmul_autotune_key": {...} },
  "warm_up_iters": 1,
  "reps": 5,
  "timing_unit": "ms",
  "timing_method": "HIP events (baseline), Instant (candidate)",
  "elapsed_ms_baseline": [1.23, 1.21, 1.22, 1.24, 1.23],
  "elapsed_ms_candidate": [2.45, 2.41, 2.42, 2.44, 2.43],
  "elapsed_min_ms_baseline": 1.21,
  "elapsed_median_ms_baseline": 1.23,
  "elapsed_min_ms_candidate": 2.41,
  "elapsed_median_ms_candidate": 2.43,
  "tflops_baseline": [4.00, 4.07, 4.03, 3.97, 4.00],
  "tflops_candidate": [2.01, 2.05, 2.04, 2.03, 2.04],
  "ratio_median": 0.506,
  "numerics_mae_baseline_vs_fp32ref": 0.0003,
  "numerics_mre_baseline_vs_fp32ref": 0.0001,
  "numerics_mae_candidate_vs_fp32ref": 0.0012,
  "numerics_mre_candidate_vs_fp32ref": 0.0003,
  "numerics_pass": true
}
```

### 8.4. Markdown Table Format

```markdown
| Shape | Batch | Baseline min (ms) | Baseline median (ms) | Cand min (ms) | Cand median (ms) | Ratio median | Numerics |
|---|---|---|---|---|---|---|---|
| S1 (QKV proj) | 1 | 1.2 | 1.3 | 2.4 | 2.5 | 0.52 | PASS |
| S1 (QKV proj) | 4 | 4.8 | 5.0 | 9.6 | 9.8 | 0.51 | PASS |
| S1 (QKV proj) | 8 | 9.6 | 10.0 | 19.2 | 19.6 | 0.51 | PASS |
| S1 (QKV proj) | 16 | 19.2 | 20.0 | 38.4 | 39.2 | 0.51 | PASS |
| S2 (MLP up) | 1 | 4.8 | 5.0 | 9.6 | 9.8 | 0.51 | PASS |
| ... | | | | | | | |
```

### 8.5. Comparability Across Containers

When baseline and candidate run in different containers, the spec states why
comparison is valid: "one kernel driver, one GPU" (AGENTS.md, line 36).
Each result records both containers' userspace versions (HIP, troch, ROCm).

## 9. Pass / Fail Semantics

### 9.1. Spike 001

```
if min_ratio_b4 < 0.75 or min_ratio_b16 < 0.75:
    verdict = "GATE CLOSED"
    spike_003 = "NOT RUN"
else:
    verdict = "GATE OPEN"
    spike_003 = "RUNS"
```

### 9.2. Spike 002

Always runs. No gate. Each shape records its ratio. Verdict carries one line
per kernel type: "GEMM: 51% of rocBLAS", "Attention: 72% of SDPA", "Conv1d:
88% of MIOpen", "STFT: 105% of torch.stft".

### 9.3. Spike 003

```
if spike_001 == GATE_OPEN:
    runs
    rtf_baseline = median_baseline_rtf
    rtf_candidate = median_candidate_rtf
    verdict_informs_roadmap = True
else:
    NOT RUN
```

### 9.4. Consoliddated Verdict

A single markdown file `spikes/perf-gate-results.md` carries:

```
## Consoliddated Perf Gate Verdict

| Spike | Status | Key Finding |
|---|---|---|
| 001 | GATE OPEN / GATE CLOSED | min ratio: X.XX (batch 4), X.XX (batch 16) |
| 002 | COMPLETED | ... |
| 003 | RUN / NOT RUN | RTF: X.XXX (baseline), X.XXX (candidate) |

**Decision:** BUILD / RE-PLAN
```

If 001 fails the gate, Decision is RE-PLAN (roadmap re-planned before any
engine code). If 001 opens but 003 RTF > 2× baseline, Decision is ASSESS
(surface bottlenecks, re-planned before committing to Burn backend).

## 10. Container Plan

### 10.1. Baseline Containers

| Spike | Container | Image | Key Libraries |
|---|---|---|---|
| 001, 002 | throwaway `baseline-001` | `ghcr.io/nousresearch/insanely-fast-whisper-rocm` | torch 2.10.0+rocm7.13, HIP 7.13.26183 |
| 003 | throwaway `baseline-003` | `ghcr.io/donicrosby/speakeasy:rocm` | CTranslate2 4.8.2, ROCm 10.1 |

Baseline-001/002 uses the same image as the live `insanely-fast-whisper-rocm`
container, but a fresh throwaway instance (never the live container — card
ruling). GPU devices: `--device /dev/kfd --device /dev/dri`.

Baseline-003 uses the speakeasy image with models volume mounted read-only:
`- v speakeasy_speakeasy_models:/models:ro` (card ruling).

### 10.2. Candidate Container

**Image:** `ghcr.io/nousresearch/insanely-fast-whisper-rocm` (same as baseline
001/002). This image carries HIP 7.13 runtime libraries: `libamdhip64.so` and
`libhiprtc.so`.

**Why this image:** it provides the HIP runtime CubeCL HIP needs at runtime.
The candidate binary compiles in the sandbox (no ROCm needed at compile time)
and runs inside this container where HIP libraries are reachable.

**Rust toolchain:** bind-mount the sandbox cargo home into the container:

```
- v /home/user/.cargo:/home/user/.cargo:ro
- v /home/user/.rustup:/home/user/.rustup:ro
- v /work/workspace/colcheia:/workspace:ro
```

ASSIMED — the sandbox Rust 1.98.1 toolchain binary is ABI-compatible with
the container's Ubuntu libc. Confirm by running `rustc --version` inside the
container after bind-mount. If it segfaults, install Rust via `rustup` inside
the container instead.

**Alterrnative (if bind-mount fails):** install Rust in the container at
startup:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.98.1
```

### 10.3. HIP Library Loading Fix

cubecl-hip-sys loads HIP libraries at runtime via `libloading`. The
`library_names()` function probes for these filenames on Linux (VERIFIED —
`cubecl-hip-sys/src/dynamic.rs`, main branch at
<https://github.com/tracel-ai/cubecl-hip/blob/main/crates/cubecl-hip-sys/src/dynamic.rs>):

```rust
vec![
    format!("lib{name}.so"),
    format!("lib{name}.so.1"),
    format!("lib{name}.so.0"),
]
```

Where `name` is `"amdhip64"` or `"hiprtc"`. It does NOT probe `.so.7` or other
versioned sufffixes.

**Pitfall:** if the container's HIP libraries are versioned (e.g.,
`libamdhip64.so.7` with no `libamdhip64.so`), the loader finds nothing
and `is_available()` returns false. The error is silent — CubeCL reports "no
devices" because it never loaded the library.

**Fix (ASSIMED — must be verified per container at runtime):**

```bash
cd $(dirname $(find / -name "libamdhip64.so*" -type f 2>/dev/null | head -1))
[ ! -e libamdhip64.so ] && ln -s libamdhip64.so.7 libamdhip64.so
[ ! -e libamdhip64.so.1 ] && ln -s libamdhip64.so.7 libamdhip64.so.1
[ ! -e libhiprtc.so ] && ln -s libhiprtc.so.7 libhiprtc.so
```

This must be done INSIDE the candidate container before running, and CANNOT be
done on the live speakeasy container (card ruling: never stop, restart or
reconfigure live container). The fix is applied inside the throwaway candidate
container only.

**Second pitfall:** partial copies of the ROCm lib directory fail on transitive
dependencies (notably `librocm_kpack`). The entire `lib` directory containing
the HIP libraries must be present and on `LD_LIBRARY_PATH`.

### 10.4. Run Commands

**Baseline 001/002 (torch):**

```bash
docker run --rm --name baseline-001 \
  --device /dev/kfd --device /dev/dri \
  -v /work/workspace/colcheia:/workspace:ro \
  ghcr.io/nousresearch/insanely-fast-whisper-rocm \
  python3 /workspace/spikes/001-gemm-parity/baseline_gemm.py
```

**Candidate 001:**

```bash
# Build in sandbox
cd /work/workspace/colcheia
cargo build --release --bin spike-001-candidate

# Run in container
docker run --rm --name candidate-001 \
  --device /dev/kfd --device /dev/dri \
  -v /work/workspace/colcheia:/workspace:ro \
  -v /home/user/.cargo:/home/user/.cargo:ro \
  ghcr.io/nousresearch/insanely-fast-whisper-rocm \
  /bin/bash -c '
    cd /workspace
    # Apply HIP library symlink fix if needed
    export LD_LIBRARY_PATH=$(dirname $(find / -name "libamdhip64.so*" -type f 2>/dev/null | head -1))
    ./target/release/spike-001-candidate
  '
```

**Baseline 003 (CTranslate2):**

```bash
docker run --rm --name baseline-003 \
  --device /dev/kfd --device /dev/dri \
  -v speakeasy_speakeasy_models:/models:ro \
  ghcr.io/donicrosby/speakeasy:rocm \
  /app/.venv/bin/python3 /workspace/spikes/003-whisper-encoder-line/baseline_encoder.py
```

## 11. Risks and Unknowns

| # | Risk | Resolution | Owner |
|---|---|---|---|
| R1 | cubecl-hip-sys 7.14.6085001 bindings may be ABI-incompatible with HIP 7.13 runtime in `insanely-fast-whisper-rocm`. | Run the CubeCL probe binary. If `is_available()` returns false or launch fails, fall back to building in `speakeasy:rocm` image (ROCm 10.1) with `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850`. | Coder |
| R2 | `libamdhip64.so` symlink missing in candidate container. | Apply the symlink fix (§10.3) and verify with `cubecl::Device::default()`. If fix fails, record the actual library filenames and note which symlink was needed. | Coder |
| R3 | Burn's CubeCL backend may not route `Linear` to cubek matmul in all cases. | Instrument the candidate binary to log the kernel selected at runtime. If a shape falls back to a generic path, record the ratio for both paths and note the fallback. | Coder |
| R4 | cubek attention 0.3.1 may not support unmasked self-attention with M=24000 (batch=16). | Test with decreasing M. If M=24000 fails (OOM or timeout), record M=12000 (batch=8) as the top end and note the limit. | Coder |
| R5 | CTranslate2 encoder via speakeasy image may not match the live server's exact configuration (e.g., different `intra_threads` / `inter_threads`). | Match the live server's `WhisperModel` constructor arguments. Read them from the live server if accessible (e.g., inspect its environment variables or process args). | Coder |
| R6 | Whisper encoder weights not cached locally (only CTranslate2 conversion). Burn encoder needs original HuggingFace safetensors. | Download from HuggingFace Hub at `openai/whisper-large-v3-turbo` using `huggingface_hub.snapshot_download()`. The HF cache at `/work/workspace/.hf-cache` is shared. If download bandwidth is limited, pre-fetch and record hash. | Coder |
| R7 | GPU may be memory-constrained with co-tenants, especially for batch=16 encoder shapes. | Run `docker stats --no-stream` before each batch size. If allocation fails, record OOM and continue with smaller batch sizes. | Coder |
| R8 | `torch.cuda.synchronize()` may not be available in the speakeasy container (the torch there is ROCm 10.1 from pip wheels). | Fall back to `ctypes.CDLL("libamdhip64.so").hipDeviceSynchronize()` or count on CTranslate2's own sync (its encoder call is synchronous). | Coder |
| R9 | Autotune state may drift between repetitions in the candidate. | Log the selected kernel configuration for every repetition, not just the first. If it changes, record the sequence and use the median of the last three (settled) reps. | Coder |
| R10 | Burn 0.22.1 `conv_forward` may only support 2D convolution and not 1D. | If `conv_forward` rejects 1D inputs, reshape to `(1, C_in, L)` 2D (height=1) and verify the kernel still dispatches to cubek convolution. | Coder |

---

## 12. Deliverables

The coder produces:

1. `spikes/001-gemm-parity/baseline_gemm.py` — torch bf16 baselines for all GEMM shapes
2. `spikes/001-gemm-parity/src/main.rs` — CubeCL HIP bf16 candidate
3. `spikes/002-attention-conv-stft-parity/baseline_attn_conv_stft.py` — torch baselines
4. `spikes/002-attention-conv-stft-parity/src/main.rs` — CubeCL HIP candidate
5. `spikes/003-whisper-encoder-line/baseline_encoder.py` — CTranslate2 baseline
6. `spikes/003-whisper-encoder-line/src/main.rs` — Burn Whisper encoder candidate
7. `spikes/perf-gate-results.md` — consolidated verdict

Each spike directory follows the spikes README convention (spikes/README.md):
a README carrying `Verdict: VALIDATED | PARTIAL | INVALIDATED`.

---

## Appendix A: Refrence Material

- Whisper config: <https://huggingface.co/openai/whisper-large-v3-turbo/raw/f1baaf0c070fd03fc67d773bebeff75023422b6d/config.json>
- Whisper encoder source: <https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/modeling_whisper.py>
- CubeCL: `crate cubecl 0.11.4` at <https://crates.io/crates/cubecl>
- CubeCL HIP: `crate cubecl-hip 0.11.0` at <https://crates.io/crates/cubecl-hip>
- CubeCL HIP Sys: `crate cubecl-hip-sys 7.14.6085001` at <https://crates.io/crates/cubecl-hip-sys>
  - Dynamic loader source: <https://github.com/tracel-ai/cubecl-hip/blob/main/crates/cubecl-hip-sys/src/dynamic.rs>
- CubeK: `crate cubek 0.3.1` at <https://crates.io/crates/cubek>
- CubeK Matmul: `crate cubek-matmul 0.3.1` at <https://docs.rs/cubek-matmul/0.3.1/>
- CubeK Attention: `crate cubek-attention 0.3.1` at <https://docs.rs/cubek-attention/0.3.1/>
- Burn Signal: `crate burn-signal 0.22.1` at <https://docs.rs/burn-signal/0.22.0/>
- Burn CubeCL: `crate burn-cubecl 0.22.1` at <https://docs.rs/burn-cubecl/0.22.1/>
- faster-whisper: source at <https://github.com/SYSTRAN/faster-whisper/blob/bced5f04/faster_whisper/transcribe.py>
- Speakeasy Dockerfile: `/work/workspace/speakeasy/Dockerfile.rocm` (read 2026-11-27)
- PyTorch STFT: <https://pytorch.org/docs/stable/generated/torch.stft.html>
- Colcheia scoping: `notes/2026-11-27-scoping.md`