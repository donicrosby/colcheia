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
| `torch_dtype` | `"float32"` (VERIFIED at the pinned commit, 2026-11-27) |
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
candidate to baseline TFLOPS ≥ 0.75, at batch=4 and batch=16 separately.

### 2.1. GEMM Shapes

All matmul operations are `C = A × B` in bf16. M = batch × 1500.

Batch values: 1, 4, 8, 16.

| Shape ID | Description | A (M×K) | B (K×N) | C (M×N) |
|---|---|---|---|---|---|
| S1 | Q/K/V/output projection | M×1280 | 1280×1280 | M×1280 |
| S2 | MLP up (fc1) | M×1280 | 1280×5120 | M×5120 |
| S3 | MLP down (fc2) | M×5120 | 5120×1280 | M×1280 |

S1 and S2 have K = 1280; S3 (fc2) has K = 5120 — the 5120-dim hidden
activations are the K dimension of the down projection. The Q projection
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

Per GEMM shape × batch, five repetitions after the ten-call warm-up. Measured independently
(not stacked inside one encoder layer — we time one GEMM at a time).

### 2.2. Baseline: rocBLAS via torch.matmul

**Container:** throwaway container from
`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm:main`
(VERIFIED — docker ps/inspect on the live container, 2026-11-27: image
`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm:main` running
`torch 2.10.0+rocm7.13.0a20260513`, `HIP 7.13.26183`).

**Dtype:** `torch.bfloat16` for A, B, and output.

**Device:** `"cuda"` (HIP maps to cuda device index 0).

**Timing:** identical method on both sides — wall clock bracketing the call
with `torch.cuda.synchronize()` barriers immediately before and after. Never
mix methods across sides (GPU events on one side and wall clock on the other
are not comparable; wall clock keeps the launch overhead inside the
measurement on both sides, which is what the decode-shaped §3.4 regime
needs).

```
A = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
B = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")

# warm-up (ten untimed calls, same count as the candidate)
for _ in range(10): torch.matmul(A, B)
torch.cuda.synchronize()

# timed iterations (5 reps, each preceded by sync)
import time
for run in range(5):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    C = torch.matmul(A, B)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    tflops = (2 * M * K * N) / (elapsed_ms / 1000) / 1e12
```

**Autotune and cache state:** rocBLAS hipBLASLt autotunes on first call.
The ten warm-up calls settle the autotune cache. No parameters are reset between
repetitions; autotune state is allowed to persist.

ASSUMED — `torch.matmul` on HIP rocm 7.13 dispatches to rocBLAS via
hipBLASLt/MIOpen heuristics. The exact backend can be confirmed by setting
`TORCH_BLAS_PREFER_HIPBLASLT=1` and verifying absence of MIOpen GEMM in the
rocm profiler.

### 2.3. Candidate: CubeCL HIP bf16 via cubek matmul

**Crate and feature:** `cubecl = { version = "0.11.4", features = ["hip"] }`,
`cubek = { version = "0.3.1", features = ["matmul"] }`. The matmul path is
reached through Burn's CubeCL backend, which routes `Module.forward` `Linear`
ops to `cubek-matmul` (ASSUMED — scoping notes state Burn 0.22.1 pins cubek
0.3.x for GEMM; the exact routing dispatch is in `burn-cubecl` source. The spike
code confirms it by logging the kernel selection).

**Dtype:** bf16 (`half::bf16` in Rust, `Elem::BF16` in CubeCL).

**Autotune:** cubek matmul autotunes on first launch. The coder runs ten
untimed calls per shape+batch (the first triggers autotune + compilation, the
rest settle caches) before the five timed runs — the same warm-up count as
the baseline. The selected configuration is logged:
`MatmulAutotuneKey` (VERIFIED — `cubek-matmul` 0.3.1 exposes
`tune_key::MatmulAutotuneKey`).

**Timing:** wall clock (`Instant::now()`) bracketing the `client.execute()`
call with a preceding and trailing `client.sync()` — identical in form to the
baseline's method. Five repetitions after the ten-call warm-up per
shape+batch combination. (`cubecl::benchmark::Benchmark` exists at 0.11.4 —
VERIFIED on docs.rs — and is an acceptable replacement only if it is used on
every candidate shape; never mix methods across sides.)

```
use std::time::Instant;

// warm-up
for _ in 0..10 { client.execute(workload); } // autotune + compilation + cache settle
client.sync();

// timed
for run in 0..5 {
    client.sync();
    let start = Instant::now();
    client.execute(workload);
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

The ratio is computed as median(candidate TFLOPS) / median(baseline TFLOPS)
per shape — the protocol's "minimum over shapes of median ratios" is
implemented here as the ratio of medians; with five repetitions of one fixed
shape this equals the median of the per-repetition ratios up to measurement
noise, and this spec pins the ratio-of-medians reading.

Gate opens when `min_ratio_b4 ≥ 0.75` AND `min_ratio_b16 ≥ 0.75` AND
numerics pass on **every gated shape** (S1, S2, S3 at batch 4 and batch 16,
§7). A shape that fails numerics is **never dropped from the min** — a
numerics failure on any gated shape closes the gate even if every ratio
passes.

If either ratio fails, or any gated shape fails numerics, spike 001
**FAILS**. Spike 002 still runs (shapes recorded, no gate). Spike 003 is
marked NOT RUN. A consolidated verdict table is written.

## 3. Spike 002: Attention, Conv1d, and STFT Parity

**Question:** How do cubek attention, burn-cubecl conv1d, and burn-signal stft
compare with torch SDPA, MIOpen conv1d, and torch.stft? Ratios recorded, no
hard gate.

### 3.1. Attention

**Baseline:** `torch.nn.functional.scaled_dot_product_attention` on the same
QKV shapes as the candidate. bf16. Five reps after the ten-call warm-up.

**Candidate:** `cubek_attention::forward::launch::launch_attention`. VERIFIED —
docs.rs at cubek-attention 0.3.1, 2026-11-27: `pub fn launch_attention<A:
Routine>(client: &Client, query: TensorBinding, key: TensorBinding,
value: TensorBinding, mask: Option<TensorBinding>, out: TensorBinding,
global_dtypes: &AttentionGlobalTypes, strategy: BlueprintStrategy<A>,
attention_options: AttentionOptions) -> Result<(),
AttentionSetupError>`. Import paths: `Routine` from
`cubek_attention::forward::routines`; `BlueprintStrategy`, `Strategy`,
`TensorArgs`, `AttentionAutotuneKey` from
`cubek_attention::forward::launch`; `AttentionGlobalTypes`,
`AttentionOptions`, `AttentionSetupError` from
`cubek_attention::forward::definition`; `TensorBinding` from
`cubecl::prelude`; `BlackboxAcceleratedRoutine`,
`BlackboxAcceleratedStrategy` from
`cubek_attention::forward::routines::blackbox_accelerated`;
`UnitRoutine` from `cubek_attention::forward::routines::unit`.

The concrete `TensorArgs` (implements `AttentionArgs`) passes Q/K/V via
caller-supplied strides. Stride layout is ASSUMED as `(batch, heads, seq,
d_k)` BHSD-contiguous — verified through stride logging at first launch.
`mask = None` for unmasked Whisper attention.

The candidate runs BOTH `Strategy::Unit(BlueprintStrategy::Inferred(()))`
and `Strategy::BlackboxAccelerated(BlueprintStrategy::Inferred(
BlackboxAcceleratedStrategy { num_planes: 1, seq_q: 1, seq_kv: 1 }))`,
benchmarked as separate variants (VERIFIED — cubek-attention 0.3.1 source,
`src/eval/forward/benchmarks/strategy.rs`). The faster median of the two is
the candidate line; BOTH go in the results JSON. Record
`AttentionAutotuneKey::generate(elem types, total_batches, seq_q, head_dim,
seq_kv, val_dim, attention_mask)` in the results JSON for every repeat.
Also record device plane size — `UnitRoutine::prepare` returns
`AttentionAvailabilityError::PlaneOpsUnavailable` when the device plane
size is below 2. Feature flag: `cubek = { features = ["attention"] }`.

Q, K, V tensors: shape `(batch, 20, 1500, 64)` — (batch, heads, sequence,
d_k) — in bf16, for both sides. M in the GEMM sense (batch × 1500) is **not**
an attention tensor dimension. No attention mask (Whisper encoder is
unmasked). Five reps after the ten-call warm-up.

### 3.2. Conv1d

**Baseline:** `torch.nn.functional.conv1d` with `padding=1`. Two cases matching
the Whisper encoder stem:

| Case | Input (N,C_in,L) | Weight (C_out,C_in,kernel) | Stride | Output (N,C_out,L_out) |
|---|---|---|---|---|
| conv1 | (batch,128,3000) | (1280,128,3) | 1 | (batch,1280,3000) |
| conv2 | (batch,1280,3000) | (1280,1280,3) | 2 | (batch,1280,1500) |

bf16. Five reps after the ten-call warm-up.

**Candidate:** `burn-cubecl` `conv_forward` (VERIFIED — burn-cubecl 0.22.1
`kernel::conv::conv_forward`). bf16. Five reps after the ten-call warm-up.

### 3.3. STFT

Two window configurations, both measured, Whisper's first:

1. **Whisper frontend (STT):** n_fft 400, hop_length 160, win_length 400,
   Hann window, center=True, 16 kHz — 30 s of audio (480 000 samples) yields
   the 3000 frames the encoder consumes. Baseline:
   `torch.stft(input, n_fft=400, hop_length=160, win_length=400,
   window=torch.hann_window(400, device="cuda"), center=True,
   return_complex=True, onesided=True)` (VERIFIED — PyTorch docs at
   <https://pytorch.org/docs/stable/generated/torch.stft.html>). Input: raw
   waveform `(16, 480000)` at 16 kHz.
2. **Codec frontend (TTS, EnCodec/Mimi-class):** n_fft 1024, hop_length 256,
   win_length 1024, Hann window, 24 kHz. Input: raw waveform `(16, 720000)`
   at 24 kHz (30 s).

An STFT takes a waveform — never feed the mel spectrogram through it. bf16 on
both sides (ASSUMED — if `torch.stft` rejects bf16 on this build, fall back
to fp32 for both sides and record the deviation). Five reps after the
ten-call warm-up.

**Candidate:** `burn_signal::stft(signal, window, StftOptions { n_fft,
hop_length, center, onesided, win_length })` (VERIFIED — burn-signal 0.22.1
docs.rs: `pub fn stft` and `StftOptions` with fields n_fft, hop_length,
win_length, center, onesided; there is no `pad_mode` field). bf16. Returns
`[..., n_frames, n_freqs, 2]` with the last dimension holding
[real, imaginary]. Five reps after the ten-call warm-up.

### 3.4. Decode-Shaped Small GEMMs (Launch-Overhead Regime)

These simulate autoregressive TTS decoders where M is small (1–16 tokens) and
kernel launch overhead dominates.

| Shape ID | A (M×K) | B (K×N) | M values |
|---|---|---|---|
| D1 (decoder self-attn Q/K/V) | M×1280 | 1280×1280 | M ∈ {1, 2, 4, 8, 16} tokens per sequence × batch ∈ {1, 4} |
| D2 (decoder cross-attn Q) | M×1280 | 1280×1280 | same as D1 (identical shape, kept as a separate row) |
| D3 (decoder MLP up) | M×1280 | 1280×5120 | same as D1 |
| D4 (decoder MLP down) | M×5120 | 5120×1280 | same as D1 |

Total GEMM M = tokens-per-sequence × batch. Same baseline and candidate
timing discipline as 001. No gate; ratios recorded.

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
live container; VERIFIED — docker inspect speakeasy, 2026-11-27: volume
`speakeasy_speakeasy_models` mounted at `/models`).

VERIFIED — the speakeasy image ships CTranslate2 4.8.2 built from source
against ROCm 10.1 (read from the speakeasy ROCm image's `Dockerfile.rocm`,
lines 75–90).

**Entry point:** `WhisperModel.encode(features)` — encoder-only forward pass.
VERIFIED — `faster-whisper` source at commit
`bced5f04c09967b91ced5d2d605e4c9853b2479e`, method `encode()` at
<https://github.com/SYSTRAN/faster-whisper/blob/bced5f04/faster_whisper/transcribe.py>
(L819): `def encode(self, features: np.ndarray) -> ctranslate2.StorageView`.
Returns `ctranslate2.StorageView`. Takes mel spectrogram features of shape
`(128, 3000)` in float32 — `encode()` adds the batch dimension itself via
`np.expand_dims(features, 0)` (L826), so the caller must NOT pass an
already-batched `(1, 128, 3000)` array.

**Timing:** wall clock from `encode()` call to return. The method copies
the NumPy array to CTranslate2 storage, runs the encoder, and copies the
output back. All latency is included.

```python
import time, numpy as np
import faster_whisper

model = faster_whisper.WhisperModel(
    "/models/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/<hash>",
    device="cuda",
    compute_type="float16",
    local_files_only=True,
)
# <hash> is the snapshot directory inside the HF cache layout — resolve it with
# os.listdir at runtime. The volume is `speakeasy_speakeasy_models` mounted at
# /models (VERIFIED — docker inspect speakeasy, 2026-11-27); the model lives
# under /models/hub/.

mel = np.random.randn(128, 3000).astype(np.float32)  # or load real audio

# warm-up (ten untimed calls, same count as the candidate)
for _ in range(10):
    _ = model.encode(mel)

# timed
for run in range(5):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    output = model.encode(mel)
    torch.cuda.synchronize()  # if torch is importable
    elapsed = time.perf_counter() - t0
    # record
```

ASSUMED — `torch.cuda.synchronize()` works in the speakeasy container because
the venv ships `torch 2.14.0+rocm10.1.0` (VERIFIED 2026-11-27:
`/app/.venv/lib/python3.12/site-packages` contains
`torch-2.14.0+rocm10.1.0.dist-info`; `/app/.venv/bin/python3 -c "import torch"`
succeeds with `torch.cuda.is_available() == True`. The system `python3` has no
torch — always invoke the script with `/app/.venv/bin/python3`). If the import
ever fails, use `hipDeviceSynchronize()` through ctypes on `libamdhip64.so`;
CTranslate2's `encode()` is itself synchronous, so wall-clock `perf_counter`
alone is the accepted fallback.

**What is timed:** the full encoder forward pass (conv1 → conv2 → positional
embed → 32 pre-LN blocks → final layer norm). The mel extraction from raw audio
is NOT included — this is encoder-only.

**RTF (Real-Time Factor):** RTF = elapsed_seconds / 30.0. A 30-second window
processed in 0.5 seconds has RTF = 0.0167.

### 4.2. Candidate: Burn Whisper Encoder on HIP

Kernels deployed through CubeCL HIP. Feature flags:

```toml
cubecl = { version = "0.11.4", features = ["hip"] }
burn = { version = "0.22.1" }
burn-cubecl = { version = "0.22.1", features = ["hip"] }
cubek = { version = "0.3.1", features = ["matmul", "attention", "convolution", "reduce"] }
burn-signal = { version = "0.22.1" }
```

(VERIFIED against the crates.io sparse index, 2026-11-27: `burn` 0.22.1 has NO
backend features — backend selection lives on the backend crates, and
`burn-cubecl` 0.22.1 exposes the `hip` feature. An earlier draft of this spec
wrote `burn = { features = ["cubecl-hip"] }`, which does not exist.)

The Burn Whisper encoder module must:

1. Port the conv1d stem (conv1 + GELU + conv2 + GELU).
2. Load the positional embedding, size 1500×1280, from the checkpoint —
   `model.encoder.embed_positions.weight` (VERIFIED present in the
   safetensors header at the pinned commit, 2026-11-27). It is initialized
   from sinusoids in the HF source and then trained: the checkpoint value is
   the trained one and MUST be loaded, not recomputed. Sinusoids are only
   the initialization fallback if the checkpoint tensor were absent.
3. Implement 32 pre-LN blocks: self-attention + MLP, each as a residual branch.
4. Apply final LayerNorm.
5. Take input `(1, 128, 3000)` in bf16 and return `(1, 1500, 1280)` in bf16.

ASSUMED — Burn's CubeCL backend routes `Linear` ops to cubek matmul, conv1d
ops to `burn-cubecl` `kernel::conv::conv_forward`, and the attention ops
to cubek attention. The spike code confirms the kernel path by logging the
selected kernel at runtime.

**Timing:** wall clock from `module.forward(input)` call to return, with
`client.sync()` before and after. Five repetitions after the ten-call
untimed warm-up.

#### 4.2.1 Amendment (2026-12-01): pins and dtype for M1

The spike 003 re-run (M1.4) uses the pins from the pin bump, not the old
pins of the original spec. The dependency block is from
`spikes/013-pin-bump/harness/Cargo.toml`:

```toml
burn = { git = "https://github.com/tracel-ai/burn", rev = "b4c723732f2819c5952df1a54b9f587b6a3e477a", features = ["rocm", "signal"] }
burn-cubecl = { git = "https://github.com/tracel-ai/burn", rev = "b4c723732f2819c5952df1a54b9f587b6a3e477a", features = ["hip", "fft"] }
burn-signal = { git = "https://github.com/tracel-ai/burn", rev = "b4c723732f2819c5952df1a54b9f587b6a3e477a", features = ["rocm"] }
```

The candidate dtype is F16 (the checkpoint's own dtype). bf16 is a measured
comparison arm. The Burn Whisper encoder module is `WhisperEncoder` as
designed in `spec/m1-whisper-encoder.md`. The CTranslate2 baseline (§4.1,
§5.5) is unchanged — same speakeasy image, same `compute_type="float16"`.

The encoder module at the new pins takes input `(batch, 128, 3000)` in F16
and returns `(batch, 1500, 1280)` in F16.

### 4.3. Pass / Fail

No hard gate. RTF recorded and compared. Findings inform feasibility: RTF
below 1.0 (faster than real-time) is the aspirational floor; RTF below
baseline RTF × 2 is the "worth building" ceiling.

## 5. Baseline Definitions

### 5.1. rocBLAS (Spike 001)

- **API:** `torch.matmul(A, B)` with A, B in `torch.bfloat16` on `device="cuda"`.
- **Warm-up:** ten untimed calls per shape (the warm-up phase).
- **Timing:** wall clock with `torch.cuda.synchronize()` barriers bracketing —
  the same method as the candidate (§6.1). Five repetitions.
- **Cache:** rocBLAS autotune heap persists between repetitions.

### 5.2. torch SDPA (Spike 002)

- **API:** `torch.nn.functional.scaled_dot_product_attention(query, key, value,
  attn_mask=None, dropout_p=0.0, is_causal=False)`. bf16.
- **Warm-up:** ten untimed calls. Five reps.

### 5.3. torch conv1d (Spike 002)

- **API:** `torch.nn.functional.conv1d(input, weight, bias, stride, padding=1)`.
  bf16. Five reps after ten warm-ups.

### 5.4. torch.stft (Spike 002)

- **API:** `torch.stft(...)` on a real waveform with `return_complex=True`.
  bf16 (fp32 fallback per §3.3). Five reps after ten warm-ups.

### 5.5. CTranslate2 Encoder (Spike 003)

- **API:** `model.encode(features)` as described in §4.1.
- **Warm-up:** ten untimed calls. Five reps. Wall clock + GPU sync.

## 6. Candidate Definitions

### 6.1. CubeCL GEMM (Spike 001)

- **Crate:** `cubecl = { version = "0.11.4", features = ["hip"] }`.
- **Backend:** HIP via `cubecl-hip 0.11.4` → `cubecl-hip-sys` ≥ 7.14.6085002
  (resolved from `^7.14.6085001`; VERIFIED — `cubecl-hip` 0.11.4 dependency list at <https://crates.io/crates/cubecl-hip>).
- **Matmul path:** cubek matmul reached through Burn's CubeCL backend.
  ASSUMED — explicit routing confirmed by spike code logging.
- **Warm-up:** ten untimed calls per shape+batch (first triggers autotune +
  compilation; §2.3).
- **Timing:** `Instant::now()` bracketing `client.execute()` with `client.sync()`
  barriers — same method as the baseline (§5.1). Five reps.
- **Kernel config:** logged per shape. Field `matmul_autotune_key` in results.

### 6.2. cubek Attention (Spike 002)

- **Crate:** `cubek = { features = ["attention"] }`.
- **Path:** FlashAttention forward pass, qkv in bf16, no mask.
  VERIFIED — `cubek-attention 0.3.1` `forward` module.

### 6.3. Burn Conv1d (Spike 002)

- **Crate:** `burn-cubecl = { version = "0.22.1", features = ["hip"] }`.
- **Path:** `kernel::conv::conv_forward` with `ConvStrategy` enum.
  VERIFIED — burn-cubecl 0.22.1 module structure.

### 6.4. burn-signal STFT (Spike 002)

- **Crate:** `burn-signal = { version = "0.22.1" }`.  <!-- no `hip` feature: stft is backend-generic -->
- **API:** `burn_signal::stft(signal, window, options)` → `[..., n_frames, n_freqs, 2]`.
  VERIFIED — burn-signal 0.22.1 docs.rs. bf16.

## 7. Numerics

Every spike records numerics alongside performance. The reference is fp32 torch.

**Reference generation:**
1. For GEMM: `C_ref = torch.matmul(A.to(torch.float32), B.to(torch.float32))`.
2. For attention: SDPA in fp32.
3. For conv1d: fp32 conv1d.
4. For STFT: fp32 stft.
5. For encoder line: fp32 encoder forward (torch, same weights).

The reference for the Rust candidate is generated by the torch baseline script
in the baseline container, written to the mounted results directory (§10.4),
and loaded by the candidate from there; the file records shape, dtype and a
content hash so the two sides cannot drift.

**Error metric:** per-row relative Frobenius error, against the same fp32
reference for baseline and candidate alike:

```
RFE_row = || candidate_row - ref_row ||_F / (|| ref_row ||_F + 1e-8)
RFE     = median over rows of RFE_row
```

Quantiles of the per-row RFE (P50, P95, P99, P100) are recorded in the raw
JSON. Absolute-error statistics may be reported alongside but are not
pass/fail criteria — with randn inputs and K = 5120 the outputs have
magnitude ≈ 72, and bf16's eight-bit mantissa puts the absolute rounding
error of a CORRECT kernel around 0.1–1.0 on the largest elements, so any
absolute-error bar tight enough to catch wrong kernels also fails correct
ones.

**Tolerances (baseline-relative, k = 2):**

- A candidate passes a shape when `RFE_candidate ≤ k × RFE_baseline` on the
  same shape and inputs, with k = 2, and no NaN or Inf anywhere in the
  candidate output.
- Rationale: the rocBLAS baseline at bf16 embodies the achievable error on
  this hardware; a correct CubeCL kernel lands near it, while a wrong kernel
  (transposed operands, wrong accumulation, bad tiling) blows past 2×.
- fp16 in spike 003 uses the same baseline-relative rule (the CTranslate2
  baseline is fp16; the Burn candidate runs F16, with bf16 as a measured
  comparison arm; the comparison is made against the same fp32 reference on
  both sides).

**What counts as numerics failure:** `RFE_candidate > 2 × RFE_baseline`, any
NaN or Inf in the candidate output, or a missing reference. If the BASELINE
itself fails against the fp32 reference, record it — it is a measurement
problem, not a candidate failure.

A single NaN or Inf is a numerics failure regardless of count.

If a gated shape fails numerics, the gate CLOSES (§2.4, §9.1) — a shape is
never dropped from the gate's min because it failed numerics, and a numerics
failure overrides passing ratios. If all shapes of one dtype fail numerics,
spike 001 FAILS regardless of perf — we cannot build on wrong math.

## 8. Measurement Discipline

### 8.1. Repetitions

Five repetitions after one ten-call warm-up phase (§5). Report **min** and
**median**, never a single run. The warm-up is not counted in either.

### 8.2. Co-Tenant Snapshot

Before and after **each shape × batch measurement** (every raw-results JSON
object carries its own before/after snapshot):

```bash
docker stats --no-stream --format "{{.Name}},{{.CPUPerc}},{{.MemUsage}},{{.MemPerc}}" \
  $(docker ps --filter "name=speakeasy" --filter "name=insanely-fast" \
     --filter "name=lemonade-server" --filter "name=spike5" -q)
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

One JSON object per shape × batch. Objects are written to a mounted writable
directory (§10.4) and committed next to the spike's code (spikes README:
"results land next to each spike's code") **before** the consolidated verdict
(§9.4) is written — the verdict cites the raw files.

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
  "co_tenants_before": { "docker_stats": "...", "mem_info_vram_used": 12345 },
  "co_tenants_after": { "docker_stats": "...", "mem_info_vram_used": 12345 },
  "container_baseline": "ghcr.io/beecave-homelab/insanely-fast-whisper-rocm:main: torch 2.10.0+rocm7.13, HIP 7.13.26183",
  "container_candidate": "ghcr.io/beecave-homelab/insanely-fast-whisper-rocm:main: cubecl 0.11.4, cubek 0.3.1, Rust 1.98.1",
  "kernel_config_candidate": { "matmul_autotune_key": {} },
  "warm_up_iters": 10,
  "reps": 5,
  "timing_unit": "ms",
  "timing_method": "wall clock + sync (identical on both sides)",
  "elapsed_ms_baseline": [1.23, 1.21, 1.22, 1.24, 1.23],
  "elapsed_ms_candidate": [2.45, 2.41, 2.42, 2.44, 2.43],
  "elapsed_min_ms_baseline": 1.21,
  "elapsed_median_ms_baseline": 1.23,
  "elapsed_min_ms_candidate": 2.41,
  "elapsed_median_ms_candidate": 2.43,
  "tflops_baseline": [63.94, 65.00, 64.46, 63.42, 63.94],
  "tflops_candidate": [32.10, 32.63, 32.50, 32.23, 32.36],
  "ratio_median": 0.507,
  "rfe_row_quantiles_baseline": { "p50": 0.0, "p95": 0.0, "p99": 0.0, "p100": 0.0 },
  "rfe_row_quantiles_candidate": { "p50": 0.0, "p95": 0.0, "p99": 0.0, "p100": 0.0 },
  "rfe_median_baseline": 0.0016,
  "rfe_median_candidate": 0.0018,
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
Each result records both containers' userspace versions (HIP, torch, ROCm).

## 9. Pass / Fail Semantics

### 9.1. Spike 001

```
numerics_pass_001 = all gated shapes (S1, S2, S3 at batch 4 and batch 16) pass §7
if min_ratio_b4 < 0.75 or min_ratio_b16 < 0.75 or not numerics_pass_001:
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

### 9.4. Consolidated Verdict

A single markdown file `spikes/perf-gate-results.md` carries:

```
## Consolidated Perf Gate Verdict

| Spike | Status | Key Finding |
|---|---|---|
| 001 | GATE OPEN / GATE CLOSED | min ratio: X.XX (batch 4), X.XX (batch 16); numerics: PASS/FAIL |
| 002 | COMPLETED | ... |
| 003 | RUNS / NOT RUN | RTF: X.XXX (baseline), X.XXX (candidate) |

**Decision:** BUILD / RE-PLAN / ASSESS
```

The consolidated verdict is written only after every raw-results JSON object
(§8.3) exists and is committed next to its spike's code; each verdict row
cites the raw files it summarizes.

If 001 fails the gate, Decision is RE-PLAN (roadmap re-planned before any
engine code). If 001 opens but 003 RTF > 2× baseline, Decision is ASSESS
(surface bottlenecks, re-planned before committing to Burn backend).

### 9.5. Consolidated verdict (M1.4, 2026-12-03)

With spike 001 open at the bumped pins and spike 003 run, the consolidated
verdict is:

| Spike | Status | Key Finding |
|---|---|---|
| 001 | GATE OPEN | the GEMM ratio met the gate line at the bumped pins (`notes/roadmap-replan.md`, M0.4 row); not re-measured in this record |
| 002 | COMPLETED | the per-kernel ratios recorded with spike 002 in the evidence repository (§9.2); not re-measured in this record |
| 003 | RUNS | encoder-line RTF, batch 1: 0.020740 candidate vs 0.007304 baseline, 2.840× by medians; batch 16: candidate 0.312288, baseline not measured (`crates/colcheia-whisper/results/rtf.md`) |

**Decision:** ASSESS

§9.4's rule applies: spike 001 opened the gate and spike 003's batch-1 RTF is
above 2× the baseline, so the Decision is ASSESS — the bottlenecks are surfaced
(the stem's share of the forward, attention's share of a block, the batch-16
gain, the autotuner's compile-bound first run) and the plan is re-planned before
the backend is committed further.

### 9.6. Addendum (2026-12-04): encoder-line RTF with the stem as F32 unfold + GEMM

Spike 003 is re-measured after the stem moved from Burn's stock `conv1d` to an
F32 unfold plus one matmul (spec §4.2; the construction and its VERIFIED line
are in `spec/m1-whisper-encoder.md`). Same protocol as §9.5: one interleaved
session, ten-call warm-up, five timed repetitions, `client.sync()` brackets,
the CTranslate2 baseline re-measured in the same session, and a co-tenant
snapshot on every rep. VERIFIED — `crates/colcheia-whisper/results/rtf.md`,
"Stem as unfold + GEMM (autotune off)".

| Spike | Status | Key Finding |
|---|---|---|
| 001 | GATE OPEN | unchanged; not re-measured in this record |
| 002 | COMPLETED | unchanged; not re-measured in this record |
| 003 | RUNS | encoder-line RTF, batch 1: 0.010894 candidate vs 0.007489 baseline, **1.455×** by medians (1.460× by minima); batch 16: candidate 0.193776, baseline not measured (`crates/colcheia-whisper/results/rtf.md`) |

**Decision:** BUILD (worth building)

§9.4's rule read for the measured ratio: spike 001 opened the gate and spike
003's batch-1 RTF is now **below 2×** the baseline (1.455× by medians, 1.460×
by minima), so the decision is "worth building" rather than ASSESS. The
bottleneck the earlier ASSESS surfaced — the stem at about half the forward —
is closed: the stem stage now measures 0.011649 s at batch 1 (3.34 % of the
forward, 0.039 % of the 30 s window) and 0.293782 s at batch 16 (3.96 %,
0.979 %), against the stock stem's 0.305493 s (48.80 %) and 4.389749 s
(46.83 %). The block loop is now essentially the whole forward, and inside a
block the attention branch is about four fifths. The batch-16 candidate is not
compared with a batch-16 baseline: `WhisperModel.encode` takes one unbatched
`(128, 3000)` mel and adds batch size 1 itself, so no batch-16 entry point is
invoked (VERIFIED — `crates/colcheia-whisper/results/rtf.md`).

ASSUMED — both reference images are still present and runnable on the host.
The record names the two userspace stacks it compared: the candidate is
`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm` (torch
2.10.0+rocm7.13.0a20260513, HIP 7.13.26183) and the baseline is
`ghcr.io/donicrosby/speakeasy:rocm` (CTranslate2 4.8.2, faster-whisper 1.2.1,
torch 2.14.0+rocm10.1.0, HIP 7.16.26385); the comparison holds because they
share one kernel driver and one GPU.

### 9.7. Addendum (2026-12-04): the decoder line (encoder + greedy decoder)

The decoder line is measured under the §9.5 protocol — one interleaved
session, the baseline re-measured in it, a co-tenant snapshot on every rep —
with the encoder forward and the production `greedy_decode` loop timed apart.
The baseline is `Whisper.generate` with `beam_size=1` (greedy). VERIFIED —
`crates/colcheia-whisper/results/rtf.md`, "Decoder line (greedy, autotune
off)".

| Arm | Median (s) | RTF (median) = median / 30 |
|---|---:|---:|
| Burn encoder + greedy decoder (444 tokens, autotune off) | 5.993635 | 0.199788 |
| CTranslate2 4.8.2, greedy (`beam_size=1`) | 1.136068 | 0.037869 |

Ratio: **5.276×** by medians (5.287× by minima). §9.4's rule → **ASSESS**
(above 2×). The decoder is the whole window (94.4 %; the encoder is 5.7 %):
444 generated steps at 12.737 ms each, and 380 measured kernel launches per
step (the runtime's execution observer; §8.2's ~80-per-step estimate is 4.75×
low because the attention op is burn's composed fallback and LayerNorm is nine
composed kernels). The conformance record's 117.8 ms/step for the same loop is
a single un-timed run of the dev-profile binary; the profile and the
first-contact kernel compilation account for the difference (see
`crates/colcheia-whisper/results/rtf.md`, "The step against the conformance
record"), with the dev-profile binary's warm figure and that run's device clock
unmeasured. Probe peaks at batch 1: **1.084 GiB (1.164 GB)** process-tree
RSS, **1.930 GiB (2.072 GB)** GTT delta.

## 10. Container Plan

### 10.1. Baseline Containers

| Spike | Container | Image | Key Libraries |
|---|---|---|---|
| 001, 002 | throwaway `baseline-001` | `ghcr.io/beecave-homelab/insanely-fast-whisper-rocm:main` | torch 2.10.0+rocm7.13, HIP 7.13.26183 |
| 003 | throwaway `baseline-003` | `ghcr.io/donicrosby/speakeasy:rocm` | CTranslate2 4.8.2, ROCm 10.1 |

Baseline-001/002 uses the same image as the live `insanely-fast-whisper-rocm`
container, but a fresh throwaway instance (never the live container — card
ruling). GPU devices: `--device /dev/kfd --device /dev/dri`.

Baseline-003 uses the speakeasy image with models volume mounted read-only:
`- v speakeasy_speakeasy_models:/models:ro` (card ruling).

### 10.2. Candidate Container

**Image:** `ghcr.io/beecave-homelab/insanely-fast-whisper-rocm:main` (same as
baseline 001/002). This image carries the HIP 7.13 runtime libraries:
(VERIFIED — docker exec in the live image, 2026-11-27:
`/opt/rocm/core-7.13/lib` holds unversioned `libamdhip64.so` and
`libhiprtc.so` alongside their `.so.7` files). The directory is NOT in
`ldconfig` and the image env leaves `LD_LIBRARY_PATH` empty, so the
`LD_LIBRARY_PATH` export in §10.4 is REQUIRED; the §10.3 symlink step is a
no-op in this image (the unversioned names already exist) and matters only
in wheel-bundled layouts like speakeasy's.

**Why this image:** it provides the HIP runtime CubeCL HIP needs at runtime.

**Build inside the container:** the candidate builds inside the ROCm
container, not in the sandbox — a sandbox-built binary must then run against
the container's glibc, and nothing in the spec checks that ABI assumption.
Bind-mount the coder's own worktree plus persistent cargo/target volumes
into the container:

```
- v <your worktree>:/workspace
- v <persistent cargo registry volume>:/cargo-registry
- v <persistent target volume>:/workspace/target
```

Never mount the shared checkout — it sits on `main`, carries no spike code,
and is read-only for workers.

**Fallback (only if the in-container build is impossible):** build in the
sandbox and copy the binary in, after verifying `rustc --version` runs
inside the container against the bind-mounted toolchain — the sandbox Rust
1.98.1 being ABI-compatible with the container's libc is an ASSUMED property
that must then be checked explicitly. If it fails, install Rust in the
container at startup:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.98.1
```

### 10.3. HIP Library Loading Fix

cubecl-hip-sys loads HIP libraries at runtime via `libloading`. The
`library_names()` function probes for these filenames on Linux (VERIFIED —
`cubecl-hip-sys/src/dynamic.rs`, tag v7.14.6085002 at
<https://github.com/tracel-ai/cubecl-hip/blob/v7.14.6085002/crates/cubecl-hip-sys/src/dynamic.rs>):

```rust
vec![
    format!("lib{name}.so"),
    format!("lib{name}.so.1"),
    format!("lib{name}.so.0"),
]
```

Where `name` is `"amdhip64"` or `"hiprtc"`. It does NOT probe `.so.7` or other
versioned suffixes.

**Pitfall:** if the container's HIP libraries are versioned (e.g.,
`libamdhip64.so.7` with no `libamdhip64.so`), the loader finds nothing
and `is_available()` returns false. The error is silent — CubeCL reports "no
devices" because it never loaded the library.

**Fix (ASSUMED — must be verified per container at runtime):**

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

`<worktree>` below is the implementer's own worktree, never the shared
checkout. Every command mounts a writable results directory — the containers
run with `--rm`, so anything written to the container filesystem is lost, and
the raw results JSON (§8.3) is a deliverable.

The pinned evidence repository is `colcheia-spikes`. The baseline spike source and result directory are `spikes/001-gemm-parity/baseline_gemm.py` and `spikes/001-gemm-parity/results/` in that repository. Mount the repository at `/workspace/spikes` for the commands below.

**Baseline 001/002 (torch):**

```bash
docker run --rm --name baseline-001 \
  --device /dev/kfd --device /dev/dri \
  -v <spikes-repository>:/workspace/spikes \
  -v <spikes-repository>/001-gemm-parity/results:/results \
  ghcr.io/beecave-homelab/insanely-fast-whisper-rocm:main \
  python3 /workspace/spikes/001-gemm-parity/baseline_gemm.py --out /results
```

(Spike 002's baseline runs the same way against
`spikes/002-attention-conv-stft-parity/baseline_attn_conv_stft.py`.)

**Candidate 001:**

```bash
# Build INSIDE the container (§10.2): bind-mount the worktree plus persistent
# cargo/target volumes, then cargo build there.
docker run --rm --name candidate-001 \
  --device /dev/kfd --device /dev/dri \
  -v <worktree>:/workspace \
  -v <spikes-repository>:/workspace/spikes \
  -v <cargo-registry-volume>:/cargo-registry \
  -v <spikes-repository>/001-gemm-parity/results:/results \
  ghcr.io/beecave-homelab/insanely-fast-whisper-rocm:main \
  /bin/bash -c '
    export CARGO_HOME=/cargo-registry
    cd /workspace/spikes/001-gemm-parity && cargo build --release
    export LD_LIBRARY_PATH=$(dirname $(find / -name "libamdhip64.so*" -type f 2>/dev/null | head -1))
    ./target/release/spike-001-candidate --out /results
  '
```

Baseline 001/002 use the pinned `colcheia-spikes` checkout at `/workspace/spikes`; their output directory lives inside that checkout. Baseline 003 was never run because spike 001 closed the gate, so its harness and result directory do not exist; this command is retained as a future-run template only.

**Baseline 003 (CTranslate2):**

Not run because spike 001 closed the gate. The pinned evidence repository records the status in `spikes/perf-gate-results.md`; it contains no baseline-003 harness or result directory.

## 11. Risks and Unknowns

| # | Risk | Resolution | Owner |
|---|---|---|---|
| R1 | cubecl-hip-sys bindings may be ABI-incompatible with the HIP 7.13 runtime in the candidate image. | VERIFIED — cubecl-hip-sys at tag v7.14.6085002 (`crates/cubecl-hip-sys/src/hipconfig.rs`): `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE` (L6) and `CUBECL_HIP_SYS_HIP_VERSION_DEFAULT` (L7) exist; `build.rs` reads the override first via `get_hip_patch_version_from_env()` and validates it against the Cargo.toml feature list. Selection order at v7.14.6085002 (`build.rs` L34–64): (1) `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE` env → validated → `set_hip_feature` → return; (2) `hipconfig --version` → `get_hip_patch_version()` → parses patch from third version component → `set_hip_feature` WITHOUT validation (L43–46); (3) `CUBECL_HIP_SYS_HIP_VERSION_DEFAULT` env → validated → `set_hip_feature` → return; (4) latest `hip_*` feature from Cargo.toml → warning → choose. The override mechanism requires cubecl-hip-sys ≥ 7.14.6085002 (`^7.14.6085001` resolves to 6085002; commit Cargo.lock with that resolution and record the resolved version in every results file). The container's HIP 7.13 → `hipconfig --version` → patch `26183` — not in the supported set `{41134, 42131, 42133, 42134, 43482, 43483, 43484, 51831, 52802, 53211, 60850}` — and the hipconfig path never validates, so it would `set_hip_feature("26183")` and break the build silently. Workflow: set `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850` (the highest supported patch) and verify the CubeCL probe binary. NEVER set a `hip_*` cargo feature manually — `set_hip_feature` panics on that path. | Coder |
| R2 | `libamdhip64.so` symlink missing in candidate container. | Apply the symlink fix (§10.3) and verify with `cubecl::Device::default()`. If fix fails, record the actual library filenames and note which symlink was needed. | Coder |
| R3 | Burn's CubeCL backend may not route `Linear` to cubek matmul in all cases. | Instrument the candidate binary to log the kernel selected at runtime. If a shape falls back to a generic path, record the ratio for both paths and note the fallback. | Coder |
| R4 | cubek attention 0.3.1 may not support unmasked self-attention at batch 16 (sequence 1500, 20 heads, d_k 64). | Test with decreasing batch. If batch 16 fails (OOM or timeout), record batch 8 as the top end and note the limit. | Coder |
| R5 | CTranslate2 encoder via speakeasy image may not match the live server's exact configuration (e.g., different `intra_threads` / `inter_threads`). | Match the live server's `WhisperModel` constructor arguments. Read them from the live server if accessible (e.g., inspect its environment variables or process args). | Coder |
| R6 | Whisper encoder weights not cached locally (only CTranslate2 conversion). Burn encoder needs original HuggingFace safetensors. | Download from HuggingFace Hub at `openai/whisper-large-v3-turbo` using `huggingface_hub.snapshot_download()`. The HF cache is shared. If download bandwidth is limited, pre-fetch and record hash. | Coder |
| R7 | GPU may be memory-constrained with co-tenants, especially for batch=16 encoder shapes. | Run `docker stats --no-stream` before each batch size. If allocation fails, record OOM and continue with smaller batch sizes. | Coder |
| R8 | `torch.cuda.synchronize()` may not be available in the speakeasy container (the torch there is ROCm 10.1 from pip wheels). | Fall back to `ctypes.CDLL("libamdhip64.so").hipDeviceSynchronize()` or count on CTranslate2's own sync (its encoder call is synchronous). | Coder |
| R9 | Autotune state may drift between repetitions in the candidate. | Log the selected kernel configuration for every repetition, not just the first. If it changes, record the sequence and use the median of the last three (settled) reps. | Coder |
| R10 | Burn 0.22.1 `conv_forward` may only support 2D convolution and not 1D. | If `conv_forward` rejects 1D inputs, reshape to `(1, C_in, L)` 2D (height=1) and verify the kernel still dispatches to cubek convolution. | Coder |
| R11 | MIOpen conv1d in bf16 may be unsupported or fall back on gfx1151. | If `torch.nn.functional.conv1d` errors in bf16, run the conv1d comparison in fp32 on both sides and record the deviation. | Coder |

---

## 12. Deliverables

The coder produces:

1. `spikes/001-gemm-parity/baseline_gemm.py` — torch bf16 baselines for all GEMM shapes
2. `spikes/001-gemm-parity/src/main.rs` — CubeCL HIP bf16 candidate
3. `spikes/002-attention-conv-stft-parity/baseline_attn_conv_stft.py` — torch baselines
4. `spikes/002-attention-conv-stft-parity/src/main.rs` — CubeCL HIP candidate
5. **Not produced.** The spike-003 CTranslate2 baseline was not run; see the gate result at `spikes/perf-gate-results.md`.
6. **Not produced.** The spike-003 Burn encoder candidate was not run; see the gate result at `spikes/perf-gate-results.md`.
7. `spikes/perf-gate-results.md` — consolidated verdict
8. Raw results: one JSON object per §8.3 per shape × batch, committed under
   each spike's `results/` directory, plus the fp32 reference files (§7) —
   these MUST exist and be committed before the consolidated verdict is
   written (§9.4)

Each spike directory follows the spikes README convention (spikes/README.md):
a README carrying `Verdict: VALIDATED | PARTIAL | INVALIDATED`.

---

## Appendix A: Reference Material

- Whisper config: <https://huggingface.co/openai/whisper-large-v3-turbo/raw/f1baaf0c070fd03fc67d773bebeff75023422b6d/config.json>
- Whisper encoder source: <https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/modeling_whisper.py>
- CubeCL: `crate cubecl 0.11.4` at <https://crates.io/crates/cubecl>
- CubeCL HIP: `crate cubecl-hip 0.11.4` at <https://crates.io/crates/cubecl-hip>
- CubeCL HIP Sys: `crate cubecl-hip-sys ≥ 7.14.6085002` at <https://crates.io/crates/cubecl-hip-sys>
  - Dynamic loader source: <https://github.com/tracel-ai/cubecl-hip/blob/v7.14.6085002/crates/cubecl-hip-sys/src/dynamic.rs>
- CubeK: `crate cubek 0.3.1` at <https://crates.io/crates/cubek>
- CubeK Matmul: `crate cubek-matmul 0.3.1` at <https://docs.rs/cubek-matmul/0.3.1/>
- CubeK Attention: `crate cubek-attention 0.3.1` at <https://docs.rs/cubek-attention/0.3.1/>
- Burn Signal: `crate burn-signal 0.22.1` at <https://docs.rs/burn-signal/0.22.1/>
- Burn CubeCL: `crate burn-cubecl 0.22.1` at <https://docs.rs/burn-cubecl/0.22.1/>
- faster-whisper: source at <https://github.com/SYSTRAN/faster-whisper/blob/bced5f04/faster_whisper/transcribe.py>
- Speakeasy Dockerfile: the speakeasy ROCm image's `Dockerfile.rocm` (read 2026-11-27)
- PyTorch STFT: <https://pytorch.org/docs/stable/generated/torch.stft.html>
- Colcheia scoping: `notes/2026-11-27-scoping.md`
