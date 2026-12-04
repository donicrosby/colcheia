# M1: the Burn Whisper encoder — design spec

**Status: Draft 2026-12-01.** M1 is the first engine code: a
Whisper-large-v3-turbo encoder in Burn that matches the PyTorch reference,
with the first end-to-end RTF number on this box. This document is the design
for the four sub-milestones of table M1 in `notes/roadmap-replan.md`: the
encoder module (M1.1), the weight loader (M1.2), the conformance harness
(M1.3), and the encoder-line RTF measurement (M1.4).

Pins at design time: burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`
(0.23.0-pre.3), cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`
(0.12.0-pre.2), cubek `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`
(0.4.0-pre.2). Read from `AGENTS.md`, 2026-12-01.

---

## 1. Scope

### 1.1 What M1 builds

| ID | Milestone | Deliverable |
|---|---|---|
| M1.1 | Burn Whisper encoder module | Stock Burn `conv1d` at the bumped pins for the conv stem + 32 pre-LN blocks + final LN in Burn; Whisper log-mel frontend on burn-signal's native STFT |
| M1.2 | Weight loader | safetensors → Burn record, positional embedding loaded from checkpoint |
| M1.3 | Encoder conformance harness | Golden logits test vs PyTorch fp32 reference; property tests |
| M1.4 | Encoder line RTF vs CTranslate2 | RTF comparison and bottleneck breakdown including stem share, frontend share, per-block share |

M1 delivers a verified encoder that matches the PyTorch reference.

### 1.2 What M1 does not build

- The decoder, server, scheduler — these are M2 and beyond.
- Hand-written kernels — the stem runs on stock Burn `conv1d`
  (VALIDATED at `spikes/014-conv-retime/`); the hand-written conv kernel
  stays unpromoted (`spikes/007-conv1d-kernel/`, INVALIDATED).
- The NPU lane — parked per Decision 5 of the roadmap.
- Any quantization or INT8/INT4 path.
- Cross-backend parity — M1 targets HIP only.

---

## 2. Crate and workspace layout

**Decision.** One model crate under `crates/colcheia-whisper/`. No kernel
crate.

**Reasoning.** The README lock says "isolate every dependency behind one
`kernel` crate." The reading confirmed from the README and
the stem outcome is that the isolation rule binds cubecl and cubek, which
model code never names. A `crates/colcheia-kernel/` is created only when a
hand-written kernel is promoted, and none is. The model crate depends on
burn, burn-cubecl, burn-signal and burn-store directly; no kernel crate
sits between them.

### 2.1 Root workspace

The root `Cargo.toml` workspace:

```toml
[workspace]
members = ["crates/colcheia-whisper"]
```

The spike harnesses live in the `colcheia-spikes` repository and never see
this workspace. The workspace has one root `Cargo.lock` resolving exactly
one burn, one cubecl and one cubek at the pinned revs.

### 2.2 `crates/colcheia-whisper/Cargo.toml`

```toml
[package]
name = "colcheia-whisper"
version = "0.1.0"
edition = "2021"
publish = false

[features]
default = ["autotune"]
autotune = ["burn/autotune"]

[dependencies]
burn = { git = "https://github.com/tracel-ai/burn", rev = "b4c723732f2819c5952df1a54b9f587b6a3e477a", default-features = false, features = ["rocm", "signal", "std", "persistence", "cubecl"] }
burn-cubecl = { git = "https://github.com/tracel-ai/burn", rev = "b4c723732f2819c5952df1a54b9f587b6a3e477a", default-features = false, features = ["hip", "fft", "std", "persistence"] }
burn-signal = { git = "https://github.com/tracel-ai/burn", rev = "b4c723732f2819c5952df1a54b9f587b6a3e477a", default-features = false, features = ["rocm", "std"] }
burn-store = { git = "https://github.com/tracel-ai/burn", rev = "b4c723732f2819c5952df1a54b9f587b6a3e477a", default-features = false, features = ["std", "safetensors", "memmap"] }
serde_json = "=1.0.154"

[dev-dependencies]
burn = { git = "https://github.com/tracel-ai/burn", rev = "b4c723732f2819c5952df1a54b9f587b6a3e477a", default-features = false, features = ["flex", "std"] }

[[bin]]
name = "whisper-conform"
path = "src/bin/conform.rs"

[[bin]]
name = "whisper-rtf"
path = "src/bin/rtf.rs"
```

VERIFIED — the three burn git dependencies match the pin-bump harness's
(`spikes/013-pin-bump/harness/Cargo.toml`); the harness also carries
`half`, `serde_json` and `sha2` which the model crate does not need,
plus `burn-store` which the model crate adds.

**Amendment (2026-12-03).** The delivered manifest differs from the block
above in four deliberate ways, each required by the measured autotune-off
path or by the CPU tests; the dependency pin and the one-burn /
one-cubecl / one-cubek lock claims are unchanged (VERIFIED — `Cargo.lock`
at the pin resolves exactly one `burn`, one `cubecl` and one `cubek`):

- `default-features = false` on `burn`, `burn-cubecl`, `burn-signal` and
  `burn-store`, with the used features named back (`std`, `persistence` on
  the first two; `std` on `burn-signal`; `std`, `safetensors`, `memmap` on
  `burn-store`). Burn's default feature set pulls `burn-dataset`,
  `burn-train`, `burn-remote` and `burn-router` and their transitive graph,
  which the model crate does not use.
- The crate's own `autotune` feature forwards to `burn/autotune` and is the
  default, so a functional run builds `--no-default-features` and a
  measurement build keeps the tuner on.
- `burn` also takes the `cubecl` feature, which the type-erased
  `Device::rocm` path and `burn::cubecl` need at this pin.
- `serde_json` is a dependency (the timing harness emits JSON) and `burn`
  with the `flex` backend is a dev-dependency (the loader's key-proof test
  builds the encoder without a GPU).

### 2.3 Source layout

```
crates/colcheia-whisper/
  Cargo.toml
  src/
    lib.rs              # re-exports
    frontend.rs         # WhisperFrontend: audio → log-mel
    encoder.rs          # WhisperEncoder: mel → (batch, 1500, 1280)
      block.rs          # WhisperEncoderBlock
      stem.rs           # ConvStem
    loader.rs           # weight loading from safetensors
    bin/
      conform.rs        # conformance harness binary
```

The encodable line is `crates/colcheia-whisper/` — no `model/` or `engine/`
prefix because the crate itself is the model component of the engine.

---

## 3. Dtype policy

**Decision.** The engine runs the checkpoint's own dtype, F16. bf16 is a
measured comparison arm at M1.4 only. The frontend (§4.1) is the sole
exception: it computes its log-mel pipeline internally in f32 and casts to
F16 at the output boundary, matching the reference's f32/f64 precision and
avoiding F16 subnormal underflow at the 1e-10 clamp.

**Evidence.**

- The checkpoint `model.safetensors` holds 587 tensors, all F16 (VERIFIED —
  safetensors header read on disk, 2026-12-01; sha256
  `542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1`).
- The CTranslate2 baseline runs `compute_type="float16"`. M1.4 compares at
  the same width.
- f16 is a fully supported element type in burn-cubecl at the pin: it
  implements `CubeElement` (:55), `FloatElement` (:58-62) and
  `MatmulElement` (:78-79) (VERIFIED —
  `crates/burn-cubecl/src/element.rs:55-79` at `b4c723732`).
- The cubek attention tile-DSL routines register F16 as a verified query
  element (VERIFIED — `crates/cubek-attention/src/kernels/tensors.rs:279-283`
  at the cubek pin `736edc96`).
- Cubek matmul F16 acceptance is VERIFIED
  (`crates/cubek-matmul/src/kernels/dense/inputs.rs:29` at the cubek pin
  `736edc96`).
- Conv and STFT acceptance at F16 is ASSUMED — conv runs through
  burn-cubecl's elementwise path, and STFT delegates to `bluestein_dft`
  whose chirp and kernel tables are computed at the tensor dtype.
- Reduce accumulation is widened, not at the input dtype: sums, products
  and means accumulate in f32/i32/u32 (VERIFIED —
  `crates/cubek-reduce/src/kernels/problem.rs:53-55` at `736edc96`).
- LayerNorm has no dedicated cubek gate at the pin; it decomposes into
  reduce + elementwise primitives (VERIFIED —
  `crates/burn-backend/src/backend/ops/modules/base.rs:1168` at
  `b4c723732`). Burn's LayerNorm implementation widens the input tensor to
  F32 for the full operation when its accumulation dtype requires it
  (VERIFIED — `crates/burn-nn/src/modules/norm/layer.rs:forward` at
  `b4c723732`).
- Softmax computes in the input tensor dtype, with no explicit widening:
  the fallback evaluates max/sub/exp/sum/div on the scores tensor (VERIFIED —
  Burn `b4c723732`, `crates/burn-backend/src/backend/ops/modules/attention.rs`
  `Softmax::new`, and `crates/burn-backend/src/backend/ops/activation.rs:235-241`).
  At F16 the scores remain F16 through those operations on this path. The first
  failing layer is before block 0, so softmax is not the source of that initial
  mismatch; its F16 numerics remain unverified against the reference.
- GELU runs through burn-cubecl's elementwise unary path (VERIFIED —
  `crates/burn-cubecl/src/ops/activation.rs:11-13` at `b4c723732`). At that
  pin, Burn's exact-erf GELU receives F16 tensors as F16 and returns the same
  dtype (VERIFIED — `crates/burn-tensor/src/tensor/activation/base.rs`
  `gelu`, plus `crates/burn-cubecl/src/ops/activation.rs:11-13`, at
  `b4c723732`). GELU is unchanged: an F32 A/B of all three GELUs moved the
  golden only from 2.4232× to 2.4117×, so it is not the fix.
- The stem convolutions are the measured cause of the residual. The fp32 torch
  reference computes the convolution products in F32 before storing F16; the
  torch F16 baseline's measured stem per-row RFE of 2.59540669e-4 is evidence
  that its accumulation is not F16-losing (conformance.md §6.1). Burn's F16 `conv1d`
  Direct path — the default with autotune disabled — accumulated in F16
  (VERIFIED — burn
  `crates/burn-cubecl/src/kernel/conv/base.rs:40-41,82` and
  `crates/burn-cubecl/src/kernel/conv/direct.rs:22,66,75` at `b4c723732`;
  cubek `crates/cubek-convolution/src/kernels/forward/direct.rs:46,78,313`
  at `736edc96`). Running both `Conv1d` layers in F32 arithmetic and narrowing
  the result back to F16 moved the golden ratio from 2.4232× to **1.0418×**
  (PASS) and the stem output's per-row RFE from 17.34× the F16 baseline to
  1.0006×. The stem computes that F32 arithmetic as an unfold plus one matmul
  (§4.2; VERIFIED — `crates/colcheia-whisper/src/encoder/stem.rs`,
  `conv_f32_unfold_matmul`), which passes the golden at 1.0492× with the stem
  per-layer ratio at 1.0003×. The measured per-layer and golden numbers are in
  `crates/colcheia-whisper/results/conformance.md`.
- The safetensors store reads F16 bytes and maps them to Burn's `DType::F16`
  through the default `IdentityAdapter` (VERIFIED — default binding at
  `crates/burn-store/src/safetensors/store.rs:141-142`, adapter struct at
  `adapter.rs:201-206`, F16 map at `store.rs:1127`; all at `b4c723732`).
  The `IdentityAdapter` preserves the stored dtype without conversion.

**Conversion at load.** No conversion — the safetensors bytes are F16, Burn
loads them as f16 through the default identity path. A dtype conversion at
load is a decision the spec states; this one states the identity path.

**What M1.4 measures.** The f16 encoder line at batch 1 and 16, plus a bf16
comparison arm at the same batches. The bf16 arm weights are the same
safetensors file loaded with `FloatCastAdapter::to(DType::BF16)`, which
casts every float tensor to BF16 regardless of source dtype (VERIFIED —
`crates/burn-store/src/adapter.rs:375-403` at `b4c723732`; that doc
names exactly this use: "BF16 safetensors into an F16 model").
`HalfPrecisionAdapter` only casts F16↔F32 and passes BF16 through
unconverted (VERIFIED — `adapter.rs:356-361`: `DType::F16 => DType::F32,
_ => return tensor`), so loading the F16 checkpoint through the
HalfPrecisionAdapter yields the F16 arm again — the bf16 arm would silently
not exist. The FloatCastAdapter is re-exported at
`crates/burn-store/src/lib.rs:96` (block :95-98).

---

## 4. The module tree

The loader strips `model.encoder.` and maps the names to the module fields one-to-one modulo
the stem rename and the LayerNorm parameter names: checkpoint `conv1.*`/`conv2.*` become
`stem.conv1.*`/`stem.conv2.*`, and checkpoint normalization `weight`/`bias` become Burn
`gamma`/`beta`. Every other field name and layer index is preserved.

### 4.1 WhisperFrontend

```rust
#[derive(Module, Debug)]
struct WhisperFrontend {
    mel_filters: Tensor<2>,  // (128, 201), loaded from a committed npy, not the safetensors
}
```

**Input:** raw audio waveform `(batch, samples)` at 16 kHz.

**Output:** log-mel spectrogram `(batch, 128, 3000)`, in F16 — computed
internally in f32 and cast to F16 at the output, matching the reference's
f32/f64 precision.

**Pipeline** (VERIFIED against the pin-bump harness —
`spikes/013-pin-bump/harness/src/runner.rs` lines 290-304 at the pin;
torch reference parity 4.6e-08 at spike 013 README:113; this is the pipeline —
the code follows it verbatim):

1. STFT via `burn::signal::stft` with `StftOptions { n_fft: 400,
   hop_length: 160, win_length: Some(400), center: true, onesided: true }`
   and a Hann window. center/reflect matches the reference (VERIFIED —
   `crates/burn-signal/src/functions/stft.rs:18` at `b4c723732`).
   - VERIFIED — `stft.rs:68-72` at `b4c723732`; the `Default` impl
     returns `Self::new(400)`, matching Whisper's frontend.
   - The `rfft` call inside `stft` routes to `bluestein_dft` when
     `n_fft` is 400 (non-power-of-two), VERIFIED —
     `crates/burn-signal/src/functions/fft.rs` at `b4c723732`.
   - The chirp and kernel tables are built on the device at the tensor
     dtype, not in f64 on the host. ASSUMED — source path traced through
     `bluestein_dft` in `fft.rs`; the chirp is computed from `Tensor` ops
     on the backend.

2. Power: `re*re + im*im` from the STFT output `[..., n_frames, n_freqs,
   2]`. The reference computes power `|X|²` (`power=2.0`; torch path
   `.abs()**2`), not magnitude. Done inline: extract the real and imaginary
   slices, square and sum.

3. Frame drop: take `frames = dims[1] - 1` from the power tensor, then
   `power.narrow(1, 0, frames)`. For a 30 s input at 16 kHz (480000
   samples), the STFT with `hop_length=160` and `center=true` produces
   3001 frames; dropping the last yields 3000 — matching the reference's
   `log_spec[:, :-1]`.

4. Mel projection: swap dims 1↔2 to get `(batch, n_freqs, 3000)` and matrix
   multiply with the 128×201 mel filterbank — `mel_filterbank.unsqueeze::<3>()
   .matmul(power)`. The filterbank is a constant tensor in the frontend (not
   loaded from the safetensors checkpoint — Whisper checkpoints do not ship
   the filterbank; the Hugging Face `WhisperFeatureExtractor` computes it
   from the sampling rate).

5. Natural log and max-8 floor: `clamp_min(1e-10)`, `log()`, then take
   `max` of the natural-log tensor, then `mul_scalar(1.0 / LN_10)`, then
   `clamp_min(max / LN_10 - 8.0)`. The max is taken on the natural-log
   values before the LN_10 division, matching the reference (VERIFIED —
   `spikes/013-pin-bump/harness/src/runner.rs` lines 300-302 at the pin:
   `log.max()` at `:300`, then the division and clamp at `:301-302`).
   The floor 1e-10 in f32 is safe (f32's smallest subnormal is ~1e-45).

6. Normalize: `(x + 4.0) / 4.0`. The reference's `(log_spec + 4.0) / 4.0`
   maps the log-mel into [0, 1].

All steps — STFT through normalize — compute in f32. The final cast to F16
happens at the frontend's output boundary. This is the only pipeline stage
that internally uses f32; §3 states this as the exception to "F16
throughout."

**Decision 3 consequence.** The engine calls burn-signal's native STFT with
`n_fft = 400`. The spike's `rfft_400`
(`spikes/010-stft-bluestein-400/src/main.rs`) stays spike evidence, not
engine code, provided the native path passes the same oracle at the pin.
That verification is M1.3 work (§6.2: the frontend conformance sub-harness).

**If the native path fails the oracle:** the spec falls back to wrapping the
spike's `rfft_400`, adapted to the API surface at the pin (the pin-bump
README's adaptations list: `StftOptions` takes named fields; the return is
`[..., n_frames, n_freqs, 2]`). The frontend module acquires an `rfft_400`
method that replaces the internal `rfft` call.

### 4.2 ConvStem

```rust
#[derive(Module, Debug)]
struct ConvStem {
    conv1: Conv1d,
    conv2: Conv1d,
}
```

**conv1:** `Conv1d(128, 1280, kernel_size=3, stride=1, padding=1)` → GELU.

**conv2:** `Conv1d(1280, 1280, kernel_size=3, stride=2, padding=1)` → GELU.

Both use the type-erased `Conv1d` from `burn::nn` for their parameters and
state names. The forward does not call `burn::tensor::module::conv1d`: it
computes each convolution as an unfold plus one matmul.

Each convolution runs in F32 arithmetic and narrows its result back to F16
(`crates/colcheia-whisper/src/encoder/stem.rs`, `conv_f32_unfold_matmul`),
computed as an unfold plus one matmul rather than a convolution: pad the
input by the module's symmetric explicit padding, take one
`narrow(2, k, sampled_span)` + `slice(s![.., .., ..; stride])` window per
kernel tap `k`, concatenate the windows along the channel axis, transpose to
`(batch, output_length, kernel · channels)`, multiply once in F32 against the
weight transposed and reshaped to `(kernel · channels, outputs)`, transpose
back, add the bias, and narrow. The construction serves symmetric explicit
padding, `groups = 1` and `dilation = 1` only; the helper rejects any other
`PaddingConfig1d` with a clear message rather than mis-padding. The fp32 torch
reference computes the convolution products in F32 before storing F16; the
torch F16 baseline's measured stem per-row RFE of 2.59540669e-4 is evidence
that its accumulation is not F16-losing (conformance.md §6.1). Burn's F16 `conv1d`
Direct path — the default with autotune disabled — accumulated in F16
(VERIFIED — burn
`crates/burn-cubecl/src/kernel/conv/base.rs:40-41,82` and
`crates/burn-cubecl/src/kernel/conv/direct.rs:22,66,75` at `b4c723732`;
cubek `crates/cubek-convolution/src/kernels/forward/direct.rs:46,78,313`
at `736edc96`). That was the measured 2.42× residual (spec §3,
`crates/colcheia-whisper/results/conformance.md`).

VERIFIED — the construction compiles at the pin, its value test reproduces a
host-side convolution for stride 1 and stride 2 at batch 2, and the
F32-arithmetic stem passes the golden at **1.0492×** with the stem per-layer
ratio at 1.0003× (`crates/colcheia-whisper/results/conformance.md`, "Stem as
F32 unfold + GEMM"). The burn ops it uses are pinned at
`b4c723732f2819c5952df1a54b9f587b6a3e477a` (`narrow`, `cat` and `slice` in
`burn-tensor/src/tensor/api/base.rs`; `matmul` in
`burn-tensor/src/tensor/api/numeric.rs`), and the F32 matmul accumulation at
cubek `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`,
`crates/cubek-matmul/src/definition/elems.rs:29-48`.

### 4.3 WhisperEncoderBlock (pre-LN)

```rust
#[derive(Module, Debug)]
struct WhisperEncoderBlock {
    self_attn_layer_norm: LayerNorm,
    self_attn: SelfAttention,
    final_layer_norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

#[derive(Module, Debug)]
struct SelfAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
}
```

**Block forward, in order:**

1. `residual = x`
2. `x = self_attn_layer_norm(x)`
3. `x = self_attn(x)` — see §4.4
4. `x = x + residual`
5. `residual = x`
6. `x = final_layer_norm(x)`
7. `x = fc1(x)` → GELU → `fc2(x)`
8. `x = x + residual`

**Weight shapes** (VERIFIED from safetensors header):

| Field | Shape | Bias |
|---|---|---|
| `self_attn_layer_norm.weight` | `[1280]` | `[1280]` |
| `self_attn.q_proj.weight` | `[1280, 1280]` | `[1280]` |
| `self_attn.k_proj.weight` | `[1280, 1280]` | none |
| `self_attn.v_proj.weight` | `[1280, 1280]` | `[1280]` |
| `self_attn.out_proj.weight` | `[1280, 1280]` | `[1280]` |
| `final_layer_norm.weight` | `[1280]` | `[1280]` |
| `fc1.weight` | `[5120, 1280]` | `[5120]` |
| `fc2.weight` | `[1280, 5120]` | `[1280]` |

The `k_proj` has no bias — 0 k_proj bias tensors in the checkpoint
(VERIFIED). The Burn `Linear` module must be configured with `bias: false`
for `k_proj`; the default `LinearConfig` includes bias, so the spec states
this explicitly.

### 4.4 Self-attention — the attention path

The attention call is:

```rust
use burn::tensor::{
    module::attention,
    ops::AttentionModuleOptions,
};

let q: Tensor<3> = /* (batch, seq, d_model) after q_proj */;
let q = q.reshape([batch, seq, 20, 64]).swap_dims(1, 2); // → (batch, 20, seq, 64)
// same for k, v

let out = attention(
    q, k, v,
    None, // mask: Whisper encoder is unmasked
    None, // attn_bias: none
    None, // cache: no KV cache in the encoder
    AttentionModuleOptions {
        is_causal: false,
        ..Default::default()
    },
);
// out: (batch, 20, seq, 64) → reshape to (batch, seq, 1280)
```

The `reshape + swap_dims` layout from `(batch, seq, d_model)` to
`(batch, 20, seq, 64)` follows the (batch, heads, seq, dim) convention
used by the pin-bump harness's attention cell — q/k/v as `Tensor<4>`
at the same pin (VERIFIED —
`spikes/013-pin-bump/harness/src/runner.rs` lines 220-227). ASSUMED — the
reshape/swap_dims ordering has not been runtime-verified against the
attention routine's layout expectation; a transposed head/seq dimension
would be caught by the conformance harness (§6.1), whose golden logits
test compares every output element against the torch reference.

**What the HIP backend dispatches to at the pin:**

1. `burn::tensor::module::attention` calls `ModuleOps::attention` on
   `CubeBackend` (VERIFIED —
   `crates/burn-cubecl/src/ops/module.rs:491-510` at `b4c723732`).
2. `ModuleOps::attention` calls `kernel::attention::attention(...,
   Default::default())`.
3. The default `AttentionStrategy` is `Autotune` (VERIFIED —
   `crates/burn-cubecl/src/kernel/attention/base.rs:22-32` at
   `b4c723732`).
4. `Autotune` checks `forward_serves` — routines take the elements, no
   bias, no masked cache, no softcap, visibility ok (VERIFIED —
   `crates/burn-cubecl/src/kernel/attention/tile.rs:93-106` at
   `b4c723732`).
5. Whisper encoder attention passes all checks: F16 is in
   `AttentionTensors::VERIFIED` (VERIFIED —
   `crates/cubek-attention/src/kernels/tensors.rs:279-283` at
   `736edc96`), unmasked, no bias, no
   softcap, query heads (20) divide evenly over key heads (20), equal
   sequence lengths.
6. The autotune races cubek's tile-DSL routines: `CubeStagedAttentionRoutine`,
   `CubeShuffleAttentionRoutine`, four `Hypercube*` variants, with
   `UnitAttentionRoutine` as the floor (VERIFIED —
   `crates/burn-cubecl/src/kernel/attention/tune/forward.rs:128-176` at
   `b4c723732`).
7. The old "Stage seq_q must divide problem seq_q" error was from
   `BlackboxAccelerated`, which is NOT in the autotune candidate list at
   this pin (VERIFIED — `forward.rs` lists no `BlackboxAccelerated`).

**ASSUMED.** The exact winning routine on gfx1151 at batch 1 and 16 with
seq=1500 and 20 heads of dim 64 is not measured. The spike 002 ratios
(0.79-0.81 of torch SDPA at the old pins) were measured on
`Unit(BlueprintStrategy::Inferred(()))`, not on the tile-DSL routines
available at this pin. M1.4 logs the selected kernel.

**Build attribution (2026-12-04).** The default above is the
feature-on default. Every M1 figure — the conformance record and the RTF
record alike — was taken on the autotune-off build
(`--no-default-features`), where the same `Default` impl returns `Fallback`
(`crates/burn-cubecl/src/kernel/attention/base.rs` at `b4c723732`: the
`Autotune` arm sits behind `#[cfg(feature = "autotune")]`), and
`ModuleOps::attention` passes that default (`crates/burn-cubecl/src/ops/module.rs:491-510`).
The fallback materializes the attention scores — a matmul, a scalar
multiply, a seven-kernel softmax and a matmul
(`crates/burn-backend/src/backend/ops/modules/attention.rs:94-111`) — so
the encoder's attention in every M1 number is the composed fallback, not a
tile-DSL routine. LayerNorm is likewise nine composed kernels
(`crates/burn-backend/src/backend/ops/modules/base.rs`, `layer_norm`). No
build of this crate compiles `burn-fusion`:
`cargo tree --locked --no-default-features -e features -i burn-cubecl --depth 0 -f '{p} [{f}]'`
reads `[fft,hip,persistence,std]`, and the resolved package list carries no
`fusion` crate. Whether the tile-DSL routines were ever timed on this
device: a search of the spikes and the records
(`git grep -n -i attention -- spikes notes crates/colcheia-whisper/results`)
finds no engine run of them. The only attention timing on this device is
spike 002's standalone cubek `launch_ref` cells (0.79-0.81 of torch SDPA,
the `Unit` routine, at the older pins), which are not this build's
dispatch; no engine number other than the fallback's exists.

### 4.5 WhisperEncoder (top-level)

```rust
#[derive(Module, Debug)]
struct EmbedPositions {
    weight: Param<Tensor<2>>,  // (1500, 1280), loaded from checkpoint
}

#[derive(Module, Debug)]
struct WhisperEncoder {
    stem: ConvStem,
    embed_positions: EmbedPositions,
    layers: Vec<WhisperEncoderBlock>,  // 32 blocks
    layer_norm: LayerNorm,
}
```

**Forward:**

1. `x = stem(mel)` — mel `(batch, 128, 3000)` → `(batch, 1280, 1500)`
2. Transpose to `(batch, 1500, 1280)` — Burn's `Linear` expects the feature
   dimension last.
3. Add positional embedding: `x = x + embed_positions.weight.unsqueeze::<3>()`
4. For each `layer` in `layers`: `x = layer(x)`
5. `x = layer_norm(x)`
6. Return `(batch, 1500, 1280)`

The positional embedding is wrapped in an `EmbedPositions` struct so the
`Module` derive visits its `weight` field as `embed_positions.weight` —
the path the loader receives after stripping `model.encoder.` from the
checkpoint key (§5.2). Without the wrapper, a bare `Tensor<2>` field
would be invisible to Burn's module visitor: `Module for Tensor` has an
empty `visit` and identity `map` (VERIFIED —
`crates/burn-core/src/module/param/constant.rs:98-103` at `b4c723732`),
the derive only forwards module fields into the visitor (VERIFIED —
`crates/burn-derive/src/module/codegen_struct.rs:39-41` at `b4c723732`),
and `SafetensorsStore` applies store tensors only to visited `Param` paths
(VERIFIED — `crates/burn-store/src/applier.rs:211,:226` at `b4c723732`).
The `embed_positions.weight` value `[1500, 1280]` is loaded from the
checkpoint (VERIFIED — present in the safetensors header). It is
initialized from sinusoids in the HF source and then trained; the
checkpoint value is the trained one and MUST be loaded, not recomputed.

### 4.6 Module tree ↔ checkpoint key mapping

The loader strips `model.encoder.` and maps the names to the module fields one-to-one modulo
the stem rename and the LayerNorm parameter names: checkpoint `conv1.*`/`conv2.*` become
`stem.conv1.*`/`stem.conv2.*`, and checkpoint normalization `weight`/`bias` become Burn
`gamma`/`beta`. Every other field name and layer index is preserved.

| Checkpoint key | Module field |
|---|---|
| `model.encoder.conv1.weight` | `stem.conv1.weight` |
| `model.encoder.conv1.bias` | `stem.conv1.bias` |
| `model.encoder.conv2.weight` | `stem.conv2.weight` |
| `model.encoder.conv2.bias` | `stem.conv2.bias` |
| `model.encoder.embed_positions.weight` | `embed_positions.weight` |
| `model.encoder.layer_norm.weight` | `layer_norm.gamma` |
| `model.encoder.layer_norm.bias` | `layer_norm.beta` |
| `model.encoder.layers.{n}.self_attn_layer_norm.weight` | `layers.{n}.self_attn_layer_norm.gamma` |
| `model.encoder.layers.{n}.self_attn_layer_norm.bias` | `layers.{n}.self_attn_layer_norm.beta` |
| `model.encoder.layers.{n}.self_attn.q_proj.weight` | `layers.{n}.self_attn.q_proj.weight` |
| `model.encoder.layers.{n}.self_attn.q_proj.bias` | `layers.{n}.self_attn.q_proj.bias` |
| `model.encoder.layers.{n}.self_attn.k_proj.weight` | `layers.{n}.self_attn.k_proj.weight` |
| `model.encoder.layers.{n}.self_attn.v_proj.weight` | `layers.{n}.self_attn.v_proj.weight` |
| `model.encoder.layers.{n}.self_attn.v_proj.bias` | `layers.{n}.self_attn.v_proj.bias` |
| `model.encoder.layers.{n}.self_attn.out_proj.weight` | `layers.{n}.self_attn.out_proj.weight` |
| `model.encoder.layers.{n}.self_attn.out_proj.bias` | `layers.{n}.self_attn.out_proj.bias` |
| `model.encoder.layers.{n}.final_layer_norm.weight` | `layers.{n}.final_layer_norm.gamma` |
| `model.encoder.layers.{n}.final_layer_norm.bias` | `layers.{n}.final_layer_norm.beta` |
| `model.encoder.layers.{n}.fc1.weight` | `layers.{n}.fc1.weight` |
| `model.encoder.layers.{n}.fc1.bias` | `layers.{n}.fc1.bias` |
| `model.encoder.layers.{n}.fc2.weight` | `layers.{n}.fc2.weight` |
| `model.encoder.layers.{n}.fc2.bias` | `layers.{n}.fc2.bias` |

The `embed_positions.weight` path remains one-to-one after the `model.encoder.` strip. The
`EmbedPositions` wrapper struct is required because Burn's `Module` derive only visits fields
whose type implements `Module`, and `Module for Tensor` has an empty `visit` (VERIFIED —
`crates/burn-core/src/module/param/constant.rs:98-103` at `b4c723732`).
`Param<Tensor<2>>` implements `Module` and is visited; `Tensor<2>` alone is
not. The default `IdentityAdapter` preserves the dtype without conversion
(`crates/burn-store/src/safetensors/store.rs:141-142`; struct at
`adapter.rs:201-206`; F16 map at `store.rs:1127`; apply path at
`applier.rs:211`; all at `b4c723732`).

Note: the checkpoint keys use `final_layer_norm` inside each layer block
ONLY (`model.encoder.layers.{n}.final_layer_norm.*`), not at the top level.
The top-level post-blocks LayerNorm is `model.encoder.layer_norm.*`, which
maps to the encoder's `layer_norm` field applied after the 32 blocks.

---

## 5. Weight loader

### 5.1 Loading path

```rust
use burn::module::Module;
use burn::tensor::{Device, FloatDType};
use burn_store::{
    KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore, SafetensorsStoreError,
};

let mut encoder_device = device.clone();
encoder_device
    .configure(FloatDType::F16)
    .map_err(|error| SafetensorsStoreError::Other(error.to_string()))?;
let mut store = SafetensorsStore::from_file("<checkpoint-dir>/model.safetensors")
    .remap(KeyRemapper::from_patterns(vec![
        (r"^model\.encoder\.", ""),
        (r"^(conv1|conv2)\.", "stem.$1."),
        (r"(^|\.)(layer_norm|self_attn_layer_norm|final_layer_norm)\.weight$", "$1$2.gamma"),
        (r"(^|\.)(layer_norm|self_attn_layer_norm|final_layer_norm)\.bias$", "$1$2.beta"),
    ])?)
    .with_from_adapter(PyTorchToBurnAdapter)
    .allow_partial(true);

let mut encoder = WhisperEncoder::new(&encoder_device);
let result = ModuleSnapshot::load_from(&mut encoder, &mut store)?;
assert!(result.is_success());
assert!(result.missing.is_empty());
assert_eq!(result.applied.len(), 487);
assert_eq!(result.unused.len(), 100);
```

VERIFIED — compiles at the pin (scratch crate `m1-api-check`).

### 5.2 What the loader does

1. Opens `model.safetensors` (memory-mapped, zero-copy where the OS allows).
2. `KeyRemapper::from_patterns` applies three ordered rule groups, implemented with four regex
   patterns: strip `model.encoder.`; rename stem `conv1.*`/`conv2.*` to `stem.conv1.*`/`stem.conv2.*`;
   and rename LayerNorm `weight`/`bias` to Burn `gamma`/`beta`.
3. `ModuleSnapshot::load_from` walks the module tree and matches each `Param` field
   name against the remapped safetensors keys. Burn's `Module` derive
   generates the visitor; the key path is the Rust field path (e.g.
   `layers.0.self_attn.q_proj.weight` for `layers[0].self_attn.q_proj.weight`).
4. `device.configure(FloatDType::F16)` sets the float default before `WhisperEncoder::new`,
   so parameters initialize as F16; the checkpoint data is also F16 and is loaded without a dtype
   cast. The `PyTorchToBurnAdapter` transposes linear weights and also resolves normalization
   `weight`/`bias` to Burn `gamma`/`beta` (VERIFIED — burn `b4c723732`,
   `crates/burn-store/src/adapter.rs:443` documents both, and
   `pytorch_norm_param_to_burn` at `:511-516` maps `weight` → `gamma`, `bias` → `beta`). That
   path is inert here because the key remapper renames those keys first, so the adapter sees
   Burn names and its norm lookup finds nothing to do.
5. 487 encoder tensors are applied; the remaining 100 tensors under `model.decoder.` are unused.
   `allow_partial(true)` permits unmatched module params (including absent tensors), so the
   loader checks the apply result for zero missing params/errors, exactly 487 applied params,
   and exactly 100 decoder tensors unused. The ignored proof test independently verifies the
   487-key remapping bijection.

**VERIFIED by the ignored checkpoint-key remapping proof test** (`checkpoint_key_remap_is_bijective_with_module_state_names`): Burn's `Module` derive emits `Vec<WhisperEncoderBlock>` keys as `.0`, `.1`, … `.31`, matching the safetensors layer indices `0`–`31`; no additional Vec-index remap rule is needed.

### 5.3 The k_proj bias gap

The checkpoint has no `k_proj.bias` for any layer (VERIFIED — 0 tensors
matching `*k_proj.bias*` in the safetensors header). When Burn's
`LinearConfig` default includes bias, the module tree has a bias param that
the loader cannot satisfy. The `Linear` for `k_proj` MUST be constructed
with `bias: false`:

```rust
let k_proj = LinearConfig::new(1280, 1280)
    .with_bias(false)
    .init(&device);
```

The loader's `allow_partial(true)` then silently skips the missing bias —
a correct skip because there is no bias to load. A missing required weight
would be a silent correctness bug; the conformance harness (§6) catches it.

---

## 6. Conformance harness

### 6.1 Golden logits test

**Golden fixture.** A committed Python script
(`crates/colcheia-whisper/scripts/make_golden.py`) produces:

1. A synthetic mel spectrogram `(1, 128, 3000)` in F16 — a fixed seed,
   deterministic input.
2. The encoder output `(1, 1500, 1280)` from torch fp32 — the reference.
3. The same output from torch F16 — the baseline for the tolerance rule.

The script records the torch version, the image tag, and a content hash of
the golden tensors. The tensors are written as `.npy` files and committed
alongside the script; they are small (1500×1280×2 bytes for F16 golden =
~3.8 MB).

**Harness binary.** `crates/colcheia-whisper/src/bin/conform.rs`:

1. Loads the Burn encoder from the safetensors checkpoint.
2. Loads the golden mel from `.npy`.
3. Runs `encoder.forward(mel)` and reads back the output to the host.
4. Computes per-row relative Frobenius error (RFE) against the torch fp32
   reference, identical method to `spec/perf-gate.md` §7:

   ```
   RFE_row = || candidate_row - ref_row ||_F / (|| ref_row ||_F + 1e-8)
   RFE     = median over rows of RFE_row
   ```

5. Reports P50, P95, P99 and P100 of per-row RFE.

**Tolerance.** The perf-gate numerics rule (§7) applied to the encoder:

- `RFE_candidate ≤ 2 × RFE_baseline`, where the baseline is torch F16
  against torch fp32 on the same input.
- No NaN or Inf anywhere in the candidate output.
- If the F16 baseline against fp32 yields, say, an RFE of `1e-3`, the
  Burn F16 candidate must not exceed `2e-3`. A wrong kernel (transposed
  weights, missing bias, wrong activation) blows past 2×.

The candidate's RFE being below the baseline's is a success but not
required — the rule only fails the candidate when it exceeds 2× the
baseline.

### 6.2 Frontend conformance sub-harness

The same binary runs a separate sub-test for the frontend alone, in **f32**
precision. The candidate is the frontend's f32 log-mel
(`WhisperFrontend::log_mel_f32`, the pipeline before the F16 boundary cast);
the reference is the Hugging Face `WhisperFeatureExtractor` evaluated in
float64; the baseline is the same extractor at fp32 against that fp64
reference. Candidate and baseline are the same quantity — the whole
frontend's log-mel — on both sides.

**Amendment (2026-12-02).** The earlier text compared the frontend against a
torch fp32 reference and named the bluestein spike's STFT-only numbers as the
oracle. The spike measured the STFT alone (f32 against fp64), a different
quantity from the whole frontend, so its numbers are recorded as context, not
used as the pass line. transformers 4.57.3's extractor hardcodes
`torch.float32` in `_torch_extract_fbank_features`
(`feature_extraction_whisper.py` lines 143 and 155) and exposes no
`torch_dtype` argument; the fp64 reference is that same extractor pipeline
evaluated in float64.

- Load the Hann window and mel filterbank from the committed npy.
- Feed a synthetic 30 s waveform `(1, 480000)` at 16 kHz through the
  frontend's f32 pipeline.
- Compare per-band RFE against the fp64 reference; the baseline is the
  extractor's fp32 output against the same fp64 reference.

**The oracle.** This is Decision 3's verification:

- The rule: candidate RFE ≤ 2 × baseline RFE, no NaN/Inf.
- The bluestein spike's STFT-only numbers
  (`spikes/010-stft-bluestein-400/RESULTS.md`): synthetic-window RFE 6.86e-8
  against a 3.94e-8 baseline; 120-clip median 3.31e-7 against 1.67e-7 —
  recorded for context only.
- If the native STFT path fails the oracle at the pin, the frontend falls
  back to wrapping the spike's `rfft_400`. NOT VERIFIED — the native path's
  numerics on HIP at the pin have not been measured; the pin bump
  re-verified padded-512, not 400-point.

If the frontend passes at the 2× line but lands outside the spike's tighter
range, it is a PASS with a recorded deviation — the spike was built against
burn 0.22.1 at a different precision path, and the native path at 0.23 is
a different implementation.

### 6.3 Property tests

Three properties, run at batch 1 and batch 16:

1. **Batch invariance.** One window's logits computed at batch 1 against the
   same window inside batch 16. The per-row RFE between the two outputs must
   be zero to within the dtype's quantization error (ASSUMED — F16
   quantisation noise is ~1e-4 relative; the test reports the exact RFE and
   asserts no NaN/Inf).

2. **Determinism.** Two runs on the same input produce bitwise-identical
   output. VERIFIED at the byte level, not approximate.

3. **No non-finite.** The output must contain no NaN or Inf at any position.
   Scanned exhaustively over all 1500×1280 elements.

---

## 7. M1.4: encoder-line RTF

### 7.1 Protocol

The measurement protocol follows `spec/perf-gate.md` §4, amended to the new
pins. The candidate runs inside a throwaway container from
`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm:main` (torch
2.10.0+rocm7.13.0a20260513, HIP 7.13.26183). The baseline runs inside a
throwaway container from `ghcr.io/donicrosby/speakeasy:rocm` with models
volume mounted read-only.

ASSUMED — both images are still present and runnable on the host; the spec
does not re-probe them (out of scope for a design card).

### 7.2 Timing method

**Candidate (Burn encoder).** Wall clock with `client.sync()` barriers
before and after the forward pass. Ten-call warm-up. Five timed repetitions
at batch 1 and batch 16. Report min and median.

**Baseline (CTranslate2).** `model.encode(features)` timed with wall clock
between `torch.cuda.synchronize()` brackets — encode returns a host array
and syncs on the copy, so the barriers are measurement discipline only
(matching the candidate's `client.sync()` brackets in purpose, not
correctness). Same warm-up and repetition count.

The comparison is valid because both sides share one kernel driver and one
GPU, with named userspace versions in the record (AGENTS.md, Benchmarks).

### 7.3 RTF and decision rules

RTF = elapsed_seconds / 30.0 (a 30-second window). Target: RTF below 1.0 is
the aspirational floor. "Worth building" is RTF below 2× the CTranslate2
baseline (perf-gate §4.3). Above 2×, the decision is ASSESS (§9.4).

### 7.4 Bottleneck breakdown

The breakdown measures the share of the 30-second window each stage
consumes. Instrumentation is per-stage timing with `client.sync()` around
each stage boundary — no `burn-instrument` dependency (ASSUMED — the crate
exists at the pin but its tracing overhead is unmeasured on this GPU; the
sync-bracketed method is the same as the perf gate's and gives wall-clock
stage times):

1. **Frontend** (audio → mel): `stft` + power (`|X|²`) + mel projection + log.
   Its share is Decision 3's 1 percent reversal line.

2. **Conv stem** (conv1 + GELU + conv2 + GELU): Decision 2's 1.0 percent
   reversal line. A stem above 300 ms (1.0 % of 30 s) at batch 1 or 16
   reopens the vendor-route evaluation.

3. **Per-block average** (32 pre-LN blocks): total blocks / 32, plus the
   slowest single block by name. The attention sub-share within a block
   (QKV projection + attention op + output projection) is broken out
   separately.

4. **Final LayerNorm** (negligible; recorded for completeness).

### 7.5 Co-tenant discipline

Every measurement record carries the co-tenant snapshot from AGENTS.md,
Benchmarks: `docker stats --no-stream` for container resource usage, plus
`mem_info_vram_used`, `mem_info_gtt_used` and `gpu_busy_percent` from the
amdgpu sysfs directory. The ROCm/HIP version of the container is recorded.
Five repetitions per data point after one warm-up; report min and median.

---

## 8. Spec amendment: `spec/perf-gate.md` §4

The perf-gate spec §4 names the old pins (cubecl 0.11.4, cubek 0.3.1, burn
0.22.1). M1 amends it to the current pins. The amendment:

- **4.2.1 Amendment (2026-12-01).** Add a dated amendment subsection with the
  current dependency block from `spikes/013-pin-bump/harness/Cargo.toml`:
  burn `b4c723732` with features `rocm, signal`, burn-cubecl `b4c723732` with
  features `hip, fft`, burn-signal `b4c723732` with feature `rocm`. The
  dtype is F16 (the checkpoint's own dtype; bf16 as a comparison arm).
  The encoder module is `WhisperEncoder` as specified here.

- **5.5 CTranslate2 baseline.** Unchanged — the speakeasy image and
  `compute_type="float16"` are the same. The torch container's image tag
  is re-verified at run time.

- The candidate now runs F16, not bf16.

## 9. Spec amendment: `spec/m0-cubecl-rdna3-pipeline.md` §13.10

Replace the current paragraph:

> M1 covers the exact-DFT path — a CubeCL HIP implementation that produces
> bitwise-deterministic complex DFT output (Colcheia column) vs PyTorch
> FP32 reference (torch column), per the protocol established by the
> spike-per-shape parity evidence. No speculation about its design is made
> here.

With:

> M1 builds the first engine code: a Whisper-large-v3-turbo encoder in Burn
> that matches the PyTorch reference, with a full encoder-line RTF
> measurement against the CTranslate2 baseline on this box. It covers the
> encoder module (stock Burn conv1d stem + 32 pre-LN blocks + final LN,
> plus the log-mel frontend on burn-signal's native STFT), the weight loader
> from the safetensors checkpoint, the conformance harness against PyTorch
> fp32 reference, and the RTF measurement with bottleneck breakdown. F16
> throughout. Its design is in `spec/m1-whisper-encoder.md`. The
> roadmap's M1 table rows (bf16, wrapping `rfft_400`) predate the spec
> and are superseded by it — the spec's dtype is F16 and the STFT path is
> burn-signal's native Bluestein with a spike-backed fallback condition.

---

## 10. Work packages

Implementation proceeds in sequential steps; each is independently
verifiable.

### Package A: workspace and encoder module (M1.1, ~3 days)

- Create `crates/colcheia-whisper/` with the Cargo.toml above.
- Add it to the root workspace.
- **Acceptance — workspace package.** `cargo metadata --no-deps --locked`
  in this repository must list exactly `colcheia-whisper` as a member.
- Implement `WhisperFrontend`, `ConvStem`, `WhisperEncoderBlock`,
  `WhisperEncoder` as specified.
- The frontend hardcodes the Hann window and mel filterbank as constants
  (committed npy files) for now — the loader for these is a later card.
- Builds and `cargo check`s on the HIP backend. No GPU needed for this
  step.

### Package B: weight loader (M1.2, ~2 days)

- Implement the loader: `SafetensorsStore::from_file` with the key remap.
- Wire `k_proj` with `bias: false`.
- Verify with `encoder.load_from(&mut store)` — the module tree must
  accept all 487 encoder tensors with no missing-weight errors other than
  the expected `k_proj.bias` skip.
- A quick smoke test: load the encoder, feed a short zero mel whose sequence
  length is the minimum that exercises every block, check the output contains
  no NaN, and run it under the memory-limited container invocation in the
  crate README. The full-length forward is measured in Package E under the
  bench protocol with co-tenant snapshots.

### Package C: conformance harness (M1.3, ~2 days)

- Write `scripts/make_golden.py`: generate the golden mel and reference
  outputs, commit the npy files.
- Write `src/bin/conform.rs`: the harness binary.
- Run the golden logits test, frontend sub-test, and property tests.
- Record results in `crates/colcheia-whisper/results/conformance.md`.

### Package D: implementation review (~1 day)

- Review the module, loader and harness for correctness against this spec.
- Required fix: any deviation from the module tree key mapping, the dtype
  policy, or the k_proj bias handling. The tolerances are verified against
  the committed golden.

### Package E: encoder-line RTF (M1.4, ~2 days)

- Gated on Package D's PASS.
- Implement the timing harness in `src/bin/rtf.rs` or inline in the
  conformance binary.
- Run in the ROCm container against the CTranslate2 baseline.
- Record the bottleneck breakdown.
- Write `crates/colcheia-whisper/results/rtf.md`.

---

## 11. Deviations and open questions

1. **The native Bluestein path is NOT VERIFIED on HIP at the pin.**
   Nothing has run a 400-point transform on this box at these revs. The pin
   bump re-verified padded-512, not 400-point. The M1.3 frontend
   sub-harness is the first measurement. If it fails, the fallback is
   documented in §4.1.

2. **The safetensors F16→f16 path is ASSUMED to be an identity conversion.**
   The `IdentityAdapter` preserves DType, and the safetensors crate's F16
   maps to Burn's F16. This has not been verified with a round-trip test
   at the pin; the conformance harness catches any discrepancy.

3. **The `burn::tensor::module::attention` dispatch to cubek tile-DSL
   routines on gfx1151 is ASSUMED.** The source shows the path exists and
   the forward_serves check passes, but the actual runtime selection has
   not been profiled at these shapes on this device. M1.4 logs the winning
   routine. **(2026-12-04.)** Resolved by the build, not by profiling: with
   the autotune feature off, the strategy is `Fallback` and the tile-DSL
   path is never reached (dispatch list, §4.4), so no M1 run selected a
   tile-DSL attention routine. The only attention timing on this device is
   spike 002's standalone cubek cells at the older pins.

4. **The self-attention head-layout ordering is ASSUMED.** The
   reshape/swap_dims ordering from `(batch, seq, d_model)` to
   `(batch, 20, seq, 64)` has not been runtime-verified against the
   attention routine's layout expectation (§4.4). A transposed head/seq
   dimension would be caught by the conformance harness (§6.1), whose
   golden logits test compares every output element against the torch
   reference.

5. **The conv and STFT F16 acceptance paths are ASSUMED.** Conv runs
   through burn-cubecl's elementwise path and STFT delegates to
   `bluestein_dft` whose chirp and kernel tables are computed at the tensor
   dtype. Neither has been measured at F16 on HIP at the pin (§3).

6. **The chirp and kernel tables are built on the device at the tensor
   dtype, not in f64 on the host.** ASSUMED — source path traced through
   `bluestein_dft` in `fft.rs`; the chirp is computed from `Tensor` ops on
   the backend but has not been runtime-traced (§4.1).

7. **The `Vec<WhisperEncoderBlock>` index-key format is VERIFIED.** The ignored
   Package B proof test derives the 487 checkpoint keys from the safetensors
   header and proves a bijection after the loader remap against the module state
   names, including `layers.0.` through `layers.31.` (§5.2).

8. **The batch-invariance quantization bound is ASSUMED.** F16
   quantisation noise is ~1e-4 relative; the test reports the exact RFE
   and asserts no NaN/Inf, but the exact bound has not been measured (§6.3).

9. **The measurement images' presence and runnability is ASSUMED.** Both
   the candidate and baseline container images are assumed still present
   and runnable on the host; the spec does not re-probe them (out of scope
   for a design card) (§7.1).

10. **The breakdown-instrument overhead choice is ASSUMED.** The manual
   `client.sync()` bracketing method has not been compared against
   `burn-instrument` on this GPU; the sync-bracketed method is the same as
   the perf gate's (§7.4).

11. **The mel filterbank is hardcoded as a constant.** Whisper checkpoints
   do not ship the filterbank; it is computed from the sampling rate by the
   Hugging Face `WhisperFeatureExtractor`. The spec commits the computed
   numpy array rather than porting the mel computation to Burn in this
   milestone. A later card (M2 frontend hardening) ports the computation.

12. **The frontend's Hann window is hardcoded.** It is a fixed 400-sample
   Hann window, identical for every call. A later card may load it or
   recompute it.

13. **The encoder output is (batch, 1500, 1280).** Whisper's encoder also
   returns `attentions` in training mode. M1 produces the last hidden state
   only, which is what inference needs.

14. **The loader does not verify weight hashes at load time.** The
   checkpoint's sha256 is recorded and the conformance harness catches
   wrong weights.

15. **`cargo check` of API shapes passes at the pin** (scratch crate
   `m1-api-check`, 2026-12-01). Before: 1.4G (with target), after cleanup:
   212K. Key finding: `Tensor<D>` is backend-erased at this pin (no `B`
   generic); `Linear` and `LayerNorm` are type-erased; `Backend` trait is
   at `burn::backend::Backend`; `burn::tensor::ops::{AttentionModuleOptions,
   ConvOptions}` is the import path; `burn::signal::{stft, StftOptions}` is
   the frontend import.

16. **The softmax decomposition is ASSUMED.** Burn-cubecl has no softmax
   override at the pin; burn-backend's default composes
   `max_dim/sub/exp/sum_dim/div` (VERIFIED —
   `crates/burn-backend/src/backend/ops/activation.rs:235-241` at
   `b4c723732`). No cubek softmax gate exists at the pins, so the runtime
   path on HIP is assumed to decompose into reduce + elementwise primitives
   (§3).

---

## Sources cited

- Pin bump harness: `spikes/013-pin-bump/harness/Cargo.toml` (the
  `colcheia-spikes` repository at the pin named in `README.md`); `src/runner.rs`
  (pipeline at :290-304, attention cell at :220-227)
- Pin bump README: `spikes/013-pin-bump/README.md` (verdict VALIDATED; torch
  reference parity 4.6e-08 at :113)
- Conv retime README: `spikes/014-conv-retime/README.md` (verdict VALIDATED)
- Bluestein spike: `spikes/010-stft-bluestein-400/RESULTS.md` and `README.md`
  (verdict VALIDATED; precise oracle numbers at RESULTS.md)
- Roadmap: `notes/roadmap-replan.md` §6 table M1
- Perf gate: `spec/perf-gate.md` §4, §7, §8-9
- M0 close-out: `spec/m0-cubecl-rdna3-pipeline.md` §13
- Charter: `README.md` (locked decisions)
- Fork clone at `b4c723732`:
  - `crates/burn-cubecl/src/ops/module.rs:21-28` (conv1d), `:491-510` (attention)
  - `crates/burn-cubecl/src/kernel/attention/base.rs:22-32` (strategy default)
  - `crates/burn-cubecl/src/kernel/attention/tile.rs:93-106` (forward_serves)
  - `crates/burn-cubecl/src/kernel/attention/tune/forward.rs:128-176` (autotune candidates)
  - `crates/burn-cubecl/src/element.rs:55-79` (f16 CubeElement/FloatElement/MatmulElement)
  - `crates/burn-cubecl/src/ops/activation.rs:11-13` (GELU)
  - `crates/burn-backend/src/backend/ops/modules/base.rs:1168` (LayerNorm default)
  - `crates/burn-backend/src/backend/ops/activation.rs:235-241` (softmax decomposition)
  - `crates/burn-core/src/module/param/constant.rs:98-103` (Module for Tensor — empty visit)
  - `crates/burn-derive/src/module/codegen_struct.rs:39-41` (derive visit — module fields only)
  - `crates/burn-signal/src/functions/stft.rs:18` (center/reflect), `:68-72` (Default n_fft=400), `:82` (stft signature)
  - `crates/burn-signal/src/functions/fft.rs` (bluestein_dft path)
  - `crates/burn-store/src/lib.rs:95-98` (re-exports)
  - `crates/burn-store/src/adapter.rs:201-206` (IdentityAdapter), `:356-361` (HalfPrecisionAdapter), `:375-403` (FloatCastAdapter)
  - `crates/burn-store/src/applier.rs:211,:226` (apply store tensors to visited Param paths)
  - `crates/burn-store/src/safetensors/store.rs:141-142` (IdentityAdapter default), `:1127` (F16 map)
- Fork clone at `736edc96`:
  - `crates/cubek-attention/src/kernels/tensors.rs:279-283` (VERIFIED elements)
  - `crates/cubek-matmul/src/kernels/dense/inputs.rs:29` (VERIFIED elements)
  - `crates/cubek-reduce/src/kernels/problem.rs:53-55` (accumulation)
- Checkpoint: `model.safetensors` at sha256
  `542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1`,
  header read on disk 2026-12-01 (487 encoder tensors, all F16)
- Scratch crate: a temporary crate outside the repository, built and
  deleted 2026-12-01 (compiles at pin)
