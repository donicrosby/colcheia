# Design: whisper-encoder

## Context

This change records the contract of landed code: the Whisper-large-v3-turbo
encoder in Burn, its safetensors checkpoint loader, its log-mel frontend, the
conformance harness and the encoder-line timing measurement, all under
`crates/colcheia-whisper`. The design was written first in prose at
`spec/m1-whisper-encoder.md` and the code landed against it, with amendments
dated in that document; this file carries that narrative, the facts with their
sources, the decisions with their reasons, the measured records with their
conditions, the history, the risks, the known gaps and what was not built.
Requirements and scenarios live in the deltas under
`openspec/changes/whisper-encoder/specs/` — one file each for
`whisper-checkpoint-loader`, `whisper-encoder`, `whisper-frontend`,
`conformance-harness` and `rtf-measurement` — and are not repeated here.

Pins, read from `AGENTS.md` and `Cargo.lock`: burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`
(0.23.0-pre.3), cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`
(0.12.0-pre.2), cubek `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`
(0.4.0-pre.2). Every claim about external behaviour below is marked VERIFIED
(source read at the tag or commit) or ASSUMED (needs a run to confirm); a
claim marked here as not re-run was read from the prose or the records, not
re-executed for this change.

Checkpoint facts (VERIFIED — safetensors header read on disk by the landed
test and the prose's design pass, sha256
`542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1`): the
file holds 587 tensors, all F16 — 487 under `model.encoder.` and 100 under
`model.decoder.` — and no `k_proj.bias` for any layer.

## Goals

- An encoder whose output matches the PyTorch reference inside a
  baseline-relative numeric rule, proven on the device from a committed
  golden fixture.
- A loader that accounts for every checkpoint tensor and refuses anything
  but the exact encoder half.
- A frontend on the native 400-point STFT that matches the reference
  extractor's f64 output within the same style of rule.
- A timing protocol whose every number carries its build, its co-tenant
  state and its baseline from the same session.
- A record of every measured figure with its conditions, and of everything
  that was not measured.

## Non-Goals

- The decoder module, its loader half, its conformance sub-tests and the
  decoder timing line (`whisper-rtf decode`): the same crate carries them
  under the decoder change.
- The bf16 comparison arm, the frontend's share of the 30-second window, the
  baseline's batch-16 time and the autotune-on figures: not measured.
- Hand-written kernels, a kernel crate, the NPU lane, quantization,
  cross-backend parity: the engine code targets HIP only.
- A configuration surface for one checkpoint's constants.

## Decisions

### One model crate, no kernel crate

One crate, `crates/colcheia-whisper/`, with the root workspace listing it as
its only member. The README's isolation rule ("isolate every dependency behind
one `kernel` crate") binds cubecl and cubek, which the model modules never
name; a `crates/colcheia-kernel/` is created only when a hand-written kernel
is promoted, and none was. The crate depends on burn, burn-cubecl, burn-signal
and burn-store directly (VERIFIED — `crates/colcheia-whisper/Cargo.toml`).
One divergence is recorded: the timing binary `src/bin/rtf.rs` does name
`burn::cubecl` (the device client for `client.sync()` and the execution
observer), which is why `burn` carries the `cubecl` feature; the model
modules (`encoder`, `frontend`, `loader`) do not.

### The manifest as delivered

`default-features = false` on the four burn crates with the used features
named back (`std`, `persistence` on burn and burn-cubecl, plus `rocm`,
`signal`, `cubecl` on burn and `hip`, `fft` on burn-cubecl; `std` on
burn-signal; `std`, `safetensors`, `memmap` on burn-store). Burn's default
feature set pulls burn-dataset, burn-train, burn-remote and burn-router, which
the crate does not use. The crate's own `autotune` feature forwards to
`burn/autotune` and is the default; a functional run builds
`--no-default-features`, and every landed figure was taken on that build.
`serde_json = "=1.0.154"` is a dependency because the timing harness emits
JSON; `burn` with the `flex` backend is a dev-dependency because the loader's
key-proof test builds the encoder without a GPU (VERIFIED — the manifest;
`Cargo.lock` resolves exactly one `burn`, one `cubecl` and one `cubek`).

`burn.toml` bounds kernel-compile parallelism to one and enables the
persistent CubeCL kernel cache; `XDG_CACHE_HOME` places the cache under the
mounted cache directory in every documented invocation.

### Dtype: the checkpoint's F16, the frontend the only f32 stage

The engine runs the checkpoint's own dtype, F16, and the CTranslate2 baseline
runs `compute_type="float16"`, so the comparison is at the same width. The
frontend computes its pipeline internally in f32 and casts to F16 at the
output boundary, matching the reference's f32/f64 precision and avoiding F16
subnormal underflow at the 1e-10 clamp.

Supporting facts at the pins: f16 is a supported element type in burn-cubecl
(VERIFIED — `crates/burn-cubecl/src/element.rs:55-79` at `b4c723732`); cubek
attention registers F16 as a verified query element (VERIFIED —
`crates/cubek-attention/src/kernels/tensors.rs:279-283` at `736edc96`) and
cubek matmul accepts it (VERIFIED —
`crates/cubek-matmul/src/kernels/dense/inputs.rs:29` at `736edc96`); reduce
accumulation is widened to f32/i32/u32 (VERIFIED —
`crates/cubek-reduce/src/kernels/problem.rs:53-55` at `736edc96`); LayerNorm
widens the input to F32 for the whole operation when its accumulation dtype
requires it (VERIFIED — `crates/burn-nn/src/modules/norm/layer.rs`,
`forward`, at `b4c723732`) and has no dedicated cubek gate, decomposing into
reduce and elementwise primitives (VERIFIED —
`crates/burn-backend/src/backend/ops/modules/base.rs:1168` at `b4c723732`);
softmax computes in the input dtype with no widening (VERIFIED —
`crates/burn-backend/src/backend/ops/attention.rs` `Softmax::new` and
`activation.rs:235-241` at `b4c723732`), so at F16 the scores stay F16 — its
F16 numerics against the reference are not separately verified; GELU runs
through burn-cubecl's elementwise unary path and keeps the input dtype
(VERIFIED — `crates/burn-cubecl/src/ops/activation.rs:11-13` and
`crates/burn-tensor/src/tensor/activation/base.rs` at `b4c723732`). Conv and
STFT acceptance at F16 is ASSUMED — conv runs through the elementwise path
and STFT delegates to `bluestein_dft`, whose chirp and kernel tables are built
on the device at the tensor dtype (source traced in
`crates/burn-signal/src/functions/fft.rs` at `b4c723732`; not runtime-traced).

Conversion at load: none. The safetensors store reads F16 bytes and maps them
to `DType::F16` through the default `IdentityAdapter` (VERIFIED —
`crates/burn-store/src/safetensors/store.rs:141-142` and `:1127`,
`adapter.rs:201-206`, all at `b4c723732`). No round-trip test pins the
identity; the golden test would catch a discrepancy.

The bf16 comparison arm the prose named for the measurement was not built.
Had it been, its weights would load through `FloatCastAdapter::to(DType::BF16)`,
which casts every float tensor (VERIFIED — `adapter.rs:375-403`), whereas
`HalfPrecisionAdapter` only casts F16 to F32 and passes BF16 through
(VERIFIED — `adapter.rs:356-361`), so the F16 checkpoint through it yields the
F16 arm again.

### The stem runs each convolution in F32 as an unfold plus one matmul

The prose's first design and its scope row named the stock Burn `conv1d` for
the stem (validated by the conv-retime spike, 2026-12-01; the hand-written
conv kernel stayed unpromoted — the conv1d kernel spike, INVALIDATED,
2026-11-28). The landed code
does not call the convolution kernel: each stem `Conv1d` is computed as an
F32 unfold plus one matmul (`crates/colcheia-whisper/src/encoder/stem.rs`,
`conv_f32_unfold_matmul`), narrowed back to F16 before GELU.

The reason is measured. The fp32 torch reference computes the convolution
products in F32 before storing F16; the torch F16 baseline's stem per-row
error of 2.59540669e-4 is evidence that its accumulation is not F16-losing.
Burn's F16 `conv1d` Direct path — the default with autotune disabled —
accumulated in F16 (VERIFIED — burn
`crates/burn-cubecl/src/kernel/conv/base.rs:40-41,82` and
`direct.rs:22,66,75` at `b4c723732`; cubek
`crates/cubek-convolution/src/kernels/forward/direct.rs:46,78,313` at
`736edc96`). Running both `Conv1d` layers in F32 arithmetic and narrowing the
result to F16 moved the golden ratio from 2.4232× to 1.0418× and the stem
output's per-row error from 17.34× the F16 baseline to 1.0006×. The unfold +
GEMM construction then replaced the F32 `conv1d`: golden 1.0492× with the stem
per-layer ratio at 1.0003×, and the encoder line from 2.840× to 1.455× the
baseline (the records below).

Two A/Bs isolate the cause and were reverted: casting all three GELUs to F32
and back moved the ratio only from 2.4232× to 2.4117×, and casting only the
first stem convolution moved it to 2.4145×. GELU therefore stays in F16.

The construction serves symmetric explicit padding, `groups = 1` and
`dilation = 1` only and rejects any other `PaddingConfig1d` with a clear
message rather than mis-padding; `ConvStem::new` builds the symmetric explicit
padding the two layers use. Its value test reproduces a host-side convolution
at stride 1 and stride 2 (batch 2), within 1e-5. The ops it uses are pinned at
`b4c723732` (`narrow`, `cat`, `slice`, `swap_dims`, `reshape`, `unsqueeze` in
`burn-tensor/src/tensor/api/base.rs`, `matmul` in `numeric.rs`), and F32 matmul
accumulation is selected for floating-point outputs at cubek
`crates/cubek-matmul/src/definition/elems.rs:29-48` (VERIFIED at `736edc96`).
Its cost: the unfold materializes a `(batch, 3 × channels, output_length)` F32
tensor per cell before the matmul — for conv2 at batch 16, 16 × 3840 × 1500 × 4 B
≈ 369 MB — so the footprint was measured, not assumed (Peaks, below).

### The attention path and its build attribution

Attention is called through `burn::tensor::module::attention` with no mask, no
attention bias, no KV cache and `is_causal: false`; query, key and value are
reshaped `(batch, seq, 1280)` → `(batch, seq, 20, 64)` and swapped to
`(batch, 20, seq, 64)`, the layout the pin-bump harness used (VERIFIED —
the pin-bump spike's harness ran burn's attention on 4-D tensors in this
layout at the bumped pins, 2026-12-01), and the output is
swapped back before the reshape to `(batch, seq, 1280)`. The inverse swap is
load-bearing: the first harness run reshaped the attention output without it,
the output was uncorrelated with the reference (flattened correlation 0.085
against the baseline's 0.99999), and inserting it dropped the golden P50 from
1.2679 to 0.009484 and the ratio from 323.9 to 2.423.

What the HIP backend dispatches to at the pin (VERIFIED —
`crates/burn-cubecl/src/ops/module.rs:491-510`, the strategy default at
`kernel/attention/base.rs:22-32`, the `forward_serves` check at
`kernel/attention/tile.rs:93-106`, the candidate list at
`kernel/attention/tune/forward.rs:128-176`, all at `b4c723732`):
`ModuleOps::attention` calls the kernel entry with the default strategy; the
default is `Autotune` when the feature is on, which races cubek's tile-DSL
routines (`CubeStagedAttentionRoutine`, `CubeShuffleAttentionRoutine`, four
`Hypercube*` variants) with `UnitAttentionRoutine` as the floor; the old
"Stage seq_q must divide problem seq_q" error came from `BlackboxAccelerated`,
which is not in the candidate list at this pin.

Build attribution: every landed figure — conformance and timing alike — was
taken on the autotune-off build, where the same default is `Fallback` (the
`Autotune` arm sits behind `#[cfg(feature = "autotune")]`). The fallback
materializes the attention scores (a matmul, a scalar multiply, a
seven-kernel softmax and a matmul; `crates/burn-backend/src/backend/ops/modules/attention.rs:94-111`
at `b4c723732`), and LayerNorm is nine composed kernels. No build of this
crate compiles `burn-fusion` per the recorded
`cargo tree --locked --no-default-features -e features -i burn-cubecl --depth 0 -f '{p} [{f}]'`
(reading `[fft,hip,persistence,std]`); not re-run for this change, and
`Cargo.lock` does list `burn-fusion` as an optional dependency of several burn
crates, which is consistent with a lock entry that the autotune-off build graph
never resolves. Whether the tile-DSL routines were ever timed on this device:
a search of the spikes and records finds no engine run of them; the only
attention timing on this device is the standalone cubek cells of the second
spike (0.79–0.81 of torch SDPA at the older pins), which are not this build's
dispatch.

### The frontend runs on the native STFT

The engine calls burn-signal's native STFT with `n_fft = 400`; the Bluestein
spike's `rfft_400` (VALIDATED, 2026-11-28) stays spike evidence. The prose
kept a fallback — wrapping `rfft_400` if the native path failed the frontend
oracle — and the native path passed at 1.811× the baseline, so the fallback was
never built. The pipeline follows the pin-bump harness (VERIFIED — the pin-bump spike's
harness ran this pipeline at the bumped pins, 2026-12-01; torch reference
parity 4.6e-08 recorded in its README): STFT (center/reflect matches the reference, VERIFIED —
`crates/burn-signal/src/functions/stft.rs:18` at `b4c723732`; the `Default`
impl is `Self::new(400)`, `:68-72`; the non-power-of-two size routes to
`bluestein_dft`, `fft.rs`), power `re² + im²`, drop the last frame
(`log_spec[:, :-1]`), the mel projection, the natural log with the 1e-10 floor,
the max taken on the natural-log values before the LN_10 division, the
`max / LN_10 − 8` clip, and `(x + 4) / 4`.

The Hann window and the `(128, 201)` slaney filterbank are committed `.npy`
constants regenerated by `scripts/make_frontend_constants.py` (the filterbank
reimplemented from numpy alone because Whisper checkpoints do not ship it and
the Hugging Face `WhisperFeatureExtractor` computes it from the sampling rate),
embedded with `include_bytes!` and parsed by a dependency-free reader; the
frontend reads no file at runtime.

### The positional embedding is a visited parameter, sliced to the sequence

The table lives in an `EmbedPositions` wrapper whose `weight` is a
`Param<Tensor<2>>`, so the `Module` derive visits it as `embed_positions.weight`
— the checkpoint key after the `model.encoder.` strip. A bare `Tensor<2>` field
would be invisible: `Module for Tensor` has an empty `visit` (VERIFIED —
`crates/burn-core/src/module/param/constant.rs:98-103` at `b4c723732`), the
derive forwards only module fields (VERIFIED —
`crates/burn-derive/src/module/codegen_struct.rs:39-41`), and the store applies
tensors only to visited `Param` paths (VERIFIED —
`crates/burn-store/src/applier.rs:211,:226`). The trained value is loaded, not
recomputed. The forward slices the table to the sequence length before adding
it, which the prose's full-table add did not say; the slice is what lets the
200-frame smoke input run.

### The loader accounts for everything and refuses the rest

The store is opened partial because the decoder's 100 tensors stay unused; the
loader then checks the store's own application result itself — no errors, no
missing parameters, exactly 487 applied, exactly 100 unused, every unused name
under `model.decoder.` — and refuses with a validation error naming the counts
otherwise. The device is configured to F16 before the module is initialized
(and left alone when it already is, because a sibling host test can lock the
process-wide default float dtype first). The `PyTorchToBurnAdapter` transposes
linear weights and would also map normalization `weight`/`bias` to
`gamma`/`beta` (VERIFIED — `crates/burn-store/src/adapter.rs:443` and
`:511-516` at `b4c723732`), but the key remapper renames those keys first, so
the adapter's norm lookup finds nothing to do. The remapper applies each
pattern to the previous path (VERIFIED — `crates/burn-store/src/keyremapper.rs`
at `b4c723732`, cited in the loader's comment).

The proof is an integration test against the real header: it reads the encoder
and decoder tensor names with the two header helper scripts, loads both halves
on the host `flex` backend in one process, and asserts the remap is a
bijection for each; negative controls rename a source key, a module path and
add a synthetic `k_proj.bias` on the decoder's names. The unit test proves the
same 487-name map on a toy-width twin of the encoder without a checkpoint.

### The harness compares against CPU torch at a baseline-relative line

The fixture is generated once on CPU from the pinned reference stack and
committed, with per-array sha256 values that a regeneration must reproduce.
The golden rule is the perf gate's numerics rule applied to the encoder:
per-row relative Frobenius error against the fp32 reference, summarized as the
median with the upper percentiles, pass when the candidate's median is at most
twice the torch F16 baseline's and no NaN or Inf. The rule is evaluated at
P50; the candidate need not beat the baseline. The `--layers` capture writes
the stem output and every block output so the first layer above the line can
be named; the output-only golden stays the pass or fail result.

The frontend rule compares whole frontends: the candidate is the frontend's
f32 log-mel before the F16 cast, the reference is the Hugging Face
`WhisperFeatureExtractor` evaluated in float64, the baseline the same extractor
at fp32 against that reference. The earlier prose compared against a torch
fp32 reference and used the bluestein spike's STFT-only numbers as the oracle;
the spike measured the STFT alone, a different quantity, so its numbers
(synthetic-window RFE 6.86e-8 against a 3.94e-8 baseline; 120-clip median
3.31e-7 against 1.67e-7) are context. transformers 4.57.3 hardcodes
`torch.float32` in `_torch_extract_fbank_features` and exposes no dtype
argument (VERIFIED — `feature_extraction_whisper.py` lines 143 and 155 at
4.57.3), so the fp64 reference is the same pipeline with that method patched
to float64.

The property checks run on a short (2 s, 200-frame) mel rather than the full
window, at batch 1 and batch 16: determinism by raw bytes, finiteness scanned
over every element of both outputs, and batch invariance as sixteen seeded
windows each computed alone and inside the batch, reported as the maximum
per-row error per window. The pass gates on determinism and finiteness; the
batch-invariance figure is reported, not gated — the prose's "zero within the
dtype's quantization error" bound was an estimate (F16 noise about 1e-4
relative), and the measurement came out at exactly 0.0.

### Timing: interleaved arms, a quiet-window gate, a separate breakdown, memory guards

Candidate: wall clock with `client.sync()` before and after the forward, ten
warm-up calls, five timed repetitions at batch 1 and batch 16, min and
median, RTF = elapsed / 30. Baseline: `WhisperModel.encode` with one unbatched
`(128, 3000)` float32 mel, wall clock between `torch.cuda.synchronize()`
brackets — encode returns a host array and syncs on the copy, so the barriers
are measurement discipline matching the candidate's — same warm-up and
repetitions. The runner starts both as stdin-driven services in throwaway
containers, warms both, and alternates candidate and baseline per repetition
so drift hits both; every ratio is against the baseline measured in the same
session on the same GPU, the two userspace stacks comparable only because they
share one kernel driver and one GPU, with both versions named.

The breakdown is a separate instrumented pass — `client.sync()` at every
observer boundary, which the encoder exposes without altering values — with no
`burn-instrument` dependency (its tracing overhead is unmeasured on this GPU,
ASSUMED). The instrumented total is reported beside the application stages so
the sync overhead is visible; the uninstrumented min and median carry the RTF.
The three stages tile the forward: the stem stage includes the transpose and
the positional add, the block loop begins at block 0, the final norm closes.

The quiet-window predicate is the measured replacement for the earlier
`gpu_busy_percent ≤ 5` gate: on this device the counter reads 100 for any
resident HIP context while the clock idles and drops to 0 only when the process
exits, so it is recorded per repetition and never gated; the gate is no
GPU-device-holding container other than the arm's own above 10 % CPU and no
other bench or build, with a 180 s wait. Every repetition's snapshot also
carries the active `pp_dpm_sclk` level and hwmon frequency, `mem_info_vram_used`,
`mem_info_gtt_used`, the host load average and `MemAvailable`, and the DRM
fdinfo GTT of each GPU-holding container; the aggregate GTT counter is
box-wide, so a co-tenant's swing appears in it.

Memory guards bound every device run. The runner's watchdog samples each
second the candidate container's RSS (the process status where the host PID is
reachable, else `docker stats`) and the GTT delta against the call's baseline
and kills the container on a breach: 10 GiB RSS / 6 GiB GTT at batch 1 in a
12 GiB cgroup (the recorded run used 3 GiB RSS), 34 GiB RSS / 32 GiB GTT at
batch 16 in a 36 GiB cgroup, no swap. The standalone probe used by the
conformance runs (`scripts/whisper_memory_probe.py`) samples the process tree's
RSS, the GTT delta and host `MemAvailable` every 0.25 s and aborts with SIGTERM
on 3 GiB RSS, 6 GiB GTT delta or `MemAvailable` below 40 GiB; the 40 GiB floor
is a host-availability guard, distinct from cgroup use and GTT growth, and it
is the probe's default because the box's steady state holds the live model
server's tens of GiB of GTT resident. The pre-tune tool enforces a 10 GiB RSS
and a 6 GiB GTT-delta watchdog; the earlier recorded attempts did not enforce
the separate RSS abort.

The decision rule reads the batch-1 ratio: below 2× the baseline is "worth
building", at or above is ASSESS; RTF below 1.0 is the aspirational floor. Two
reversal lines from the roadmap are read off the breakdown: a stem above
300 ms (1.0 % of the 30 s window) at batch 1 or 16 reopens the vendor-route
evaluation (Decision 2), and a Bluestein frontend share above 1 % reverses
the frontend route (Decision 3). The harness emits shares of the instrumented
total; the record computes the share of the 30 s window from the medians.

Autotune-off is the production path, by measurement rather than choice: the
autotune-on full-length forward never completed (below), and the pre-tune that
would warm its cache did not complete either, so no tuned number exists at the
pins.

### Alternatives discarded

- Stock `conv1d` at F16 for the stem: accumulated in F16, 2.4232× the baseline.
- Stock `conv1d` at F32 for the stem: conformant (1.0418×) but 48.80 % of the
  batch-1 forward; replaced by the unfold + GEMM at 3.34 %.
- Casting the GELUs to F32: 2.4117×, not the cause.
- `HalfPrecisionAdapter` for a bf16 arm: would silently yield F16 again.
- `gpu_busy_percent` as a quiet gate: pinned at 100 by a resident HIP context.
- `burn-instrument` for the breakdown: overhead unmeasured; sync brackets used.
- Wrapping the spike's `rfft_400`: the native path passed.
- A kernel crate between the model and burn: no kernel promoted.
- A torch fp32 reference for the frontend: replaced by the f64 reference with
  the fp32 extractor as baseline, so both sides are the whole frontend.

## Where the code differs from the prose

The requirements follow the code in each case.

- Stem construction: the prose's scope row and layout name the stock Burn
  `conv1d`; the code computes each stem convolution as an F32 unfold plus one
  matmul. The prose's stem section was amended to describe this construction.
- Positional add: the prose adds the full `[1500, 1280]` table; the code
  narrows it to the sequence length first.
- Proof test: the prose names
  `checkpoint_key_remap_is_bijective_with_module_state_names`; the landed test
  is `checkpoint_header_and_flex_load_cover_every_module_path` in
  `tests/checkpoint.rs`, which proves the encoder and the decoder halves.
- Key-projection bias: the prose says `allow_partial` "silently skips the
  missing bias"; with `bias: false` there is no such parameter, so nothing is
  missing and the loader asserts exactly that. `allow_partial` exists for the
  unused decoder tensors.
- Device dtype configuration: the prose configures F16 unconditionally; the
  code does so only when the device is not already F16.
- "Model code never names cubecl": the timing binary does, for the device
  client and the execution observer.
- Non-finite scan: the prose scans all 1500 × 1280 elements in the property
  test; the `property` sub-test scans the short window (100 × 1280 at batch 1
  and 16 × 100 × 1280 at batch 16), and the full 1500 × 1280 scan is in
  `golden`.
- Batch invariance: the prose requires the per-row error to be zero within
  the dtype's quantization; the code reports it and does not gate on it.
- Breakdown stages: the prose lists the frontend as the first stage; the
  encoder-line window starts at the committed mel, so the frontend is not in
  it. The attention sub-share is broken out for one observed block (block 0),
  not for every block; the per-block times are reported for all 32 with the
  slowest by index.
- Tolerance percentile: the prose compares medians; the code compares P50 only
  on the encoder line (the decoder's incremental sub-test compares all four
  percentiles, under the decoder change).
- Loader success check: the prose asserts `is_success()` and empty `missing`;
  the code checks empty `errors`, empty `missing`, both counts and the decoder
  prefix.

## Measured records

Conditions common to every device figure: candidate on the HIP device
(`rocm:0`) inside a throwaway container from the pinned ROCm reference image
(digest `sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`,
torch 2.10.0+rocm7.13.0a20260513, HIP 7.13.26183), built
`--no-default-features` (autotune off) — the conformance binary in the debug
profile, the timing binary in release; the reference on CPU from the same
image digest (transformers 4.57.3, numpy 2.2.6, model `openai/whisper-large-v3-turbo`
at `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`); a persistent CubeCL kernel
cache; no live container stopped, restarted or reconfigured. The figures are
evidence about the machine they ran on.

### Conformance (`crates/colcheia-whisper/results/conformance.md`)

Golden logits, F16 encoder on `mel_input_f16.npy`, per-row RFE against the
fp32 reference, torch F16 output as baseline:

| Build | Candidate P50 / P95 / P99 / P100 | Baseline P50 / P95 / P99 / P100 | Ratio | Result |
|---|---|---|---|---|
| stock `conv1d` in F32 arithmetic | 0.004078 / 0.005507 / 0.006752 / 0.011399 | 0.003914 / 0.005435 / 0.006474 / 0.014483 | 1.0418 | PASS |
| stem as F32 unfold + GEMM | 0.0041064 / 0.0055343 / 0.0063183 / 0.0099931 | 0.0039139 / 0.0054348 / 0.0064739 / 0.0144833 | 1.0492 | PASS |

The path to the pass: missing inverse head swap, P50 1.2679, ratio 323.9;
with the swap, 0.009484 and 2.423; stem accumulating in F16, 2.4232 FAIL; GELU
F32 A/B 2.4117; conv1-only F32 2.4145; both convolutions F32, 1.0418 PASS.
Per-layer ratios (stock-`conv1d` F32 run): index 0 (stem output after the
positional add) 2.59698615e-4 against 2.59540669e-4, 1.0006; 1 → 1.1094; 8 →
1.0451; 16 → 1.0216; 24 → 1.0143; 32 → 1.0388; every layer between 1.0006×
and 1.1094×. Unfold + GEMM run: stem 2.59630133e-4 against 2.59540669e-4,
1.0003; every layer between 1.0003× and 1.1099×.

Frontend, f32 log-mel on `waveform_f32.npy` (30 s, 16 kHz), per-band RFE
against the fp64 reference, HF fp32 as baseline: candidate 7.1603e-8 /
1.9474e-7 / 1.0841e-6 / 1.3887e-6; baseline 3.9539e-8 / 1.2334e-7 /
3.2565e-7 / 3.7797e-7; ratio 1.811, PASS, NaN 0, Inf 0 — the native 400-point
Bluestein path on HIP at the pin.

Properties on the short mel `[B, 128, 200]` → 100 positions: determinism
byte-equal `true`; NaN 0 / Inf 0 on the candidate and the batch-16 output;
batch invariance max per-row RFE 0.0, every one of the sixteen windows 0.0.

Memory (process-tree RSS / GTT delta, probe budgets 3 GiB / 6 GiB, host
`MemAvailable` floor 40 GiB):

| Run | Build | Limit | Peak RSS | Peak GTT delta | Result |
|---|---|---|---|---|---|
| smoke warm-up | autotune off | 6 GiB | 1.86 GB | 1.53 GB | pass, 31.7 s |
| `golden` (pre-fix) | autotune off | 12 GiB | 1.79 GB | 1.72 GB | FAIL 2.4232× |
| `golden --layers` (pre-fix) | autotune off | 12 GiB | 1.74 GB | 1.72 GB | stem ratio 17.34× |
| `golden` (post-fix) | autotune off | 12 GiB | 1.79 GB | 1.72 GB | PASS 1.0418× |
| `frontend` | autotune off | 12 GiB | 0.46 GB | 0.29 GB | PASS 1.811× |
| `property` | autotune off | 12 GiB | 1.72 GB | 1.56 GB | PASS |
| `golden --layers` (unfold + GEMM) | autotune off | 12 GiB | 1.70 GB | 1.80 GB | PASS 1.0492× |
| `property` (unfold + GEMM) | autotune off | 6 GiB | 1.52 GB | 1.72 GB | PASS |

The autotune-on full-length forward did not complete: at 6 GiB it aborted the
RSS watchdog at 6.46 GB; at 12 GiB it ran 43 and 45 minutes with the GPU at
100 % and the process near 99 % CPU before being killed, with no kernel-cache
writes after the first minute; the short-mel property run did not complete in
33 minutes. Its completion time and peak are not measured.

Co-tenant snapshot before the post-fix golden run: `comfyui` 0.49 % CPU /
1.84 GiB, `lemonade-server` 1.70 % / 457 MiB, `speakeasy` 0.12 % / 170 MiB,
the live `insanely-fast-whisper-rocm` 0.11 % / 19 MiB; `mem_info_gtt_used`
7.24 GB, `mem_info_vram_used` 252 MB, `gpu_busy_percent` 0 before and 9 after.

Fixture regeneration: one fp32 encoder forward on CPU measures 164.3 s on that
host; the regeneration finished in 799 s (13:15:17Z to 13:28:36Z) under a
3600 s timeout, and all eleven committed arrays reproduced byte-identically.

### Encoder-line timing (`crates/colcheia-whisper/results/rtf.md`)

One interleaved session per table, ten-call warm-up per arm, five timed
repetitions with sync brackets, baseline CTranslate2 4.8.2 (faster-whisper
1.2.1, torch 2.14.0+rocm10.1.0, HIP 7.16.26385) at `compute_type="float16"`,
both arms on `golden/mel_input_f16.npy`.

Stock `conv1d` stem in F32 arithmetic, autotune off:

| Arm | Batch | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---|---|---|---|---|
| Burn encoder, F16 | 1 | 0.614467 | 0.622206 | 0.020740 | 0.614467, 0.645510, 0.624900, 0.614920, 0.622206 |
| CTranslate2 | 1 | 0.217995 | 0.219122 | 0.007304 | 0.217995, 0.218594, 0.221511, 0.219870, 0.219122 |
| Burn encoder, F16 | 16 | 9.355627 | 9.368637 | 0.312288 | 9.421838, 9.393895, 9.355627, 9.356709, 9.368637 |
| CTranslate2 | 16 | not measured | not measured | not measured | — |

Ratio 2.840× by medians, 2.819× by minima → ASSESS. Per window at batch 16,
0.585540 s against 0.622206 s — 0.941×, a 5.9 % batching gain.

Stem as F32 unfold + GEMM, autotune off, same protocol, baseline re-measured
in the session:

| Arm | Batch | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---|---|---|---|---|
| Burn encoder, F16 | 1 | 0.321252 | 0.326819 | 0.010894 | 0.326819, 0.321252, 0.330165, 0.326650, 0.339177 |
| CTranslate2 | 1 | 0.220058 | 0.224673 | 0.007489 | 0.222989, 0.224673, 0.220058, 0.229845, 0.228603 |
| Burn encoder, F16 | 16 | 5.780469 | 5.813290 | 0.193776 | 5.986649, 5.806873, 5.813290, 5.780469, 5.842234 |
| CTranslate2 | 16 | not measured | not measured | not measured | — |

Ratio 1.455× by medians, 1.460× by minima → worth building; 0.512× the
previous ratio and 0.525× the previous candidate median. Batch 16: 0.620× the
previous batch-16 median; per window 0.363331 s against 0.326819 s — 1.112×,
an 11.2 % batching penalty; the stock stem's batching gain does not survive
the stem's removal from the window.

Breakdown, instrumented (five repetitions after ten instrumented warm-ups;
the uninstrumented min/median above are the RTF figures):

| Build, batch | Instrumented total median | Stem + positional | Block loop | Final norm | Block 0 attention / MLP |
|---|---|---|---|---|---|
| stock stem, 1 | 0.625925 s (0.6 % overhead) | 0.305493 s, 48.80 % | 0.319931 s, 51.11 % | 0.000359 s, 0.06 % | 82.0 % / 18.0 % |
| stock stem, 16 | 9.374683 s (0.06 %) | 4.389749 s, 46.83 % | 4.988264 s, 53.21 % | 0.008856 s, 0.09 % | 78.3 % / 21.7 % |
| unfold + GEMM, 1 | 0.348891 s (6.8 %) | 0.011649 s, 3.34 % (0.039 % of the window) | 0.336018 s, 96.31 % (1.120 %) | 0.000380 s, 0.11 % | 81.4 % / 18.6 % |
| unfold + GEMM, 16 | 7.427062 s (27.8 %; spread 5.819770–10.814936 s) | 0.293782 s, 3.96 % (0.979 %) | 7.124782 s, 95.93 % (23.75 %) | 0.010186 s, 0.14 % | 80.4 % / 19.6 % |

Per-block spread with the stock stem: the 32 block medians run 0.009954 s to
0.010063 s at batch 1 and 0.155279 s to 0.156026 s at batch 16; the slowest
by median is block 3 at batch 1 and block 0 at batch 16; the sum of the 32
block medians matches the loop total (0.3200 s against 0.3199 s). The stem
stage is at the spike's own isolated figure (0.011649 s against 11.716 ms for
the two stem cells). Decision 2's reversal line (300 ms, 1.0 % of the window):
the stock stem crossed it at batch 1 by 1.8 % and at batch 16 by a factor of
14.6; the unfold + GEMM stem is at 0.039 % and 0.979 %, no longer crossed at
batch 1 and at the line at batch 16. Every attention figure is the composed
fallback's.

Projection check: the spike projected the whole encoder at 359.780 ms = 1.642×
the baseline on arithmetic alone; the measured batch-1 median is 0.326819 s,
32.96 ms below (0.909×), the difference being the stock stem figure the
arithmetic used (the spike's isolated 274.143 ms against the engine's own
305.493 ms); substituting the engine's own stage
(0.622206 − 0.305493 + 0.011716 = 0.328429 s) leaves the projection within
1.6 ms. The projection is arithmetic, not a re-measurement.

Peaks (unfold + GEMM): batch 1, a single guarded forward under the 12 GiB
cgroup — 1.646 GB RSS, 1.804 GB GTT delta; batch 16 under the runner's 36 GiB
cgroup and 34 GiB / 32 GiB budgets — all five reps completed, per-rep RSS peak
0.467 GB, while a separate single batch-16 forward under the 6 GiB GTT-delta
watchdog refused at 6.875 GB and a retry at 18 GB aborted at 18.758 GB, so the
exact batch-16 peak GTT delta is not measured (above 18.758 GB, below 32 GiB).

Co-tenants per repetition, unfold + GEMM session (ranges over five reps per
batch): `docker stats` GPU holders — `comfyui` 0.48–0.58 %, `insanely-fast-whisper-rocm`
0.07–0.15 %, `lemonade` 0.01–5.60 %, `lemonade-server` 0.16–5.23 %, `speakeasy`
0.07–4.94 % at batch 1, and 0.44–0.53 %, 0.07–0.14 %, 0.01–5.69 %, 0.19–0.52 %,
0.05–8.08 % at batch 16; no co-tenant CPU violation; `gpu_busy_percent` 100;
clock 2725–2893 MHz and 2885–2897 MHz; `mem_info_gtt_used` 23 884 107 776 –
52 501 291 008 bytes and 55 487 037 440 bytes; `mem_info_vram_used`
328 441 856 – 499 458 048 bytes and 502 091 776 bytes; host `MemAvailable`
62.8–92.4 GB and 61.7–61.9 GB; load 4.47–5.49 and 7.30–8.12. The batch-1 GTT
counter stepped from 23 884 107 776 to 52 501 291 008 bytes between reps 4
and 5 with no bench of ours in between. Stock-stem session: identical to
recording precision across reps — `comfyui` 0.43–0.50 % / 1.887 GiB,
`insanely-fast-whisper-rocm` 0.11–0.16 % / 6.572 GiB, `lemonade-server`
0.01–0.64 % / 175 MiB, `speakeasy` 0.06–0.16 % / 398 MiB; attributed GTT
`comfyui` 3.73 GB, `speakeasy` 3.50 GB, `insanely-fast-whisper-rocm` 2.14 GB,
the resident LLM's not resolved; `mem_info_gtt_used` 13 262 794 752 bytes at
batch 1 and 9 373 519 872 at batch 16 (after the baseline container closed);
`mem_info_vram_used` 259 203 072 and 255 463 424 bytes; host `MemAvailable`
101.2–101.5 GB and 100.9–101.0 GB; load 3.36–3.86 and 3.4–3.9.

### Autotune on: pre-tune and cache stability

The tuner keys on shapes, so the cache is warmed once per batch before a
measurement run; the autotune-off build needs none. Sessions under the 12 GiB
cgroup, no swap, `CUBECL_DEBUG_LOG` to a file (at cubecl `1f933c32`,
`cubecl-runtime`'s `src/config/env.rs` reads it at `:14`, routes a bare path to
that sink at `:128-140`, and sets the compilation and autotune levels to
`Full` at `:195-200`; VERIFIED):

| Session | Cache at start | Cap (s) | Elapsed (s) | Kernels compiled | Cache after | Peak RSS | GTT delta | Outcome |
|---|---|---|---|---|---|---|---|---|
| Attempt 1, batch 1 | 0 | — | 1100.3 | 79 | 3 213 564 | 5.71 GB | 1.89 GB | stopped while the first attention candidate compiled |
| Attempt 2, batch 1 | 3 213 564 | 5400 | 5401.6 | 37 | 9 378 668 | 5.87 GB | 1.84 GB | wall cap fired, attention autotune still compiling |
| Warm-cache check, batch 1 | 9 378 668 | 180 | 180.9 | 0 | 9 378 668 | — | — | cap fired, no compilation |

The first attention candidate
(`cubek_attention::kernels::routines::cube::staged::kernel::CubeStagedAttentionKernel`,
cube dim `(32, 2, 1)`) held the process for about 16.5 minutes of in-process
work and wrote a 182 442-line IR dump; attempt 2 compiled 37 further
candidates in 90 minutes, roughly 2.4 minutes each once the store had warmed,
without a decision. An earlier characterization under a 600 s cap had a cold
session stop after 420 s on a `FullKernel` compilation and a warm session's cap
fire at 608 s with five log lines and an `AttentionKey` `Miss`. Attempt 2's
window was not perfectly quiet: 8 of 303 samples had a live GPU-holding
co-tenant above the 10 % predicate (`speakeasy` in 7, `lemonade-server` in 1,
each 14–15 %); no bench or build of ours ran beside it. Every operator the
encoder reaches before attention is tuned and committed (two `conv1d`, the
matmul family, the final LayerNorm reduction: 6 tunes); attention is the
binding cost. So the autotune-on RTF was not produced.

Cache stability: a tune is stored under a table name and an entry
(`cubecl-runtime`'s `src/tune/cache/table.rs:93-115` and `:27-33` at the pin;
VERIFIED), both functions of the binary and the device. A fresh container
against the warmed cache wrote five lookup lines, all `Hit` for the committed
tunes, no compilation, and left the cache at 9 378 668 bytes; the `AttentionKey`
is a `Miss` (F16 q/k/v, 20 heads over 20, head dim 64, queries and keys 2048 —
the power-of-two bucket at or above 1500, `cubek-attention`'s
`src/kernels/key.rs:113-115` — batch 1, scale `Standard(0.125)`, unmasked)
because no attention tune reached a decision.

## History

- Design written 2026-12-01 at the pins above, with a scratch crate confirming
  the API shapes compile (`Tensor<D>` backend-erased, `Linear` and `LayerNorm`
  type-erased, `burn::signal::{stft, StftOptions}` the frontend import), and
  the perf gate amended to the new pins with F16 as the candidate dtype.
- 2026-12-02: the frontend oracle restated — the whole frontend against an
  f64 reference with the fp32 extractor as baseline, the STFT-only spike
  numbers demoted to context.
- 2026-12-03: the manifest amendment (default features off, the `autotune`
  feature, the `cubecl` feature, `serde_json`, the `flex` dev-dependency); the
  performance lane ordered before the decoder.
- The harness caught two defects in order: the missing inverse head swap
  (323.9 → 2.423) and the stem's F16 accumulation (2.4232 → 1.0418 with F32
  convolutions). The per-layer capture and the GELU and conv1-only A/Bs were
  built for that localization.
- 2026-12-04: the stem replaced by the F32 unfold + GEMM (golden 1.0492×,
  stem 1.0003×, encoder line 1.455×); the build attribution of every figure
  to the autotune-off fallback; the pre-tune attempts and the cache-stability
  run recorded; the perf gate's decision moved from ASSESS to worth building;
  the pipeline document's forward-looking paragraph replaced by what was
  built. The decoder line followed under its own change.

## Risks

- The native Bluestein path's numerics on HIP were unverified before the
  frontend sub-test; it passed at 1.811×, inside the line but outside the
  spike's tighter STFT-only range — a recorded deviation, since the spike was
  built against burn 0.22.1 on a different precision path.
- The safetensors F16 → F16 identity path is read at the pin, not round-trip
  tested; the golden test is the catch.
- The attention head-layout ordering is verified only through the golden; a
  transposed head/sequence axis would blow past 2×, as the first run showed.
- The exact winning tile-DSL attention routine on this device at batch 1 and
  16 (seq 1500, 20 heads of 64) is not measured; no engine run has reached it.
- The softmax decomposition at F16 and the conv and STFT F16 acceptance paths
  are assumed from source, not isolated.
- The batch-invariance quantization bound was an estimate; the measurement
  came out at exactly 0.0 on the short window, which is stronger than the
  bound but does not measure it.
- The measurement images' presence and runnability was assumed at design
  time; the records show them running.
- The instrumented breakdown's sync overhead (0.6 % to 27.8 %) sits inside the
  instrumented total, so shares are of that total, not of the uninstrumented
  forward; the batch-16 instrumented spread is wide.
- The GTT guards measure the box, not the process: a co-tenant's swing can
  abort a run nowhere near its budget, and did.
- The autotune-on path is a default feature that cannot complete a full-length
  forward on this device in 45 minutes; a user who builds with defaults gets
  the path with no completed figure.
- The per-launch cost of the fallback's composed graph (matmul, seven-kernel
  softmax, nine-kernel LayerNorm) is the lever the breakdown surfaces; it is
  not yet addressed.

## Known gaps

- One checkpoint's constants are hard-coded with no configuration surface:
  `d_model` 1280, 20 heads of 64, 32 blocks, FFN 5120, 1500 positions, 487
  encoder and 100 decoder tensors, F16 throughout. The prose specified exactly
  these values for Whisper-large-v3-turbo; the loader and encoder cannot load
  another checkpoint without a code change.
- The frontend's Hann window is a fixed 400-sample constant and the mel
  filterbank is a committed array; the filterbank's computation is not ported
  to Burn (a later change was named for it).
- The bf16 comparison arm is named in the prose and not built or measured.
- The frontend's share of the 30-second window (Decision 3's 1 % reversal
  line) is not measured: the encoder-line window starts at the committed mel.
- No autotune-on conformance or timing figure exists: the full-length forward
  and the pre-tune never completed.
- The baseline's batch-16 time is not measured (`encode` takes one unbatched
  mel); the batch-16 exact peak GTT delta is not measured.
- Full-length batch-16 numerics were not run; the property checks use a short
  window.
- No same-backend per-operation reference comparison exists; the per-layer
  table compares the HIP candidate against CPU torch references.
- The loader does not verify weight hashes at load time; the checkpoint's
  sha256 is recorded and the golden catches wrong weights.
- The loader's refusal on a mismatched checkpoint has no test.
- The stem's groups and dilation assertions have no test.
- The encoder returns the last hidden state only (no `attentions`).
- The tolerance rule is evaluated at P50 only on the encoder line.
- `burn-fusion` appears in `Cargo.lock` as an optional dependency; the
  "no fusion crate in the build graph" claim rests on the recorded `cargo tree`
  and was not re-run for this change.

## What was not built

- The fallback `rfft_400` wrapper for the frontend.
- A kernel crate, a promoted hand-written convolution kernel, the NPU lane,
  any INT8/INT4 or quantization path, cross-backend parity beyond HIP.
- The decoder, server and scheduler (the decoder landed under its own change).
- The bf16 arm, the frontend share measurement, the autotune-on measurement.
- The mel filterbank computation in Burn; a loader for the frontend constants.
- A `burn-instrument` integration for the breakdown.

## Related surfaces outside this change

The same crate carries `load_decoder` and `load_decoder_report`
(`src/loader/decoder.rs`, the mirror accounting: applied 100, unused 487 under
`model.encoder.`), the decoder sub-tests of `whisper-conform`
(`decoder-golden`, `decoder-golden-incremental`, `decoder-cache-identity`,
`decoder-greedy`, `decoder-batch-invariance`) and its `loader --check-all-keys`
subcommand (both loader passes applied 587, unused 0, missing 0), the
`whisper-rtf decode` line and its runner mode, and
`scripts/run_conform_decoder_greedy_pair.py`. They belong to the decoder
change and are not required here.

## Sources

- Prose: `spec/m1-whisper-encoder.md` (sections on scope, layout, dtype, the
  module tree, the loader, the harness, the timing protocol and the
  deviations); `spec/perf-gate.md` (the numerics rule, the measurement
  discipline, the CTranslate2 baseline, the amendments and addenda);
  `notes/roadmap-replan.md` (Decisions 2, 3 and 5, the reversal lines, the
  milestone table); `notes/m1-results.md`.
- Records: `crates/colcheia-whisper/results/conformance.md`,
  `crates/colcheia-whisper/results/rtf.md`,
  `crates/colcheia-whisper/golden/PROVENANCE.json`,
  `crates/colcheia-whisper/README.md`.
- Code: `crates/colcheia-whisper/src/{encoder.rs,encoder/stem.rs,encoder/block.rs,frontend.rs,loader.rs,loader/decoder.rs,bin/conform.rs,bin/rtf.rs}`,
  `crates/colcheia-whisper/tests/{checkpoint.rs,device_smoke.rs}`,
  `crates/colcheia-whisper/scripts/*.py`, `crates/colcheia-whisper/{Cargo.toml,burn.toml}`,
  `scripts/make_frontend_constants.py`.
- Spikes (in the project's spike repository, cited by name and date): the
  pin bump (harness and README, VALIDATED, parity 4.6e-08), the conv retime
  (VALIDATED), the exact 400-point Bluestein frontend (VALIDATED) and the
  hand-written conv1d kernel (INVALIDATED).
- Upstream at burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`:
  `crates/burn-cubecl/src/{element.rs,ops/module.rs,ops/activation.rs,kernel/conv/base.rs,kernel/conv/direct.rs,kernel/attention/base.rs,kernel/attention/tile.rs,kernel/attention/tune/forward.rs}`,
  `crates/burn-backend/src/backend/ops/modules/{base.rs,attention.rs}` and
  `ops/activation.rs`, `crates/burn-nn/src/modules/norm/layer.rs`,
  `crates/burn-core/src/module/param/constant.rs`,
  `crates/burn-derive/src/module/codegen_struct.rs`,
  `crates/burn-signal/src/functions/{stft.rs,fft.rs}`,
  `crates/burn-store/src/{adapter.rs,applier.rs,keyremapper.rs,lib.rs}` and
  `safetensors/store.rs`, `crates/burn-tensor/src/tensor/api/{base.rs,numeric.rs}`
  and `tensor/activation/base.rs`.
- Upstream at cubek `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`:
  `crates/cubek-attention/src/kernels/{tensors.rs,key.rs}`,
  `crates/cubek-matmul/src/kernels/dense/inputs.rs` and
  `definition/elems.rs`, `crates/cubek-reduce/src/kernels/problem.rs`,
  `crates/cubek-convolution/src/kernels/forward/direct.rs`.
- Upstream at cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`:
  `crates/cubecl-runtime/src/config/env.rs` and `src/tune/cache/table.rs`.
- transformers 4.57.3: `feature_extraction_whisper.py`.
