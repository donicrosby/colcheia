# Colcheia roadmap — re-plan after the perf gate

Perf gate verdict: **GATE CLOSED** (spike 001, `min_ratio_b16 = 0.704`,
`min_ratio_b4 = 0.784`; spike 002 PARTIAL; spike 003 NOT RUN). This document
re-plans the roadmap before any engine code, per spec §9.4 Decision RE-PLAN
and the charter (README.md line 50-54).

Evidence cited below: spikes 001, 002, 004, 005, 005a and 006, source-read
at the pinned versions (cubecl 0.11.4 / cubek 0.3.1 / burn-cubecl 0.22.1);
spikes 005, 005a and 006 evidence from the branches listed in Sources cited;
scoping notes and NPU research of 2026-11-27; the perf gate spec §1-9.

---

## Decisions

Each item below presents the options, one recommendation with reasoning, the
cost, and what would reverse it. The decision is recorded with each item.

---

### 1. GEMM path: CubeK at the algorithm level, CubeCL at the lowering level

**Options.**

- **(a) Owned CubeCL-level kernel for the encoder shapes.** Write a
  shape-specialized `#[cube]` bf16 GEMM for the two encoder shapes (S1
  K=1280 N=1280, S2 K=1280 N=5120; M = 1500·batch) in CubeCL, no CubeK, with f32
  accumulate. Use CubeK for attention — it is already competitive per
  spike 002. Spike 006 tested this path: the kernel is correct and its
  hot loop loads every WMMA operand with `ds_load_b128` (162 VGPR,
  16384 B LDS, 14 × b128 loads per 12 WMMA, zero `ds_load_u16`), but it
  is 1.6-1.9× slower than the CubeK kernel in the same window
  (candidate/CubeK median 0.539 S1 b16, 0.635 S2 b16) and at batch 16
  reaches only 0.358-0.466 of rocBLAS (at batch 4 the same kernel
  reached 0.622 S1, 0.976 S2, 0.420 S3). The fence cost dominates the
  load-width saving: the lowering still emits full `s_barrier` + `buffer_gl0_inv`
  + `s_waitcnt lgkmcnt(0)` at every K-step boundary, and this kernel
  pays it twice per 16-deep K-step.
- **(b) Upstream AMD-lowering fix in CubeCL.** Change how CubeCL's AMD
  backend lowers `sync_cube` calls: replace the full barrier + L1
  invalidate with exact-counter waits (`s_waitcnt lgkmcnt(N)` on the
  staged-element count), and extend the ring depth so the wait pins the
  right buffer slot rather than draining all LDS. rocBLAS reaches the
  same silicon with exact-counter waits + LDS double buffering +
  DepthU 64, ordinary synchronous kernel semantics, no async-barrier
  instructions (spike 004). After the fix lands, re-measure the generic
  CubeK path (re-run spike 001). If the fix does not close the gate,
  path (a) becomes the fallback — an owned kernel on the fixed lowering.
- **(c) rocBLAS route (fallback).** Route GEMM to rocBLAS through a HIP
  FFI path, keep CubeCL for everything else. Passes the gate today,
  abandons portability. This is the reversal path if neither (b) nor (a)
  closes the gate.

**Recommendation: (b) — fix the AMD lowering upstream, re-measure CubeK.**

The recommendation is to fix CubeCL's AMD backend lowering (b), submit it
upstream to `tracel-ai/cubecl`, then re-measure the generic CubeK path.
The owned kernel (a) is not v1 — spike 006 INVALIDATED on the current
lowering — but it is the right fallback if the fixing lowering does not
close the gate alone. The rocBLAS route (c) is the hard reversal.

Reasoning:

1. **CubeK owns the algorithm; CubeCL owns the lowering.** CubeK specifies
   the tiling, the stage loop, and *which* `sync_cube` calls happen and
   where — it is the backend-agnostic library it was designed to be.
   CubeCL's AMD backend decides *how* those sync calls lower: WMMA operand-
   load width (scalar `ds_load_u16` vs vector `ds_load_b128`), wait
   placement, the barrier instruction, VGPR pressure. The old text's
   cross-crate CubeK redesign — deeper ring machinery inside
   `DoubleBufferingMatmulFamily`, a revamped `num_stages()`, ring-buffer
   enumeration — is **withdrawn**: it crossed the crate boundary in the
   wrong direction. The ring depth is a lowering-level concept (how many
   buffer slots the AMD backend manages under one `sync_cube` call), not a
   cubek family enumeration. The fix lives in cubecl-core (the frontend
   intrinsic), cubecl-ir (IR node), and the AMD sync lowering in cubecl-llvm
   (where spike 005's barrier patch landed, `amdgpu/synchronization.rs`),
   with its cubecl-cpp counterpart for the C++/RTC backend — not in
   cubek-matmul.
2. **The evidence chain pins the lowering, not the kernel definition.**
   - Spike 005 (`spikes/005-gemm-pipeline-fork/README.md`, INVALIDATED):
     removing the `buffer_gl0_inv` from the sync
     lowering changed the generated kernel as designed and moved no
     throughput — the per-K-step full drain plus barrier is the cost, and
     the LDS operand loads and occupancy are the consequence.
   - Spike 005a (`spikes/005a-hip-backend-compare/README.md`, INVALIDATED):
     the C++/RTC backend cannot compile the Cmma family at
     all (rocWMMA bf16 type mismatch under HIP RTC), and on the Mma
     family it is 0.895/0.693 of the LLVM backend on S1/S2 b16 — the
     C++ path is not the shortcut. The instruction mix is essentially the
     same (same 64 `v_wmma`, same 512 `ds_load_u16`, same 4 `s_barrier` +
     4 `buffer_gl0_inv` per K-loop) across both front ends, so the LDS
     shape is a property of the cubek blueprint, not the compiler.
   - Spike 006 (`spikes/006-cubecl-gemm/README.md`, INVALIDATED):
     a pure CubeCL GEMM with vector LDS loads (14 × `ds_load_b128`, zero
     `ds_load_u16`, 162 VGPR vs CubeK's 256, 44 K-loop instructions vs
     CubeK's 1080, 2 `s_barrier` + 2 `buffer_gl0_inv` + 5 `s_waitcnt`
     per 16-deep K-step) is 1.6-1.9× behind CubeK — the lowering's fence,
     not the load width, is the cost. Gate measurement: min_ratio 0.420
     (b4) / 0.358 (b16); cand/CubeK 0.539/0.635. No configuration in the
     tuned grid beats CubeK.
   - Spike 004 (`spikes/004-gemm-root-cause/README.md`, VALIDATED): rocBLAS's
     Tensile solution on the same shapes uses `MT96x128x64`/`MT128x96x64`,
     DepthU 64, LDS double buffering (LDSB1), prefetch global read 2
     (PGR2), and exact-counter waits — ordinary synchronous kernel
     semantics, no async-barrier instructions. CubeK's 2-buffer sync
     pipeline fences every 32-deep K-step with a full drain; the hardware
     can overlap them.
3. **The lowering fix is the right level of change.** rocBLAS's solution
   is a pipeline shape, not a hardware feature. The change is: a new
   `sync_cube` variant (or a lowering-rule change) that emits
   `s_waitcnt lgkmcnt(N)` on the staged-element count rather than
   `lgkmcnt(0)`, without the `buffer_gl0_inv` that spike 005 already
   showed is free to drop, and ring-depth plumbing so the wait pins the
   right buffer slot. This is a cubecl-core (frontend intrinsic),
   cubecl-ir (IR node), cubecl-llvm (AMD sync lowering, where spike 005's
   barrier patch landed) and cubecl-cpp (C++/RTC counterpart) change, not
   a cubek-matmul change. It benefits every RDNA 3.x user through the same
   `sync_cube` intrinsic, lowered per backend.
4. **Path (a) is not v1.** Spike 006's owned kernel is correct and
   reaches the vector-load path, but it is behind CubeK on the current
   lowering. It would need the same lowering fix as (b) to become
   competitive, and then it would be measured against a CubeK that also
   benefits from the fix. The owned kernel's value — Colcheia owns the
   pipeline end-to-end and can tune for the encoder shapes alone — is
   real but contingent on the lowering fix landing first.
5. **Path (c) stays as the hard reversal.** The rocBLAS route passes the
   gate today at the cost of portability (HIP-only, second matmul code
   path). It is not the recommendation but it is the measured fallback.

**Cost.** 2-4 weeks for the upstream lowering change: a partial-wait sync
intrinsic in cubecl-core, its IR node, the AMD-backend lowering that emits
`s_waitcnt lgkmcnt(N)` instead of `lgkmcnt(0)` + `s_barrier` +
`buffer_gl0_inv`, and ring-depth support in the lowering. Tested on gfx1151
and at least one discrete RDNA 3 GPU. Plus 1 day to re-run spike 001 with
the fix. The owned kernel (a) is 3-5 days of CubeCL kernel engineering
(the spike 006 kernel is ~300 lines and correct; adapting it to the fixed
lowering is a smaller delta), gated on the lowering fix landing.

**What would reverse it.** If the lowering fix is rejected upstream and a
local fork causes untenable maintenance burden, or if the fix does not
close the gated gap (M0.4 shows `min_ratio_b4 < 0.75` on S1/S2, or the
mechanism evidence shows the fixed lowering cannot scale to competitive b4
throughput), fall back to (c) — route GEMM to rocBLAS through a HIP FFI
path and keep CubeCL for everything else. The b16 ratio is informational
per Decision 4 (batch 16 is not a v1 gate). If the lowering fix
closes only part of the gap — measurable improvement but `min_ratio_b4`
still below 0.75 — evaluate path (a): an owned kernel on the fixed
lowering, tuned for the two encoder shapes.

---

### 2. Conv1d stem

**Options.**

- **(a) MIOpen route.** Write a MIOpen conv1d path in burn-cubecl (or a HIP
  FFI to MIOpen from Colcheia's kernel crate), route the Whisper stem's two
  conv1d calls to it.
- **(b) Hand-written CubeCL kernel.** Write a dedicated conv1d kernel in
  CubeCL for the two specific stem shapes (conv1: 128→1280 k3-s1; conv2:
  1280→1280 k3-s2), with an optional GELU fusion.

**Recommendation at the old pins (history; superseded by the outcome below):
(b) — hand-written CubeCL kernel.**

Reasoning:

1. burn-cubecl 0.22.1 has **no MIOpen path** at all (spike 004 confirmed:
   no `miopen` reference in the crate; its conv strategies are Direct,
   Autotune, and ImplicitGemm). "Route to MIOpen" means writing a MIOpen
   backend for burn-cubecl's conv1d — a general contribution with broad
   testing scope on many shapes and devices.
2. The Whisper stem uses exactly two conv1d shapes. Both are small: the input
   mel is `(batch, 128, 3000)` and the intermediate is `(batch, 1280, 3000)`.
   A hand-written kernel for these two shapes is perhaps 200-300 lines of
   CubeCL and can fuse the GELU that follows each conv1d, saving a kernel
   launch and a memory round-trip.
3. The conv1d gap is the largest single finding of the whole perf gate:
   0.2-5.5% of MIOpen (18-500× slower). A dedicated kernel fixes it with
   minimal surface area. An MIOpen route fixes it with a large surface area.
4. Spike 004 recorded `conv_direct` as the winning tunable for the conv1d
   cells, with the caveat that the recorded `ConvAutotuneKey`s do not
   match the stem shapes (the artifact carries one identical F32 key
   that includes the bf16-labeled cases; the caveat was corrected
   in the landed spike 004 README — keys retained only as probe identifiers).
   The implicit-GEMM variants that could be faster are the
   same unavailable async/specialized families spike 001 hit. So even
   if we wrote a MIOpen path, there is no CubeCL fallback to compare
   against; the dedicated kernel is the comparison.

**Cost.** 3-5 days: a 1-day spike to verify the hand-written-kernel approach
(spike 005, conv1d kernel), then 2-4 days to write, tune and verify numerics
for the two stem shapes. The spike confirms the approach before committing.

**Original reversal condition (old-pin hypothesis; history).** If the
hand-written kernel underperformed MIOpen by more than 2×, write the MIOpen
path instead. If the GEMM lowering fix (Decision 1) changed how `sync_cube`
lowered on AMD, re-measure the implicit-GEMM conv variants that use the same
sync primitive; the async variants (AsyncBarrier / AsyncCopy / TMA) are a
separate path and are not affected. These were the pre-retime conditions;
the measured outcome below supersedes the proposed kernel promotion.

**Outcome at the bumped pins: stock Burn `conv1d` is the stem path.** The
hand-written kernel remains correct on every tested cell (per-row RFE about
1.66e-3 at bf16 output precision, zero non-finite), but its measured
performance did not meet its original promotion hypothesis. In the no-GELU
cells, conv1 reached parity only at batch 16 (median-of-pairs ratio 1.051);
at batch 4 it reached parity only when the fused GELU was included (1.148,
versus 0.541 without GELU). The deep stride-2 conv2 was 2.4–2.5× off (ratios
0.413 at batch 4 and 0.394 at batch 16). The instruction mix and waits are
consistent with load-use latency on staged operands; runtime occupancy and
stall counters were not measured, so that mechanism remains **ASSUMED**.
The baseline selected a Composable Kernel XDL/CShuffle matrix-core kernel
(**VERIFIED** from `spikes/007-conv1d-kernel/RESULTS.md`, per-cell results,
generated-kernel evidence and MIOpen probe). These measurements and the
INVALIDATED verdict are **VERIFIED** in
`spikes/007-conv1d-kernel/README.md` and `RESULTS.md`.

At the bumped pins, Burn's stock `conv1d` measured median-of-pairs
baseline/candidate ratios of 2.262 (conv1 bf16), 1.288 (conv1 f32), 0.763
(conv2 bf16) and 1.183 (conv2 f32), batch 8; all four cells passed numerics
with zero non-finite outputs. The paired matrix has nine pairs per cell and
is **VALIDATED** under its recorded 0.5 minimum-ratio rule (**VERIFIED**:
`spikes/014-conv-retime/README.md`, `RESULTS.md` and committed
`results/pairs.json`). This supports stock Burn conv1d at the bumped pins for
the measured stem shapes. The historical timing matrix's exact MIOpen
version, image digest and dispatch were not recorded; its attribution to
MIOpen is **ASSUMED / unrecorded**. The separate probe verifies the f32
dispatch paths for that probe invocation only, not for the historical timing
matrix (**VERIFIED**: `spikes/014-conv-retime/README.md` and
`results/miopen_probe.json.gz`). Do not read the ratios as universal proof of
the historical matrix's MIOpen call path.

The outcome is to use stock Burn `conv1d` with Burn's autotune for the
encoder stem at these pins, and not to promote the hand-written kernel or
add a vendor-library route. The old-pin custom-kernel result misses its
2×-everywhere criterion on conv2, while the bumped-pin stock path meets its
recorded criterion on all four cells. Keeping the existing CubeCL/Burn path
also avoids a new AMD-only FFI seam (**VERIFIED**: root `README.md`,
section "Locked decisions (kickoff, 2026-11-27)"). The encoder-line
breakdown at M1.4 is the reversal measurement:
reopen evaluation of a vendor-library route if the stem consumes more than
1.0% of the 30-second window (more than 300 ms) at batch 1 or batch 16.
This 1.0% materiality threshold is **ASSUMED**; the actual stem share is
**not measured** until M1.4, and crossing it reopens evaluation rather than
automatically selecting a vendor route.

**Addendum (2026-12-03): the reversal condition fired.** The encoder-line
breakdown measures the stem (both `conv1d` layers plus the positional-embedding
add) at 0.305493 s median at batch 1 and 4.389749 s median at batch 16 — 48.80 %
and 46.83 % of the forward, or 1.018 % and 14.63 % of the 30-second window
(`crates/colcheia-whisper/results/rtf.md`, Breakdown). Against the 1.0 % / 300 ms
line the stem crosses at batch 1 by 1.8 % and at batch 16 by a factor of 14.6,
so the pre-committed reversal condition has fired and evaluation of a
vendor-library route for the stem is reopened. This addendum records the
crossing only: it supersedes the "not measured until M1.4" clause above, and it
does NOT select a route — whether the stem becomes a kernel lane or takes a
vendor route is an owner decision, still open, taken up in the performance lane
that Decision 6 orders ahead of M2.

**Addendum (2026-12-04): the vendor-route evaluation is closed; the in-tree F32
unfold + GEMM is the stem's route.** The performance lane's stem spike measured
the two stem cells as an F32 unfold plus one matmul at 11.716 ms against
274.143 ms for stock Burn `conv1d` (0.043×), its error at or below stock's own,
and the vendor F32 convolution at 6.868 ms — a 1.706× gap, inside the 2× that
made the vendor route moot. The construction has since landed in the crate and
the encoder line re-measured: batch 1 at 1.455× the CTranslate2 baseline (from
2.840×), the stem stage at 0.011649 s (3.34 % of the forward) against the stock
stem's 0.305493 s (48.80 %) (`crates/colcheia-whisper/results/rtf.md`, "Stem as
unfold + GEMM (autotune off)"). The stem no longer crosses Decision 2's
1.0 % / 300 ms reversal line at batch 1. The F16 comparison the spike recorded
(both F16 arms failing the baseline-relative numerics rule) selects nothing, so
the F16 stem stays off under the current numerics rule. This addendum closes the
evaluation the 2026-12-03 addendum reopened and selects the in-tree
construction; a vendor route would be reopened only by a new materiality
crossing, not by the earlier one.

---

### 3. STFT frontend for Whisper

**Options.**

- **(a) Exact 400-point DFT via Bluestein's algorithm.** Compute `n_fft = 400`
  exactly by orchestrating Bluestein's algorithm over burn-signal 0.22.1's
  existing power-of-two FFT kernels (M = 1024, host f64 chirp tables, no
  kernel change), with the checkpoint's own 201×128 mel filterbank. No fork,
  no dependency change — the engine's frontend module carries the
  orchestration on burn-signal's public ops until upstream ships the same.
- **(b) Pad n_fft 400 → 512.** Accept the changed frequency resolution
  (40 Hz bins → 31.25 Hz bins), recompute the mel filterbank on the 257-bin
  grid, verify the encoder output against the PyTorch reference with the same
  padding. This is the verified fallback.
- **(c) FFI to an external STFT.** Call a Rust FFT crate for the Whisper
  frontend only, use burn-signal for the codec frontend.

**Recommendation: (a) — exact 400-point DFT via Bluestein.**

Reasoning:

1. **Where the limitation lives.** burn-signal 0.22.1 `stft.rs:46` asserts a
   power-of-two `n_fft`; the FFT kernels are CubeK's `cubek-fft` (reached
   through burn-cubecl's `fft` feature); what rejects a non-power-of-two
   length today is burn-signal's assertion — nothing above the kernels exposes
   a non-power-of-two path. Whether `cubek-fft`'s kernel itself accepts a
   non-power-of-two length was not examined (the spike used burn-signal's
   `rfft`/`irfft`/`stft` only, not `cubek-fft` directly; this decision wraps
   the existing kernels either way). The upstream panic text itself names
   Bluestein's algorithm as a planned follow-up — the change is orchestration
   only (relax the assertions, wrap the existing kernels), not a new kernel.
   VERIFIED
   (source: `spikes/010-stft-bluestein-400/UPSTREAM.md`, read at the pin
   named in `README.md`; quotes the panic from burn-signal 0.22.1 `fft.rs` and
   `stft.rs`; `spikes/010-stft-bluestein-400/Cargo.lock` shows
   burn-cubecl 0.22.1 → cubek 0.3.1 → `cubek-fft` 0.3.1).
2. **The Bluestein path composes from public ops.** Two `rfft` plus two
   `irfft` of length 1024 per frame plus elementwise complex multiplies — no
   fork, no dependency change, no new kernel. The chirp and convolution tables
   are built in f64 on the host from `n^2 mod 2N` and cast to f32, so nothing
   overflows. VERIFIED (source: spike 010 `UPSTREAM.md` at the repository pin; the spike's
   `rfft_400` was oracle-verified on CPU against a direct O(N²) f64 DFT).
3. **Numerics are indistinguishable from the checkpoint.** Rust mel versus
   torch's 400-point mel: RFE 3.31e-7 median over 120 LibriSpeech test-clean
   clips (baseline torch f32-vs-fp64 1.67e-7, rule `≤ 2× baseline` PASS by
   1.0 %); synthetic window RFE 6.86e-8 (baseline 3.94e-8, PASS by 13 %); no
   NaN/Inf. Token identity 99.2 % (119/120 — the one differing clip is
   casing/punctuation only), WER delta 0.00 points (both sides 2.08 % over
   2400 reference words). VERIFIED (source: spike 010 `RESULTS.md` at the
   repository pin; all numbers were recomputed from committed evidence during
   review; PASS on both criteria).
4. **Frontend cost is not yet measured.** The GPU was held by the lowering
   work's bench throughout (`gpu_busy_percent` 99–100, GTT 41–49 GB). The
   engine milestone measures it against the padded path at batch 1 and 16
   before any claim. ASSUMED: the frontend is a small fraction of the encoder
   window (one STFT per 30-second window versus 32 transformer blocks); the
   measurement confirms or rejects this.
5. **kaldi fbank keeps its pad to 512.** Kaldi itself pads
   (`RoundUpToNearestPowerOfTwo`), so the reference behaviour is the padded
   one by default. VERIFIED (source: kaldi-asr/kaldi
   `src/feat/feature-window.h` in `kaldi-asr/kaldi` at
   `0cc71f19a26f95b798b0141f70c16157270115a6`, `PaddedWindowSize` calls
   `RoundUpToNearestPowerOfTwo` when `round_to_power_of_two` defaults true;
   400 → 512). The two frontends are separate paths — the 400-point
   Bluestein path serves the Whisper frontend only, and the kaldi fbank uses
   the padded-512 path — and are not conflated.

**Cost.** ~1 day: the spike's `rfft_400` is a drop-in for the engine's
Whisper frontend module; the engine milestone wraps it on burn-signal's
public ops. The upstream pull request (draft in the spike's UPSTREAM.md)
opens only once approved. ASSUMED: no new dependency; the
existing burn-signal 0.22.1 dependency suffices.

**What would reverse it.** If the engine's cost check shows the Bluestein
frontend share of a 30-second window above 1 %, or token identity drops
below 95 % on the engine's own run, fall back to (b) — the padded frontend,
which is verified and acceptable: WER neutral (Δ −0.25 points),
token identity 86.7 % (104/120), 12 of 16 differing clips
casing/punctuation only. VERIFIED (source: `spikes/008-stft-pad-512/README.md`
and `RESULTS.md` at the repository pin). If upstream
refuses the Bluestein contribution and maintaining the orchestration locally
proves untenable, also fall back to (b). Path (c) is the hard reversal if
neither (a) nor (b) meets the engine's bar.

---

### 4. Batch-16 throughput

**Question.** Is the batch-16 regime a v1 requirement, given the streaming-first
charter and the b1-b4 ratios (0.784-1.044, i.e., 78-104 percent of rocBLAS)?

**Recommendation: batch 16 is not a v1 gate. Batch 4 is the v1 throughput
target.**

Reasoning:

1. The charter (README.md lines 3, 37-46) says "streaming-first" and lists
   four scheduler paradigms. A streaming STT box processes one audio stream at
   a time; batching comes from concurrent streams. At batch 4 the GEMM is at
   0.784-0.900 of rocBLAS — competitive for a streaming service.
2. The GEMM gap at batch 16 for the two failing shapes (S1 and S2, K=1280) is
   the same mechanism as batch 4 (the K-step + barrier count, same K, just
   larger M). Note that S3 (K=5120) improves at larger batches (0.900 → 1.081
   from b4 to b16) — batch-scaling is shape-dependent. For S1/S2 the lowering
   fix that closes the b4 gap (decision 1) is expected to also improve b16
   proportionally (this is an assumption; the M0.4 re-run tests it). Making b16
   a gate collects no new information beyond what the b4 gate already captures
   if the assumption holds.
3. The scoping notes (line 51-52) mark batch shapes as "fixed 30 s windows.
   Batching fixed shapes." The batch axis amortises the encoder's fixed cost
   across concurrent streams, not across one stream's time steps. A scheduler
   that caps batch size at the point where GEMM throughput begins to degrade
   (batch 8 at 0.761-0.999) will not bottleneck real workloads.
4. The real competitor (CTranslate2 at batch 1) is the production baseline;
   the 75%-of-rocBLAS floor at batch 4 is already a stricter target than
   parity with the production encoder. Batch 16 at present GEMM ratios would
   still be ~30% slower than rocBLAS, but if the v1 design point is
   streaming-first with 1-4 concurrent streams, that is not the bottleneck.

**Cost.** None — scope decision.

**What would reverse it.** If the scheduler's real-world workload requires
batch sizes above 8 (e.g., >8 concurrent streams peaking at batch 16 during
peak load), then batch 16 throughput matters for v1. The scheduler can cap
batch size and the cap's impact can be measured in production before deciding.

**Measured (2026-12-03).** The encoder-line RTF run measures the candidate at
batch 16: 9.368637 s median for sixteen windows, or 0.585540 s per window
against 0.622206 s at batch 1 — 0.941×, a 5.9 % batching gain
(`crates/colcheia-whisper/results/rtf.md`). The CTranslate2 baseline's batch 16
is **not measured**: `WhisperModel.encode` takes one unbatched `(128, 3000)`
mel and adds batch size 1 itself, and the live server invokes no batch-16 entry
point (VERIFIED — `crates/colcheia-whisper/results/rtf.md`;
`openspec/specs/rtf-measurement/spec.md`).

---

### 5. NPU lane

**Where it sits.** The NPU (XDNA 2, 32 AIE2P cores, 50 TOPS INT8 peak) on the
same Strix Halo APU is a third device for the scheduler — a low-power tier
(the research note quotes vendor measurements of ~2 W vs ~25 W for the iGPU;
these are not our measurements — see N1 below). The NPU lane (spikes N1-N3,
defined in `notes/2026-11-27-npu-research.md` §5) was explored in parallel
with the GPU engine build and is now parked.

**Recommendation: parked.**

The NPU lane is parked — it is not a v1 compute tier. The only form in which it
may return is as an optional hybrid accelerator (federation of a FastFlowLM
endpoint as a scheduler backend, with the iGPU as the default compute tier), no
earlier than M4, and only on a new owner decision. The direct-kernel path (IRON
behind our scheduler) stays parked: slower than the iGPU on our workloads
(1.4–3.0× per N1), heavy toolchain, no verified power win.

- **N1** (stack + baseline, 1 day) is **done** (`spikes/101-npu-stack/README.md`,
  VALIDATED). FLM v1.0.14 Whisper-large-v3-turbo RTF medians: 0.306 / 0.215 /
  0.195 / 0.190 (6 / 30 / 80 / 300 s clips) vs faster-whisper on the iGPU
  0.129 / 0.078 / 0.065 / 0.136 — the NPU is 1.4–3× slower. Package power is
  **not measurable** on this host (intel-rapl reads a flat ~100 W, Δ0.031 W at
  32-core saturation); declared not measured. The N1 README states the energy
  argument needs a bench with a working power counter before it is
  load-bearing.
- **N2** (open-path IRON GEMM on the full `npu2` array) is **done**
  (`spikes/102-npu-iron-gemm/`, VALIDATED): 5.53 TOPS median (10.83 % of the
  51 TOPS peak) on S2 batch 4 INT8 at `tile_n=128` — an out-of-domain tiling
  that IRON's shipped autotune pins out. The kill line (≥5 TOPS INT8) passes.
  The Rust XRT driver runs the kernel and reads C back bit-exactly, but
  `xrtBOAllocUserPtr` (zero-copy userptr over pinned host memory) was not
  tried.
- **N3** (NPU↔GPU handoff + power-tier routing policy) is **parked** as a
  direct-kernel item (`spikes/103-npu-handoff/`, VALIDATED). Its design work —
  zero-copy handoff via `xrt::bo` userptr over `hipHostMalloc` memory
  (byte-identical, no sync call; the reverse `hipHostRegister` over XRT BO
  is refused), the partition-boundary rule, and a three-device routing
  policy — is preserved as design notes for the federation re-entry path.

**Reversal condition.** A listener-tier requirement (always-on NPU STT with the
iGPU asleep) combined with a measured power win on this hardware (verified
against a working power counter) would reverse the parking decision. The
federation shape (FastFlowLM endpoint as scheduler backend, iGPU default) is
the only re-entry path; the direct-kernel path does not return without a new
owner decision.

---

### 6. Revised milestone list

The original scoping estimate (notes/2026-11-27-scoping.md, "Time, solo,
full-time") started the engine at week 3 after the perf gate. The gate is
complete (2 days), but the gate CLOSED, so one new milestone precedes any
engine code.

---

#### M0: Foundation — close the GEMM gate (Weeks 1-4)

| ID | Milestone | Depends on | Duration | Deliverable |
|---|---|---|---|---|
| M0.1 | CubeCL AMD-lowering fix (upstream) | Decision 1 | 2-4 w | PR to cubecl: partial-wait sync intrinsic + exact-counter waits in AMD lowering for GFX11/RDNA3 |
| M0.2 | Conv1d stem disposition | Decision 2 | done | `spikes/007-conv1d-kernel/` (INVALIDATED performance hypothesis); stock Burn conv1d at the bumped pins per `spikes/014-conv-retime/` (VALIDATED); no kernel crate promoted |
| M0.3 | STFT frontend: Bluestein 400-point DFT | Decision 3 | done | `spikes/010-stft-bluestein-400/` VALIDATED; token identity 99.2 %, WER 0.00 Δ; cost measured at M1 |
| M0.4 | GEMM re-gate (spike 001 re-run) | M0.1 lands, Decision 4 | done | Passed inside the pin bump (`spikes/013-pin-bump/README.md`): `min_ratio` medians 0.903 at batch 4 and 0.903 at batch 16 against the 0.75 line, 21/21 numerics; `min_ratio_b16` informational per Decision 4 |
| M0.5 | NPU N2 (IRON GEMM) | N1 done, NPU window | done | `spikes/102-npu-iron-gemm/` VALIDATED; 5.53 TOPS INT8, kill line PASS |

M0.2 is dispositioned; M0.3, M0.4 and M0.5 are done. M0.3
(STFT frontend) is done — spike 010 VALIDATED, exact 400-point DFT via
Bluestein.
M0.4 (GEMM re-gate) passed inside the pin bump (`spikes/013-pin-bump/README.md`): `min_ratio`
medians 0.903 at batch 4 and 0.903 at batch 16 against the 0.75 line, 21/21
numerics.
M0.5 (NPU N2) is done (`spikes/102-npu-iron-gemm/`, VALIDATED; 5.53 TOPS
INT8, kill line PASS). N1 is done (`spikes/101-npu-stack/`, VALIDATED); its
RTF numbers are in Decision 5. The NPU lane is parked (Decision 5).

**First engine milestone: M0.4 — the GEMM re-gate passed.** No model or
application code before it. The stem runs on stock Burn `conv1d`; no kernel
crate is added. With M0.4 passed, the gate opened and the real build could
begin.

---

#### M1: Whisper STT encoder (Weeks 4-8)

| ID | Milestone | Depends on | Duration | Deliverable |
|---|---|---|---|---|
| M1.1 | Burn Whisper encoder module | M0.2, M0.3, M0.4 | done | `crates/colcheia-whisper`: stock Burn `conv1d` stem with both stem convolutions in F32 arithmetic narrowed to F16, 32 pre-LN blocks and the final LayerNorm, F16, plus the log-mel frontend on burn-signal's native 400-point Bluestein path (no orchestration wrapped). Measured: frontend 1.811× its baseline (`crates/colcheia-whisper/results/conformance.md` §6.2) |
| M1.2 | Weight loader | M1.1 | done | `crates/colcheia-whisper/`: safetensors → Burn record with the key remap, the positional embedding from the checkpoint, and `k_proj` without bias; a bidirectional key-proof test over the 487 encoder tensors |
| M1.3 | Encoder conformance harness | M1.2 | done | Golden-logits, frontend and property sub-tests. Measured: golden 1.0418× the torch F16 baseline, frontend 1.811×, properties PASS (`crates/colcheia-whisper/results/conformance.md`) |
| M1.4 | Encoder line RTF vs CTranslate2 | M1.3 | done | Encoder-line RTF and per-stage breakdown. Measured: batch 1 candidate 0.622206 s vs baseline 0.219122 s → 2.840× (RTF 0.020740 vs 0.007304); batch 16 candidate RTF 0.312288, baseline not measured; decision rule §7.3 → ASSESS (`crates/colcheia-whisper/results/rtf.md`). Re-measured with the stem as an F32 unfold + GEMM: batch 1 candidate 0.326819 s vs baseline 0.224673 s → **1.455×** (RTF 0.010894 vs 0.007489); batch 16 candidate RTF 0.193776, baseline not measured; decision rule §7.3 → **worth building**; stem stage 0.011649 s (3.34 % of the forward) at batch 1 (`crates/colcheia-whisper/results/rtf.md`, "Stem as unfold + GEMM (autotune off)") |

M1 is closed: the encoder matches the PyTorch reference inside the golden's 2×
line, and its RTF and breakdown are measured. The M1.1 row's original text
(bf16, the frontend wrapping `rfft_400`) is now stale — the spec's dtype is F16
and the frontend runs on burn-signal's native 400-point path, Decision 3's
"upstream ships the same" condition met and measured at 1.811× its baseline
(`crates/colcheia-whisper/results/conformance.md` §6.2).

**Ordering (owner, 2026-12-03).** The next lane is decided, not open: a
performance lane first, then M2.1. The performance lane leads because the
encoder line measures 2.840× the CTranslate2 baseline at batch 1 with the stem
at about half the forward — Decision 2's reversal condition, now fired — and
because the tuned-versus-untuned question for the autotuner is open: the
measured RTF is the autotune-off build, no autotune-on RTF was obtained, and a
cold-cache autotune-on forward is compile-bound. M2.1, the decoder module,
follows the performance lane.

**Attention attribution (2026-12-04).** The M1 figures' attention is burn's
composed fallback: with the autotune feature off, the default
`AttentionStrategy` is `Fallback`, which materializes the scores, not the
fused tile-DSL routine the autotuner would race
(`openspec/specs/whisper-encoder/spec.md`, build attribution). No M1 run selected a
tile-DSL attention routine.

---

#### M2: Whisper STT server (Weeks 8-14)

| ID | Milestone | Depends on | Duration | Deliverable |
|---|---|---|---|---|
| M2.1 | Decoder module + beam/greedy | M1.1 | 1 w | Cross-attention decoder with KV cache, token sampling. Measured: the decoder line — encoder + greedy decode of the golden mel, 444 tokens — is 5.993635 s median against CTranslate2 greedy's 1.136068 s → **5.276×**, ASSESS (`crates/colcheia-whisper/results/rtf.md`, "Decoder line (greedy, autotune off)") |
| M2.2 | VAD-chunked long-form streaming | M2.1 | 1 w | Silero VAD port, chunk assembly, timestamp alignment |
| M2.3 | OpenAI audio API | M2.2 | 1 w | `/v1/audio/transcriptions` endpoint, streaming response |
| M2.4 | INT8 quantization | M2.1 | 1 w | cubek INT8 matmul + attention, weight quantization, accuracy validation |

M2 delivers a working Whisper STT server with streaming long-form transcription.

---

#### M3: LLM-backed AR TTS (Weeks 14-22)

| ID | Milestone | Depends on | Duration | Deliverable |
|---|---|---|---|---|
| M3.1 | Continuous batching scheduler | M0 (any) | 2 w | Batch queue, prefill/decode split, request admission |
| M3.2 | Paged KV cache | M3.1 | 2 w | Block table, block manager, copy-on-write for prefixes |
| M3.3 | Codec decoder (transposed conv1d) | M0.2 | 2 w | Polyphase or direct transposed conv1d kernel |
| M3.4 | Frame-level streaming emission | M3.3 | 1 w | Token → audio frame streaming, chunked decode |
| M3.5 | First AR TTS family | M3.2, M3.4 | 2 w | e.g., Orpheus-TTS: weight mapping, config, golden tests |

---

#### M4: Streaming STT (Weeks 22-30)

| ID | Milestone | Depends on | Duration | Deliverable |
|---|---|---|---|---|
| M4.1 | RNNT/TDT streaming state machine | M0 (any) | 3 w | Per-stream caches, chunk cadence, greedy/TDT alignment |
| M4.2 | Endpointing | M4.1 | 1 w | VAD-based + silence-threshold endpointing |
| M4.3 | First streaming STT family | M4.2 | 2 w | e.g., zipformer or Parakeet TDT |

---

#### M5: Flow-matching TTS (Weeks 30-36)

| ID | Milestone | Depends on | Duration | Deliverable |
|---|---|---|---|---|
| M5.1 | CFM sampler | M0 (any) | 2 w | ODE solver, CFG, shared across families |
| M5.2 | Length-bucket scheduler | M5.1 | 1 w | Batch by output length, shared across families |
| M5.3 | First flow-matching TTS family | M5.2 | 2 w | e.g., F5-TTS or Kokoro |

---

#### M6: Hardening (Weeks 36-44)

| ID | Milestone | Depends on | Duration | Deliverable |
|---|---|---|---|---|
| M6.1 | INT4 quantization | M2.4 | 2 w | INT4 GEMM + attention, accuracy validation |
| M6.2 | CUDA + ROCm parity | All M1-M5 | 2 w | Cross-backend CI, autotune tables per device |
| M6.3 | Autotune tables | All M1-M5 | 2 w | Per-device, per-shape autotune cache shipped as artifacts |
| M6.4 | Metrics + monitoring | All M1-M5 | 2 w | Prometheus metrics, request tracing, latency histograms |

---

#### NPU parking

| ID | Milestone | Depends on | Duration | Deliverable |
|---|---|---|---|---|
| N1 | NPU stack + baseline | NPU window | done | `spikes/101-npu-stack/` VALIDATED |
| N2 | IRON open-path GEMM | N1, NPU window | done | `spikes/102-npu-iron-gemm/` VALIDATED; 5.53 TOPS INT8, kill line PASS |
| N3 | NPU↔GPU handoff + power-tier | — | parked | `spikes/103-npu-handoff/` VALIDATED; design notes preserved; see Decision 5 for re-entry path |

N1 and N2 are done. N3 is parked. See Decision 5 for the parking rationale
and reversal condition.

---

### Sources cited

- Spike 001: `spikes/001-gemm-parity/README.md` and `RESULTS.md` on `main`
- Spike 002: `spikes/002-attention-conv-stft-parity/README.md` and `RESULTS.md` on `main`
- Spike 004: `spikes/004-gemm-root-cause/README.md` at the repository pin
  (verdict VALIDATED)
- Spike 005: `spikes/005-gemm-pipeline-fork/README.md` and `RESULTS.md` at
  the repository pin (verdict INVALIDATED)
- Spike 005a: `spikes/005a-hip-backend-compare/README.md` and `RESULTS.md`
  at the repository pin (verdict INVALIDATED)
- Spike 006: `spikes/006-cubecl-gemm/README.md` and `RESULTS.md` at the
  repository pin (verdict INVALIDATED)
- Spike 008: `spikes/008-stft-pad-512/README.md` and `RESULTS.md` at the
  repository pin (verdict INVALIDATED; padded frontend WER neutral, token
  identity 86.7 %)
- Spike 010: `spikes/010-stft-bluestein-400/README.md` and `RESULTS.md` at
  the repository pin (verdict VALIDATED; exact 400-point DFT via Bluestein, token identity
  99.2 %, WER 0.00 Δ)
- Spike 007: `spikes/007-conv1d-kernel/README.md` and `RESULTS.md` on `main`
  (verdict INVALIDATED; the hand-written conv1d is correct on every cell but
  2.4-2.5x off on the deep stride-2 shape)
- Spike 014: `spikes/014-conv-retime/README.md`, `RESULTS.md` and
  `results/pairs.json` on `main` (verdict VALIDATED; stock Burn conv1d within
  the recorded 0.5 ratio line on all four stem cells at the bumped pins)
- Spec: `openspec/specs/performance-gate/spec.md`; records in
  `openspec/changes/archive/2026-12-05-performance-gate/design.md`
- Scoping: `notes/2026-11-27-scoping.md` on `main`
- NPU research: `notes/2026-11-27-npu-research.md` on `main`
- Charter: `README.md` on `main`
