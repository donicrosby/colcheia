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
cost, and what would reverse it. The owner rules on each item.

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
   - Spike 005 (branch `spike/005-gemm-pipeline-fork` @ `f97bac9`,
     INVALIDATED per review): removing the `buffer_gl0_inv` from the sync
     lowering changed the generated kernel as designed and moved no
     throughput — the per-K-step full drain plus barrier is the cost, and
     the LDS operand loads and occupancy are the consequence.
   - Spike 005a (branch `spike/005a-hip-backend-compare` @ `2cf72aa`,
     INVALIDATED): the C++/RTC backend cannot compile the Cmma family at
     all (rocWMMA bf16 type mismatch under HIP RTC), and on the Mma
     family it is 0.895/0.693 of the LLVM backend on S1/S2 b16 — the
     C++ path is not the shortcut. The instruction mix is essentially the
     same (same 64 `v_wmma`, same 512 `ds_load_u16`, same 4 `s_barrier` +
     4 `buffer_gl0_inv` per K-loop) across both front ends, so the LDS
     shape is a property of the cubek blueprint, not the compiler.
   - Spike 006 (branch `spike/006-cubecl-gemm` @ `485ba1d`, INVALIDATED):
     a pure CubeCL GEMM with vector LDS loads (14 × `ds_load_b128`, zero
     `ds_load_u16`, 162 VGPR vs CubeK's 256, 44 K-loop instructions vs
     CubeK's 1080, 2 `s_barrier` + 2 `buffer_gl0_inv` + 5 `s_waitcnt`
     per 16-deep K-step) is 1.6-1.9× behind CubeK — the lowering's fence,
     not the load width, is the cost. Gate measurement: min_ratio 0.420
     (b4) / 0.358 (b16); cand/CubeK 0.539/0.635. No configuration in the
     tuned grid beats CubeK.
   - Spike 004 (branch `spike/004-gemm-root-cause` @ `4e2c504`): rocBLAS's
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
per Decision 4 (contingent on the owner's ruling). If the lowering fix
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

**Recommendation: (b) — hand-written CubeCL kernel.**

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

**What would reverse it.** If the hand-written kernel underperforms MIOpen
by more than 2× in spike 005 (unlikely — the shapes are tiny and the direct
kernel already produces correct results), write the MIOpen path instead.
Also: if the GEMM lowering fix (decision 1) changes how `sync_cube` lowers on
AMD, the implicit-GEMM conv variants that use the same sync primitive
should be re-measured in the spike (the async variants — AsyncBarrier /
AsyncCopy / TMA — are a separate path and are not affected by the
lowering fix).

---

### 3. STFT frontend for Whisper

**Options.**

- **(a) Pad n_fft 400 → 512.** Accept the changed frequency resolution
  (40 Hz bins → 31.25 Hz bins), run the mel filterbank over it, verify the
  encoder output against the PyTorch reference with the same padding.
- **(b) Mixed-radix FFT.** Implement a mixed-radix FFT kernel in CubeCL (or
  pull in a Rust FFT library for this one frontend call).
- **(c) FFI to an external STFT.** Call torch / librosa / a Rust FFT crate
  for the Whisper frontend only, use burn-signal for the codec frontend.

**Recommendation: (a) — pad to 512, verify against the checkpoint.**

Reasoning:

1. The Whisper frontend runs once per 30-second audio window. Performance is
   not the bottleneck — the encoder's 32 transformer blocks dominate runtime by
   100-1000×. (Spike 002's codec-STFT median is 17.2 ms at batch 16 with
   n_fft 1024; the Whisper STFT cell was not measured — burn-signal rejects
   n_fft 400 — so the frontend cost is an unmeasured estimate.)
2. Padding an STFT changes the frequency grid but the mel filterbank smooths
   across frequency bins: the 128 mel filters span 0-8 kHz with 400-point FFT
   (201 unique bins) and would span the same range with 512-point FFT (257
   unique bins). The mel energies shift slightly but the model is trained with
   dropout and SpecAugment — it is robust to small spectral perturbations.
3. The verification is cheap: one PyTorch script computes mel spectrograms
   with both FFT sizes from the same audio, feeds both through the reference
   encoder. Note that the mel filterbank must be recomputed on the 257-bin
   (512-point) grid — the checkpoint's 201×128 filterbank cannot be reused;
   this is a deliberate frontend deviation the test gates. Go/no-go is
   unchanged tokens / WER equivalence on a named test set (e.g. a LibriSpeech
   subset); the encoder-output diff (final encoder hidden states, relative L2) is
   informational, not the decision criterion. An encoder-output difference is
   expected: recomputing the mel filterbank on the 512-point grid is an
   input-distribution change, not a numerical perturbation — per-band mel
   energies shift by orders of magnitude above 1e-3 relative (a slaney-128
   check measures per-band mel relative-L2 ≈ 0.45 median on a synthetic tonal
   signal), so the 1e-3 threshold appropriate for same-n_fft reimplementation
   verification (the spec's RFE rule ≈ 1.7e-3) is self-reversing here.
4. A mixed-radix FFT in CubeCL is a multi-week kernel project that adds no
   value beyond this one shape. Whisper's n_fft 400 is not the only
   non-power-of-two STFT in the v1 model list: kaldi fbank (one of the three
   v1 frontends per the scoping note, lines 73-74) uses 25 ms frames at 16 kHz
   — 400 samples — which Kaldi itself zero-pads to 512
   (`RoundUpToNearestPowerOfTwo`). The M4.3 zipformer and Parakeet families
   sit on the same grid. This strengthens option (a): one validated pad-to-512
   mel path covers both Whisper and kaldi fbank. An FFI to an external STFT
   (c) adds a build dependency and a data-transfer step for a call that runs
   once per window.

**Cost.** 1 day: write and run the pad-to-512 mel verification script against
the PyTorch reference encoder. If the diff passes, no further work. If it
fails, 2-5 days for option (c) — FFI to a Rust FFT.

**What would reverse it.** If the pad-to-512 mel path produces different
tokens or a WER degradation on the named test set, fall back to (c) — use a
Rust FFT crate for the Whisper frontend STFT. The encoder-output diff is
informational (a difference is expected from the filterbank recomputation on
the 257-bin grid); token/WER equivalence is the decision criterion.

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

- **N1** (stack + baseline, 1 day) is **done** (`spikes/101-npu-stack/` @ `84300f9`,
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
| M0.2 | Conv1d kernel spike → kernel | Decision 2 | 1 w | `spikes/005-conv1d-kernel/` (VALIDATED) → kernel in `crates/colcheia-kernel/` |
| M0.3 | STFT pad-to-512 verification | Decision 3 | 1 d | Script + results: mel diff vs PyTorch reference; go/no-go on padding |
| M0.4 | GEMM re-gate (spike 001 re-run) | M0.1 lands, Decision 4 | 1 d | `min_ratio_b4 ≥ 0.75`, `min_ratio_b16` informational per owner ruling on Decision 4; CTranslate2 GEMM baseline alongside |
| M0.5 | NPU N2 (IRON GEMM) | N1 done, NPU window | done | `spikes/102-npu-iron-gemm/` VALIDATED; 5.53 TOPS INT8, kill line PASS |

M0.1-M0.4 are sequential gate work. M0.5 (NPU N2) is done
(`spikes/102-npu-iron-gemm/`, VALIDATED; 5.53 TOPS INT8, kill line PASS).
N1 is done (`spikes/101-npu-stack/`, VALIDATED); its RTF numbers are in
Decision 5. The NPU lane is parked (Decision 5).

**First engine milestone: M0.4 — the GEMM re-gate passes.** No model or
application code before this. M0.2's kernel lives in `crates/colcheia-kernel/`
and is a spike deliverable (kernel engineering, not the engine application).
Once M0.4 passes, the gate opens and the real build begins.

---

#### M1: Whisper STT encoder (Weeks 4-8)

| ID | Milestone | Depends on | Duration | Deliverable |
|---|---|---|---|---|
| M1.1 | Burn Whisper encoder module | M0.2, M0.3, M0.4 | 1 w | Conv stem + 32 pre-LN blocks + final LN in Burn, bf16 |
| M1.2 | Weight loader | M1.1 | 3 d | safetensors → Burn record, positional embedding loaded from checkpoint |
| M1.3 | Encoder conformance harness | M1.2 | 3 d | Golden logits test vs PyTorch fp32/bf16; property tests |
| M1.4 | Encoder line RTF vs CTranslate2 | M1.3 | 2 d | Spike 003 re-run; RTF comparison, bottleneck breakdown |

M1 delivers a verified encoder that matches the PyTorch reference. The decoder
can start in parallel with M1.3-M1.4.

---

#### M2: Whisper STT server (Weeks 8-14)

| ID | Milestone | Depends on | Duration | Deliverable |
|---|---|---|---|---|
| M2.1 | Decoder module + beam/greedy | M1.1 | 1 w | Cross-attention decoder with KV cache, token sampling |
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
- Spike 004: landed on `main` (merge `fe8ea20`, reviewed head `f8123cd`,
  verdict VALIDATED)
- Spike 005: branch `spike/005-gemm-pipeline-fork` @ `f97bac9`
  (reviewed merge `ce0836a`, fix tip `1bc9865`)
- Spike 005a: branch `spike/005a-hip-backend-compare` @ `2cf72aa`
- Spike 006: branch `spike/006-cubecl-gemm` @ `485ba1d`
  (landed merge `714184e`)
- Spec: `spec/perf-gate.md` commit `f0b7fa4` on `main`
- Scoping: `notes/2026-11-27-scoping.md` on `main`
- NPU research: `notes/2026-11-27-npu-research.md` on `main`
- Charter: `README.md` on `main`
