# Colcheia roadmap — re-plan after the perf gate

Perf gate verdict: **GATE CLOSED** (spike 001, `min_ratio_b16 = 0.704`,
`min_ratio_b4 = 0.784`; spike 002 PARTIAL; spike 003 NOT RUN). This document
re-plans the roadmap before any engine code, per spec §9.4 Decision RE-PLAN
and the charter (README.md line 50-54).

Evidence cited below: spikes 001, 002 and the root-cause spike 004, source-read
at the pinned versions (cubecl 0.11.4 / cubek 0.3.1 / burn-cubecl 0.22.1);
scoping notes and NPU research of 2026-11-27; the perf gate spec §1-9.

---

## Decisions

Each item below presents the options, one recommendation with reasoning, the
cost, and what would reverse it. The owner rules on each item.

---

### 1. GEMM path

**Options.**

- **(a) Stay on CubeCL.** Write an upstream pipeline change in cubecl for
  RDNA 3.x that does not depend on the unavailable async-barrier feature, then
  re-run spike 001. This is the path spike 004 recommends.
- **(b) Route GEMM to rocBLAS.** Write a HIP FFI backend (or a burn-cubecl
  rocBLAS path) for matmul, keep Burn for everything else. This would pass the
  gate today.
- **(c) Both, benchmarked head-to-head.** Implement both, time both, pick the
  winner.

**Recommendation: (a) — stay on CubeCL, fix the pipeline upstream.**

Reasoning:

1. Spike 004 swept cubek 0.3.1's configuration space: 227 points per cell
   × 5 cells; 165 launched (28 inferred + 137 forced), 62 rejected with exact
   messages. No launched configuration closes the gap — the best forced tiling
   is 0.28-0.59 of the inferred one. Buffer count and barrier primitive are
   not launch-time knobs. The sweep omitted 15 of 39 non-Naive multi-level
   Strategy variants: the async and Tma families cannot run on gfx1151
   (recorded `base.rs:79` async-barrier rejection covers the family), and the
   remaining variants (SimpleVecMat, DoubleVecMat, SpecializedCyclicMma,
   SpecializedStridedMma, and two Specialized-Tma variants) are being added
   in the 004 fix round now under way. "Exhausted" is not established until
   that fix lands.
2. The mechanism is named with code-level evidence (spike 004 README, section
   "The mechanism"): the sync double-buffered family carries exactly two stage
   buffers and fences every 32-deep K-step with `s_barrier` +
   `buffer_gl0_inv` + `s_waitcnt lgkmcnt(0)`, so global→LDS staging cannot
   overlap MMA issue. rocBLAS achieves the same silicon with DepthU 64 + LDS
   double buffering + exact-counter waits — ordinary synchronous kernel
   semantics, no async-barrier instructions.
3. The gap is a fixable pipeline shape, not a hardware limit, but the fix is
   a cross-crate effort, not a constant flip. Specifically:

   - **Deeper LDS ring (3-4 stages):** `StageBuffer` is a two-variant enum
     (`reader/shared.rs:10-14`), the double-buffering execute loop hard-codes
     two-phase A/B alternation ("Algorithm assumes an even number of stages",
     `matmul.rs:137-139`), and no family in cubek 0.3.1 implements more than
     two stages (every `num_stages()` impl is (1,1), (1,2) or (2,2)). A 3-4
     stage ring is new pipeline machinery in the
     `DoubleBufferingMatmulFamily`, not a constant flip.
   - **Exact-counter waits:** cubecl 0.11.4's frontend exposes only full
     barriers (`sync_cube`, `sync_plane`, `sync_storage` —
     `synchronization.rs:22,35,62`); the only partial-wait machinery is the
     Barrier/memcpy_async/TMA path (`barrier.rs`) that gfx1151 rejects ("Async
     barrier instructions are not available on the current device").
     `s_waitcnt` on exact LDS counts has no primitive to call — it needs a
     new cubecl intrinsic spanning frontend, IR, and per-backend lowering.

   The fix spans **cubecl-core, cubecl-ir, cubecl-cpp AND cubek-matmul**, not
   a single crate.
4. An rocBLAS route (b) would pass the gate today, but it abandons portability:
   the CUDA path and the discrete-AMD path use the same CubeCL pipeline. Fixing
   the pipeline fixes all three backends. Writing an rocBLAS FFI path fixes
   only HIP and introduces a second matmul code path to maintain.
5. The upstream contribution carries a risk (review/acceptance latency), but
   the change benefits every CubeCL user on RDNA 3.x. The 2-4 week estimate
   stands (see Cost below for scope). If upstream acceptance stalls beyond
   4 weeks, a local fork unblocks us without committing to (b) forever.

**Should spike 003 run as an informational step before the choice?** No.
CTranslate2 uses its own kernels, not rocBLAS; an encoder-line RTF now would
only re-measure the quantified conv1d (0.2-5.5% of MIOpen) and STFT (no n_fft
400) gaps, plus add the GEMM gap's end-to-end expression — none of which
changes the mechanism or the fix. The recommendation from the perf-gate
implementation review is better: when spike 001 is re-run with the fixed
pipeline, include a CTranslate2 GEMM-only baseline alongside rocBLAS to
calibrate how strict the 75%-of-rocBLAS floor is against the production GEMM
target.

**Cost.** 2-4 weeks of upstream CubeCL work: a deeper LDS ring (3-4 stages)
with exact-counter waits, tested on gfx1151 and at least one discrete RDNA 3
GPU. Plus one day to re-run spike 001 with the fix. The work is kernel/pipeline
engineering, not application code.

**What would reverse it.** If the pipeline change is rejected upstream and
a local fork causes untenable maintenance burden, or if the change does not
close the gated gap (M0.4 shows `min_ratio_b4 < 0.75` on S1/S2, or the
mechanism evidence shows the pipeline fix cannot scale to competitive b4
throughput), fall back to (b) — route GEMM to rocBLAS through a HIP FFI path
and keep CubeCL for everything else. The b16 ratio is informational per
Decision 4 (contingent on the owner's ruling).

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
   that includes the bf16-labeled cases; under correction in the 004
   fix round). The implicit-GEMM variants that could be faster are the
   same unavailable async/specialized families spike 001 hit. So even
   if we wrote a MIOpen path, there is no CubeCL fallback to compare
   against; the dedicated kernel is the comparison.

**Cost.** 3-5 days: a 1-day spike to verify the hand-written-kernel approach
(spike 005, conv1d kernel), then 2-4 days to write, tune and verify numerics
for the two stem shapes. The spike confirms the approach before committing.

**What would reverse it.** If the hand-written kernel underperforms MIOpen
by more than 2× in spike 005 (unlikely — the shapes are tiny and the direct
kernel already produces correct results), write the MIOpen path instead.
Also: if the GEMM pipeline fix (decision 1) happens to unblock the implicit-GEMM
conv variants (they share the same unavailable async families), re-measure
those in the spike.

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
   subset); the encoder-output diff (which tensors, which norm) is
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

1. The charter (README.md lines 3, 39-46) says "streaming-first" and lists
   four scheduler paradigms. A streaming STT box processes one audio stream at
   a time; batching comes from concurrent streams. At batch 4 the GEMM is at
   0.784-0.900 of rocBLAS — competitive for a streaming service.
2. The GEMM gap at batch 16 for the two failing shapes (S1 and S2, K=1280) is
   the same mechanism as batch 4 (the K-step + barrier count, same K, just
   larger M). Note that S3 (K=5120) improves at larger batches (0.900 → 1.081
   from b4 to b16) — batch-scaling is shape-dependent. For S1/S2 the pipeline
   fix that closes the b4 gap (decision 1) is expected to also improve b16
   proportionally (this is an assumption; the M0.4 re-run tests it). Making b16
   a gate collects no new information beyond what the b4 gate already captures
   if the assumption holds.
3. The scoping notes (line 51-52) mark batch shapes as "fixed 30 s windows.
   Batching fixed shapes." The batch axis amortises the encoder's fixed cost
   across concurrent streams, not across one stream's time steps. A scheduler
   that caps batch size at the point where GEMM throughput begins to degrade
   (batch 8 at 0.761-0.999, well within noise) will not bottleneck real workloads.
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
defined in `notes/2026-11-27-npu-research.md` §5) runs in parallel with the
GPU engine build, not as a prerequisite.

**Recommendation: parallel track, gated on N2.**

- **N1** (stack + baseline, 1 day) is **done** (`spikes/101-npu-stack/` @ `84300f9`,
  VALIDATED). FLM v1.0.14 Whisper-large-v3-turbo RTF medians: 0.306 / 0.215 /
  0.195 / 0.190 (6 / 30 / 80 / 300 s clips) vs faster-whisper on the iGPU
  0.129 / 0.078 / 0.065 / 0.136 — the NPU is 1.4–3× slower. Package power is
  **not measurable** on this host (intel-rapl reads a flat ~100 W, Δ0.031 W at
  32-core saturation); declared not measured. The N1 README states the energy
  argument needs a bench with a working power counter before it is
  load-bearing.
- **N2** (open-path IRON GEMM on the full `npu2` array, 1-2 weeks) runs
  **during M0** (the GEMM pipeline fix). Kill line: under 10% of the synthetic
  51 TOPS peak on S2 or S3 at batch 4 after IRON's autotune (i.e., <5 TOPS
  INT8). If it passes, the NPU earns a power-tier slot in the scheduler.
- **N3** (NPU↔GPU handoff + power-tier routing policy, 1 week) runs only if N2
  passes, after M2 (Whisper STT server) lands. Includes the NPU context-budget
  check with lemonade's LLM co-resident. It tests zero-copy handoff through
  `hipHostRegister`ed buffers and a three-device routing policy.

The NPU's value is power efficiency and parallelism, not raw speed (the iGPU's
rocBLAS bf16 throughput is ~26–31 TFLOPS on this GPU per spike 001 README; the
NPU's Whisper encoder is ~3.8 TFLOPS effective from the research note). The
argument: an always-on listener on the NPU keeps the iGPU idle and its VRAM
untouched, and STT flows on the NPU while TTS/LLM decode runs on the iGPU.

**Risk.** The lemonade-server co-tenant already occupies the NPU with a
9B-parameter LLM. The NPU holds 16 hardware contexts across all processes;
N1/N2 need an idle NPU window (the owner pauses lemonade's FLM process). If
co-residency is impossible, the NPU lane is a v1.5 item.

**What must the NPU prove to earn a power-tier.** N2's pass: open-path
full-array GEMM ≥ 5 TOPS INT8 (10% of synthetic peak) on encoder shapes, with
correct numerics. Below that, encoder work on the NPU needs a kernel project,
not an integration — and the NPU stays a future item.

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
| M0.1 | CubeCL pipeline fix (upstream) | Decision 1 | 2-4 w | PR to cubecl/cubek: deeper LDS ring + exact-counter waits for sync families on GFX11/RDNA3 |
| M0.2 | Conv1d kernel spike → kernel | Decision 2 | 1 w | `spikes/005-conv1d-kernel/` (VALIDATED) → kernel in `crates/colcheia-kernel/` |
| M0.3 | STFT pad-to-512 verification | Decision 3 | 1 d | Script + results: mel diff vs PyTorch reference; go/no-go on padding |
| M0.4 | GEMM re-gate (spike 001 re-run) | M0.1 lands, Decision 4 | 1 d | `min_ratio_b4 ≥ 0.75`, `min_ratio_b16` informational per owner ruling on Decision 4; CTranslate2 GEMM baseline alongside |
| M0.5 | NPU N2 (IRON GEMM) | N1 done, NPU window | 1-2 w | `spikes/102-npu-iron-gemm/` VERDICT: pass/kill; NPU GEMM TFLOPS vs rocBLAS |

M0.1-M0.4 are sequential gate work. M0.5 (NPU N2) runs in parallel with M0.1,
sharing NPU measurement windows. N1 is done (`spikes/101-npu-stack/`,
VALIDATED); its RTF numbers are in Decision 5.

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

#### NPU parallel track

| ID | Milestone | Depends on | Duration | Deliverable |
|---|---|---|---|---|
| N1 | NPU stack + baseline | NPU window | 1 d | `spikes/101-npu-stack/` |
| N2 | IRON open-path GEMM | N1, NPU window | 1-2 w | `spikes/102-npu-iron-gemm/` VERDICT; kill line ≥5 TOPS INT8 |
| N3 | NPU↔GPU handoff + power-tier | N2 pass, M2 done | 1 w | `spikes/103-npu-handoff/`; three-device routing policy, NPU context budget with lemonade's LLM co-resident |

N1/N2 run during M0. N3 runs after M2 if N2 passes. The power-tier abstraction
lands in the scheduler no earlier than M2.

---

### Sources cited

- Spike 001: `spikes/001-gemm-parity/README.md` and `RESULTS.md` on `main`
- Spike 002: `spikes/002-attention-conv-stft-parity/README.md` and `RESULTS.md` on `main`
- Spike 004: branch `spike/004-gemm-root-cause` @ `4e2c504` (under review;
  findings cited as evidence, not landed fact)
- Spec: `spec/perf-gate.md` commit `f0b7fa4` on `main`
- Scoping: `notes/2026-11-27-scoping.md` on `main`
- NPU research: `notes/2026-11-27-npu-research.md` on `main`
- Charter: `README.md` on `main`
