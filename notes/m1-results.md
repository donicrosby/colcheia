# M1 results — the Whisper encoder

What the M1 milestone built and what it measured. Every figure below is from
the landed records `crates/colcheia-whisper-harness/results/conformance.md` and
`crates/colcheia-whisper-harness/results/rtf.md` on `main`; a figure in neither is
written as not measured.

## What was built

`crates/colcheia-whisper` holds the first engine code: a Whisper-large-v3-turbo
encoder in Burn — the F32 unfold + GEMM stem, 32 pre-LN blocks and the final
LayerNorm, F16 throughout — with the log-mel frontend on burn-signal's native
400-point Bluestein path, a safetensors weight loader, and a conformance
harness. The stem's two convolutions run in F32 arithmetic (as an unfold plus
one matmul, spec §4.2) and narrow to F16; the rest is the checkpoint's own F16.

## Conformance

- **Golden logits — PASS.** The F16 encoder's per-row RFE against the fp32
  reference is 1.0418× the torch F16 baseline, inside the 2× line (VERIFIED —
  `crates/colcheia-whisper-harness/results/conformance.md` §6.1).
- **Frontend — PASS.** The Rust f32 log-mel is 1.811× the HF fp32-vs-fp64
  baseline on the native 400-point path (VERIFIED —
  `crates/colcheia-whisper-harness/results/conformance.md` §6.2).
- **Properties — PASS.** Determinism, no non-finite values, and batch
  invariance with all sixteen per-window RFEs exactly 0.0 (VERIFIED —
  `crates/colcheia-whisper-harness/results/conformance.md` §6.3).

## The two defects the harness caught

The attention output was reshaped from `(batch, heads, seq, dim)` to
`(batch, seq, d_model)` without the inverse `swap_dims(1, 2)`, scrambling the
head and sequence axes, and the missing swap took the golden ratio from 323.9
to 2.423 (`crates/colcheia-whisper-harness/results/conformance.md` §6.1).

The residual 2.42× was the stem's convolution accumulation — Burn's F16
`conv1d` Direct path accumulates in F16 where the reference accumulates in F32
before storing F16 (VERIFIED — burn
`crates/burn-cubecl/src/kernel/conv/direct.rs` at `b4c723732`) — and running
both stem convolutions in F32 and narrowing to F16 took the golden ratio to
1.0418× and the stem output's per-row RFE from 17.34× the F16 baseline to
1.0006× (`crates/colcheia-whisper-harness/results/conformance.md` §6.1).

## Encoder-line RTF

One session, interleaved arms, five timed repetitions after a ten-call warm-up,
`client.sync()` before and after every timed forward
(`crates/colcheia-whisper-harness/results/rtf.md`).

| Arm | Batch | Min (s) | Median (s) | RTF (median) |
|---|---:|---:|---:|---:|
| Burn encoder, autotune off, F16 | 1 | 0.614467 | 0.622206 | 0.020740 |
| CTranslate2 4.8.2, float16 | 1 | 0.217995 | 0.219122 | 0.007304 |
| Burn encoder, autotune off, F16 | 16 | 9.355627 | 9.368637 | 0.312288 |
| CTranslate2 4.8.2, float16 | 16 | not measured | not measured | not measured |

Candidate over baseline at batch 1 is **2.840×** by medians (2.819× by minima),
above the 2× line, so the decision rule is **ASSESS**: the bottlenecks are
surfaced and the plan is re-planned before the backend is committed further.
The CTranslate2 baseline's batch 16 is not measured because
`WhisperModel.encode` takes one unbatched `(128, 3000)` mel and adds batch size
1 itself (VERIFIED — `crates/colcheia-whisper-harness/results/rtf.md`;
`openspec/specs/rtf-measurement/spec.md`).

### With the stem as an F32 unfold + GEMM

The performance lane replaced the stem's stock `conv1d` with an F32 unfold plus
one matmul (spec §4.2) and re-measured the encoder line in one interleaved
session on the same protocol:

| Arm | Batch | Min (s) | Median (s) | RTF (median) |
|---|---:|---:|---:|---:|
| Burn encoder, autotune off, F16 | 1 | 0.321252 | 0.326819 | 0.010894 |
| CTranslate2 4.8.2, float16 | 1 | 0.220058 | 0.224673 | 0.007489 |
| Burn encoder, autotune off, F16 | 16 | 5.780469 | 5.813290 | 0.193776 |
| CTranslate2 4.8.2, float16 | 16 | not measured | not measured | not measured |

Candidate over baseline at batch 1 is now **1.455×** by medians (1.460× by
minima), below the 2× line, so the decision rule is **worth building**
(`crates/colcheia-whisper-harness/results/rtf.md`, "Stem as unfold + GEMM (autotune
off)"). The stem stage falls from 0.305493 s (48.80 % of the forward) to
0.011649 s (3.34 %) at batch 1 and from 4.389749 s (46.83 %) to 0.293782 s
(3.96 %) at batch 16, so Decision 2's 1.0 % / 300 ms reversal line is no longer
crossed at batch 1. The golden holds: 1.0492× the torch F16 baseline with the
stem per-layer ratio at 1.0003 (`crates/colcheia-whisper-harness/results/conformance.md`).

## Levers the breakdown surfaces

- **The stem was about half the forward** — 48.80 % at batch 1 and 46.83 % at
  batch 16 with the stock `conv1d` stem, with the positional-embedding add
  counted inside it; that was the crossing of Decision 2's 1.0 % / 300 ms
  reversal line. With the stem as an F32 unfold + GEMM the stage is 3.34 % and
  3.96 % of the forward, and the line is no longer crossed at batch 1.
- **Attention is about four fifths of a block** — 81.4 % of the sampled block
  at batch 1 and 80.4 % at batch 16; the block loop is 96.31 % of the
  instrumented forward at batch 1 and 95.93 % at batch 16. The attention in
  those figures is burn's composed fallback — the autotune-off build's default
  strategy, which materializes the scores — not the fused tile-DSL routine
  (`openspec/specs/whisper-encoder/spec.md`).
- **Batching is an 11.2 % penalty at batch 16** — 0.363331 s per window
  against 0.326819 s at batch 1, 1.112×; the stock `conv1d` stem's 5.9 % gain
  (0.585540 s against 0.622206 s, 0.941×) does not survive the stem's removal
  from the window (`crates/colcheia-whisper-harness/results/rtf.md`).
- **The autotuner's first run is compile-bound.** A cold-cache autotune-on
  forward never reached a tuner verdict inside the run's 600 s cap (78 kernel
  compilations in the window), and the warm-cache attempt's cap fired while the
  tuner still worked the attention family; a shipped persistent kernel cache is
  an engineering lever, not a kernel lever.

## Not measured

- Autotune-on RTF and completion time: both bounded attempts hit the cap.
- The baseline's batch-16 time: `WhisperModel.encode` takes one unbatched mel.
- Full-length batch-16 numerics: no full-length batch-16 forward was run.
- The frontend's share of the 30-second window: the encoder-line window starts
  at the committed mel input, so the frontend is not in its breakdown.
- The autotune stall's exact operator and shape, and the bf16 comparison arm.

## The next lane

The ordering was decided: a performance lane first, then M2.1.
The performance lane answered both of its questions and is complete. No tuned
RTF exists at the pins, because the attention tuner's candidates never finish
compiling, so autotune-off is the production path
(`crates/colcheia-whisper-harness/results/rtf.md`, "Pre-tune (autotune on)"); and the
stem's route is settled — the in-tree F32 unfold + GEMM construction
(`notes/roadmap-replan.md`, Decision 2 addendum), which took the
encoder line from 2.840× to 1.455× the CTranslate2 baseline at batch 1 and
moved the decision rule from ASSESS to "worth building". The next lane is
**M2.1, the decoder module** (cross-attention decoder with KV cache and token
sampling). The decoder line is measured: the encoder plus the production
greedy decode of the golden mel runs to the 448-position cap — 444 generated
steps at 12.737 ms each — for a 5.993635 s median against CTranslate2 greedy's
1.136068 s, a **5.276×** ratio and an ASSESS decision
(`crates/colcheia-whisper-harness/results/rtf.md`, "Decoder line (greedy, autotune
off)"). The step is launch-bound at 380 measured kernel launches per step.
