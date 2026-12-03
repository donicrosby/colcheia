# M1 results — the Whisper encoder

What the M1 milestone built and what it measured. Every figure below is from
the landed records `crates/colcheia-whisper/results/conformance.md` and
`crates/colcheia-whisper/results/rtf.md` on `main`; a figure in neither is
written as not measured.

## What was built

`crates/colcheia-whisper` holds the first engine code: a Whisper-large-v3-turbo
encoder in Burn — the stock `conv1d` stem, 32 pre-LN blocks and the final
LayerNorm, F16 throughout — with the log-mel frontend on burn-signal's native
400-point Bluestein path, a safetensors weight loader, and a conformance
harness. The stem's two convolutions run in F32 arithmetic and narrow to F16;
the rest is the checkpoint's own F16.

## Conformance

- **Golden logits — PASS.** The F16 encoder's per-row RFE against the fp32
  reference is 1.0418× the torch F16 baseline, inside the 2× line (VERIFIED —
  `crates/colcheia-whisper/results/conformance.md` §6.1).
- **Frontend — PASS.** The Rust f32 log-mel is 1.811× the HF fp32-vs-fp64
  baseline on the native 400-point path (VERIFIED —
  `crates/colcheia-whisper/results/conformance.md` §6.2).
- **Properties — PASS.** Determinism, no non-finite values, and batch
  invariance with all sixteen per-window RFEs exactly 0.0 (VERIFIED —
  `crates/colcheia-whisper/results/conformance.md` §6.3).

## The two defects the harness caught

The attention output was reshaped from `(batch, heads, seq, dim)` to
`(batch, seq, d_model)` without the inverse `swap_dims(1, 2)`, scrambling the
head and sequence axes, and the missing swap took the golden ratio from 323.9
to 2.423 (`crates/colcheia-whisper/results/conformance.md` §6.1).

The residual 2.42× was the stem's convolution accumulation — Burn's F16
`conv1d` Direct path accumulates in F16 where the reference accumulates in F32
before storing F16 (VERIFIED — burn
`crates/burn-cubecl/src/kernel/conv/direct.rs` at `b4c723732`) — and running
both stem convolutions in F32 and narrowing to F16 took the golden ratio to
1.0418× and the stem output's per-row RFE from 17.34× the F16 baseline to
1.0006× (`crates/colcheia-whisper/results/conformance.md` §6.1).

## Encoder-line RTF

One session, interleaved arms, five timed repetitions after a ten-call warm-up,
`client.sync()` before and after every timed forward
(`crates/colcheia-whisper/results/rtf.md`).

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
1 itself (VERIFIED — `crates/colcheia-whisper/results/rtf.md`;
`spec/perf-gate.md` §4.1).

## Levers the breakdown surfaces

- **The stem is about half the forward** — 48.80 % at batch 1 and 46.83 % at
  batch 16, with the positional-embedding add counted inside it. That is the
  crossing of Decision 2's 1.0 % / 300 ms reversal line.
- **Attention is about four fifths of a block** — 82.0 % of the sampled block
  at batch 1 and 78.3 % at batch 16; the block loop is the other half of the
  forward.
- **Batching gains 5.9 % at batch 16** — 0.585540 s per window against
  0.622206 s at batch 1, 0.941×.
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

The ordering is decided (owner, 2026-12-03): a performance lane first, then
M2.1. The performance lane leads because the encoder line is 2.840× the
CTranslate2 baseline at batch 1 with the stem about half the forward —
Decision 2's reversal condition, already fired — and because the
tuned-versus-untuned question for the autotuner is open: the measured RTF is
the autotune-off build, no autotune-on RTF was obtained, and a cold-cache
autotune-on forward is compile-bound. M2.1, the decoder module, follows the
performance lane.
