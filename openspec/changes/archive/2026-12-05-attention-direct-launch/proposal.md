# Proposal: `attention-direct-launch`

## Why

With autotune off — the build every figure of this engine is measured on —
both attention call sites run burn's composed fallback. Read at burn
`b4c723732f2819c5952df1a54b9f587b6a3e477a`:

- The encoder block's self-attention
  (`crates/colcheia-whisper/src/encoder/block.rs:79-90`) and the decoder's
  self- and cross-attention
  (`crates/colcheia-whisper/src/decoder/attention.rs:94-107`) call
  `burn::tensor::module::attention`
  (`crates/burn-tensor/src/tensor/module.rs:1269-1317`), which dispatches
  through `ModuleOps::attention`
  (`crates/burn-cubecl/src/ops/module.rs:491-510`) with the default strategy.
- Without the `autotune` feature the default strategy is `Fallback`
  (`crates/burn-cubecl/src/kernel/attention/base.rs:22-32`), and the call runs
  `attention_fallback` (`base.rs:58-65`): the scores materialized, a scalar
  multiply, a softmax, a second matmul
  (`crates/burn-backend/src/backend/ops/modules/attention.rs:99-112`). The
  softmax alone is seven kernels and the fallback is near a hundred launches
  per decoder layer — the measured 380.0 dispatches per forward
  (`crates/colcheia-whisper/results/rtf.md`, "Launch accounting").
- The fused tile-DSL routine is compiled only under the `autotune` feature and
  chosen only by a tuner (`base.rs:10-20, 47-56`); the launch past the tuner,
  `launch_tuned`, is `pub(crate)`
  (`crates/burn-cubecl/src/kernel/attention/tune/forward.rs:90`). The attention
  candidates compile at minutes each on this device: the bounded pre-tune ran
  90 minutes without one attention decision
  (`crates/colcheia-whisper/results/rtf.md`, "Pre-tune (autotune on)"), and no
  autotune-on figure exists.
- cubek carries a public selection and launch API at
  `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`: `select`
  (`crates/cubek-attention/src/kernels/select/selector.rs:47`) resolves
  `AttentionOpStrategy::Heuristic(AttentionKernelHeuristic::Tile)` to an
  in-order rule plan that never measures
  (`select/strategy.rs:128-133`), and `Plan::launch` runs it
  (`crates/cubek-std/src/plan/base.rs:8-21`). burn's own tile path reaches the
  routines through this API
  (`crates/burn-cubecl/src/kernel/attention/tile.rs:169-184, 198-202`). The
  fused routines are reachable at the pins without the tuner, the autotune
  feature or a tune cache.

A throwaway harness launched the routine directly for both call sites and
measured it on the local Strix Halo gfx1151: one session, 2026-12-05, five
interleaved repetitions after one warm-up per arm, autotune off, release-built
harnesses in one pinned ROCm container image, batch 1, each device run alone on
the GPU under the quiet predicate, the engine at its 2026-12-05 commit "Merge
the configuration-driven construction's regression guard and close-out: the
fallback test made real, the change archived". No second party has re-measured
it on the device.

- The decoder step fell from 12.020 ms to 4.229 ms over the fixture's 444-token
  decode (medians 5.336717 s → 1.877621 s; minima 5.295274 s → 1.837796 s).
- The encoder window fell from 0.330147 s to 0.192828 s median (minima
  0.328275 s → 0.181983 s).
- The encoder golden ratio moved from 1.049201 to 1.014796 against the same
  torch F16 baseline, and the transcript stayed identical to the record's
  (444 tokens, the sha256 the greedy-decoding spec names).
- The routine's error against an F32 reference computed from the same input
  bytes was 0.66–0.83× the fallback's on all five micro cells.

The line's verdict as the record states it: **PARTIAL**. The mechanism is
validated — every shape the engine asks launches, and the numerics are better
than the fallback's — but the gate's line on the encoder's own record is not
cleared: `E_r + T_best` = 0.192828 + 5.655289 = 5.848117 s against `2 × B` =
1.990367 s, where `T_best` is the decoder-line record's eager median
(`results/rtf.md`, "Breakdown") and `B` the session's baseline decode median
0.995184 s. The rule's combined-build estimate does clear it: `E_r +
T_captured` = 1.849768 s, with `T_captured` = 1.656940 s, a fixed-shape graph
capture of the same decode loop measured on the same device (batch 1, autotune
off, fusion off, the engine at its 2026-12-05 commit "Merge the config-driven
model construction change: the model built from the checkpoint's
configuration"; its arm PARTIAL). The session's own routine decode alone puts
the line at 2.070449 s, 4 % above it. Closing the line is the decoder-side
lever's work, not this change's.

Not measured: batch above one (every cell batch 1); the routine's first-run
compile cost (the warm-up covers it; no cold/warm figure is recorded); the
routine's dispatch count (the execution observer was not run); any second-party
re-measurement on the device.

## What Changes

- A new module `attention_direct`: both call sites launch cubek's fused tile
  routine through the selection's rule plan — no tuner, no tune cache. When the
  inputs, the selection or the launch decline, the call runs burn's attention
  for that call and counts the decline in a process-wide count the harnesses
  read. A decline is data, never a panic.
- The manifest gains `cubek` at the pin with `default-features = false` and the
  features its manifest names for the attention routines. The crate's
  `autotune` feature keeps forwarding to `burn/autotune` for the other ops and
  no longer decides the attention path.
- The conformance and timing summaries name their build and attention path and
  carry the decline count; each timed repetition carries its own count, and the
  routine's figures come only from zero-decline repetitions.
- The engine's own conformance suite and encoder/decoder-line re-measurement
  under the engine's protocol, and the launch accounting with the routine in
  place, recorded in `results/conformance.md` and `results/rtf.md`.
- The spec surface: the autotune-feature requirement restated (its name is
  false after the change), the encoder golden figure restated to the rule, the
  decoder's launch and numerics obligations added, and the record's content
  requirements added.

## Impact

- Files: `crates/colcheia-whisper/Cargo.toml`, `src/lib.rs`,
  `src/attention_direct.rs` (new), `src/encoder/block.rs`,
  `src/decoder/attention.rs`, `tests/attention_direct.rs` (new),
  `src/bin/conform.rs`, `src/bin/rtf.rs`, `README.md`,
  `results/conformance.md`, `results/rtf.md`.
- Capabilities under `openspec/specs/`: `whisper-encoder`, `whisper-decoder`,
  `rtf-measurement`. The active `beam-search` change is untouched; its
  conformance will run on the direct-launch build once both land.
- `Cargo.lock` gains the engine's direct `cubek` edge — one package at the same
  revision burn already resolves (burn `Cargo.toml:231` at the pin), so the
  types cross the burn boundary unchanged.
- Unchanged: the loader, the projections, the KV cache's write-and-advance
  discipline, the greedy loop, the frontend, every tolerance, and the
  captured-step work.

## Non-goals

- The captured step (graph capture and replay) — a separate lever; this change
  neither builds nor depends on it.
- Autotune: turning it on, its pre-tune, or any tune cache.
- A mask, an attention bias, a softcap, a sliding window or a paged/packed
  cache — the engine's attentions carry none; the module declines such a call
  to burn's attention.
- Batch above one in production.
- Any change to the loader or the projections.
- Clearing the gate's line — the decoder-side lever's work; this change records
  the ratio its own re-measurement produces.
