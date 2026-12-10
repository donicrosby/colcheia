# Proposal: `decoder-step-fewer-launches`

## Why

The decoder's generated-token step is bound by host work, not by its kernels.
A dispatch-cost profile measured on 2026-12-06 (engine `main` at `39181f58fb0e`,
the release `whisper-rtf` binary built by the crate's documented command with
autotune off, the candidate arm alone — no baseline was started, so no ratio was
measured in that session — inside a 12 GiB cgroup under the crate's process-tree
probe, co-tenants at or under 0.7 % CPU, the clock at level 2, ten warm-ups then
five timed decodes of 444 tokens with zero declines) found one generated step
carrying 323 GPU work items: 288 kernel launches and 35 host-to-device uploads.
The GPU was busy 2.25 ms of the step and idle the rest; the main thread was on a
CPU for at least 3.64 ms of a 3.93 ms step without making one launch call; the
HIP launch call itself was 1.8 µs. While the step stays host-bound, about 12 µs
of step time leaves with each work item that leaves the step — arithmetic over
the thread clocks and the trace, not a sampling profile.

The step map attributes those items. Thirteen composed LayerNorms carry 195 of
the 323 (169 launches and 26 uploads), 60.4 % of the step's items and 254.558 µs
of its GPU busy time. Each LayerNorm is burn's composed module: three F16→F32
casts, two F32 mean reductions, seven F32 pointwise ops, one F32→F16 cast and two
reduction-metadata uploads. The direct attention's eight length uploads carry one
decode-invariant encoder extent (four cross-attention calls) and one number shared
by every block in the step (four self-attention calls).

The decoder line stands at 2.187× its baseline against a 2× gate (the decoder-line
record in `crates/colcheia-whisper/results/rtf.md`: 1.874240 s for 444 tokens,
4.221 ms a step, 288 dispatches a forward, against the same-session CTranslate2
greedy baseline median 0.944998 s; ASSESS). Closing the line is decoder-side work.

What was not measured: a per-function profile of the host work (the cost is
attributed per thread, not per function); the fused kernel's own numerics and
time; the step after the cut; batch above one.

## What Changes

- `whisper-decoder`: each of the decoder's thirteen LayerNorm call sites runs the
  engine's own fused LayerNorm kernel as one launch — F16 in, F32 accumulated
  inside the kernel, F16 out — with a counted decline to burn's composed
  LayerNorm. The kernel is written in CubeCL's language and compiled by its
  runtime, serves every shape the decoder's norms see by one code path, and holds
  no shape, vendor or runtime constant.
- `whisper-decoder`: the direct attention's counts tensors are hoisted out of the
  per-step loop — cross-attention counts built once per decode, self-attention
  counts once per cache length and shared across the block loop — byte-identical
  to the per-call upload they replace.
- `rtf-measurement`: the record of this engine carries the new per-step launch and
  upload counts, the LayerNorm path and its decline count beside the attention's,
  and zero-decline repetitions, under the landed measurement protocol.

## Impact

- Adds `crates/colcheia-whisper/src/layernorm_direct.rs` (the kernel, the launch
  bridge and the decline path) and its host tests; the thirteen call sites in
  `src/decoder/block.rs` and `src/decoder.rs` dispatch to it. The burn LayerNorm
  modules stay the parameter holders and the decline path, so the module tree and
  its state paths are unchanged.
- The counts hoist lives in `src/attention_direct.rs`; the greedy loop's structure
  and the KV cache are untouched.
- Touches the capabilities `whisper-decoder` and `rtf-measurement`; the
  `greedy-decoding` per-step sync requirement and the `whisper-decoder` F16 and
  direct-launch numerics requirements stay byte-identical.
- Intends to move the per-step launch count, the step time and the decoder line's
  ratio; every numeric oracle stands as landed (the conformance record's
  teacher-forced and incremental logits rules, the cache controls, the batched
  bound, the greedy transcript identity, the encoder golden).

## Non-goals

- The per-step device sync: its requirement stands byte-identical; the profile's
  bound on its cost is recorded as the number a later question starts from.
- The stack's own per-op host cost (anything inside burn, cubecl or cubek): where
  the step turns GPU-bound is the map's estimate; the residual host cost per op is
  a later lane's question.
- The batch-1 matmul kernels (the next bottleneck once the cut lands): not this
  change.
- The cache identity-copy removal and the bias/residual pointwise fusion: ranked
  in the design's cut list with their estimates, deferred — the first is
  conditional ownership-path work, the second changes accumulation order.
- Graph capture or replay (banned on this device after two host faults) and burn's
  fusion feature (measured slower on this step and outside the numerics rule at
  these pins): never proposed.
- A tolerance widened: a bound that fails is a finding with its per-layer trace;
  a restatement rides a later change.
