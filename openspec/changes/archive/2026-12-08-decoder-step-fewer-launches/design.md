# Design: `decoder-step-fewer-launches`

The decoder's generated-token step is host-bound. This file carries the facts
with their sources, the cut list with each cut's class and estimate, the decisions
with their reasons, the alternatives discarded, the numerics contract, and the
open questions the implementation must close. Requirements and scenarios live in
the deltas under `specs/`; none are restated here. Nothing in this file describes
landed code.

Pins at design time: burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`, cubecl
`1f933c32852973c052e2eac3ae08eb62235aa725`, cubek
`736edc96064e5a5e8ac3cd19d47dd41dfef842dd`, as recorded in `AGENTS.md`. Engine
facts are read at `main` `39181f58fb0ee1b70b7f79cbf7bcb9614b8f45d1`. Stack paths
below are cited by their crate-relative path at the pin, never by a local clone.

## Context

The landed decoder runs thirteen LayerNorms a generated step — three per block
(pre-self-attention, pre-cross-attention, pre-feed-forward) across
`config.decoder_layers` blocks, plus the final norm before the logits projection
(`crates/colcheia-whisper/src/decoder/block.rs:56,63,73`, `src/decoder.rs:143`).
Every one is burn's composed `LayerNorm` module today. The direct attention
(`src/attention_direct.rs`) already launches cubek's fused routine through the
selection's rule plan with a counted decline; this change follows that precedent
for the norms and hoists the attention's counts uploads. The greedy loop
(`src/decoder/generate.rs`) enqueues one forward and syncs once a step; that sync
is untouched.

## Facts with sources

### Measured (the dispatch-cost profile and step map, 2026-12-06)

Conditions, one line: engine `main` at `39181f58fb0e`, the release `whisper-rtf`
binary built by the crate's documented command in the pinned ROCm image with
autotune off, the candidate arm alone (no CTranslate2 baseline started, so no ratio
measured that session), the 12 GiB cgroup and the crate's process-tree probe as the
only guard inside a bracket, co-tenants at or under 0.7 % CPU, the clock at level 2,
ten warm-ups then five timed decodes of 444 tokens with zero declines. Traced
figures carry 14–21 % tracer overhead; absolute times come from the untraced run,
structure from the trace. Nothing of this session is published; the figures stand
here with their conditions and date.

- One generated step: 323 GPU work items — 288 kernel launches and 35 host-to-device
  uploads. GPU busy 2.25 ms, idle the rest. The main thread on a CPU for at least
  3.64 ms of a 3.93 ms step without making one launch call. The HIP launch call
  1.8 µs (median; 2.29 µs mean over 288 calls). — measured 2026-12-06.
- About 12 µs of step time leaves with each removed GPU work item while the step
  stays host-bound. — derived (arithmetic over the thread clocks and the trace, not
  a sampling profile); labelled an estimate wherever it is used below.
- Thirteen LayerNorms: 195 items (169 launches + 26 uploads), 60.4 % of the step's
  items, 254.558 µs GPU busy. Per norm: three F16→F32 casts (input, gamma, beta),
  two F32 mean reductions, seven F32 pointwise ops (center, square, epsilon-add,
  sqrt, divide, gamma-mul, beta-add), one F32→F16 output cast, two reduction-metadata
  uploads. — measured 2026-12-06 (the step map's per-item sequence).
- The 35 uploads: 26 reduction launch metadata, 8 attention lengths (4 self + 4
  cross), 1 token input. — measured 2026-12-06.
- The decoder line as the record states it (`crates/colcheia-whisper/results/rtf.md`,
  "Decoder line, batch 1"): decoder median 1.874240 s for 444 tokens, 4.221 ms a
  step, 288 dispatches a forward; same-session CTranslate2 greedy baseline median
  0.944998 s; ratio 2.187× by medians (2.685× by minima); ASSESS against the 2×
  gate. Encoder median 0.191757 s; end-to-end median 2.066444 s. — measured, the
  landed record.

### Stack facts (VERIFIED at the pins)

- burn-nn's `LayerNorm::forward` widens F16 input, gamma and beta to F32, calls the
  backend `layer_norm`, and narrows the result back — VERIFIED,
  `crates/burn-nn/src/modules/norm/layer.rs:99-119` at burn `b4c723732`. The widening
  is the module's, not the engine's and not the composed backend op's.
- The composed `layer_norm` default is nine launches: `mean_dim → sub →
  mul(centered,centered) → mean_dim → add_scalar(epsilon) → sqrt → div → mul(gamma)
  → add(beta)`; the gamma/beta reshapes are metadata-only — VERIFIED,
  `crates/burn-backend/src/backend/ops/modules/base.rs:1168-1197` at burn
  `b4c723732`. burn-cubecl's `ModuleOps` impl carries no `layer_norm`, `rms_norm` or
  `linear` override, so CubeBackend inherits the composed default — VERIFIED,
  `crates/burn-cubecl/src/ops/module.rs` at burn `b4c723732` (a pin grep for
  `fn layer_norm|fn rms_norm|fn linear` returns no match).
- The two means run as cubek tile reductions with a hierarchical lane → plane →
  cube/(optional split-cube) grouping and part-index-ordered partial merges, not one
  serial left-to-right row walk; changing the grouping can change F32 rounding —
  VERIFIED, `crates/burn-cubecl/src/kernel/reduce/base.rs:637-658`,
  `crates/cubek-reduce/src/kernels/select.rs:31-56` and the cubek-microkernel reduce
  paths at cubek `736edc96`.
- The stack holds an RMSNorm kernel family (one dispatch reads each row once, the
  square-sum in F32, a cube owns a row with its planes summing runs and meeting in
  shared memory), but no LayerNorm and no add-and-normalize kernel — VERIFIED,
  `crates/cubek-rms-norm/src/kernels/mod.rs:1-24` and `call.rs:6-14` at cubek
  `736edc96`; pin greps over cubecl's and cubek's `crates/` find no LayerNorm kernel.
  RMSNorm is `x/sqrt(mean(x²)+eps)·weight` — no mean subtraction — so it is not
  LayerNorm; the engine writes its own, and the family is the one-dispatch-per-row
  precedent.
- No fused matmul+bias kernel: `float_matmul(lhs, rhs)` and `kernel::matmul(lhs,
  rhs, out, strategy, out_dtype)` take no bias; `Linear`'s bias is a following
  separate `float_add` — VERIFIED, `crates/burn-backend/src/backend/ops/tensor.rs:379`,
  `crates/burn-cubecl/src/kernel/matmul/base.rs:42-48`,
  `crates/burn-backend/src/backend/ops/modules/linear.rs:17-59` at burn `b4c723732`
  (a pin grep for `-i bias` over burn-cubecl's matmul kernel and `ops/tensor.rs`
  returns no match).
- The cache write's identity copy: `write_self` clones the cache tensor and
  `slice_assign`s; the extra live handle makes `can_mut()` false, so `slice_assign`
  first runs `tensor.copy()` (a `Copy` unary launch) — VERIFIED,
  `crates/colcheia-whisper/src/decoder/cache.rs:144-149` at engine `main`,
  `crates/burn-cubecl/src/kernel/index/slice_assign.rs:111-115`,
  `crates/burn-cubecl/src/tensor/base.rs:340-358`,
  `crates/cubecl-runtime/src/memory_management/handle.rs:88-90` at the pins.
- The engine-owned kernel launch path: recover each input with
  `Tensor::try_into_primitive::<CubeBackend>()`, allocate an output with
  `TensorHandle::empty(&client, shape, dtype)`, define `#[cube(launch)]` and call its
  generated launcher on the tensor's client, rebuild with `CubeTensor::new` and
  return with `Tensor::from_primitive` — VERIFIED,
  `crates/colcheia-whisper/src/attention_direct.rs:162-179` at engine `main`,
  `crates/cubecl-std/src/tensor/handle.rs:71-81`,
  `crates/burn-cubecl/src/tensor/base.rs:123-140`,
  `crates/cubecl-macros/src/generate/launch.rs:141-158` at the pins. The generated
  launcher enqueues through `client.launch` on the current stream and returns
  without a barrier; the explicit sync is separate — VERIFIED,
  `crates/cubecl-runtime/src/client.rs:1723-1727` at cubecl `1f933c32`. The crate
  reaches CubeCL's language through `burn::cubecl` (burn re-exports `cubecl::*`,
  `crates/burn/src/lib.rs:299-300` at burn `b4c723732`; the crate enables burn's
  `cubecl` feature).
- The launch-info path: a launch's scalars and tensor metadata are packed into info
  words; HIP builds — or reuses from a cache keyed on the exact words — a device
  buffer carrying them; a lookup miss copies and stores, a hit copies nothing —
  VERIFIED, `crates/cubecl-hip/src/compute/server.rs:917-943`,
  `crates/cubecl-server/src/metadata_cache.rs:271-280` at cubecl `1f933c32`. The HIP
  stream's cache policy is the default 4096 entries / 2048 bytes — VERIFIED,
  `crates/cubecl-hip/src/compute/stream.rs:124`,
  `crates/cubecl-server/src/metadata_cache.rs:85-92`. The info words carry each
  tensor argument's buffer length as `size_in_used() = size − offset_start −
  offset_end` (the allocation's byte size, not the logical element count), plus its
  shape and strides — VERIFIED, `crates/cubecl-core/src/compute/launcher.rs:298`,
  `crates/cubecl-runtime/src/server/handle.rs:276-278`,
  `crates/cubecl-core/src/codegen/metadata.rs:117-136`. The separate `TensorMeta.len`
  is the logical element count (`shape.iter().product()`) — VERIFIED,
  `crates/cubecl-core/src/frontend/container/tensor/launch.rs:62-64,119-120`.
- cubek-reduce does no explicit data upload (only `client.empty` workspace
  allocations), so a reduction's host-to-device copy is the launch-info path —
  VERIFIED, a pin grep over `crates/cubek-reduce/src` for
  `create_from_slice|create_tensor|from_data|of_u32s` finds only `client.empty` —
  at cubek `736edc96`.
- The attention counts: a `[batch]` u32 device tensor of attended KV lengths, built
  per call as `PlainTensor::of_u32s(&client, &[batch], &vec![seq_kv_u32; batch])`,
  `seq_kv` read from the key tensor's metadata each call; `of_u32s` serializes the
  values to little-endian bytes and uploads via `create_from_slice` — VERIFIED,
  `crates/colcheia-whisper/src/attention_direct.rs:195,210-212` at engine `main`,
  `crates/cubek-matmul/src/kernels/tensor/plain.rs:85-101` at cubek `736edc96`.
  `AttentionTuneInputs::new` takes the lengths tensor by value and the routine reads
  it as the attended lengths (the arrival counters are a separate tensor) — VERIFIED,
  `crates/cubek-attention/src/kernels/tune_inputs.rs:42-75` at cubek `736edc96`.
  burn's own tile path fills the same tensor on device with `full_device_dtype`
  instead of uploading — VERIFIED,
  `crates/burn-cubecl/src/kernel/attention/tile.rs:161-168` at burn `b4c723732`.

### Engine facts (VERIFIED at main 39181f58fb0e)

- The thirteen call sites and their parameter modules: `decoder/block.rs:56,63,73`
  (three a block) and `decoder.rs:143` (the final norm); the modules are initialized
  at `config.d_model` (`block.rs:37-43`, `decoder.rs:69`). The decoder is configured
  F16 (`decoder.rs:51-56`); input, gamma and beta to each norm are F16.
- The module-tree state paths (`self_attn_layer_norm.gamma`/`.beta`, etc.) are pinned
  by `decoder_state_paths_match_every_checkpoint_key_once`
  (`decoder.rs:244-262`); the burn LayerNorm modules must stay the parameter holders.
- The greedy loop's one sync a step (`generate.rs:88-91`) and the cache's
  write-at-`len`/read-`[0,len+1)` discipline (`cache.rs:113-154`) are unchanged here.

## The cut list

Each cut: the items it removes a step (the map's count), its class, and its step-time
estimate at the profile's ~12 µs/item while host-bound — every estimate labelled an
estimate, none built or timed. In/out status is the decision below.

1. **One LayerNorm kernel a invocation — IN.** 195 items → 13 launches (plus the
   kernel's own steady-state uploads, ideally zero): removes 182 items if no upload
   remains, 169 if one info-copy a launch persists. Class: a fusion with a different
   reduction order (the two means) and the same per-element pointwise order. Estimate
   ~2.184 ms (182 × 12 µs) at zero uploads, ~2.028 ms (169 × 12 µs) at one a launch.
   Residual device busy ~1.986 ms plus the thirteen unmeasured fused-kernel durations.
2. **The LayerNorm weight-widen casts — subsumed by cut 1.** The 26 gamma/beta widen
   casts (~33.62 µs GPU) leave the step because the fused kernel reads F16 weights and
   widens inside itself; no separate cut. Class: same-order conversion folded into the
   kernel. Not independently ranked.
3. **The attention-counts hoist — IN.** 8 uploads → 1 a step (cross once per decode,
   self once per cache length): removes 7 items. Class: a hoist, no arithmetic change,
   no new kernel. Estimate ~84 µs (7 × 12 µs). The map could not rank it (its run ended
   before the pin reads); ranked here from the pin inventory.
4. **The cache identity copy — OUT (deferred).** 8 unary identity-copy kernels
   (~51.3 µs GPU), at most ~96 µs host estimate. Class: removing a defensive copy
   through the backend's alias/ownership path. Conditional and not established-safe:
   it depends on `can_mut()` ownership and the cache identity proof, and is engine/stack
   ownership-path work. It does not remove the 8 required slice writes.
5. **Bias/residual pointwise fusion — OUT (deferred).** Up to 28 bias adds + 12 residual
   adds = 40 items, ~480 µs host estimate. Class: a fusion with a different accumulation
   order. No same-order matmul epilogue or combined-add implementation is verified at the
   pins (no fused matmul+bias kernel exists); a matmul accumulation/epilogue change can
   alter rounding. Lower priority than the norms; needs the same oracles and no widening.

## Decisions with reasons

### The LayerNorm kernel — one launch a site, a counted decline

**Where the code lives.** A new module `crates/colcheia-whisper/src/layernorm_direct.rs`,
written in CubeCL's language (`#[cube(launch)]`, reached through `burn::cubecl`) and
compiled by CubeCL's runtime. No shape, vendor or runtime constant in the engine's code:
the reduction extent is the module's gamma dimension, read as the composed forward reads
it, the row count is read from the input tensor's metadata at launch, and the epsilon is
the engine's own constant, decided below. The module mirrors `attention_direct`:
a public `layernorm` entry, an injectable `layernorm_with_attempt`, a process-wide
`decline_count()` the harness summaries read, and a `LAYERNORM_PATH` constant.

**What it computes.** The composed path's arithmetic, two-pass: mean over the last
dimension, centered variance (`mean((x − mean)²)`, biased, divided by the extent),
epsilon add, sqrt, divide, scale by gamma, shift by beta. Accumulation in F32; the
kernel reads F16 input, gamma and beta, widens inside itself, and writes F16. The
per-element pointwise order is the composed path's (center, square, epsilon, sqrt,
divide, gamma, beta). The reduction grouping is the kernel's own — one cube a row, its
planes summing runs and meeting in shared memory, the RMSNorm cube-scope precedent —
which is a different tree from cubek's hierarchical reduction, so F32 rounding can
differ. That difference is bounded by the oracles below, never required bitwise.

**How it is launched.** The path the stack facts name: downcast each input with
`try_into_primitive::<CubeBackend>()`, allocate the output with `TensorHandle::empty`,
call the generated launcher on the tensor's client, rebuild with `CubeTensor::new` and
return with `Tensor::from_primitive`. The launch enqueues on the current stream without
a barrier; the step's one sync stays the greedy loop's readback.

**The decline path.** When the backend is not CubeBackend, the shape is one the kernel
does not serve, or the launch declines, the call runs burn's composed LayerNorm (the
module's `forward`) for that call with every argument unchanged and increments the
process-wide count. A decline is data, never a panic — the pattern `attention_direct`
set. The host proof forces a decline by construction (an injectable attempt returning
`Err`, or a non-CubeBackend tensor on the host `flex` backend) and asserts the composed
output and the count's step, serialized on a lock with `--test-threads=1`.

**The call sites keep the burn module.** Each site dispatches to
`layernorm_direct::layernorm(input, &module)`, which reads the module's gamma and beta,
attempts the kernel with the engine's epsilon, and declines to `module.forward(input)`.
The burn LayerNorm
modules stay the parameter holders, so the module tree and its state paths are unchanged
and `decoder_state_paths_match_every_checkpoint_key_once` stays green.

**No residual or bias fold.** The kernel computes only the norm. In Whisper's pre-LN
block the residual add is after the branch, not before a norm, so there is no
add-then-norm to fold; the projection biases are after matmuls, not before norms. Folding
either would change which additions happen in which order — that is the deferred cut 5,
not this kernel. Keeping the kernel a pure norm leaves the residual and bias arithmetic
order untouched.

**One code path for every shape.** The kernel serves the prefix-prefill forwards
(multi-row), the batched tests and the one-row incremental step from one source. The
extent (the module's gamma dimension) and the epsilon (the engine's constant) are
comptime; the row count is read from the input tensor's metadata. Each distinct comptime
shape is one kernel identity, compiled once and cached; the source is one path.

### The comptime decision and the launch-info finding

**Decision: extent and epsilon comptime, row count from metadata.** The extent is the
module's gamma dimension, read as the composed forward reads it
(`crates/burn-nn/src/modules/norm/layer.rs:101` at the burn pin). The epsilon is the
engine's constant `LAYER_NORM_EPSILON`, and every decoder LayerNorm is built through the
engine's constructor with it, so the fused path and the decline path share one epsilon by
construction: the module's own epsilon is a private field with no public accessor at the
pinned revision (`crates/burn-nn/src/modules/norm/layer.rs:46-53`), so the bridge cannot
read it. Making the extent and epsilon comptime removes the runtime scalar info words the
composed reduction carries (its two `ReduceSplitExtents` scalars) and lets the kernel use
compile-time loop bounds. The cost is one kernel identity per distinct (extent, epsilon),
compiled once and cached.

Two alternatives were declined. Reconstructing `LayerNormConfig::new(extent)` to read its
default epsilon reads the configuration type's default, not the module's value: it
diverges silently the day a construction site sets another epsilon. Carrying the epsilon
through the call sites as a signature parameter makes the decoder store it, a
construction change for no gain over one constructor.

**Finding: comptime scalars alone do not guarantee zero uploads.** A launch's info words
also carry each tensor argument's buffer length, and that length is the allocation's
`size_in_used`, not the logical element count (VERIFIED above). The info cache hits only
when the words are byte-identical to a cached entry; a miss copies. The composed
reduction's 26 per-step copies are info-cache misses (cubek-reduce does no explicit
upload); the exact words are not captured, so whether the variation is the
allocation-derived buffer lengths or another field is not measured. The fused kernel
binds no workspace and fewer tensors than the reduction, but its tensor arguments'
buffer lengths are still allocation-derived. **Whether its steady-state launches hit the
info cache — and so carry zero host-to-device copies — is a measurement the first trace
settles, not a guarantee comptime provides.** The requirement targets one launch and zero
steady-state copies; the trace verifies; a residual copy is a finding
recorded with its count, and the zero-copy clause then rides a later change — never
silently widened. The upload count comes from a trace, because the engine's execution
observer counts launches only (the map's count reconciliation).

### The attention-counts hoist

**Decision: a value-keyed memo of the counts tensors in `attention_direct`.** The counts
tensor is built once and reused: cross-attention counts (the encoder extent,
decode-invariant) once per decode; self-attention counts (`cache.len() + 1`) once per
cache length, shared across the four self-attention calls of a step. A miss rebuilds via
`of_u32s` exactly as today, so correctness never depends on the memo. Because
`AttentionTuneInputs::new` consumes the lengths tensor, the memo holds the device handle
and clones it per call (a host-side clone, no launch or upload); the reused tensor carries
byte-identical little-endian u32 lengths to the per-call upload, and the routine reads the
same filled window.

**Where it lives and what it holds.** The memo lives in `attention_direct` (the module
that builds the counts today), keyed by (device, batch, seq_kv), bounded by a small
least-recently-used cap so it holds a handful of `[batch]` u32 device buffers — a few
kilobytes. It does not touch the greedy loop's structure or the KV cache, so it does not
collide with the beam-search change's cache extension. Under a beam batch the key's batch
changes and the tensor rebuilds once; the counts still equal the filled window, so no
beam-search delta is contradicted. The prefix-prefill forwards and the generated steps
agree on the same input: the counts bytes are identical to today's per-call upload at
every length.

**Rank.** A hoist: removes 7 uploads a step (8 → 1), no new kernel, no arithmetic change,
estimate ~84 µs. The alternative — replacing the upload with burn's `full_device_dtype`
on-device fill — swaps one upload for one fill launch, leaving the item count unchanged;
it is not the hoist and is not chosen.

### The dtype policy

The `whisper-decoder` requirement "Decoder arithmetic stays in F16 with LayerNorm widened
to F32" stays byte-identical: the fused kernel widens to F32 inside itself, so "LayerNorm
MUST widen to F32 internally" reads true after the change — more directly than today, when
the widening is explicit cast kernels around the composed op. The casts around each
LayerNorm (the three F16→F32 and one F32→F16) leave the step; the widening moves inside the
kernel. The requirement's landed scenario figures are the record's; the re-run records its
own under the numerics requirement below, the pattern the direct-launch change set. The
direct-launch numerics requirement also stays byte-identical (it governs the attention
path; its oracles hold under this change too).

## The numerics contract

The figures this change intends to move: the launches a step, the step time, the decoder
line's ratio. Every other oracle stands as landed, each named by its requirement and
record (`crates/colcheia-whisper/results/conformance.md`):

- Teacher-forced decoder logits within twice the torch F16 baseline's per-row relative
  error at every percentile (`decoder-golden`; the landed worst ratio 1.32, the
  direct-launch re-run 1.1178).
- Incremental logits within twice the baseline's error at every percentile
  (`decoder-golden-incremental`; landed worst 1.27, direct-launch 1.1455 at P50).
- Batched and incremental forwards agreeing within four F16 ulps at magnitude 1
  (2⁻⁸) at every observed layer (`decoder-cache-identity` assertion 3); the
  diagnostic ratio remains measured against 2⁻¹⁰ (one F16 ulp at magnitude 1),
  so the pass is at max ratio 4.
- The first incremental step bitwise identical to a one-position teacher-forced query
  (`decoder-cache-identity` assertion 4, `one_position_query_bitwise_equal`).
- Cache-length invariance under the poison protocol, bitwise
  (`decoder-cache-identity` assertion 1, `cache_length_invariant_bitwise`).
- Greedy token identity against the reference: 444 generated tokens, transcript sha256
  `4b669c25e6122bc7c3f2d03937a6a35f295999f7d49e4af8761ccbe19811b377`
  (`decoder-greedy`; the `greedy-decoding` transcript requirement).
- Batch invariance bitwise at batch 1 against batch 2 (`decoder-batch-invariance`).
- The encoder golden and its figures untouched.

A tolerance widened is out of bounds. A bound that fails is a finding with its per-layer
trace, left standing; the spec is restated only through a later change. The fused kernel's
reduction grouping differs from the composed tree, so the logits figures may move within
the rule — a moving figure recorded, not a tolerance adjusted, exactly as the direct-launch
re-run recorded its moving ratios.

## Out of this change, each with its reason

- **The per-step device sync.** Its `greedy-decoding` requirement stands byte-identical.
  The profile's bound on its cost: the main thread's one HIP call a step is
  `hipEventSynchronize`, 601 µs under the tracer (the wait for the step's last event); the
  gap at the step cut and the main thread's wait are the profile's, and the untraced cost
  of the sync was not measured on its own. That bound is the number a later question starts
  from, not a cut this change makes.
- **The stack's own per-op host cost (the map's class (d)).** Where the step turns
  GPU-bound is the map's estimate: about 2 ms of GPU time a step would remain once the
  LayerNorms are one launch each (~1.986 ms plus the fused kernels' durations), and past
  that point host cost per op stops binding. What remains of it is a later lane's
  question, put with its numbers, not this change.
- **The batch-1 matmul kernels.** The 33 batch-1 matmuls take 72 % of the GPU's time at
  ~49 µs each — the next bottleneck once the step stops being host-bound. Not this change.

## Never proposed

- **Graph capture or replay.** Banned on this device after two host faults; a page fault in
  a replayed graph can take every GPU context and the host. Never proposed.
- **burn's fusion feature.** Measured slower on this step and outside the numerics rule at
  these pins; the production build resolves no fusion crate. Never proposed.

## The record's requirements for the last stage

The last stage's record rides the landed `rtf-measurement` protocol, each requirement
named: the decoder line interleaved with the CTranslate2 greedy baseline in one session;
ten warm-ups and five timed repetitions with min and median; a co-tenant snapshot before
and after every repetition; the quiet window awaited; the memory watchdogs; the encoder
and decoder timed apart inside one repetition; the launches a step counted through the
runtime's execution observer outside the timed repetitions; the step time's warm
conditions named; every summary naming its build and attention path and carrying the
decline count; a dated subsection of the record; the verdict stated as measured — the
work reports the ratio and the decision rule's label and does not declare the gate's
token. This change adds the
LayerNorm path and its decline count beside the attention's, and the per-step upload count
from a trace beside the observer's launch count.

## The device runs of the stages that follow

The first run of the new kernel code on this device happens only in a window explicitly
authorized and witnessed before the run. The blast radius: a page fault in a kernel can
take every GPU context on the box, and this box's driver failed its reset once doing so and
took the host — the reason the first run waits for that authorized window. A device fault
cancels the work that ran; evidence is read-only, the running work stops its own processes
and reports, and recovery is never its to attempt. So `tasks.md` keeps every item host-gated
(a `Gate:` is a host command that fails on `main` today) and lists the device runs — the
numerics guard, the record — as items whose proof is a raw file and a summary, never a gate.

## Alternatives discarded

- **Replacing the counts upload with an on-device fill (`full_device_dtype`).** Swaps one
  upload for one fill launch; the item count is unchanged, so it does not remove the work.
  The hoist (reuse the tensor) removes the upload outright.
- **Folding the residual add or a projection bias into the LayerNorm kernel.** Changes
  which additions happen in which order; the pre-LN structure has no add-then-norm to fold,
  and the bias fusion is the deferred cut with its rounding risk. The kernel stays a pure
  norm.
- **A one-pass variance (`E[x²] − E[x]²`).** Numerically different from the composed
  two-pass centered variance; would move the figures further than the reduction grouping
  alone. The kernel keeps the two-pass arithmetic.
- **Threading the counts state through the KV cache or the greedy loop.** Collides with the
  beam-search change's cache extension and the loop structure this change stays out of. The
  memo lives in `attention_direct`.
- **A separate engine LayerNorm module replacing burn's.** Would change the module-tree
  state paths the checkpoint-key test pins. The burn module stays the parameter holder;
  only the forward call dispatches to the engine kernel.

## Open questions

- **Whether the fused kernel's steady-state launches carry zero host-to-device copies.**
  The info words carry allocation-derived buffer lengths; comptime scalars remove the
  scalar words but not the tensor metadata. Settled by the first trace's per-step upload
  count beside the observer's launch count. If a copy a launch persists, it is a finding
  recorded with its count and the zero-copy clause rides a later change.
- **The fused kernel's own numerics and time.** Not measured. Settled by the numerics guard
  (the conformance oracles) and the record's timed repetitions on the device.
- **The exact info words behind the composed reduction's 26 per-step copies.** Not captured
  (the map records cache-hit status as unmeasured). Settled by a trace that records the info
  words or the cache-hit status; not required for this change, which measures its own
  kernel's upload count directly.
- **The step after the cut and where it turns GPU-bound.** The map's ~2 ms residual is an
  estimate. Settled by the record's measured step time and a post-cut profile.

## What is not built

No fused LayerNorm kernel exists in the crate; the thirteen sites still call burn's
composed module. The attention counts are still uploaded per call. No launch or upload
count for the cut exists, no fused-kernel numerics or time, and no post-cut step time. The
cache identity copy and the bias/residual fusion are unbuilt. Nothing here is archived
until the implementation lands.
