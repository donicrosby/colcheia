# Design: `attention-direct-launch`

This file carries the design: the facts with their sources, the decisions with
their reasons, the alternatives discarded, the risks, and the open questions
the implementation must close. Requirements and scenarios live in the deltas
under `specs/` in this change; none are restated here.

Pins at design time: burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`, cubecl
`1f933c32852973c052e2eac3ae08eb62235aa725`, cubek
`736edc96064e5a5e8ac3cd19d47dd41dfef842dd`, as recorded in `AGENTS.md`.
Every external fact below was read at the named pin in the upstream repository
it names; the engine facts were read at `main` (`a1be997`). The measured basis
is a measurement, not a source read: its conditions and date stand beside its
figures, and no second party has re-measured it on the device.

## Context

The engine's two attention call sites dispatch through burn's attention. With
autotune off — the build every landed figure was taken on — that is the
composed fallback: the scores materialized, a scalar multiply, a seven-kernel
softmax, a second matmul, near a hundred launches per decoder layer. The fused
tile-DSL routine exists only under the autotune feature, behind a tuner whose
attention candidates compile at minutes each on this device; no tune has
completed for these shapes. cubek's selection and launch API is public at the
pin. burn's tuner never calls `select`: the tile path builds the inputs
through the public constructor (`AttentionTuneInputs::new`,
`crates/burn-cubecl/src/kernel/attention/tile.rs:146, 169`) and the tuner
races the routines' candidates through cubecl's `LocalTuner`
(`launch_tuned`, `crates/burn-cubecl/src/kernel/attention/tune/forward.rs:90-114`;
the candidate lists `:128-218`) — the two paths share the routine-launch
machinery, not the selector. This change makes the engine a
direct caller: the rule plan launches the fused routine, and a decline — an
input the routines do not take, a selection or launch refusal — runs burn's
attention for that call, counted, never a panic.

The measured basis (the proposal carries the figures and the verdict): a
throwaway harness launched the routine directly at both call sites on the
local Strix Halo gfx1151, one session on 2026-12-05, five interleaved
repetitions after one warm-up per arm, autotune off, release-built harnesses in
one pinned ROCm container image, batch 1, each device run alone on the GPU. The
decoder step fell 12.020 → 4.229 ms, the encoder window 0.330147 → 0.192828 s,
the encoder golden ratio 1.049201 → 1.014796, the transcript identical to the
record's. Its patches are this lane's starting point, not its design: they
`expect` and panic where the routine declines; the engine's module gains the
decline path and its observation, which the patches do not have.

## Facts with sources

### burn at `b4c723732f2819c5952df1a54b9f587b6a3e477a`

- The public attention takes `(query, key, value, mask, attn_bias, cache,
  options)` and dispatches to the backend — VERIFIED,
  `crates/burn-tensor/src/tensor/module.rs:1269-1317`; the cache type is
  `AttentionCache { lengths, pages, depth }` (`:1322-1337`).
- `ModuleOps::attention` on the CubeCL backend calls the kernel entry with
  `Default::default()` as the strategy — VERIFIED,
  `crates/burn-cubecl/src/ops/module.rs:491-510`.
- `AttentionStrategy` is `Fallback` plus `Autotune` (the latter compiled only
  under the `autotune` feature); without the feature the default is `Fallback`
  — VERIFIED, `crates/burn-cubecl/src/kernel/attention/base.rs:10-32`.
- The dispatch runs the autotune arm only where `forward_serves` admits the
  call, and `attention_fallback` (or the over-cache variant) otherwise —
  VERIFIED, `base.rs:35-67`.
- The fallback is `scaled_products` → `attention_scores` → `Softmax` →
  `context`: the scores materialized, the scale applied, the mask/bias/causal
  edge stated, the softmax, the product with the values — VERIFIED,
  `crates/burn-backend/src/backend/ops/modules/attention.rs:99-112`; the scale
  is `options.scale` or `1 / sqrt(head_dim)` (`:38-43`). The seven-kernel
  softmax and the 380.0 dispatches per forward are the engine's own measured
  record (`crates/colcheia-whisper/results/rtf.md`, "Launch accounting").
- `forward_serves` admits the call when the routines take the operands
  (`routines_take`: one element across query/key/value in
  `AttentionTensors::VERIFIED`, the device runs it, query heads a whole group
  per key head), there is no additive bias and no masked cache, no softcap, and
  the visibility is stateable as one query placement — VERIFIED,
  `crates/burn-cubecl/src/kernel/attention/tile.rs:26-39, 77-106`.
- The tile path's scoring: `Some(scale)` → `ScoreScale::Custom(scale as f32)`,
  `None` → `ScoreScale::standard(head_dim)` — VERIFIED, `tile.rs:43-51`.
- The tile path's visibility: a sliding window → `Windowed { window, queries:
  Last }`; otherwise `AttentionVisibility::new(is_causal, None, BottomRight →
  Last, TopLeft → First)` — VERIFIED, `tile.rs:56-72`.
- The no-cache bridge: a `u32` lengths tensor `[batch]` filled with `seq_kv`,
  `AttentionTuneInputs::new(&client, q.plain(), k.plain(), v.plain(), None,
  lengths.plain(), seq_kv, None, scoring)`; "burn's key and value are the
  call's own, every position attended" — VERIFIED, `tile.rs:161-184`.
- The output bridge: the routines write `[b, q, h, dv]`; burn rebuilds a
  `CubeTensor` from the returned handle and metadata and swaps dims 1↔2 to view
  `[b, h, q, dv]` without a copy — VERIFIED, `tile.rs:198-202`.
- `launch_tuned` is `pub(crate)`: two `LocalTuner`s ("prefill", "decode") race
  candidates and the output is the inputs' own allocated tensor — VERIFIED,
  `crates/burn-cubecl/src/kernel/attention/tune/forward.rs:90-114`. The launch
  past the tuner is not public; a direct caller reproduces the bridge.
- `try_into_primitive::<B>` returns `Err(BackendMismatch)` when the tensor does
  not live on `B`; `from_primitive` is its inverse; with fusion enabled the
  primitive is a fusion handle, not a raw CubeCL tensor — VERIFIED,
  `crates/burn-tensor/src/tensor/api/extension.rs:85-124, 129-135`. The engine's
  measured build compiles no fusion crate (the `default-features = false`
  resolution; `results/rtf.md` and the archived encoder design's readback).
- `CubeTensor { client, handle, meta, device, dtype, qparams }` and
  `CubeTensor::new` — VERIFIED,
  `crates/burn-cubecl/src/tensor/base.rs:19-32, 125-140`; `CubeTensor::plain`
  binds the tensor as its values at their stored element — VERIFIED,
  `crates/burn-cubecl/src/tensor/stored.rs:12-15`.
- `AttentionModuleOptions { scale, softcap, is_causal, causal_alignment,
  sliding_window }`; `CausalAlignment::BottomRight` is offset `seq_k - seq_q`
  (the KV-cache convention), `TopLeft` offset 0 — VERIFIED,
  `crates/burn-std/src/ops.rs:626-695`.
- burn-cubecl depends on cubek with features `attention, attention-tiled,
  attention-backward, matmul, matmul-tiled, microkernel, convolution,
  interpolate, pool, reduce, random, quantization, rms-norm, stdlib, swiglu` —
  VERIFIED, `crates/burn-cubecl/Cargo.toml:81-97`; the burn workspace pins cubek
  at `736edc96064e5a5e8ac3cd19d47dd41dfef842dd` — VERIFIED, burn
  `Cargo.toml:231`. burn-cubecl's `autotune` feature forwards to
  `burn-cubecl-fusion?/autotune` (`crates/burn-cubecl/Cargo.toml:53`); the burn
  facade's to `burn-core/autotune` and `burn-signal?/autotune`
  (`crates/burn/Cargo.toml:109`).

### cubek at `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`

- `select(strategy, queries, cache, measured)` returns
  `Result<AttentionPlan, Decline>`; over a float cache it always builds the
  choice's plan — the only select-level refusal is a pin of a kernel that reads
  no packed cache, over a packed cache — VERIFIED,
  `crates/cubek-attention/src/kernels/select/selector.rs:25-27, 47-70`.
- The rule: one query position → the hypercube shuffle merged on the last
  arrival; many → the cube fragment; each kernel's rule chain falls through
  `instead_by_rule` to the unit routine, whose lead serves every problem —
  VERIFIED, `selector.rs:17-22, 85-94, 108-112`,
  `select/strategy.rs:177-186`. The `measured` callback is called only for a
  measuring choice (`selector.rs:106`); `Heuristic(Tile)` never measures —
  VERIFIED, `strategy.rs:128-133` ("the tiled routines by rule, at their lead
  settings, with nothing timed").
- `AttentionOpStrategy` is `Autotune` (the default), `Heuristic(Tile | Cubek)`,
  `Specific(kernel)`; a `Specific` that cannot serve the problem panics at the
  launch rather than falling back — VERIFIED, `strategy.rs:15-46`.
- `QueryPositions::of(seq_q)` is `One` at 1, `Many` otherwise; `KvKind` is
  `Float` or `Packed` — VERIFIED, `select/problem.rs:11-27`.
- `AttentionTuneInputs::new(client, query, key, value, pages, lengths, depth,
  arrivals, scoring)` returns `Result<Self, Decline>`; its errors are what
  `AttentionTensors::attention` declines; `depth` over keys of the call's own
  is their extent — VERIFIED,
  `crates/cubek-attention/src/kernels/tune_inputs.rs:42-75`.
- The inputs' refusal surface, all before anything is allocated or launched:
  `ATTENTION_ELEMENT_UNVERIFIED` (the query takes f32, f16 or bf16; keys and
  values those or e4m3), `ATTENTION_GROUP_UNEVEN` (query heads a whole group
  per key head), `ATTENTION_QUERIES_UNREAD` (rank, layout, head dim),
  `ATTENTION_QUERIES_UNCOUNTED`, `ATTENTION_LENGTHS_UNREAD` (u32, rank one, one
  value or one a sequence), `CACHE_SEQUENCES_DISAGREE`, `ELEMENT_NOT_ON_DEVICE`
  — VERIFIED, `crates/cubek-attention/src/kernels/tensors.rs:32-80, 162-213`.
- `AttentionTensors::VERIFIED` is `[F32, F16, BF16]`; the output is allocated
  `[b, q, h, dv]`, a token's heads adjacent — VERIFIED, `tensors.rs:86-88,
  102-105, 279-283`.
- `AttentionScoring { visibility, scale }`; `ScoreScale::standard(head_dim)` is
  `1 / sqrt(head_dim)`, `Custom` a caller's scale — VERIFIED,
  `crates/cubek-attention/src/kernels/scoring.rs:6-36`.
- `AttentionVisibility::new(causal, window, queries)`: `(false, None)` →
  `Attended`, `(true, None)` → `Causal { queries }`; `QueryPlacement::Last`
  places the queries at the newest positions — VERIFIED,
  `crates/cubek-microkernel/src/attention/base/visibility.rs:6-44`.
- `KernelLead::launch` reads only the call's hardware and tensors; a plan built
  for the other cache read declines (`OTHER_CACHE`) — VERIFIED,
  `crates/cubek-attention/src/kernels/plan/kernel.rs:22-24, 36-45`.
- `AttentionPlan = BoxedPlan<AttentionCall, TensorHandle>`;
  `FloatAttentionCall { hw, device, inputs }` — VERIFIED,
  `crates/cubek-attention/src/kernels/plan/call.rs:10-27`.
- `Plan::launch` returns `Result<Output, Declined>`; `Declined { plan, why }`
  names what declined and why; a routine declines before compiling, while it
  prepares — VERIFIED, `crates/cubek-std/src/plan/base.rs:5-21, 38-55`.
- `Hardware::from_client` reads the device the client runs on — VERIFIED,
  `crates/cubek-std/src/hardware.rs:76-78`.
- `PlainTensor::of_u32s(client, shape, values)` uploads a row-major u32 tensor;
  an upload is not a launch — VERIFIED,
  `crates/cubek-matmul/src/kernels/tensor/plain.rs:64-66, 86-101`.
- The facade's features: `attention` → cubek-attention, `attention-tiled` →
  its `tiled`, `matmul` → cubek-matmul + stdlib, `stdlib` → cubek-std, `std`;
  the re-exports `cubek::attention`, `cubek::matmul`, `cubek::std` — VERIFIED,
  `crates/cubek/Cargo.toml:39-75`, `crates/cubek/src/lib.rs:16-46`.
- `AttentionKeyElements` is the tuner's key — what tells two attentions apart
  for a caller that measures them; a direct launch builds none — VERIFIED,
  `crates/cubek-attention/src/kernels/key.rs:1-44`.
- A launch's compile-time decisions (microkernel, partitioning, widths, shared
  memory) are the blueprint, settled inside the routine's prepare — VERIFIED,
  `crates/cubek-attention/src/kernels/blueprint.rs:15-28`; a candidate lists
  every setting with its default first and launches at one — VERIFIED,
  `crates/cubek-attention/src/kernels/candidate.rs:29-40, 59-68`.

### The engine at `main` (`a1be997`)

- The encoder call site passes `is_causal: false` and no scale (the standard
  `1 / sqrt(head_dim)` applies); the decoder pre-scales the query by
  `1 / sqrt(head_dim)` and passes `scale: Some(1.0)`, the causal flag and
  `CausalAlignment::BottomRight` — VERIFIED,
  `crates/colcheia-whisper/src/encoder/block.rs:79-90`,
  `src/decoder/attention.rs:66-107`.
- The cache's `write_self` writes at `len` and returns the key and value
  narrowed to `[0, len + 1)` — the filled window is the tensors the attention
  call receives — VERIFIED, `src/decoder/cache.rs:113-155`.
- The manifest carries no cubek dependency; `default = ["autotune"]`,
  `autotune = ["burn/autotune"]` — VERIFIED,
  `crates/colcheia-whisper/Cargo.toml:7-13`.
- The timing summary carries `candidate_build: "Burn autotune-off"`; the decode
  sample and launch report are JSON events — VERIFIED, `src/bin/rtf.rs:100,
  456-520, 967-1000`; the conformance summaries are built with a `Json` builder
  (`num`, `flag`, `string`) — VERIFIED, `src/bin/conform.rs:1630-1682`.
- The landed figures the numerics contract rests on: the encoder golden ratio
  1.0492 (`results/conformance.md`, "Stem as F32 unfold + GEMM"), the transcript
  1776 chars sha256
  `4b669c25e6122bc7c3f2d03937a6a35f295999f7d49e4af8761ccbe19811b377`
  ("End-to-end greedy transcription through the production loop"), the cache
  controls bitwise and the batched-against-incremental bound at one F16 ulp at
  magnitude 1 ("Decoder cache-oracle restatement"), the decoder-line eager
  median 5.655289 s at 12.737 ms a step and the 169 877 dispatches / 380.0 per
  forward (`results/rtf.md`, "Breakdown", "Launch accounting").

### The measured basis (a measurement, not a source read)

The fused-attention direct-launch measurement, 2026-12-05, one session on the
local Strix Halo gfx1151: five interleaved repetitions after one warm-up per
arm, autotune off, release-built harnesses in one pinned ROCm container image,
batch 1, each device run alone on the GPU under the quiet predicate, the engine
at its 2026-12-05 commit "Merge the configuration-driven construction's
regression guard and close-out: the fallback test made real, the change
archived". The decoder step 12.020 → 4.229 ms (444 tokens, 5.336717 →
1.877621 s), the encoder window 0.330147 → 0.192828 s, the encoder golden ratio
1.049201 → 1.014796, the transcript identical, the routine's micro-cell error
0.66–0.83× the fallback's. On that device the rule plan launched
`cube-fragment-attention` at the encoder's many-position shape and
`hypercube-last-arrival-shuffle-attention` at the single-position shapes; every
one of the six kernel pins launched, none declined. These kernel names are
observations on one device, never requirements: the rule chain is cubek's, and
another device falls through it to the unit routine. Not measured: batch above
one, the first-run compile cost, the routine's dispatch count, any second-party
re-measurement. The engine's own re-measurement under its own protocol is this
change's last stage; until it runs, the figures above are one session's
evidence about that machine.

## Decisions with reasons

**The launch: `Heuristic(Tile)`, `select`, `Plan::launch`.** The module calls
`select(AttentionOpStrategy::Heuristic(AttentionKernelHeuristic::Tile),
QueryPositions::of(seq_q), KvKind::Float, measured)` and launches the returned
plan on `AttentionCall::Float(FloatAttentionCall { hw, device, inputs })`. The
Tile heuristic is the rule plan: nothing measured, nothing timed, no tune key,
no tune cache. At one query position the rule names the hypercube shuffle
merged on the last arrival; at many, the cube fragment; each declines through
its scope's chain to the unit routine. Reason: the tuner's attention candidates
compile at minutes each on this device and no tune has completed; the rule plan
is cubek's own portable selection, and a decline is data the chain absorbs.

**The measured callback never runs, and is not a panic.** `select`'s fourth
argument is called only for a measuring choice; under `Heuristic(Tile)` it is
never called (VERIFIED above). The engine passes a closure returning a plan
that declines on a float call — a `KernelLead` built for the packed cache read,
whose launch on a float call declines with `OTHER_CACHE` — so if a later pin
ever measures under the Tile heuristic, the call declines to burn's attention
instead of panicking. The throwaway patches passed `unreachable!()`; the engine
does not.

**The bridge mirrors burn's tile path, no-cache arm.** `AttentionTuneInputs::new`
with the query/key/value bound plain, `pages: None`, `arrivals: None`,
`depth = seq_kv`, and a `u32` counts tensor `[batch]` whose every entry is
`seq_kv` read from the key tensor's own sequence dimension (the value tensor
holds the same extent; the inputs constructor refuses a disagreement). The
counts are built with `PlainTensor::of_u32s` — an upload, not a launch — where
burn's tile path fills a device tensor; both state the same u32 lengths, and
the upload spends no fill kernel per call. The output handle comes back with
the routines' `[b, q, h, dv]` metadata; the module swaps dims 1↔2 in the
metadata and rebuilds the `CubeTensor` — burn's own view, without a copy.
Reason: this is the bridge burn's tuner builds, reproduced; the measurement
validated it end to end (transcript identity, golden pass).

**The scale and the visibility mirror burn's tile path.** `Some(scale)` →
`ScoreScale::Custom(scale as f32)`, `None` → `ScoreScale::standard(head_dim)`;
the visibility is `AttentionVisibility::new(is_causal, None, BottomRight →
Last, TopLeft → First)`, the window arm mirrored as burn states it. So the
decoder's query stays pre-scaled with a unit scale (the routine applies no
second scaling), self-attention is causal bottom-right over the filled window,
cross-attention is non-causal, and the encoder is unmasked at the standard
scale. The filled window is the key and value tensors the cache hands the call;
the counts tensor is their own extent, so the routine reads no unfilled slot.

**The decline path: data, never a panic.** The module's entry mirrors burn's
public attention signature — `(query, key, value, mask, attn_bias, cache,
options)` — so a declined call hands every argument to
`burn::tensor::module::attention` unchanged: exactly the call the engine runs
today. Before the attempt, a served-check declines any call carrying a mask, an
attention bias, a cache or a softcap (the engine's attentions carry none; burn's
`forward_serves` excludes bias, masked cache and softcap, and this change adds
no mask support), and a visibility burn's tile path cannot state as one
placement. The attempt then downcasts to the CubeCL primitive, builds the
inputs, selects and launches; any `Err` — a backend mismatch, an inputs
refusal, a launch decline — is a decline. Every decline increments a
process-wide `AtomicU64` and runs burn's attention for that call. On the
measured build (autotune off) that is the composed fallback. Reason: production
serves every call; a shape or device the routines do not take must cost the
fallback's time, not the process. The throwaway patches `expect` and panic; the
engine counts and continues.

**The decline is observable where the harnesses read it.** The module exposes
`decline_count()`; the conformance summaries carry the count read at summary
time, the timing summary carries it beside the build name and the attention
path, and each timed repetition carries the difference of the count across the
repetition. The routine's figures come only from zero-decline repetitions; a
repetition with a decline is recorded with its count and excluded. Reason: a
timed repetition that silently fell back measures the fallback, not the
routine; the count is what tells the two apart, and the record must carry it.

**A test forces a decline by construction, three ways.** The entry takes the
attempt as a parameter (`attention_with_attempt`); the production entry passes
the real attempt. (1) A host test injects an attempt that returns `Err` — the
launch-decline branch forced by construction on any backend. (2) A host test
passes an attention bias — the served-check declines, and burn's fallback
serves the bias. (3) A host test runs the real attempt on the host `flex`
backend — `try_into_primitive` returns `BackendMismatch`, the inputs-decline
branch. Each asserts the output equals burn's attention on the same inputs, the
count incremented by exactly one (read as a before/after difference), and no
panic. The tests run in their own integration binary with `--test-threads=1`:
the count is process-wide and concurrent tests would race their deltas. The
inputs the pinned constructor itself refuses are read at the pin
(`ATTENTION_GROUP_UNEVEN`, `CACHE_SEQUENCES_DISAGREE`, the element and layout
refusals above); they are not the host tests' forcing inputs because burn's
fallback asserts the same shape contract and would not serve them either — a
decline to a call burn itself refuses reproduces today's behavior, which is the
contract, but it is not a clean fallback test.

**No shape, batch or sequence literal in the module.** Every dimension is read
from the tensors' metadata: the query's `[batch, heads, seq_q, head_dim]`, the
key's sequence extent, the batch for the counts tensor. The module takes
tensors, not the configuration record; the same code serves the encoder's
many-position calls and the decoder's single-position calls, and any batch.
Reason: the engine builds its shapes from the checkpoint's record; a literal in
the module would be a second source of the same constants.

**The manifest: one cubek at the pin.** `cubek = { git =
"https://github.com/tracel-ai/cubek", rev =
"736edc96064e5a5e8ac3cd19d47dd41dfef842dd", default-features = false, features
= ["attention", "attention-tiled", "matmul", "std", "stdlib"] }` — every feature
name read at the facade's manifest at the pin. The revision is the burn
workspace's own, so cargo resolves one cubek package and the types cross the
burn boundary unchanged; a second revision would be two packages with
incompatible types. The resolved feature set is the union with burn-cubecl's
own cubek features — read back with `cargo tree` at the landing, never
inferred. No autotune feature on any path of the measured build; the crate's
`autotune` feature keeps forwarding to `burn/autotune` for the other ops and no
longer decides the attention path.

**The numerics contract.** The encoder golden ratio moves to the routine's
figure — below the fallback's recorded 1.0492 and inside the 2× rule — and it is
the only figure this change intends to move. The transcript identity (444
tokens, the record's sha256) must hold; the cache's bitwise controls (the poison
protocol, the one-position query) must hold; the batched-against-incremental
bound is asserted as it stands — a bound that fails is recorded with its
per-layer trace and left standing, the spec restated only through a later
change, never a tolerance widened. The decoder-side figures (the teacher-forced
ratio, the incremental logits, the bound's per-layer maxima) were not measured
under the routine; the engine's own suite settles them, and a moving figure is
a finding recorded, not a tolerance adjusted.

**The record's requirements.** The last stage runs the engine's own protocol —
ten warm-ups, five interleaved repetitions, the same-session CTranslate2
baseline, the quiet window, co-tenant snapshots, the memory watchdogs, the
release build, autotune off — and records: the summaries naming their build and
attention path and carrying the decline count, zero declines in every timed
repetition, and the launches per step counted with the routine through the
execution observer outside the timed reps, beside the fallback's recorded
count.

**The delta mechanics.** The requirement "The attention strategy follows the
autotune feature" is false in its name after the change: the attention path no
longer follows the feature. A MODIFIED delta preserves the requirement's header,
so the restatement rides REMOVED (the old name) plus ADDED (the new behaviour
name), carrying every still-true scenario forward — the same mechanics the
configuration-driven change used for the decoder-constants rename. "The encoder
maps a log-mel spectrogram to hidden states" is MODIFIED: its golden scenario
pins the landed figure as the current claim, and this change moves that figure;
the restatement pins the rule (inside the 2× line, below the fallback's recorded
ratio) and the record carries the measured number. Every other requirement in
the three capabilities was checked word by word and stays byte-identical:
"Self-attention runs unmasked with the head layout restored" (the direct launch
projects, reshapes, swaps, calls attention unmasked, swaps back and reshapes
exactly as written; the module returns burn's layout), "Attention scales the
query before the head split and disables the routine's own scale" (the unit
scale now reaches the routine as `ScoreScale::Custom(1.0)`; every clause stays
true), "Attention never reads unfilled cache slots" (its proof unchanged; the
counts requirement reinforces it). The decoder's launch, filled-window and
decline obligations and the numerics contract are ADDED requirements beside the
scale requirement, and the record's content requirements are ADDED to
`rtf-measurement`.

**Batch above one is closed against the suite's existing oracles.** Every
measured cell of the basis is batch 1, and the module carries no batch literal,
so the path is shape-agnostic by construction. The numerics above one are
settled by oracles the suite already holds: `property` runs the encoder at
batch 16 and `decoder-batch-invariance` the decoder at batch 2
(`crates/colcheia-whisper/src/bin/conform.rs`), and the record stage's full
suite is what settles them; the batch-16 timing the engine's protocol already
requires completes it. Production stays batch 1 (a non-goal).

## Alternatives discarded

- **A panic on a decline** (the throwaway patches' `expect`): production serves
  every call; a decline is data. The engine runs burn's attention for that call
  and counts it.
- **A fork of burn exposing the tuner's launch**: `launch_tuned` is
  `pub(crate)` at the pin, but cubek's public `select` + `Plan::launch` drives
  the same routine-launch machinery the tuner's candidates launch through
  (`AttentionTuneCandidate::launch`,
  `crates/burn-cubecl/src/kernel/attention/tune/forward.rs:128-218`); the
  tuner itself never calls `select` — it races its candidate lists through
  cubecl's `LocalTuner` (`launch_tuned`, `tune/forward.rs:90-114`). A fork
  would carry a maintenance surface and
  still face the tuner's minutes-long candidate compiles. The public API
  suffices, verified at the pin.
- **Autotune on**: the attention candidates compile at minutes each on this
  device; the bounded pre-tune ran 90 minutes without one attention decision,
  and no autotune-on figure exists. The rule plan needs no measurement.
- **`Specific(kernel)` pins**: a pin that cannot serve the problem panics at the
  launch (the caller asked for that kernel), and a pin hardcodes one kernel
  across devices. The heuristic's rule chain is the portable path; a decline
  falls through to the unit routine.
- **A tune cache or an `AttentionKey`**: the direct launch builds no key and
  measures nothing; there is nothing to cache. The rule plan is a pure function
  of the strategy, the query positions and the cache kind.
- **MODIFIED under the old requirement name**: the name itself would read false
  after the change, and a requirement is named by its behaviour. REMOVED +
  ADDED is the store's own rename precedent.
- **A second cubek revision**: two packages at two revisions make the types
  incompatible across the burn boundary; the engine's dependency is at the burn
  workspace's own revision.
- **A device-side forced-decline test on an input cubek refuses**: burn's
  fallback asserts the same shape contract (`AttentionShapes::new`), so the
  fallback would not serve the refused input either; the host seam tests force
  the decline branches cleanly, and the pinned refusal surface is documented
  rather than exercised as a fallback test.

## Risks

- The metadata swap is the axis-scramble class: a wrong swap passes every shape
  check and scores orders of magnitude off (the landed 323.9 history). The
  golden is the oracle; a review is not. The engine's own conformance run is the
  first stage's gate before any timing.
- The rule plan's choice is device-dependent. The kernel names in the measured
  basis are observations on one device; the requirement pins the behaviour (the
  rule plan, the decline chain), never a kernel name. Another device falls
  through the chain, and a decline is counted.
- The process-wide count races concurrent tests' deltas; the integration binary
  runs `--test-threads=1`, and every test reads a before/after difference.
- The lock file gains the direct cubek edge. One package at the same revision is
  the design; the `cargo tree` readback at the landing proves it, never the
  manifest alone.
- On an autotune-on build the decline path inherits burn's dispatch — the
  attention tuner. The measured build is autotune off; the autotune-on path
  stays unmeasured (an open question).
- The first-run compile cost is not measured; the warm-up covers it. A cold
  cache's first forward pays compilation inside its wall time, as the landed
  cold-cache record shows for the fallback build.

## Open questions

- **The routine's dispatch count per step.** Not measured — the execution
  observer was not run in the measurement. Settled by the last stage's launch
  accounting: one production decode observed outside the timed reps, the total
  and the per-forward mean beside the fallback's 169 877 / 380.0.
- **The first-run compile cost, cold against warm.** Not measured; the warm-up
  covers it and the verdict does not depend on it. Settled by a cold/warm pair
  under the engine's protocol, recording the cache's byte and file counts
  beside each wall.
- **The decoder-side figures under the routine.** The measurement took the
  encoder golden and the transcript identity; the teacher-forced ratio, the
  incremental logits and the batched-against-incremental per-layer maxima were
  not measured under the routine. Settled by the engine's full conformance
  suite in the last stage; a bound that fails is recorded with its per-layer
  trace and left standing.
- **Whether the engine's own re-measurement reproduces the ratios.** One
  session, no second party. Settled by the last stage's interleaved session
  under the engine's protocol; the record carries its own figures, and the
  measured basis stands as one session's evidence, never a promise.
- **The decline path on an autotune-on build.** Burn's attention dispatch would
  reach the attention tuner on a declined call. Not a production path at these
  pins; settled by an autotune-on run if one is ever paid for, and recorded as
  unmeasured until then.

## What is not built

No module, no manifest dependency, no call-site change, no harness field, no
record: the change is designed, not built. It lands ACTIVE; the implementation
follows as the stages in `tasks.md`, and the archive runs when the last stage's
record lands.
