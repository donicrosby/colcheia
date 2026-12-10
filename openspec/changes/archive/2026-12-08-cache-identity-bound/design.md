# Design: `cache-identity-bound`

This file carries the facts with their sources, the decisions with their reasons, the
alternatives discarded and the open questions. Requirements and scenarios live in the
delta under `specs/conformance-harness/spec.md`; none are restated here. Nothing in
this file describes landed code.

Pins at design time: burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`, cubecl
`1f933c32852973c052e2eac3ae08eb62235aa725`, cubek
`736edc96064e5a5e8ac3cd19d47dd41dfef842dd`, as recorded in `AGENTS.md`. Engine
facts are read at `main` `3241afa`. The two runs compared are the numerics guard's
fused-LayerNorm run (2026-12-07) and the previous build's composed-LayerNorm run
(2026-12-05), same fixture, same device, autotune off, the release `whisper-conform`
binary. Neither run's raw arrays are published; the figures stand here with their
conditions and date.

## How every figure below was re-derived

Every measured figure in this file was recomputed from the two runs' recorded per-layer
arrays (`teacher_layer_00.npy` … `teacher_layer_04.npy` and the matching
`incremental_layer_XX.npy`, five observers: 0 the embedding, 1–4 blocks 0–3, each
`(1, 14, 1280)` = 17,920 elements) and their two `summary.json` files. The
re-derivation ran in a CPU-only throwaway container from the pinned reference image
(the `image_digest` in `crates/colcheia-whisper/golden/PROVENANCE.json`), numpy 2.2.6,
`--network none`, no device flag, the evidence mounted read-only; the container was
removed. The script and its JSON output are kept with the run evidence (not published).
Each array was confirmed F16-exact (its float64 values round-trip through float16
unchanged). Figures marked VERIFIED below are this re-derivation's output; figures
marked ASSUMED need a run to confirm. The re-derivation reproduces the guard's recorded
summary ratios exactly (fused `[0, 1, 1, 1, 2]`, composed `[0, 1, 1, 1, 0.5]`).

## Facts with sources

### The failure and the comparison (VERIFIED, re-derived 2026-12-07)

Per observed layer, teacher-forced against incremental, fused / composed:

| layer | differing elements | ≥ 2^-12 | ≥ 2^-11 | > 2^-10 | maximum | ratio to 2^-10 | root mean square |
|---|---|---|---|---|---|---|---|
| embedding | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| block 0 | 8701 / 8681 | 3 / 3 | 2 / 2 | 0 / 0 | 2^-10 / 2^-10 | 1 / 1 | 1.512e-5 / 1.491e-5 |
| block 1 | 12802 / 12795 | 4 / 4 | 1 / 1 | 0 / 0 | 2^-10 / 2^-10 | 1 / 1 | 2.843e-5 / 2.825e-5 |
| block 2 | 13880 / 13784 | 11 / 11 | 1 / 1 | 0 / 0 | 2^-10 / 2^-10 | 1 / 1 | 4.253e-5 / 4.178e-5 |
| block 3 | 14497 / 14405 | 762 / 642 | 25 / 7 | 1 / 0 | 2·2^-10 / 0.5·2^-10 | 2 / 0.5 | 1.048e-4 / 9.978e-5 |

- Both builds start bitwise equal at the embedding, in both teacher and incremental
  modes — VERIFIED (the embedding arrays are byte-equal across builds).
- At blocks 0, 1 and 2 the worst element is the same element with the same values in
  both builds — VERIFIED: block 0 position 0 element 343 (teacher 1.67578125,
  incremental 1.6748046875, magnitude 1.67578125, 1 local ulp); blocks 1 and 2
  position 0 element 496 (block 1 teacher −1.11328125, incremental −1.1123046875;
  block 2 teacher −1.095703125, incremental −1.0947265625; each 1 local ulp).
- The differing-element counts agree closely but not to a fifth of a percent at every
  block — VERIFIED: the relative gaps are 0.23 % (block 0), 0.05 % (block 1), 0.70 %
  (block 2), 0.64 % (block 3). The largest is 0.70 % at block 2. The distributions
  match; the counts are not identical.
- At block 3 the two builds' worst elements differ — VERIFIED: the fused build's worst
  element is position 0 element 979 (teacher −0.703125, incremental −0.705078125,
  magnitude 0.705078125, absolute difference 0.001953125 = 2·2^-10, 4 local ulps of its
  own magnitude); the composed build's worst element is position 0 element 496
  (teacher −0.20556640625, incremental −0.205078125, magnitude 0.20556640625, absolute
  difference 0.00048828125 = 0.5·2^-10, 4 local ulps of its own magnitude). Both tails
  are four local ulps; the fused tail lands on a larger-magnitude element, so its
  absolute difference is four times the composed tail's. The bound is absolute, so the
  verdict turns on that magnitude.
- The composed build sat at exactly the bound (ratio 1.0) at three of its four blocks
  (blocks 0, 1, 2) — VERIFIED (its recorded `layer_max_ulp_ratio` is `[0, 1, 1, 1,
  0.5]`). No margin.
- Exactly one element of 17,920 exceeds 2^-10 in the fused build, at block 3 — VERIFIED
  (`> 2^-10` count 1 at block 3, 0 elsewhere).
- The recorded final-LayerNorm maximum absolute difference (recorded, never gated):
  fused 0.0625 (2^-4), composed 0.03125 (2^-5) — VERIFIED from the two summaries
  (`max_abs_difference`).
- The bitwise controls pass in both builds — VERIFIED from the summaries:
  `cache_length_invariant_bitwise: true`, `one_position_query_bitwise_equal: true`,
  difference 0.
- The worst per-element absolute difference either build showed at any observed layer
  is 0.001953125 = 2·2^-10 — VERIFIED (the fused block-3 tail). This is the rounding
  noise's maximum across both builds.

### The local-ulp diagnostic (VERIFIED, re-derived; the record's earlier figure noted)

For this diagnostic, a local F16 ulp is the spacing of the binade containing each element's magnitude, applied at every magnitude.

On the block-1 output (observer index 2), the teacher-forced-against-incremental
difference measured in local F16 ulps of each element's own magnitude: the median
element differs by 2.0 local ulps and the near-zero elements by up to 2048 local ulps,
in both the fused and the composed run — VERIFIED. The record's restatement section
(2026-12-04) recorded this diagnostic as "about 2 local ulps" median and "up to 1024
local ulps" tail; that was the 2026-12-04 run's figure. The tail maximum is
run-dependent: the two runs re-derived here reach 2048. Both confirm the same fact —
the per-element local-ulp form does not hold, because an F16 value near zero has a very
small local ulp while the absolute difference is set by the accumulation-order change
at the layer's scale. The delta carries the recorded diagnostic forward (its proof
cites the record); this re-derivation is the restatement's own confirmation.

### The bound's history (VERIFIED, read in the record at main)

- The original §6.3 oracle was bitwise equality between the batched teacher-forced
  forward and the incremental decode after the final LayerNorm. It failed from rounding
  noise (decoder conformance, 2026-12-04): the largest difference over the observed
  layers was 2^-10, the final-LayerNorm difference 2^-4, and the two controls exonerated
  the cache. The divergence is a function of the query row count — the 14-row batched
  forward and the 1-row incremental step select different GEMM configurations on this
  backend, so their F16 accumulation orders differ. No timing number was taken while
  the bitwise oracle failed. — VERIFIED, `crates/colcheia-whisper/results/conformance.md`,
  "§6.3 KV-cache identity property — ORACLE FAILS, cache exonerated".
- The oracle was restated (2026-12-04) to four assertions, the batched-against-
  incremental regression bound being the absolute `|a − b| ≤ 2^-10`, one F16 ulp at
  magnitude 1. The restatement's recorded per-layer maxima were 0, 2^-12, 2^-10, 2^-10,
  3·2^-12 (ratios 0, 0.25, 1, 1, 0.75) — a different run from the 2026-12-05 composed
  run compared above. — VERIFIED, the record's "Decoder cache-oracle restatement
  (2026-12-04)".

### The oracle as code (VERIFIED, read at main 3241afa)

- `decoder_cache_identity` (`crates/colcheia-whisper/src/bin/conform.rs:811`) runs the
  two bitwise controls and the regression bound. Its doc comment (lines 802–810) states
  assertion 3 as "at most one F16 ulp at magnitude 1 (2^-10) per observed element — the
  measured regression bound for the query-row-count hypothesis, never a bitwise-equality
  requirement".
- `within_one_f16_ulp` (line 1073) is the bound: `const ONE_ULP_AT_ONE: f64 = 1.0 /
  1024.0; // 2^-10`; it returns `(within, maximum_ratio)` where `within` is every
  `|a − b| ≤ 2^-10` and `maximum_ratio` is the largest `|a − b| / 2^-10`; a non-finite
  element sets `within = false` and the ratio to infinity. Its doc comment (lines
  1064–1072) states the bound's reason and that a magnitude-keyed form does not hold.
- The summary fields: `layer_within_one_ulp` (per-layer pass), `layer_max_ulp_ratio`
  (per-layer ratio to 2^-10), `max_ulp_ratio` (the maximum), `max_layer_abs_difference`,
  `max_abs_difference` (the final-LayerNorm difference, recorded never gated),
  `first_diverging_layer`, `first_diverging_position`, `nan`, `inf`, `pass`.
- **The bound function has no unit tests on `main` today** — VERIFIED: a tree-wide grep
  for `within_one_f16_ulp` returns only its definition (line 1073) and its one call site
  (line 908); `conform.rs` carries no `#[test]` for it. The implementation stage adds
  unit tests with the restated bound; they move with the renamed function.

### Everything that reads the two fields (VERIFIED, tree-wide grep at main)

`git grep -n -E 'layer_within_one_ulp|max_ulp_ratio' main` returns: the writer
`conform.rs` (lines 870, 910, 972–974); the record's restatement table
(`results/conformance.md:506`); the main spec's scenario
(`openspec/specs/conformance-harness/spec.md:308`); and two archived changes
(`2026-12-05-self-contained-records`, `2026-12-05-whisper-decoder`). No script parses
these fields. The only live readers are the record's table and the spec's scenario; the
archived changes are history and stay byte-identical.

## Decisions with reasons

### The bound's value: four F16 ulps at magnitude 1 (2^-8)

The restated bound is an absolute per-element difference of at most 2^-8 = 4·2^-10 =
0.00390625 at every observed layer. It sits between two figures:

- **Above the rounding noise.** The worst per-element absolute difference either build
  showed at any observed layer is 2·2^-10 (VERIFIED above). The restated bound is twice
  that — a headroom factor of 2.0 over the worst noise observed. Under 2^-8 the fused
  build's block-3 tail reads ratio 0.5 and the composed build's reads 0.125; both builds
  pass at every observed layer (VERIFIED: every per-layer maximum is ≤ 2^-8). The
  distributions behind the noise: at blocks 0–2 the worst element is 1 local ulp and the
  per-layer maximum is exactly 2^-10 in both builds; at block 3 the tail is 4 local ulps
  in both builds, landing on magnitude 0.7051 (fused) and 0.2056 (composed). The
  per-layer root-mean-square differences agree to within ~5 % across builds at every
  block (VERIFIED table). The noise is the same distribution; only the magnitude its
  tail lands on differs.
- **Below a wrong cache's signature.** VERIFIED by the implementation mutation run: shifting both cache writes one position late produces a maximum observed per-layer difference of 2.2265625 (570 times the `2^-8` bound) and a final-output difference of 35.2890625. The per-layer ratios to `2^-8` are `[0,261,562,570,428.25]`; first divergence is layer 1, position 0. The signature is well above the bound. This evidence replaces the former ASSUMED `>= 2^-4` floor; the measured wrong-cache signature is recorded with the conformance run.

The value is four, the value authorized for this restatement. A bound of two ulps
(2^-9) would exactly fit the worst observed noise — fitted, not met, the same defect as
the one-ulp bound the composed build met exactly at three of four blocks: no margin for
the next equally valid rounding. Four gives a factor of two over the worst noise and a
round power-of-two multiple of the F16 ulp at magnitude 1.

### The absolute form stays

The requirement's own words stand: the bound MUST NOT be keyed to each element's own
magnitude. The measured reason stands: the local-ulp diagnostic (VERIFIED above) shows
the median element differs by ~2 local ulps and near-zero elements by up to thousands of
local ulps, so a magnitude-keyed bound `|a − b| ≤ ulp(max(|a|, |b|))` fails on the same
arrays the absolute bound passes. The absolute form is the assertion because the
difference is set by the accumulation-order change at the layer's scale, not by each
element's magnitude. Both the words and the reason carry forward into the restated
requirement; the local-ulp scenario carries forward as the diagnostic that proves the
form does not hold.

### The heading carries the bound

A requirement is named by its behaviour, and this requirement's behaviour is the bound
it states. Restating the bound renames the requirement: the delta REMOVES it under its
present heading ("…within one F16 ulp at magnitude 1…") and ADDS it under the new one
("…within four F16 ulps at magnitude 1…"), carrying the full text, the absolute form, the
never-gated final-LayerNorm difference, the reported first divergence and the local-ulp
diagnostic forward. The fold is proven in a scratch copy of the store before it is relied
on (the completion records what the scratch fold printed): the archived main spec carries
the new heading and text, the old heading is gone, and nothing else moved. The two
bitwise controls beside the requirement are not part of the fold and stay byte-identical.

### What the oracle reports

The field `layer_within_one_ulp` states a bound that is no longer the bound. Decision:

- `layer_within_one_ulp` → `layer_within_bound`: the per-layer pass field names the bound
  itself (whatever its value), not a stale "one ulp". It is true when every element of
  the layer is within the restated absolute bound (2^-8).
- `layer_max_ulp_ratio` and `max_ulp_ratio` stay the ratio to 2^-10 (one F16 ulp at
  magnitude 1). The pass number becomes 4. Reason: every landed figure is a ratio to
  2^-10 — the composed run's 1, the fused run's 2, the record's restatement table. Keeping
  that unit means the restated bound's pass number (4) and the historical figures remain
  directly comparable without re-derivation; renaming the ratio to a ratio-to-2^-8 would
  orphan every landed figure. The ratio's unit is documented in the function and the
  scenario so "ulp ratio" is never read as "pass at 1".
- The bound function `within_one_f16_ulp` → `within_cache_identity_bound`, named by the
  bound it serves rather than a stale ulp count. It keeps the `(bool, f64)` shape: the
  bool is "within 2^-8", the f64 is the ratio to 2^-10. The bound constant becomes
  `2^-8` and the ratio unit stays `2^-10`. Its doc comment states the restated bound's
  reason (the noise tail and the fault signature). Unit tests move with it — added, since
  none exist today: a pair differing by exactly 2^-8 passes at ratio 4; a pair just above
  2^-8 fails; a pair differing by 2^-10 passes at ratio 1; a non-finite element fails with
  an infinite ratio.
- The `decoder_cache_identity` doc comment's assertion-3 sentence is restated to four F16
  ulps at magnitude 1 (2^-8), keeping the query-row-count reason and the never-bitwise
  clause.

The tree-wide grep (VERIFIED above) found no script reading these fields, so the rename
touches only the writer, the record's new dated section and the spec's restated scenario;
the archived changes and the record's existing dated sections stay byte-identical.

### The scenarios

The present "Measured regression bound" scenario pins one run's per-layer figures (the
2026-12-04 restatement run). Decision: the restated scenario **states the bound and names
its record**, rather than pinning the passing run's figures. Reason: the passing run under
the restated bound does not exist at authoring time — it is the implementation stage's.
Pinning figures that do not exist yet would either backfill numbers (forbidden) or leave a
hole the implementation stage must edit the spec to fill, making the review's oracle a
moving target. The bound is the contract; the record is where one run's figures live.
The restated scenario's THEN states the bound (every observed layer ≤ 2^-8,
`layer_within_bound` true everywhere, `max_ulp_ratio` ≤ 4, no NaN or Inf, the
final-LayerNorm difference recorded never gated) and its proof names the dated
record section "Fused LayerNorm numerics" that carries the passing run's per-layer
figures. Decision: the local-ulp scenario carries the measured diagnostic, not just
the 2026-12-04 record's earlier tail: a median of about 2 local ulps and near-zero
elements by more than a thousand local ulps (1024 in the 2026-12-04 diagnostic,
2048 in both compared runs: the 2026-12-05 composed run and the 2026-12-07 fused
run). Reason: the two compared runs (the 2026-12-07 fused run and the 2026-12-05
composed run) re-derive 2048;
carrying both dated figures states what the record measured without implying 1024
is the maximum across runs. This remains the measured reason the absolute form
stays.

### The record

VERIFIED: this implementation stage wrote `## Fused LayerNorm numerics (2026-12-08)` in `crates/colcheia-whisper/results/conformance.md`. It includes the 2026-12-07 first-run failure, the restated bound and the current passing run, the measured wrong-cache signature, every oracle beside its first-run result and landed bound, the local-ulp diagnostic rederived from both sets of arrays, the decline evidence, run conditions and deviations. Existing dated sections are unchanged. A number not measured is written as not measured, never backfilled.

### The sibling change's stale bound phrase

The sibling change `decoder-step-fewer-launches` named the former one-ulp bound in its numerics-guard task and design's numerics contract. VERIFIED at implementation time: its task now names four F16 ulps at magnitude 1, its design states `2^-8` with the ratio still relative to `2^-10`, and the numerics-guard item is ticked by the passing run. The two active changes no longer contradict; only the bound phrase and that task checkbox changed. The lane's close-out archives both changes.

### The timing requirement's cross-reference

The timing requirement "No decoder timing number is taken before the four cache
assertions pass" names assertion 3 "the one-ulp regression bound". Decision: change
that cross-reference to "the batched-against-incremental regression bound". Reason:
this change restates the bound, so the former phrase names a bound that no longer
exists; naming what the bound compares remains accurate if its value is restated
again. This changes only the cross-reference, not the timing requirement's four
assertions or their ordering.

## Alternatives discarded

- **Holding the bound and searching for a kernel formulation whose realization happens to
  pass.** The one-ulp bound was set at the reference realization's maximum (the composed
  build met it exactly at three of four blocks). A bound the reference build met exactly is
  fitted, not met: the next equally valid rounding — a kernel whose F32 reduction tree
  differs — lands the tail on a larger magnitude and fails it. Searching for a formulation
  that happens to pass fits the noise again rather than bounding it. The bound is restated
  with headroom above the worst noise instead.
- **A bound keyed to each element's magnitude.** The requirement's measured reason excludes
  it: the local-ulp diagnostic shows near-zero elements differ by up to thousands of local
  ulps, so `|a − b| ≤ ulp(max(|a|, |b|))` fails on the same arrays the absolute bound passes.
  The absolute form stays.
- **Reverting the kernel.** The fused kernel removes the step's LayerNorm launches (the
  sibling change's cut); reverting it loses that cut to a bound set at the noise's maximum.
  The kernel agreed with the composed path on zero differing elements over three shapes and
  every other oracle passed; the failure is the bound's margin, not a kernel defect. The
  bound is restated, the kernel kept.
- **A root-mean-square or quantile form.** An RMS or quantile bound would catch a
  distributed regression (many elements shifted) but would not catch a single-element
  fault: one wrong element among 17,920 barely moves the RMS or a high quantile, yet it is
  exactly the wrong-cache signature this guard must detect. The per-element absolute maximum
  catches both the distributed noise (with headroom) and the single-element fault. The
  absolute per-element form stays.

## Open questions

The implementation evidence closes the wrong-cache signature and bound-value questions recorded here.

- **The wrong cache's measured signature.** VERIFIED by the implementation mutation run: the cache-write mutation yields a maximum observed per-layer difference of 2.2265625, over 570 times the `2^-8` bound, with a final-output difference of 35.2890625. The measured per-layer ratios are recorded in the conformance section. The signature is not below the restated bound.
- **The cache-identity bound's value.** The authorized restatement is four F16 ulps at magnitude 1; the observed rounding noise reaches ratio 2 to 2^-10 in both first and passing runs, while the one-slot-late cache-write mutation reaches 570 times the `2^-8` bound. The measured separation supports keeping four.

- The requirements changed by this work are implemented and pass their recorded gates. The active OpenSpec changes are not archived by this implementation stage.
