# Proposal: `cache-identity-bound`

## Why

The conformance harness states one numerics bound that the fused-LayerNorm build
fails: the teacher-forced decoder forward and the one-position incremental forward
agree at every observed layer within one F16 ulp at magnitude 1 — an absolute
per-element difference of at most 2^-10. On 2026-12-07 the numerics guard ran every
conformance oracle on the build carrying the fused LayerNorm kernel (autotune off,
the release `whisper-conform` binary, each oracle alone on the GPU under the crate's
documented invocation). One oracle failed: `decoder-cache-identity`, at one element
of 17,920 at the last observed block (block 3), by twice the bound — a per-element
absolute difference of 0.001953125 = 2·2^-10. Every other oracle passed; the fused
kernel agreed with the composed path it replaces on zero differing elements over
three shapes; and the oracle's two bitwise controls — the poisoned cache against the
clean one, and the first step against a one-position query — passed.

The comparison that grounds this change is of the failed run's recorded per-layer
arrays against the previous build's run of the same oracle (burn's composed
LayerNorm, 2026-12-05, same fixture, same device). Both builds start bitwise equal at
the embedding, in both modes. At the first three blocks the worst element is the same
element with the same values in both builds (block 0: position 0, element 343; blocks
1 and 2: position 0, element 496), and the counts of differing elements agree closely
(the largest relative gap is 0.70 % at block 2). At the last block both builds' worst
element differs by four F16 ulps of its own magnitude: the composed build's worst
element sits at magnitude 0.2056 (absolute 0.00048828125, half the bound, passes), the
fused build's at magnitude 0.7051 (absolute 0.001953125, twice the bound, fails). The
composed build sat at exactly the bound (ratio 1.0) at three of its four blocks — no
margin. The bound is absolute, so its verdict turns on the magnitude of the element
that carries the tail of a distribution the two builds share.

The bound's history: the original §6.3 oracle was bitwise equality between the batched
and incremental forwards. It failed from rounding noise (decoder conformance,
2026-12-04), with the cache exonerated by its two controls — the divergence is a
function of the query row count, the 14-row batched forward and the 1-row incremental
step selecting different GEMM configurations. The oracle was restated (2026-12-04) to
the absolute one-ulp regression bound. That restatement set the bound at the reference
realization's maximum: the composed build met it exactly at three of four blocks. A
kernel whose F32 reduction tree differs is a new realization of the same rounding
noise, and it landed the last block's tail on a larger-magnitude element, where the
absolute bound reads twice itself while both builds' distributions match. A regression
guard set at the noise's maximum has no margin for the next equally valid rounding.

## What Changes

- `conformance-harness`: the one requirement "Batched and incremental forwards agree
  within one F16 ulp at magnitude 1 at every observed layer" is restated at four F16
  ulps at magnitude 1 — an absolute per-element difference of at most 2^-8 — the value
  authorized for this restatement. The requirement is renamed by the bound it states
  (REMOVED under its present heading, ADDED under the new one). The absolute form
  stays: the bound MUST NOT be keyed to each element's own magnitude. The never-gated
  final-LayerNorm difference, the reported first divergence and the local-ulp
  diagnostic carry forward.
- `conformance-harness`: what the oracle reports for the bound. The per-layer pass
  field `layer_within_one_ulp` names a bound that is no longer the bound; it becomes
  `layer_within_bound`. The ratio fields `layer_max_ulp_ratio` and `max_ulp_ratio`
  stay the ratio to 2^-10 (one F16 ulp at magnitude 1), so the landed figures remain
  comparable; the pass number becomes 4. The bound function is renamed with its bound
  and carries unit tests (none exist for it today).
- The implementation stage writes a dated section of
  `crates/colcheia-whisper/results/conformance.md`, heading `## Fused LayerNorm
  numerics (<the date>)`, carrying the first run and its failure under the former
  bound, the restatement, the passing run under the restated bound on the final build,
  the wrong cache's measured signature, every other oracle's figures beside the landed
  ones, the decline counts as the summaries carry them, the wall times with their
  profile, and the conditions and deviations. The dated sections already in the record
  stay byte-identical: they describe their own builds.

## Impact

- The oracle: `crates/colcheia-whisper/src/bin/conform.rs` — the bound function
  (`within_one_f16_ulp`), its call in `decoder_cache_identity`, the summary fields and
  the doc comments that state the bound's reason. The bound function gains unit tests.
- The record: a new dated section of `crates/colcheia-whisper/results/conformance.md`;
  every existing dated section byte-identical.
- The requirement: `openspec/specs/conformance-harness/spec.md`, through this change's
  delta and its archive. The two bitwise controls beside the restated requirement —
  cache-length invariance under the poison protocol and the first-step one-position
  query — stay byte-identical; one more requirement is MODIFIED, its cross-reference
  only.
- The sibling change `decoder-step-fewer-launches` names the former one-ulp bound in
  its numerics-guard task and its design's numerics contract. The implementation stage
  amends both to cite the restated requirement and ticks its numerics-guard item by the
  same passing run, so the two active changes do not contradict. The lane's close-out
  archives both changes; this change is not archived here.

## Non-goals

- The fused LayerNorm kernel: its arithmetic, its reduction grouping and its device
  test are not touched. The kernel agreed with the composed path on zero differing
  elements over three shapes; this change restates the bound, not the kernel.
- Every other bound: the teacher-forced and incremental logits rules, the greedy
  transcript identity, the batch-invariance rule, the encoder golden and frontend
  figures stand as landed.
- The bitwise controls: cache-length invariance under the poison protocol and the
  first-step one-position query stay byte-identical and bitwise.
- The local-ulp form: a per-element bound keyed to each element's own magnitude is not
  adopted; the measured diagnostic shows it does not hold on this data, and the
  absolute form stays.
