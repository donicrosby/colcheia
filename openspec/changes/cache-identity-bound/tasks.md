# Tasks

The implementation restates the cache-identity bound in the oracle, measures the wrong
cache's signature and the passing run on the device, writes the dated record, and ticks
the lane's numerics-guard item in the sibling change. Every box is open. Every `Gate:` is
a host command that fails on `main` today — a `git grep` for what must exist; none is a
device run or a number. The device runs (the mutation signature, the oracles, the record)
are items whose proof is a raw file and a summary; their gate names the text the record
must carry. The first device run of the mutated build waits for the authorized, witnessed
window the sibling change's design names. The archive is not an item here: the lane's
close-out card archives both changes.

## The oracle's bound, its fields and its unit tests

- [x] Restate the bound in `crates/colcheia-whisper/src/bin/conform.rs`: rename
  `within_one_f16_ulp` to `within_cache_identity_bound`, its bound constant to 2^-8 (four
  F16 ulps at magnitude 1) and its ratio unit kept at 2^-10, returning `(within 2^-8, ratio
  to 2^-10)`; rename the summary field `layer_within_one_ulp` to `layer_within_bound`, keep
  `layer_max_ulp_ratio` and `max_ulp_ratio` as the ratio to 2^-10 with the pass number 4;
  restate the `decoder_cache_identity` assertion-3 doc comment and the bound function's doc
  comment to four F16 ulps at magnitude 1, keeping the query-row-count reason, the
  never-bitwise clause and the magnitude-keyed exclusion. Add unit tests for the bound
  function (none exist on `main`): a pair differing by exactly 2^-8 passes at ratio 4, a
  pair just above 2^-8 fails, a pair differing by 2^-10 passes at ratio 1, a non-finite
  element fails with an infinite ratio. Gates, each a host command failing on `main`:
  `git grep -n 'fn within_cache_identity_bound' -- crates/colcheia-whisper/src/bin/conform.rs`
  finds it; `git grep -n 'layer_within_bound' -- crates/colcheia-whisper/src/bin/conform.rs`
  finds it; `git grep -n 'fn bound_passes_at_four_ulps_and_fails_above' -- crates/colcheia-whisper/src/bin/conform.rs`
  finds the named test.

## The device stage

- [x] Measure the wrong cache's signature on a mutated build: mutate the cache's write in
  `crates/colcheia-whisper/src/decoder/cache.rs`, run `whisper-conform decoder-cache-identity`
  alone under the crate README's documented invocation with autotune off, the memory probe
  and a co-tenant snapshot before and after, and record the per-element absolute difference
  the mutation produces at the observed layers (the design's ASSUMED ≥ 2^-4 floor is
  replaced by the measured figure). Revert the mutation (`git checkout -- crates/colcheia-whisper/src/decoder/cache.rs`)
  and prove the restored build (`git status --short` prints nothing for that file; the bound
  function and the kernel are unchanged). Nothing of the mutation is committed. Proof: the
  mutated run's raw summary and the restored tree's clean status. Gate:
  `git grep -n 'Fused LayerNorm numerics' -- crates/colcheia-whisper/results/conformance.md`
  finds the record's heading (the record carries the measured signature).
- [x] Run every conformance oracle on the final build, each alone under the crate README's
  documented invocation with autotune off, a co-tenant snapshot before and after, and the
  memory probe: `decoder-golden`, `decoder-golden-incremental`, `decoder-cache-identity`,
  `decoder-greedy`, `decoder-batch-invariance`, the encoder golden, `frontend`, `property`
  and the loader. Require the restated cache-identity bound (four F16 ulps at magnitude 1)
  and every other landed bound unchanged — the logits rules at every percentile, the cache
  controls bitwise, the 444-token transcript identity, the encoder figures. A bound that
  fails is recorded with its per-layer trace and left standing; no other tolerance is
  widened. Proof: the raw summaries and candidate tensors under `results/raw/`. Gate:
  `git grep -n 'Fused LayerNorm numerics' -- crates/colcheia-whisper/results/conformance.md`
  finds the record's heading.
- [x] Write the dated section of `crates/colcheia-whisper/results/conformance.md`, heading
  `## Fused LayerNorm numerics (<the date>)`, carrying: the first run and its failure under
  the former bound (the 2026-12-07 fused run, block-3 ratio 2, one element of 17,920); the
  restatement (four F16 ulps at magnitude 1); the passing run under the restated bound on the
  final build; the wrong cache's measured signature; every other oracle's figures beside the
  landed ones; the decline counts as the summaries carry them (the attention path and count;
  the LayerNorm decline evidence named as the device test's zero-delta assertion until the
  sibling change's record stage adds the count); the wall times with their profile (the
  release binary); the conditions and the deviations. The dated sections already in the
  record stay byte-identical. A number not measured is written as not measured, never
  backfilled. Gate:
  `git grep -n 'Fused LayerNorm numerics' -- crates/colcheia-whisper/results/conformance.md`
  finds the heading.

## The lane's numerics-guard item

- [x] Tick the numerics-guard item in `openspec/changes/decoder-step-fewer-launches/tasks.md`
  ("Re-run every conformance oracle on the fused-kernel build") by the same passing run, and
  amend its bound phrase from "one F16 ulp at magnitude 1" to cite the restated requirement
  (four F16 ulps at magnitude 1); amend the sibling design's numerics-contract line
  (`openspec/changes/decoder-step-fewer-launches/design.md`, "Batched and incremental forwards
  agreeing within one F16 ulp at magnitude 1") to the restated bound in the same pass, so the
  two active changes do not contradict. Only the bound phrase and the tick change; the
  sibling's other tasks and requirements are untouched. Gates, each a host command failing on
  `main`: `git grep -n '\[x\] Re-run every conformance oracle' -- openspec/changes/decoder-step-fewer-launches/tasks.md`
  finds the ticked item; `git grep -n 'four F16 ulps' -- openspec/changes/decoder-step-fewer-launches/tasks.md`
  finds the restated phrase; `git grep -n 'four F16 ulps' -- openspec/changes/decoder-step-fewer-launches/design.md`
  finds the restated phrase.

## The store gate and the commit-time checks

- [x] Run `scripts/openspec-validate.sh` (it prints `openspec: OK`), the commit-time checks
  (`uvx --from pre-commit pre-commit run --all-files`) and `tools/check-public-surface.sh repo main`
  over the range. The change stays ACTIVE: the lane's close-out card archives both changes
  through the CLI, not this stage. Gate:
  `git grep -n 'Fused LayerNorm numerics' -- crates/colcheia-whisper/results/conformance.md`
  finds the heading (the implementation's record exists, so the hygiene pass runs on a landed
  implementation).
