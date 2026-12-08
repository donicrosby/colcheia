# Tasks

The implementation follows the design's cut list: the fused LayerNorm kernel and its decline path, the thirteen call sites, the attention-counts hoist, then the device numerics guard and the record. The cache-identity oracle now uses the restated four-F16-ulp-at-magnitude-1 bound, with ratios remaining relative to 2^-10. Tasks run in order, each gated on the one before it. Every `Gate:` is a host command that fails on `main` today — a `git grep` for what must exist; none is a device run or a number. The device runs (the numerics guard, the record) are items whose proof is a raw file and a summary; their gate names the text the record must carry. The first device run of the new kernel code waits for the authorized, witnessed window the design names.

## The fused LayerNorm kernel and its decline path

- [x] Write `crates/colcheia-whisper/src/layernorm_direct.rs`: a `#[cube(launch)]` kernel
  computing the composed path's two-pass arithmetic (mean over the last dimension,
  centered variance, epsilon, sqrt, divide, gamma, beta) in F32 from F16 input, gamma and
  beta, writing F16, one cube a row; the launch bridge (`try_into_primitive` →
  `TensorHandle::empty` → the generated launcher on the client → `CubeTensor::new` →
  `from_primitive`); an injectable `layernorm_with_attempt`; a process-wide `decline_count()`;
  a `LAYERNORM_PATH` constant. The extent is the module's gamma dimension and the epsilon
  is the engine's constant `LAYER_NORM_EPSILON` (the module's own epsilon is not readable
  at the pinned revision), both comptime, the row count from the input metadata; no shape,
  vendor or runtime literal. Gate:
  `git grep -n 'pub fn layernorm_with_attempt' -- crates/colcheia-whisper/src` finds it.

- [x] Add the host decline tests `crates/colcheia-whisper/tests/layernorm_direct.rs`: a
  forced decline (an attempt returning `Err`, or a non-CubeBackend tensor on the host `flex`
  backend) runs burn's composed LayerNorm for that call, the process-wide count steps by
  exactly one, and the call returns without panicking; serialized on a lock, run with
  `--test-threads=1`. The test fails once with the fallback removed and once with the count's
  step removed. Gate:
  `git grep -n 'fn decline_runs_composed_layernorm_and_counts' -- crates/colcheia-whisper/tests`
  finds it.

## The call sites

- [x] Dispatch all thirteen LayerNorm call sites (`src/decoder/block.rs:56,63,73` across the
  blocks, `src/decoder.rs:143`) to `layernorm_direct::layernorm(input, &module)`, reading the
  module's gamma and beta and the engine's epsilon and declining to `module.forward(input)`.
  Every decoder LayerNorm is built through the engine's constructor with
  `LAYER_NORM_EPSILON`, so the fused path and the decline path share one epsilon by
  construction and `LayerNormConfig` is named nowhere in the decoder's files. The burn
  LayerNorm modules stay the parameter holders, so the module tree and its state paths are
  unchanged and `decoder_state_paths_match_every_checkpoint_key_once` stays green. Gates, one
  per file: `git grep -n 'layernorm_direct::layernorm' -- crates/colcheia-whisper/src/decoder/block.rs`
  prints three lines, and the same command on `crates/colcheia-whisper/src/decoder.rs` prints
  one.

## The attention-counts hoist

- [x] Hoist the direct attention's counts tensors in `src/attention_direct.rs`: a value-keyed
  memo (device, batch, seq_kv) with a bounded least-recently-used cap, holding the device
  handle and cloning it per call; cross-attention counts built once per decode, self-attention
  counts once per cache length and shared across the block loop; a miss rebuilds via
  `of_u32s` exactly as today. The reused tensor carries byte-identical little-endian u32
  lengths and the routine reads the same filled window. The greedy loop's structure and the
  KV cache are untouched. Gate:
  `git grep -n 'struct CountsMemo' -- crates/colcheia-whisper/src/attention_direct.rs` finds it.

- [x] Prove the hoist in two parts. The memo's logic is proven by host tests with an injected
  builder that counts its calls: the same key returns the same value without a rebuild, another
  key rebuilds, a capped memo evicts its least-recently-used entry, and concurrent callers on one
  key build once. The byte identity needs a CubeCL client, which exists only with the device:
  `hoisted_counts_are_byte_identical`, an ignored device test the numerics guard runs, asserts
  the reused counts tensor's bytes equal `PlainTensor::of_u32s`'s output for the same (batch,
  seq_kv) and that a memo miss rebuilds byte-identically. Gate:
  `git grep -n 'fn hoisted_counts_are_byte_identical' -- crates/colcheia-whisper/tests` finds it.

## The numerics guard on the device

- [x] Re-run every conformance oracle on the fused-kernel build, each alone under the crate
  README's documented invocation with autotune off, a co-tenant snapshot before and after, and
  the memory probe: `decoder-golden`, `decoder-golden-incremental`, `decoder-cache-identity`,
  `decoder-greedy`, `decoder-batch-invariance` and the encoder golden. Require the landed
  bounds — the logits rules at every percentile, the cache controls bitwise, the batched bound
  at four F16 ulps at magnitude 1, the 444-token transcript identity, the encoder figures
  untouched. A bound that fails is recorded with its per-layer trace and left standing; no
  tolerance is widened. Proof: the raw summaries and candidate tensors under `results/raw/`
  and a dated subsection of `results/conformance.md`. The first device run of the kernel waits
  for the authorized, witnessed window. Gate:
  `git grep -n 'Fused LayerNorm numerics' -- crates/colcheia-whisper/results/conformance.md`
  finds the record's subsection.

## The record on the device

- [ ] Measure the decoder line interleaved with the CTranslate2 greedy baseline in one session
  under the landed protocol: ten warm-ups and five timed repetitions with min and median, a
  co-tenant snapshot before and after every repetition, the quiet window awaited, the memory
  watchdogs, the encoder and decoder timed apart inside one repetition, the launches a step
  counted through the execution observer outside the timed reps, the per-step upload count
  from a trace beside it, the step time's warm conditions named, every summary naming its
  build, attention path and LayerNorm path and carrying both decline counts, zero-decline
  repetitions, a dated subsection, and the verdict stated as measured. Proof: the raw JSONL
  and a dated subsection of `results/rtf.md`. Gate:
  `git grep -n 'Decoder line with the fused LayerNorm' -- crates/colcheia-whisper/results/rtf.md`
  finds the record's subsection.

## Close-out

- [ ] Run `scripts/openspec-validate.sh` (it prints `openspec: OK`), the commit-time checks
  (`uvx --from pre-commit pre-commit run --all-files`) and `tools/check-public-surface.sh repo`
  over the range; then archive the change through the CLI
  (`openspec archive decoder-step-fewer-launches --yes`) and run
  `openspec validate --specs --strict` on the merged main specs. Gate:
  `git grep -n 'decoder-step-fewer-launches' -- openspec/changes/archive` finds the archived
  change.
