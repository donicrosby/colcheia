# Tasks

Every box is open; nothing is built under this change. Tasks run in order, each
gated on the one before it; the two stages land one commit each, and the
close-out archives the change through the CLI. Every gate is a host command
that fails on `main` before the work lands — no gate is a device run or a
number; a record item's gate names the text the record must carry. The device
runs the task bodies name follow the crate README's documented invocation,
autotune off, alone on the GPU, under the memory probe.

## Stage 1 — the module, the manifest and the call sites

- [x] Add the cubek dependency to `crates/colcheia-whisper/Cargo.toml`:
  `cubek = { git = "https://github.com/tracel-ai/cubek", rev =
  "736edc96064e5a5e8ac3cd19d47dd41dfef842dd", default-features = false,
  features = ["attention", "attention-tiled", "matmul", "std", "stdlib"] }` —
  the revision burn's own workspace resolves, the feature names read at the
  facade's manifest at the pin. At the landing, read back
  `cargo tree --locked --no-default-features -e features -i cubek --depth 0 -f
  '{p} [{f}]'` and the burn-cubecl list: one cubek package, the resolved
  features the union with burn-cubecl's, no autotune feature on the measured
  path, no fusion crate; record the readback in this change's design. Gate:
  `git grep -n 'cubek' HEAD -- crates/colcheia-whisper/Cargo.toml` prints the
  dependency line.

- [x] Implement `crates/colcheia-whisper/src/attention_direct.rs` and register
  it in `src/lib.rs`: the entry mirrors burn's public attention signature
  `(query, key, value, mask, attn_bias, cache, options)`; a served-check
  declines any mask, bias, cache or softcap and a visibility burn's tile path
  cannot state; the attempt downcasts to the CubeCL primitive, builds
  `AttentionTuneInputs::new` with the u32 counts tensor from the key tensor's
  own sequence dimension (`PlainTensor::of_u32s`, batch entries), selects with
  `AttentionOpStrategy::Heuristic(AttentionKernelHeuristic::Tile)`,
  `QueryPositions::of(seq_q)`, `KvKind::Float` and a measured callback that
  returns a declining plan (never `unreachable!()`), launches
  `AttentionCall::Float` through `Plan::launch`, and views the output
  `[b, q, h, dv]` as `[b, h, q, dv]` by the metadata swap without a copy; the
  scale and visibility mirror burn's tile path (`Some(scale)` →
  `ScoreScale::Custom`, `None` → `ScoreScale::standard(head_dim)`;
  `BottomRight` → `QueryPlacement::Last`). Every decline increments a
  process-wide `AtomicU64` and runs `burn::tensor::module::attention` with all
  arguments unchanged; `decline_count()` exposes the count; no shape, batch or
  sequence literal anywhere in the module. Gate:
  `git cat-file -e HEAD:crates/colcheia-whisper/src/attention_direct.rs`.

- [x] Move both call sites to the module:
  `crates/colcheia-whisper/src/encoder/block.rs` and
  `crates/colcheia-whisper/src/decoder/attention.rs` call
  `crate::attention_direct`'s entry with the same tensors and options they pass
  today (the encoder unmasked at the standard scale; the decoder pre-scaled
  query, `scale: Some(1.0)`, the causal flag, `BottomRight`); the projections,
  the head layout, the cache write-and-advance and the output merge are
  untouched; the crate's `autotune` feature keeps forwarding to `burn/autotune`
  and no longer decides the attention path. Gate:
  `git grep -q attention_direct HEAD -- crates/colcheia-whisper/src/lib.rs &&
  git grep -q attention_direct HEAD -- crates/colcheia-whisper/src/encoder/block.rs &&
  git grep -q attention_direct HEAD -- crates/colcheia-whisper/src/decoder/attention.rs`.

- [x] Add the host decline tests in
  `crates/colcheia-whisper/tests/attention_direct.rs`, on the host `flex`
  backend, run with `--test-threads=1`: an injected attempt returning `Err`
  (the entry takes the attempt as a parameter), an attention bias the
  served-check declines, and the real attempt on a non-CubeCL backend
  (`BackendMismatch`); each asserts the output equals
  `burn::tensor::module::attention` on the same inputs, the process-wide count
  incremented by exactly one (a before/after difference), and no panic. Gate:
  `git grep -n 'fn decline_runs_burn_attention_and_counts' HEAD --
  crates/colcheia-whisper/tests/attention_direct.rs && cargo test --locked -p
  colcheia-whisper --no-default-features --test attention_direct --
  --test-threads=1` passes.

- [x] Carry the decline count and the attention path in the harnesses: every
  `whisper-conform` sub-test summary carries `decline_count()` read at summary
  time (the `Json` builder); `whisper-rtf`'s `Summary` carries the count and the
  attention path beside `candidate_build`, each decode sample carries the
  count's difference across the repetition, and the runner excludes a
  nonzero-decline repetition from the routine's min and median, recording it
  with its count; unit tests pin the new summary fields. Gate:
  `git grep -n -i 'decline' HEAD -- crates/colcheia-whisper/src/bin/conform.rs
  crates/colcheia-whisper/src/bin/rtf.rs` prints the new fields.

- [x] Update the crate README's build-feature sentences: the attention call
  launches the fused routine directly on every build; `--no-default-features`
  still disables the tuner for the other ops and remains the measured build;
  the invocation itself is unchanged. Gate:
  `git grep -n 'launches the fused routine directly' HEAD --
  crates/colcheia-whisper/README.md` prints the new sentence.

## Stage 2 — conformance, re-measurement and the records

- [ ] Run the engine's full conformance suite on the direct-launch build in one
  session under the crate README's documented invocation: every sub-test the
  README names, autotune off, alone on the GPU, under the memory probe, the
  release-built harness where the README names it. Require: the encoder golden
  ratio inside the 2× line and below the fallback build's recorded 1.0492; the
  transcript identity (444 tokens, the record's sha256); the poison protocol
  and the one-position query bitwise; the batched-against-incremental bound as
  it stands — a bound that fails is recorded with its per-layer trace and left
  standing, no tolerance widened. Record a `## Direct-launch attention`
  section in `crates/colcheia-whisper/results/conformance.md`: the build name
  and attention path, the decline count, the measured golden ratio beside the
  fallback's, every sub-test's result, the run table (sub-test, time, memory
  peak), the config sha256 and the co-tenant state. Gate:
  `git grep -n '^## Direct-launch attention' HEAD --
  crates/colcheia-whisper/results/conformance.md` prints the section.

- [ ] Re-measure the encoder line and the decoder line under the engine's own
  protocol: ten warm-ups, five timed repetitions interleaved with the
  same-session CTranslate2 baseline, the quiet window, co-tenant snapshots
  before and after every repetition, the memory watchdogs, the release build,
  autotune off, the encoder line at batch 1 and batch 16, the decoder line at
  batch 1. Every timed repetition records its decline count and
  it is zero; the routine's figures come only from zero-decline repetitions.
  Record a `## Direct-launch attention` section in
  `crates/colcheia-whisper/results/rtf.md`: the build name and attention path,
  min and median per arm, every repetition with its decline count, the
  per-step mean, the same-session ratio and the decision rule applied to it,
  the co-tenant ranges and the memory peaks. Gate:
  `git grep -n '^## Direct-launch attention' HEAD --
  crates/colcheia-whisper/results/rtf.md` prints the section.

- [ ] Count the launches per step with the routine in place: one production
  decode observed through the runtime's execution observer
  (`burn::cubecl::logging`, `ExecutionKind::Kernel`) after the warm-up and
  outside the timed reps; record the total dispatches over the prefix-prefill
  plus generated forwards and the per-forward mean beside the fallback's
  169 877 / 380.0, the per-launch cost labelled arithmetic. Record a
  `### Launch accounting with the direct launch` subsection in
  `crates/colcheia-whisper/results/rtf.md`. Gate:
  `git grep -n '^### Launch accounting with the direct launch' HEAD --
  crates/colcheia-whisper/results/rtf.md` prints the subsection.

## Close-out

- [ ] Tick every box whose gate holds, run `scripts/openspec-validate.sh` and
  the commit-time checks (`uvx --from pre-commit pre-commit run --all-files`),
  then `tools/check-public-surface.sh repo main` over the landed range; archive
  through the CLI (`npx -y @fission-ai/openspec@2.2.0 archive
  attention-direct-launch --yes`, never `--skip-specs`), run
  `openspec validate --specs --strict` and replace any auto-created Purpose
  placeholder with the capability's real prose, and commit the archive and the
  main specs. Gate:
  `git ls-tree --name-only HEAD openspec/changes/archive/ | grep -q
  attention-direct-launch && bash scripts/openspec-validate.sh` prints
  `openspec: OK`.
