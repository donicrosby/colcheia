# Shared engine executor: tasks

A proof line in a delta spec carries `(planned; not built)` until the task
that builds the proof clears the marker in that task's own commit. The
first stage runs now and touches nothing the transcription endpoint change
is editing; the second stage is gated on that change's landing, and each of
its tasks opens with the entry gate that names the fact it waits on — when
the entry gate fails, the task does not run.

No test in any crate asserts a dependency's feature set, version,
dependency tree, cache layout, internal paths or request headers — those
facts stay a record in the design's dependency decision, read at the tag,
never a test; the resolution's proofs run against the fake loader behind
the executor's trait.

## Stage 1 — runs now

- [x] 1. Scaffold the `colcheia-executor` crate and move the startup device
      factory in verbatim: the probe order across the compiled-in
      accelerator runtimes in the framework's declared order, the typed
      absence naming every probed runtime, never a CPU fallback, never a
      panic, and the factory's two host tests
      (`probe_list_holds_only_accelerator_runtimes`,
      `device_absence_is_a_typed_error`); the server's `device.rs` becomes
      a re-export of the executor's factory; the crate joins the workspace
      and its documentation records which runtimes are measured for the
      served line and which are not measured, excluding none. No behavior
      change.
  Gate: `cargo build --workspace && cargo test -p colcheia-executor && cargo test -p colcheia-audio-server && cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings` green on the host.
  Landed; the commit the task names, by
  `git log --format='%h %s' --grep 'add shared engine executor crate'`:
  117016a feat(executor): add shared engine executor crate

- [x] 2. Put loading behind the executor: define the architecture trait —
      the five responsibilities the design's trait surface fixes, its
      methods answering with the executor's typed errors (the design's
      error decision) — and the registry keyed on the architecture id;
      implement the trait in the server crate over the Whisper loaders and
      register the Whisper architecture; the executor's engine startup
      owns the configure, load, allocate order so no caller can violate
      the dtype lock; the engine binaries keep calling the model crate
      directly.
  Gate: `cargo test -p colcheia-whisper` green on the host with the header and checkpoint-count assertions unchanged — the real-checkpoint tests' unset case stops being a skip and becomes a resolve from the shared model home in task 3; this task's gate fetches nothing; a host test in `crates/colcheia-audio-server` loads the committed fixture checkpoint through the registry and asserts the configure-before-load order; `cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings`.
  Landed; the commits the task names, by
  `git log --format='%h %s' --grep 'architecture registry with typed entries'`
  and `git log --format='%h %s' --grep 'start the engine through the executor registry'`:
  aa27e9f feat(executor): add architecture registry with typed entries and refusals
  bb224e4 feat(server): start the engine through the executor registry

- [ ] 3. Build checkpoint resolution into the executor: a `checkpoints`
      module owning the shared model home — the precedence the
      `checkpoint-resolution` delta names once, decided as a pure function
      over an injectable environment snapshot — the design's loader
      trait behind the crate's typed errors, with loaders registered by
      name in the design's registry — the configuration selects one, the
      first registered serving by default — and the hub-backed loader of
      the design's dependency decision registered first, and
      the resolve the delta fixes: startup settles the revision, consults
      the home, and fetches only what is absent; the host-test paths take
      the same resolve. The executor's engine startup
      becomes resolve → configure → load → allocate; the registry entry
      gains the typed checkpoint source — an enum with a
      `Remote { reference, revision }` variant (the remote reference and
      the files the architecture's loader reads, revision latest by
      default) and a `Local { path }` variant — keyed by an open
      `ArchitectureId`; the user's
      configuration carries the model input, a remote reference or a local
      path with the engine type, and the optional pin, a full commit sha or
      a tag name, exactly as given, and anything else is a typed startup
      refusal; the Whisper crate publishes its source
      constants — the remote reference, the loader's files — and gains
      the executor as a dev-dependency; the
      checkpoint environment constant and its readers go: the server's
      `Config` removes the checkpoint directory and `MissingCheckpoint` and
      gains the `MODEL_HOME` model-home setting beside the model input — a
      remote reference or a local path — and the engine type that names
      the registered architecture, the endpoint test resolves
      from the home — a cold home on the test host fetches once — and the
      real-checkpoint host tests in both crates resolve from the home
      through the same resolve, never skipping for want of a checkpoint;
      the whisper crate's README describes the two inputs — a remote
      reference or a local path, with the engine type — and the home. The landed
      proofs naming the removed variable ride this commit as MODIFIED
      blocks: `specs/whisper-checkpoint-loader/spec.md` carries every
      requirement whose text or proofs name it, and the
      `specs/model-configuration/spec.md` delta's MODIFIED block carries
      the header-cross-check proof, each reworded to the resolve-from-home
      invocation this task's rewrite actually runs. Every resolution test runs against
      a fake loader implementing the executor's trait — never a real
      remote source, and no resolution test touches a network: the fetch
      byte-identical, the cache hit (a second
      resolve on a pinned source makes zero requests; on an unpinned one,
      the head request and no fetch), the interrupted download (nothing
      under the served path; the next resolve replaces the partial and
      completes), two concurrent fetches leaving one valid home, the
      offline refusal in both arms — a connection the fake loader
      refuses and a transfer that never completes within the executor's
      deadline — the unresolved head with a snapshot present served with
      one log line naming the revision
      (`an_unreachable_head_with_a_snapshot_present_serves_it`), the
      unpinned head resolution (`an_unpinned_source_resolves_the_head`)
      and the pin's request-free load
      (`the_registered_source_pins_a_commit_sha_and_the_loaders_files`),
      and the unknown-revision refusal naming the
      source, the revision and the home, the corrupt-bytes load
      refusal, the unsafe-home refusals — a planted tree under a
      world-writable, repository-internal or symlinked home never loaded
      (`an_unsafe_home_is_refused_and_a_planted_tree_never_loads`) — and
      the credential absent from every error text and log line, the second
      registered loader serving a remote source
      (`a_second_registered_loader_serves_a_remote_source`), the
      first-registered default
      (`the_first_registered_loader_is_the_default`) and a configuration
      naming an unregistered loader refusing before any fetch
      (`a_configuration_naming_an_unregistered_loader_refuses_before_any_fetch`).
      The delta's remaining
      proofs ride the same suite: the home tree laid by the hub's tooling
      served
      without a request
      (`a_home_tree_laid_by_hub_tooling_is_served_without_a_request`), a
      second architecture sharing the one home
      (`two_architectures_share_one_home_tree`) and no endpoint traffic
      after the startup returns
      (`no_endpoint_traffic_after_start_returns`), plus the one
      trait-contract integration test against a loopback endpoint the test
      itself starts (`the_hub_backed_loader_lands_the_declared_files`),
      which drives the real hub-backed loader and asserts the trait's
      contract only.
      Clear the `(planned; not built)` markers of the proofs this task
      builds in `specs/checkpoint-resolution/spec.md`,
      `specs/whisper-checkpoint-loader/spec.md` and the MODIFIED block of
      `specs/model-configuration/spec.md` in this commit.
  Gate: `cargo test -p colcheia-executor && cargo test -p colcheia-whisper && cargo test -p colcheia-audio-server` green on the host, including the fake-loader suite — the byte-identical fetch and the cold-home fetch-then-load, the cache hit, the interrupted-download replacement, the concurrent fetches, the unsafe-home refusals, the offline refusal in both arms (a refused connection and a transfer that never completes within the deadline) naming the source, the revision and the home, the second registered loader serving a remote source and the
      first-registered default, a configuration naming an unregistered
      loader refusing before any fetch, and the unresolved head with a
      snapshot present served with one log line naming the revision — with
      no test reaching a network endpoint at all except the one
      trait-contract integration test, on the loopback endpoint it starts
      itself, and no test asserting a dependency's feature set, version,
      dependency tree, cache layout, internal paths or request headers;
      `cargo build --workspace && cargo fmt --check && cargo clippy
      --workspace --all-targets -- -D warnings`; `git grep -n 'planned; not
      built' -- openspec/changes/engine-executor/specs/checkpoint-resolution/spec.md
      openspec/changes/engine-executor/specs/whisper-checkpoint-loader/spec.md`
      prints nothing.

      Progress — the executor crate's part of this task is built: the
      `checkpoints` module (the model home as a pure function over an
      injected variable map, the loader trait behind the crate's typed
      errors, the name-keyed registry with the hub-backed loader
      registered first, `hf-hub` at 1.0.0 with `blocking` and
      `rustls-tls` through the workspace dependency table, the dependency
      recorded in the crate README) and the startup resolve-before-load
      order. Proof: `cargo test -p colcheia-executor` green, including the
      resolution suite — the home precedence over injected variables, the
      local missing-file refusal before any request, the absent-only fetch
      against the loopback hub with the server's request count, the laid
      home tree served with zero requests, the tag and the full sha
      settling to the same tree the hub's tooling lays, the unknown-tag
      typed refusal naming the source, the revision and the home, the
      first-registered default, the unregistered-name refusal, and the
      startup resolve-through-the-named-loader order against a fake
      loader. Remaining under this task: the architecture's published
      source constants and the whisper crate's resolve, the serving
      configuration's model input and loader selection, the unsafe-home
      refusals, the resolve deadline, the unresolved-head fallback, and
      the `(planned; not built)` marker sweep.

- [x] 4. Allocate one cache slot at startup and add the decode trait's cache-taking method.
      cache-taking method: the Whisper crate gains a decode trait whose
      method takes an externally allocated cache slot as a parameter, its
      setup — the forced prefix, the request validation and the cache
      binding — written once in the implementation, the method answering
      with the model crate's typed error (the design's error decision);
      the existing free decode functions stay exactly as they are, and
      `beam_decode` is untouched; the executor's engine startup allocates
      one slot through the architecture trait and resets it between
      requests (committed length zero, unfilled positions re-filled); add
      the host tests
      `startup_allocates_the_slot_from_the_checkpoint_config` (server
      crate) and `reset_slot_decodes_identically_to_a_fresh_cache`
      (Whisper crate — the trait method on a reset slot bitwise-equal to
      the same decode on a fresh cache), and clear the `(planned; not
      built)` markers of the proofs this task builds in
      `specs/model-configuration/spec.md` in this commit.
  Gate: `cargo test -p colcheia-whisper && cargo test -p colcheia-audio-server` green on the host, including the existing `cache_controls_hold_at_a_beam_batch_on_the_host_backend`; a device session under the measurement protocol (the invocation the crate README's GPU section documents) records the `CacheStart`→`CacheReady` gap of a second decode on the slot against a fresh allocation, in the timing record under `crates/colcheia-whisper/results/` — measured, never backfilled; `git grep -n 'planned; not built' -- openspec/changes/engine-executor/specs/model-configuration/spec.md` prints nothing.

## Stage 2 — gated on the transcription endpoint change's landing

- [ ] 5. Wire the server's startup and warm-up: `main` runs configuration —
      its flags mirror the environment variables (clap derive) — and the
      engine startup resolves the checkpoint, selects the device,
      loads through the registry, allocates one cache slot and warms
      every served shape — the encoder at each served window length, one
      decoder step, the front-end — with one structured log line per shape
      carrying its duration and metadata only, `router(engine)`, bind, in
      that order with the bind last; `Config` gains the warm-up skip field,
      default on; the served greedy path calls the decode trait's
      cache-taking method on the executor-owned slot — the existing free
      functions stay exactly as they are, their refactor a later, separate
      change; add the host tests `bind_follows_warm_up`,
      `failed_warm_up_refuses_to_serve`, `warm_up_logs_one_line_per_shape`
      and `warm_up_flag_defaults_on_and_skips`.
  Entry gate: `git show main:crates/colcheia-audio-server/src/lib.rs | grep -q 'pub trait Transcriber'` — the engine seam has landed; the file's existence alone is not the condition, it is already on main without the trait.
  Gate: `cargo test -p colcheia-audio-server` green on the host, including the endpoint host tests; `cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings`; the free decode functions stay exactly as they are — this task's diff in `crates/colcheia-whisper/src/decoder/generate.rs` is empty.
  Landed under this task so far; the cache-slot allocation and its host
  tests, by `git log --format='%h %s' --grep 'allocate one cache slot'`:
  3b4b5d3 feat(executor): allocate one cache slot per engine and reset it between requests
  the reset-span host test, by `git log --format='%h %s' --grep 'cache slot' -- crates`:
  cc67c2e test(executor): record the cache slot's reset span against a fresh allocation
  and the startup slot test named in the scenario, by
  `git log --format='%h %s' -S startup_allocates_the_slot_from_the_checkpoint_config -- crates`:
  297c3e4 refactor(server): refuse the pin at the executor's resolve
  The warm-up and its one-line-per-shape log, the warm-up skip field and the
  warm-up host tests remain under this task.

- [ ] 6. Add this change's `audio-serving` delta: write
      `openspec/changes/engine-executor/specs/audio-serving/spec.md` from
      the design's intended requirement text, reconciled against the folded
      main spec — the MODIFIED block carries every scenario
      `openspec/specs/audio-serving/spec.md` still has, each scenario's text
      and proof line as they stand there, amended only where the intended
      text amends (the requirement's body; the device-absence test's home,
      `crates/colcheia-executor`); the proofs the startup wiring's host
      tests already built carry no marker, and the measurement-record proof
      keeps its marker until the measurement task clears it.
  Entry gate: `test -f openspec/specs/audio-serving/spec.md` — the transcription endpoint change has archived and the capability is a main spec.
  Gate: `bash scripts/openspec-validate.sh` prints `openspec: OK`, and the pinned CLI's `validate engine-executor --strict` output contains no `would refuse` line (the pin is the gate script's `VERSION` line).

- [ ] 7. Record the startup measurement: a device session under the
      measurement protocol — startup wall with a cold against a warm
      compile cache, first against second request latency after startup,
      min and median over at least five repetitions after one warm-up,
      against the pre-refactor server measured as the baseline in the same
      session on the same GPU; the run's evidence also carries the
      first-start wall a cold model home pays — the checkpoint download —
      beside the session's warm-start figures, and that figure joins no
      document; verify a served request pays no compilation
      (the compile-cache directory gains no entry while the request is
      served); the figures and their conditions join the results records
      under `crates/colcheia-whisper/results/`, and the measurement proof's
      marker in the `audio-serving` delta is cleared in the same commit. No
      figure enters any other file. A script this task adds or edits ends
      with its justification — who runs it, on which system, and what in
      the repository needs it.
  Entry gate: task 5's engine-seam check, and `test -f openspec/changes/engine-executor/specs/audio-serving/spec.md`.
  Gate: the record's startup section committed with its figures, conditions and what is not measured; the task's diff carries figures only inside the results records; `git grep -n 'planned; not built' -- openspec/changes/engine-executor/specs/audio-serving/spec.md` prints nothing.

- [ ] 8. Update the READMEs: the root README and the server README gain the
      startup sequence — configuration, resolve, device, load, allocate,
      warm, router, bind — and the executor crate in the layout; the
      executor crate's own README says what the crate is and how to build,
      run and test it. Evergreen: no figure, no date, no digest.
  Entry gate: task 5's engine-seam check.
  Gate: the task's diff touches README files only; `uvx --from pre-commit pre-commit run --all-files` passes.

- [ ] 9. Close out: run the repository's gates at the final tip, sweep this
      change's spec files for leftover proof markers, and archive the
      change with the pinned CLI (`openspec archive engine-executor --yes`;
      the release is the one `scripts/openspec-validate.sh` names in its
      `VERSION` line), then re-run the store gate after the archive.
  Gate: `bash scripts/openspec-validate.sh` prints `openspec: OK`; `uvx --from pre-commit pre-commit run --all-files` passes; `git grep -n 'planned; not built' -- 'openspec/changes/engine-executor/*/spec.md' 'openspec/changes/engine-executor/specs/*/spec.md'` prints nothing; the CLI prints `Change 'engine-executor' archived`; `bash scripts/openspec-validate.sh` prints `openspec: OK` again after the archive.
