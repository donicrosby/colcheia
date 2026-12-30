# Shared engine executor: design

## Facts

Repository facts were read at main
`ff0fc09f296634ac2cefacbb3832cc6e8ef479a1`; framework claims cite the
pinned commits (burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`, cubecl
`1f933c32852973c052e2eac3ae08eb62235aa725`). The pins live in the crate
manifests and the lockfile, not in the workspace root `Cargo.toml`, which
carries only the member list: each crate that depends on the framework
carries the burn revision as a git `rev` dependency in its own manifest,
and `Cargo.lock` resolves the cubecl revision through the pinned
frameworks' own dependencies (VERIFIED: `git grep -l
'b4c723732f2819c5952df1a54b9f587b6a3e477a' -- '*.toml'` prints the crate
manifests and not the root, and `git grep -c
'1f933c32852973c052e2eac3ae08eb62235aa725' -- Cargo.lock` counts its
entries in the lock).

- Startup today (VERIFIED, `crates/colcheia-audio-server/src/main.rs`):
  the startup settles the configuration from the environment, selects the
  device, configures its float dtype for the checkpoint, then binds the
  listener and serves an empty router. No engine exists when the port
  binds. The transcription endpoint change adds the engine seam — a
  `Transcriber` trait and `router(engine: Arc<dyn Transcriber>)` in the
  server's `src/lib.rs`; at this writing `src/lib.rs` is on main with the
  HTTP boundary but without the trait, and the gated stage's condition is
  the trait's presence on main.
- Device selection (VERIFIED, `crates/colcheia-audio-server/src/device.rs`):
  `first_present_device` probes the compiled-in accelerator runtimes at
  index 0 in the framework's declared order (the `LINKED` order in cubecl's
  `crates/cubecl/src/device.rs` at the pin), answers a typed absence naming
  every probed runtime, never falls back to the portable CPU runtime, and
  never panics — the indexed constructors answer `NotLinked` or
  `NoSuchDevice` as errors rather than a device that fails at first call.
- Dtype lock (VERIFIED, `crates/colcheia-whisper/src/loader.rs` and burn at
  the pin, `crates/burn-tensor/src/device.rs`, `configure`): a device's
  default data types lock on its first tensor operation or first
  `configure`; a later change is refused with `AlreadyInitialized`. The
  checkpoint configuration call must run before any tensor is created, and
  the decoder's attention cache is allocated in the device's configured
  dtype.
- The loaders (VERIFIED, `crates/colcheia-whisper/src/loader.rs` and
  `loader/decoder.rs`): the safetensors header is cross-checked against the
  configuration record before any tensor moves; applied, missing and unused
  counts are asserted against the layer arithmetic; key remapping rides the
  store. This is model-specific code and stays in the model crate.
- Per-request cache construction (VERIFIED,
  `crates/colcheia-whisper/src/decoder/generate.rs`, lines 62, 133 and
  278): the three greedy decode entries each construct
  `KVCache::new(1, &device, &config.model)` per call — the full window's
  buffers allocated zero-filled, then dropped when the decode ends.
  `beam_decode` (line 754) constructs its own cache at beam width; the beam
  entry is not the served path and is untouched by this change.
- Cache layout (VERIFIED, `crates/colcheia-whisper/src/decoder/cache.rs`):
  `KVCache::new` allocates zero-filled self-attention buffers at the
  checkpoint's `max_target_positions` capacity in the device's configured
  float dtype; `fill_unfilled_self_slots` overwrites every slot at or past
  the committed length; there is no reset method today. In-place write
  aliasing on the HIP backend is ASSUMED (the module's own marking, guarded
  by the conformance harness's `decoder_cache_identity` mode, which
  compares logits bitwise).
- Compile cache (VERIFIED, `crates/colcheia-whisper/burn.toml`): the CubeCL
  compile cache is on with a global cache directory. A cold-cache process
  pays every shape's compilation on first use; a warm cache directory
  spares a restart the recompilation.
- The served-models constant (VERIFIED,
  `crates/colcheia-audio-server/src/models.rs`): one hard-coded constant
  feeds the `/v1/models` list and the transcription request's model
  validation; the checkpoint path is already read from the environment by
  the server's `Config` (a checkpoint environment variable).
- Checkpoint provenance today (VERIFIED,
  `crates/colcheia-audio-server/src/config.rs` and the test helpers of both
  crates): the loaders take a directory; the server's `Config` reads it
  from that variable and refuses startup with `MissingCheckpoint` when it
  is unset; the host tests that need the real checkpoint print a reason and
  pass without asserting when it is unset. No code path fetches a
  checkpoint.
- A second model crate (VERIFIED,
  `crates/colcheia-voice-activity/src/loader/safetensors.rs`): the
  voice-activity model has its own loader and stays its own in this change;
  the registry shape must admit it later without an executor edit.
- The engine seam's shape (VERIFIED at authoring against the transcription
  endpoint change's implementation ahead of its landing on main; the gated
  stage re-verifies it as its entry condition): a `Transcriber` trait with
  a blocking `transcribe` call, and `router(engine)` storing the engine in
  the router's state; request handlers call the engine inside
  `spawn_blocking`.
- The hub's Rust client at its tag (VERIFIED, `hf-hub` 1.0.0, read from the
  crate source at that release): the home resolution `HF_HUB_CACHE` →
  `HUGGINGFACE_HUB_CACHE` → `<hf_home>/hub`, with `hf_home` = `HF_HOME` →
  `$XDG_CACHE_HOME/huggingface` → `~/.cache/huggingface`, and an explicit
  builder `cache_dir` setting winning over all of them (`src/constants.rs`,
  `src/client.rs`); the hub cache layout — repository folders joining the
  repo type and the repository id's segments with `--`
  (`models--openai--whisper-large-v3-turbo`), content-addressed
  `blobs/<etag>`,
  `snapshots/<commit>/<file>` pointers, `refs/<name>`
  (`src/cache/storage.rs`); a snapshot already on disk answered with no
  network call when the revision is a full 40-hex commit sha, and a
  cache-only mode that never issues a network request and answers a typed
  local-miss error (`local_files_only`, `src/repository/download.rs`); an
  existing cached blob is served without re-verification — a conditional
  request whose etag matches finalizes the cached file unchanged (the 304
  path, `src/repository/download.rs`), no download path re-checks bytes,
  and the hash dependency serves only the upload path; downloads streamed
  to `<blob>.incomplete` and renamed onto the blob on
  both the HTTP and the xet transfer paths, the plain stream opened with
  `File::create`, so an interrupted partial is replaced on the next fetch
  (`src/repository/download.rs`, `src/xet.rs`); an on-disk lock at
  `.locks/<repo>/<etag>.lock` with a ten-second acquisition timeout
  answering a typed lock-timeout error (`src/cache/storage.rs`,
  `src/constants.rs`); a retry schedule bounded at five attempts from a
  100 ms doubling base, covering transient statuses and transport errors,
  with a pre-jitter sleep budget bounded by the doubling cap
  (`src/retry.rs`); no request timeout set anywhere in the client — an
  HTTP wait is unbounded by default; a `blocking` feature whose
  synchronous client runs
  on a dedicated background runtime, safe to call from inside another
  runtime, with xet transfers backed by their own thread pool
  (`src/blocking.rs`); the endpoint override by builder setting or
  `HF_ENDPOINT`, and the token from `HF_TOKEN` or its path variable,
  resolved by the client and carried in request headers
  (`src/constants.rs`, `src/client.rs`); typed errors distinguishing
  repository, revision, entry and local-entry absence, lock timeout,
  transport and I/O (`src/error.rs`).
- The Whisper checkpoint repository (VERIFIED against the hub's API at
  authoring): `openai/whisper-large-v3-turbo`, head at authoring time
  `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`, serves the files `WhisperArchitecture::checkpoint_files` names — `config.json`, `generation_config.json`, `preprocessor_config.json` and `model.safetensors`. The tokenizer the decode path uses is committed in
  the model crate and is not part of the source.
- The served model input's shape, from the serving engine's precedent: vLLM,
  read at tag `v0.35.0`, documents its `model` argument as "Name or path of
  the Hugging Face model to use" (`vllm/config/model.py`, `ModelConfig.model`)
  and its `revision` argument as "The specific model version to use. It can be
  a branch name, a tag name, or a commit id. If unspecified, will use the
  default version" (same file); its configuration resolution takes a hub
  repository id or a local directory — "Provide a valid Hugging Face
  repository ID" or "Specify a local directory that contains a recognized
  configuration file" (`vllm/transformers_utils/config.py`, `get_config`),
  where an explicit path's validation is the recognized configuration file it
  contains; and its engine kind resolves against a registry open to external
  registration (`vllm/model_executor/models/registry.py`,
  `ModelRegistry.register_model`: "Register an external model to be used in
  vLLM"). VERIFIED (source named, read at tag v0.35.0). The precedent's
  difference: the engine type here is passed in with the input rather than
  read from the checkpoint's own configuration, and `ArchitectureId` stays
  open so a GGUF source or an ONNX engine registers later without touching
  the inputs.
- The serving engine's loader registry, the precedent for the seam
  (VERIFIED, vLLM read at tag `v0.35.0`):
  `vllm/model_executor/model_loader/__init__.py` holds
  `_LOAD_FORMAT_TO_MODEL_LOADER: dict[str, type[BaseModelLoader]]`,
  `register_model_loader(load_format)` adds a loader class under its name,
  and `get_model_loader(load_config)` selects the loader by
  `LoadConfig.load_format`;
  `vllm/model_executor/model_loader/base_loader.py` defines
  `class BaseModelLoader(ABC)` with the abstract
  `download_model(self, model_config: ModelConfig) -> None` — the loader
  makes the model's files present, the model's own code consumes them; and
  `default_loader.py`'s `_prepare_weights` resolves
  `maybe_download_from_modelscope(model_name_or_path, revision) or
  model_name_or_path`, then `is_local = os.path.isdir(model_name_or_path)`,
  and downloads only `if not is_local` — a local directory is a first-class
  source there too. The registry is the part that makes any downloader or
  loader a registration rather than a design change. The precedent's
  difference, as before: the engine type here is passed in with the input,
  and the loader name is a configuration choice with a default — the first
  registered loader.

## Decisions

- **A shared executor crate.** A new crate `colcheia-executor` owns startup
  device selection, checkpoint loading behind an architecture registry,
  cache-slot ownership and warm-up. It names no model and depends on no
  model crate, per the repository's code-layout rule: model-independent
  machinery lives in its own crate so every model reuses it. The
  application crate — the server — names both sides and wires them. The
  name says the crate's job — it executes the loaded model; a
  `runtime`-flavored name was refused because "runtime" already means the
  CubeCL hardware runtime in this repository.
- **The trait surface.** The executor defines one small trait that a served
  architecture implements, with five responsibilities: name the
  architecture id the registry keys on; configure the device and load the
  engine from the checkpoint directory the startup's resolution hands it
  — the configure-before-first-tensor order, the header cross-check and
  the count assertions stay the model crate's loader code, which the
  implementation calls; allocate one decoder
  cache slot from the loaded engine's checkpoint configuration; enumerate
  the served shapes that must be compiled before serving; and run one shape
  once for warm-up, reporting its wall duration. The engine and cache types
  stay the model crate's, held opaquely by the executor (associated types
  or boxed handles — the implementer's choice within this contract). What
  is fixed: every responsibility above is a trait method, no model type
  appears in the executor's interface, and the server's engine seam is
  wired to the loaded engine in the application crate. The executor owns a
  second small trait — the loader, the loader/downloader seam, the name
  carrying no host — that the checkpoint resolution is written against,
  with one contract: given a source and the model home, make the
  architecture's declared files present there and return the directory, as
  a typed result; no weights are parsed by it — the architecture's existing
  loader consumes that directory, the `download_model` split the Facts
  record. Resolving a source's head revision to a commit sha — the one
  request an unpinned source pays — and landing declared files at a
  revision are that contract's remote arm. Loaders register in a registry
  under open names; the configuration selects the loader by name, the
  first registered serving by default; the hub-backed loader (`hf-hub`, the
  dependency decision) is the first registration, and registering another —
  another host, a plain `https://` directory, a git remote, an object
  store — is a registration, never a change to the executor, the trait or
  the source type. The engine's crates depend on the trait and the
  registry, never on a client.
- **Startup order.** Configuration, checkpoint resolution, device, load,
  allocate one cache slot, warm every served shape, `router(engine)`, bind
  — the bind last. The configuration inputs arrive by flag or by
  environment through clap, built with the second stage's startup task.
  A request cannot arrive before the engine exists and its
  shapes are compiled, so no request pays a compilation and no request path
  ever resolves a checkpoint; the dtype lock forces configure-before-load,
  and the slot reads the configured dtype, so allocation follows load;
  resolution precedes configure because the load consumes the directory the
  resolution hands it. Fail-fast survives: a device absence, an unresolvable
  or refused checkpoint or a failed warm-up exits the process non-zero
  before any bind.
- **Checkpoint resolution from one shared model home.** The executor owns
  the resolution machinery, model-independent per the repository's
  code-layout rule: the home's precedence — the delta names it once, and
  here it is decided as a pure function over an injectable environment
  snapshot, so the order is tested without mutating the process
  environment — the loader trait behind the crate's typed errors, with
  loaders registered by name and the configuration selecting one, the
  hub-backed loader first, an unregistered name — one no registered
  loader carries — a typed startup refusal naming it, raised before any
  fetch or load, the executor's own error, not a loader's, and one
  resolve entry: startup settles the revision, consults the home, and
  fetches only what is absent; the host-test paths take the same resolve,
  and a cold home on the test host fetches once. The resolved home is
  validated before any fetch or load: the check
  resolves symlinks — through the nearest existing ancestor when the home
  does not exist yet — and refuses, typed and naming the path, a resolved
  location inside the repository's own tree or one that is world-writable.
  The repository's own tree is known at build time — the
  workspace the executor crate was compiled from, carried as a build-time
  constant — so the wrapper or unit that points the cache at the checkout
  is refused where the mistake happens. The validation is the control
  because the client re-verifies nothing it finds cached, as the Facts
  record: a tree planted under a hostile or mistaken home would otherwise
  load. The executor bounds every fetch itself: a deadline around the
  blocking resolve covering the connect and the total transfer wall, with
  bounded retries, answered on expiry by the same typed refusal naming the
  source, the revision and the home — the client's own bounds, which
  the Facts record, stop a stuck lock and a transient failure but never an
  endpoint that accepts and does not finish. The existing loaders keep
  taking a directory; resolution hands them one. The configuration's model
  input — a remote reference or a local path, passed with the engine type
  that names the registered architecture — selects the source, the shape the
  serving engine's precedent gives it (the vLLM fact): a local path is read
  directly, with no remote contact, its validation its existence and readability
  and the load its presence proof — the path is the user's explicit choice,
  as an unpinned revision is. The source is typed `Remote { reference,
  revision }` — `revision` latest or a pin, a commit sha or a tag name
  exactly as given — or `Local { path }`; `reference` is interpreted by the
  selected loader and nothing in the executor parses it. The shared model
  home is the only source of a remote-resolved checkpoint: the checkpoint
  environment constant and
  its readers go — the `Config` checkpoint directory and `MissingCheckpoint`
  are removed — the endpoint test resolves from the home, a cold home on
  the test host fetching once, no test skips for want of a checkpoint, and
  the whisper crate's README describes the two inputs — a remote reference
  or a local path, with the engine type — and the home;
  the server's model-home setting (`MODEL_HOME`, a `Config` field) is the
  precedence's second tier. The endpoint override is configuration surface
  only: the endpoint is read once at startup from the same environment
  snapshot the home precedence reads, and nothing on a request path can
  name an endpoint — the loaded engine carries no loader. Each
  architecture's source — the remote reference and the files its loader
  reads, revision latest by default — is published as typed constants by
  the model crate, which names no client, and carried by the registration
  into the registry entry.
  The source is a typed enum — `Remote { reference, revision }` and
  `Local { path }` — and
  the engine type is an open `ArchitectureId`, not a closed enumeration: a
  later source format (a GGUF file) or engine (an ONNX runtime) registers
  without touching the inputs; neither is designed here.
  Latest is the default: an unpinned source resolves the source's head
  revision at startup with one request, the home holding that revision
  loads without a fetch, and an absent one is fetched. The user's
  configuration pins the revision when they choose: a full commit sha, or a
  tag that resolves to the commit it names at fetch time; a pin the home
  holds loads without any request, a pin it lacks is fetched, and a pin
  that is neither a full commit sha nor a resolvable tag is a typed
  startup refusal. An unpinned source trusts the source's current
  head; pinning is the user's control. The home records the commit sha
  each snapshot holds — the cache layout's `refs/<name>` beside its
  snapshots — and keys the snapshots by that sha, so a moving head never
  aliases an older snapshot; when the head request cannot complete, the
  resolve serves the snapshot keyed by the last head revision the home
  recorded and writes one metadata-only log line naming it, and a home
  with no recorded snapshot answers the typed refusal. The resolution
  tests run against a fake loader implementing the trait — the trait's
  fake is a fake loader, never a fake host — and no resolution
  test touches a network. At most one integration test drives the real
  hub-backed loader against a loopback endpoint the test starts itself,
  and it asserts the
  trait's contract only. No test in any crate asserts a dependency's
  feature set, version, dependency tree, cache layout, internal paths or
  request headers — those facts stay the dependency decision's record,
  read at the tag, never a test's subject: the suite proves the fetch byte-identical, the cache
  hit (a second resolve on a pinned source makes zero requests; on an
  unpinned one, the head request and no fetch), the interrupted download
  (nothing under the served path; the next resolve replaces the partial),
  concurrent fetches leaving one valid home, the offline refusal in both
  arms — a refused connection and a body that never completes within the
  deadline — the unresolved head with a snapshot present served with one
  log line naming the revision, the unpinned head resolution and the pin's
  request-free load, and the unknown-revision refusal naming the source, the
  revision and the home, the corrupt-bytes load refusal, the unsafe-home
  refusals — a planted tree under a world-writable, repository-internal or
  symlinked home never loaded — the credential's absence from every error text
  and log line, the
  home tree laid by the hub's tooling served without a request, a second
  registered loader serving a remote source, the first-registered default,
  a second architecture sharing the one home, and no endpoint traffic after the
  startup returns. The real-checkpoint host tests in both crates resolve
  from the home through the same resolve — a cold home on the test host
  fetches once — and no test skips for want of a checkpoint. A cold home
  means the first start also pays the
  checkpoint download; that wall is measured in the startup measurement's
  run evidence beside the warm-start figures and is never written into a
  document.
- **The hub-backed loader's dependency.** The hub-backed loader rides the
  hub's own Rust client, `hf-hub` — the first registered implementation of
  the executor's loader trait, swappable by registration without a
  resolution edit — pinned in the executor's manifest
  and cited there —
  `default-features = false` with the `blocking` and `rustls-tls` features:
  the blocking client gives the synchronous startup its own background
  runtime, safe inside the server's, and rustls keeps the build off any
  system TLS library. The client is Apache-2.0 at the tag, as is its xet
  transfer client, and its own default feature set is empty —
  `default-features = false` only makes the minimized surface explicit,
  `blocking` pulling tokio's runtime feature and `rustls-tls` pulling
  reqwest's rustls. Its direct dependency set, exactly as read at the tag:
  reqwest 0.13 with `json`, `stream`, `multipart` and `query` over its own
  defaults; the xet transfer client 1.5.3, non-optional; serde and its
  JSON form; sha2 0.11, which serves only the upload path; thiserror 2,
  already resolved in the lockfile; tokio 1 with its I/O utilities and the
  runtime feature the blocking client runs as a dedicated current-thread
  background thread; tracing, hyper, url, percent-encoding, base64, bytes,
  futures, globset, pathdiff, bon, tokio-retry and tokio-util. No response
  decompression anywhere: no compression feature is enabled in the tree —
  reqwest's defaults carry none and the xet stack enables none — so no
  gzip, brotli or zstd dependency lands. The Facts section's citations are
  the API read at that tag — a record, never a test's subject. The
  dependency is the executor crate's alone —
  the model crate gains the executor as a test-only dependency for its
  home resolve, and its library surface stays network-free.
- **Warm-up.** Each served shape runs once at startup — the encoder at each
  served window length, one decoder step, the front-end — and each logs one
  structured line carrying the shape and its duration, metadata only: never
  audio bytes, transcript text, prompt text or the token, the serving
  line's logging rule. A
  configuration field skips the warm-up, defaulting to on, so host tests
  start without device work. The cost is a longer startup on a cold compile
  cache; it is measured and recorded, never backfilled, and no document
  carries the figure.
- **The registry stays internal; the served list stays the constant.** The
  `/v1/models` list and the transcription request's model validation keep
  reading the one hard-coded constant. A list derived from the loaded
  engines needs a loaded-engine surface and an alias policy and is a later
  change; this change keeps the wire identical.
- **One slot, one inference at a time.** The executor owns exactly one
  cache slot today, matching the served line's admission — one inference at
  a time. No paging, no batching, no prefix caching, and no CUDA-graph-style
  capture or replay: capture is banned on the device this repository
  measures on, where it has taken the host down. The slot count follows the
  admission model; an admission that admits concurrent inferences brings
  its own slot count in its own change.
- **Task-agnostic; no TTS seam.** The executor's responsibilities — device,
  load, slot, warm — carry no task vocabulary. The second task seam, for a
  speech-synthesis engine ported to this stack (the Kokoro line), lands
  beside `Transcriber` in a later change rather than this change
  generalizing the seam against a hypothetical engine: two concrete seams
  design the abstraction, one guess does not.
- **The cache-taking decode entry is a method on a decode trait.** The one
  decode entry point this change adds — the entry that takes a cache slot —
  is a method on a decode trait in the model crate, not another
  `greedy_*_with_*` free function beside the existing ones: its
  implementation writes the decode setup once and shares it — the forced
  prefix, the request validation and the cache binding that every greedy
  entry repeats today (Facts, `generate.rs` lines 62, 133 and 278) — and
  takes the slot as a parameter instead of constructing a cache inside the
  call. The existing free functions stay exactly as they are in this
  change, signatures, bodies and callers untouched; a later, separate
  change refactors them onto the trait. When the transcription endpoint
  change has landed, the served path calls the trait method on the
  executor-owned slot; until then the free entries serve. Adding the trait
  beside the entries, not editing them, keeps this work's files disjoint
  from the endpoint change's while both are in flight. `beam_decode` keeps
  its own construction: it is not the served path, and its beam-width cache
  is not the slot's shape.
- **Typed errors on the new public surfaces.** Every public API this change
  adds — the architecture trait's methods, the registry, the engine
  startup and the decode trait's cache-taking method — answers with typed
  errors defined in the crate's own error module and derived with
  `thiserror` 2.0.21, the version the workspace's `Cargo.lock` already
  resolves through the pinned frameworks' dependencies, so no new locked
  version enters (VERIFIED: `grep -A1 '^name = "thiserror"' Cargo.lock`
  prints 2.0.21 among the resolved versions, and the lock's `cubek-fft`
  entry at the pinned cubek lists `thiserror 2.0.21` among its
  dependencies). No new public surface returns `Result<_, String>`;
  `#[must_use]` appears only on a result that is expensive or unsafe to
  drop; input validation returns the error and never asserts; wire codes
  are enums or constants, never inline strings — and this change adds no
  wire code, the wire surface being untouched; `anyhow` is confined to the
  server binary. Two surfaces keep the shapes they already have: the
  device factory's typed absence moves verbatim with its hand-written
  `Display`, and the existing free decode functions keep their current
  `Result<_, String>` returns until their later refactor.
- **Device selection moves verbatim.** The device factory moves to the
  executor as it stands — the same probe order, the same typed absence, the
  same two host tests; the server's `device.rs` becomes a re-export. The
  transcription endpoint change's own design records this factory as
  application wiring that a second serving surface moves to a shared
  utility; a behavior-preserving move keeps its device-absence scenarios
  true with only the tests' home changed.
- **Two stages.** The first stage runs now and touches nothing the
  transcription endpoint change is editing: the executor crate with the
  device factory moved in, loading behind the executor with the Whisper
  architecture registered, checkpoint resolution from the shared model
  home, and one cache slot allocated at startup with the decode trait's
  cache-taking method added beside the existing entries.
  The second stage is gated on that change's landing: the startup wiring
  and warm-up in the server's `main`, this change's `audio-serving` delta,
  the startup measurement record and the README updates. Two active
  changes never edit one capability's spec, and staging keeps their files
  disjoint until the first has landed.

## Intended `audio-serving` requirement text

`audio-serving` becomes a main spec when the transcription endpoint change
archives; until then it stands only as that change's delta, and a second
active change never edits a capability another active change is editing.
This change's `audio-serving` delta is therefore added by the gated stage,
whose entry condition is the main spec's existence. The text below is the
decided delta content — the gated task copies it into
`openspec/changes/engine-executor/specs/audio-serving/spec.md` and
reconciles the MODIFIED block against the folded main spec: a MODIFIED
block must carry every scenario the main spec still has, each scenario's
text and proof line as they stand there, amended only where this text
amends — the requirement's body, and the home of the device-absence test,
which the first stage moves to `crates/colcheia-executor`. This section is
decided delta text staged in the design because the capability's spec does
not exist yet; it is not a second source of truth beside the delta.

```markdown
# audio-serving Delta

## ADDED Requirements

### Requirement: The engine is loaded and warmed before serving starts

The server SHALL load the engine and warm every served shape before the
port binds and before any request is served, SHALL exit non-zero before
the port binds when the checkpoint's resolution or load is refused or a
warm-up fails — never hanging and serving no request — SHALL log one
structured line per warmed shape carrying its duration and no other
payload, and SHALL offer a configuration field that skips the warm-up for
host tests.

#### Scenario: No bind before the warm-up completes
- **WHEN** the server starts with the warm-up enabled
- **THEN** the listener binds only after the configuration, the checkpoint resolution, the device, the load, the slot allocation and every served shape's warm-up have completed, and no request can arrive before the warm-up is done
- Proved by: host test `bind_follows_warm_up` in `crates/colcheia-audio-server` (planned; not built)

#### Scenario: A failed warm-up refuses to serve
- **WHEN** a served shape's warm-up fails at startup, or the checkpoint's resolution or load is refused
- **THEN** the process exits non-zero before the port binds, never hangs, serves no request, and one metadata-only log line names the failure
- Proved by: host test `failed_warm_up_refuses_to_serve` in `crates/colcheia-audio-server` (planned; not built)

#### Scenario: One log line per warmed shape, metadata only
- **WHEN** the warm-up runs the served shapes at startup
- **THEN** each shape yields exactly one structured log line naming the shape and carrying its duration, and no warm-up log line carries audio bytes, transcript text, prompt text or the token
- Proved by: host test `warm_up_logs_one_line_per_shape` in `crates/colcheia-audio-server` (planned; not built)

#### Scenario: The warm-up skip is a configuration field, default on
- **WHEN** the configuration field disables the warm-up
- **THEN** startup runs no shape and logs no warm-up line; the field defaults to enabled, and a served deployment runs the warm-up
- Proved by: host test `warm_up_flag_defaults_on_and_skips` in `crates/colcheia-audio-server` (planned; not built)

#### Scenario: A served request pays no compilation
- **WHEN** the first request after a cold-cache startup is served on the device
- **THEN** no framework kernel compilation runs during the request — the compile-cache directory gains no entry while the request is served, and the warm-up's log lines carry every served shape's duration
- Proved by: the startup section of the measurement record in `crates/colcheia-whisper/results/startup-measurement-2026-12-24/`

### Requirement: The server's configuration flags mirror its environment variables

The serving binary SHALL take its configuration from long flags parsed
with clap's derive API, one per environment-read input,
`--<kebab-case of the input>`; precedence runs flag, environment
variable, default. The authentication token stays environment-only,
never a flag: a flag's value is visible in the process list. An unknown
flag or invalid value exits non-zero with the parser's text before any
device is opened; exposure-and-authentication applies to the resolved
value whatever its source.

#### Scenario: A flag overrides a set environment variable
- **WHEN** an input's environment variable is set and its flag is given with a different value
- **THEN** the resolved configuration carries the flag's value
- Proved by: host test `a_flag_overrides_a_set_environment_variable` in `crates/colcheia-audio-server/tests/startup.rs` (planned; not built)

#### Scenario: The environment alone configures as before
- **WHEN** no flag is given and the environment variables carry the configuration
- **THEN** every input resolves exactly as before the flags existed: the variable's value, or the default where the variable is unset
- Proved by: host test `the_environment_alone_configures_as_before` in `crates/colcheia-audio-server/tests/startup.rs` (planned; not built)

#### Scenario: An unknown flag exits non-zero before any device is opened
- **WHEN** the binary is invoked with a flag it does not define
- **THEN** the process exits non-zero with the parser's text before any device is opened, and that text names the failing argument only: no other argument's value — a checkpoint path given by flag — is echoed, and the text for a refused or unknown flag never carries that flag's value
- Proved by: host test `an_unknown_flag_exits_before_any_device_is_opened` in `crates/colcheia-audio-server/tests/startup.rs` — the failure text names the failing flag and contains none of the other flags' value strings, nor the value attempted with `--token` (planned; not built)

#### Scenario: Exposure without authentication is refused from a flag value
- **WHEN** the bind address arrives by flag, is non-loopback, and no token is configured
- **THEN** startup is refused exactly as when the same address arrives by environment: exposure-and-authentication applies to the resolved value whatever its source
- Proved by: host test `exposure_without_authentication_is_refused_from_a_flag_value` in `crates/colcheia-audio-server/tests/startup.rs` (planned; not built)

#### Scenario: The token is refused as a flag
- **WHEN** the binary is invoked with `--token`
- **THEN** `--token` is an unknown flag: the process exits non-zero with the parser's text before any device is opened, and the token arrives only through its environment variable
- Proved by: host test `the_token_is_refused_as_a_flag` in `crates/colcheia-audio-server/tests/startup.rs` (planned; not built)

## MODIFIED Requirements

### Requirement: Device absence and faults answer with status

The server SHALL exit non-zero when no device is present at startup — the
startup device probe is owned by the shared executor: the compiled-in
accelerator runtimes in the framework's declared order, a typed absence
naming every probed runtime, and never a fallback to the portable CPU
runtime — SHALL latch unhealthy after an engine-call error, and SHALL
attempt no recovery and restart nothing.

#### Scenario: Absence at startup is fail-fast
- **WHEN** the device factory finds no present device among the compiled-in runtimes
- **THEN** the process exits non-zero with one log line naming the absence, never hanging and never falling back to CPU
- Proved by: host test `device_absence_is_a_typed_error` in `crates/colcheia-executor`

#### Scenario: A fault latches; validation errors do not
- **WHEN** the engine call returns an error, or a request fails validation or decode before inference
- **THEN** the engine error answers that request 500 and latches the server so every later request answers 503 with `Retry-After` and a log line, while the pre-inference failures answer their 4xx without latching; no recovery is attempted and nothing is restarted
- Proved by: host test `fault_latches_503` in `crates/colcheia-audio-server/tests/admit.rs` (planned; not built)
```

## Conditions the gated stage waits on

The second stage's tasks carry these as entry gates, run before any other
work in the task:

- The engine seam has landed on main:
  `git cat-file -e main:crates/colcheia-audio-server/src/lib.rs` and
  `git show main:crates/colcheia-audio-server/src/lib.rs` contains
  `pub trait Transcriber`. The file's existence alone is not the condition
  — it is already on main without the trait.
- The transcription endpoint change has archived and `audio-serving` is a
  main spec: `test -f openspec/specs/audio-serving/spec.md`.

## Discarded alternatives

- **Bind first, warm in the background behind a readiness gate.** A smaller
  cold-start wall for the first byte served. Discarded for now: nothing
  measured says the cold-cache warm-up wall is too long for the bind-last
  startup, and load-before-bind, warm-before-serve is the structure this
  change decides. If the startup measurement shows the warm-up wall is
  unacceptable, this alternative is reconsidered on the numbers; the
  decision is not pre-made.
- **A hand-rolled downloader against the hub's HTTP endpoints.** Loses on
  everything the resolution needs and the client already carries: the hub
  cache layout, so a tree fetched by hub tooling is a hit; content-addressed
  blobs with conditional etag requests; the on-disk fetch lock; the atomic
  incomplete-to-rename landing on both the HTTP and the xet paths; the xet
  transfer protocol large files are served through; retries on transient
  failures; and the typed hub errors. Re-implementing that surface is a
  larger risk than the dependency's footprint.
- **CUDA-graph-style capture and replay.** Banned on the device this
  repository measures on: capture runs have taken the host down.
- **Memory profiling to size the cache.** The cache is sized by the
  checkpoint's own `max_target_positions` at the configured dtype; no
  profile run is needed, and no system-memory budget is managed here.
  Profiling to size a key/value block pool pays off where one paged pool
  serves many models and concurrency levels; this executor owns one slot
  for one inference at a time.
- **Deriving `/v1/models` from the registry.** A truth-fuller list, but it
  changes the wire surface and needs an alias policy; a later change.
- **A post-load weight-repack hook.** None until a kernel or a quantization
  path needs one.
- **Lifting the decode loop behind a step seam.** The enabler for per-token
  deltas; lifting the loop out of the model crate now would edit the files
  the transcription endpoint change is editing. A follow-up.
- **Rewriting device selection inside the executor.** A clean-sheet factory
  would restate proven behavior and put the endpoint change's
  device-absence scenarios in question; the verbatim move changes only the
  tests' home.
- **Generalizing the engine seam for a hypothetical synthesis engine now.**
  An abstraction designed against one concrete seam and one imagined one is
  a guess; the executor stays task-agnostic and the second seam lands
  beside `Transcriber` when its engine exists.
