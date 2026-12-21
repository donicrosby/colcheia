# checkpoint-resolution Delta

## Purpose

Where the engine's checkpoints come from: one model home every registered
architecture resolves from, laid out so a single download serves every
consumer, typed sources per architecture — the source's head by
default, the user's pin by choice — loaders registered by name behind the
executor's loader trait, a model input that names a remote reference or a
local path, passed with the engine type, a fetch at load when the home is
cold, and typed answers whenever a remote source cannot serve — never a
fallback, never a resolution on a request path.

## ADDED Requirements

### Requirement: Every architecture resolves checkpoints from one shared model home

The engine SHALL resolve every registered architecture's checkpoint from
one directory tree — the model home — laid out in the selected loader's
cache format, so a tree fetched once is a hit for every consumer and for
that loader's own tooling. The home SHALL be located by one precedence,
named here and nowhere else: the selected loader's own cache environment
variables win when any is set; else the server's model-home setting; else
the loader tooling's default location.

#### Scenario: One precedence locates the home
- **WHEN** any of the selected loader's cache environment variables is set
- **THEN** the home is the location that loader's own resolution derives from it, whatever the server's model-home setting says
- **WHEN** none of them is set and the server's model-home setting is
- **THEN** the home is the setting's directory
- **WHEN** neither is set
- **THEN** the home is the loader tooling's default location
- Proved by: host tests `loader_environment_wins_over_the_server_setting`, `the_server_setting_names_the_home_when_the_environment_does_not` and `without_either_the_home_is_the_loader_default` in `crates/colcheia-executor`, over an injectable environment snapshot — the precedence never mutates the process environment (planned; not built)

#### Scenario: A second architecture shares the home
- **WHEN** a second registered architecture declares a different remote source
- **THEN** its checkpoint resolves under the same home tree, and the first architecture's fetched files are untouched
- Proved by: host test `two_architectures_share_one_home_tree` in `crates/colcheia-executor` (planned; not built)

### Requirement: The resolved home is validated before any fetch or load

The home the precedence resolves SHALL be validated before any fetch or
load: a path inside the repository's own tree, a world-writable path, or a
symlink resolving to either is a typed startup refusal naming the path.

#### Scenario: A planted tree under an unsafe home is refused, never loaded
- **WHEN** the precedence resolves a home that is world-writable, inside the repository's own tree, or a symlink into either, and that home holds a tree planted to look like a resolved revision
- **THEN** the startup answers a typed refusal naming the home path before any fetch or load, the planted tree never reaches the architecture's loader, and the resolution issues no request
- Proved by: host test `an_unsafe_home_is_refused_and_a_planted_tree_never_loads` in `crates/colcheia-executor` — the fake loader's call counter stays at zero and the architecture's loader is never entered (planned; not built)

### Requirement: The engine resolves at load and the load is the proof of presence

The engine's startup SHALL resolve the architecture's checkpoint before
configure and load from the shared model home or a local-path input at the
revision resolution settles on, fetching an absent revision first. The
load, never a file's existence, is the proof of a usable checkpoint: a
present or fetched checkpoint that fails the load is a typed startup
refusal. Resolution is written against the executor's loader trait, never
a client, and runs only at startup and on explicit test paths.

#### Scenario: A local-path input bypasses every remote source

- **WHEN** the configuration's model input names a local path
- **THEN** the architecture's loader reads the declared files from it and no remote endpoint is ever contacted, even when one is configured and unreachable; the path's validation is its existence and readability and the load is the presence proof
- Proved by: host test `the_configured_path_bypasses_the_remote_source` in `crates/colcheia-executor` against a fake loader whose call counter stays at zero (planned; not built)

#### Scenario: A cold home fetches at startup and then loads
- **WHEN** the home lacks the revision resolution settled on and the selected loader can fetch it
- **THEN** the engine's startup fetches the declared files into the home and loads from the landed snapshot directory, and the startup completes with the engine ready to serve
- Proved by: host test `a_cold_home_fetches_then_loads` in `crates/colcheia-executor` — a fake loader behind the executor's trait lands the committed fixture checkpoint; no resolution test reaches a network endpoint beyond the loopback endpoint the one real-client integration test drives itself (planned; not built)

#### Scenario: A warm home loads without a request
- **WHEN** the home holds the pinned revision
- **THEN** the startup loads from the snapshot directory and the resolution makes no HTTP request
- Proved by: host test `a_warm_home_loads_without_a_request` in `crates/colcheia-executor` — the fake loader's call counter stays at zero across the resolve (planned; not built)

#### Scenario: Fetched bytes that fail the load are a typed refusal
- **WHEN** a checkpoint present in the home or freshly fetched fails the architecture's loader's header cross-check or its count assertions
- **THEN** the engine's startup answers a typed refusal naming the failed load; the refused start's exit and single metadata-only log line belong to the audio-serving requirement "The engine is loaded and warmed before serving starts", whose "A failed warm-up refuses to serve" scenario names the refused checkpoint
- Proved by: host test `a_corrupt_checkpoint_refuses_the_engine_start` in `crates/colcheia-executor` (planned; not built)

### Requirement: No resolution on a request path

A served request SHALL pay no resolution and no fetch: the loaded
engine carries the resolved directory and no loader, and once the
startup has returned the remote source sees no traffic.

#### Scenario: No resolution on a request path
- **WHEN** the engine's startup has returned and requests are served
- **THEN** no remote endpoint sees further traffic and the served path holds no resolution call — the loaded engine carries the resolved directory and no loader
- Proved by: host test `no_endpoint_traffic_after_start_returns` in `crates/colcheia-executor` (the fake loader's call counter is unchanged after the startup returns) and the executor's loaded-engine surface, which names no loader (planned; not built)

### Requirement: The model input selects the source

The configuration's model input — a remote reference or a local path, with the engine type — SHALL select the source the loader reads: the typed source is `Remote { reference, revision }` — `revision` latest or a pin, a sha or a tag name exactly as given — or `Local { path }`; `reference` is interpreted by the selected loader, never parsed by the executor. A local path bypasses every remote source; with no input the declared source resolves from the shared model home.

#### Scenario: A remote reference and a local path both select a typed source
- **WHEN** the configuration carries a model input with the engine type, or carries none
- **THEN** the input names the source — a remote reference the selected loader resolves as the declared source, or a local path read directly, the path the user's explicit choice as an unpinned revision is — and with no input the declared source resolves
- Proved by: host test `the_model_input_selects_the_source` in `crates/colcheia-executor` against the fake loader (planned; not built)

### Requirement: Architectures declare typed checkpoint sources; latest by default, pinning is the user's option

Every registered architecture SHALL declare its checkpoint source as typed
constants in its registry entry: the remote reference and the files its
loader reads — no revision, never a string parsed at runtime. An unpinned
source — the default — SHALL resolve the source's head revision with
one request; the user's configuration MAY pin a full commit sha or a tag
resolved at fetch time. The home SHALL key snapshots by the commit sha
each holds — a moving head never aliases an older one.

#### Scenario: An unpinned source resolves the source's head
- **WHEN** a source carries no pin
- **THEN** startup resolves the source's head revision with one request: the home holding a snapshot keyed by that sha loads without a fetch, an absent one is fetched, and a head that moved since the last fetch lands under its new sha — never aliased to the older snapshot
- Proved by: host test `an_unpinned_source_resolves_the_head` in `crates/colcheia-executor` — one request resolves the head, the second startup on an unmoved head fetches nothing, and a moved head never aliases the older snapshot (planned; not built)

#### Scenario: A pinned source loads the revision the user's configuration names
- **WHEN** the user's configuration pins a revision — a full commit sha, or a tag that resolves to the commit it names at fetch time
- **THEN** the pinned source carries the commit sha beside the registry entry's declared reference and loader's files — the constants the model crate publishes, which names no client; the home holding the snapshot keyed by that sha loads without any request, a pin the home lacks is fetched, and a pin that is neither a full commit sha nor a resolvable tag is a typed startup refusal
- Proved by: host test `the_registered_source_pins_a_commit_sha_and_the_loaders_files` in `crates/colcheia-audio-server` — the pinned source pins the commit sha beside the loader's declared files, the warm pin resolves with its request counter at zero, and a malformed pin answers the typed refusal (planned; not built)

#### Scenario: A later source format or engine registers without touching the inputs
- **WHEN** an architecture the registry does not yet carry registers — a source format or an engine kind added later
- **THEN** the typed source enum — `Remote { reference, revision }` and `Local { path }` — and the open `ArchitectureId` take it with no change to the inputs
- Proved by: host test `a_second_engine_registers_without_a_change_to_the_inputs` in `crates/colcheia-executor` (planned; not built)

#### Scenario: An unresolved head with a snapshot present serves it
- **WHEN** an unpinned source's head request cannot complete — the remote offline, the connection refused, the deadline expired — and the home holds a snapshot
- **THEN** startup loads the snapshot the home holds and writes exactly one metadata-only log line naming the revision it holds; the user who chose not to pin accepted serving the home's recorded snapshot
- Proved by: host test `an_unreachable_head_with_a_snapshot_present_serves_it` in `crates/colcheia-executor` — the load succeeds, the single log line names the revision, and no other source is consulted (planned; not built)

#### Scenario: Resolution fetches exactly the declared files
- **WHEN** the remote source serves the revision resolution settled on but lacks one declared file
- **THEN** resolution answers a typed missing-file refusal naming the source, the revision and the file
- **WHEN** the remote source serves every declared file
- **THEN** the landed snapshot directory holds exactly the declared files, byte-identical to what was served
- Proved by: host test `resolution_fetches_exactly_the_declared_files` in `crates/colcheia-executor` — the fetch names exactly the declared files at the resolved revision through the fake loader (planned; not built)

### Requirement: Loaders register by name behind the executor's loader trait

Checkpoint loaders SHALL register under an open name; the configuration
SHALL select the loader by name, the first registered serving by default.
Every loader answers to one trait: given a source and the model home, make
the declared files present and return the directory, parsing no weights.
Registering another loader — another host, a plain `https://` directory, a
git remote, an object store — never changes the executor, the trait or the
source type: it is a registration.

#### Scenario: A second loader is a registration, never a design change
- **WHEN** a second fake loader is registered under its own name and the configuration selects it
- **THEN** a remote source resolves through it — it makes the declared files present in the home and returns the snapshot directory — and the executor, the loader trait and the source type are unchanged
- Proved by: host test `a_second_registered_loader_serves_a_remote_source` in `crates/colcheia-executor` (planned; not built)

#### Scenario: The first registered loader is the default
- **WHEN** the configuration names no loader
- **THEN** the first registered loader serves the remote source
- Proved by: host test `the_first_registered_loader_is_the_default` in `crates/colcheia-executor` (planned; not built)

#### Scenario: A configuration naming an unregistered loader is a typed refusal
- **WHEN** the configuration names a loader that no registration carries
- **THEN** startup refuses with the typed refusal naming the unknown name, before any fetch or load, with one metadata-only log line carrying the name and nothing else
- Proved by: host test `a_configuration_naming_an_unregistered_loader_refuses_before_any_fetch` in `crates/colcheia-executor` (planned; not built)

### Requirement: The hub-backed loader is the first registered loader

The first registered loader SHALL be the hub-backed loader: it reads
`reference` as a hub repository id, resolves `revision` against the hub,
landing the declared files under the cache layout the hub's tooling
shares, so a tree it fetched is served without a request. Its
cache environment (`HF_HUB_CACHE` → `HUGGINGFACE_HUB_CACHE` → `HF_HOME`)
heads the precedence and the hub's default location ends it; its
credential is the standard token variable; its client is the design's
dependency decision.

#### Scenario: A home tree laid by hub tooling is served without a request
- **WHEN** the home holds the pinned revision's tree in the hub's cache format — the repository folder with its content-addressed blobs, the revision's snapshot directory and its file pointers — as a fetch by hub tooling leaves it
- **THEN** resolution answers the snapshot directory with no network call, and the architecture's loader loads from it
- Proved by: host test `a_home_tree_laid_by_hub_tooling_is_served_without_a_request` in `crates/colcheia-executor` (planned; not built)

#### Scenario: The one real-client test drives the hub-backed loader
- **WHEN** the one integration test that drives a real client runs
- **THEN** it drives the real hub-backed loader against a loopback hub the test starts itself and asserts the trait's contract on the bytes served and nothing else — every other resolution proof runs against the fake loader
- Proved by: host test `the_hub_backed_loader_lands_the_declared_files` in `crates/colcheia-executor` (planned; not built)

### Requirement: Fetches land atomically and survive interruption and concurrency

A fetch SHALL write outside the served path and SHALL land under its final
content-addressed name only when complete; a half-fetched or interrupted
download SHALL never load, and the next start SHALL replace or resume it.
Two processes fetching the same revision into one home SHALL not corrupt
it — the trait's contract serializes the writers, the client's on-disk
lock being one implementation's means — and a wait that times out is a
typed answer, never corruption.

#### Scenario: An interrupted download never serves
- **WHEN** a transfer stops mid-body
- **THEN** the served snapshot path holds no file, the partial artifact stays outside it, and the next resolve replaces the partial and completes the fetch byte-identically
- Proved by: host test `an_interrupted_download_never_loads_and_is_replaced` in `crates/colcheia-executor` (the fake loader aborts the transfer mid-way) (planned; not built)

#### Scenario: Concurrent fetches leave one valid home
- **WHEN** two concurrent fetches of one absent revision run against one home
- **THEN** both answer a valid snapshot directory holding identical bytes, and a lock-acquisition timeout, where one occurs, is a typed error — the home is never corrupted
- Proved by: host test `two_concurrent_fetches_leave_one_valid_home` in `crates/colcheia-executor` (planned; not built)

### Requirement: Remote failures answer as typed refusals

A remote source that cannot serve the revision resolution settled on —
unreachable, silent past the executor's fetch deadline, revision unknown,
file missing, disk full, a lock wait timed out — SHALL answer a typed error
naming the source, the revision and the home path. The engine SHALL never
fall back to another revision, another runtime or an empty router.
Credentials SHALL come only from the selected loader's own environment
variable and SHALL never appear in a log line or an error text.

#### Scenario: An unreachable remote source is a typed refusal
- **WHEN** the endpoint does not answer — or accepts the connection and the transfer does not finish within the executor's fetch deadline, which bounds the connect and the total transfer wall with bounded retries — and the home lacks the revision
- **THEN** the startup answers a typed error naming the source, the revision and the home path — a deadline expiry is that same typed refusal, never an open wait; the refused start's exit belongs to the audio-serving requirement "The engine is loaded and warmed before serving starts", whose "A failed warm-up refuses to serve" scenario names the refused checkpoint
- Proved by: host test `an_unreachable_remote_is_a_typed_refusal` in `crates/colcheia-executor` — both arms: a connection the fake loader refuses, and a transfer it accepts and never completes within the deadline (planned; not built)

#### Scenario: An unknown revision is refused, never rerouted
- **WHEN** the remote source answers that it does not know the revision resolution settled on — a pin the source does not carry, or the commit a pinned tag names
- **THEN** the answer is the typed unknown-revision refusal — never a fetch of a branch head or any other revision
- Proved by: host test `an_unknown_revision_is_refused_never_rerouted` in `crates/colcheia-executor` (planned; not built)

#### Scenario: The credential never appears in a refusal or a log line
- **WHEN** the selected loader's credential is set in its own environment variable and any refusal happens
- **THEN** neither the rendered error text nor any log line carries the credential's value
- Proved by: host test `the_credential_never_appears_in_a_refusal_or_log_line` in `crates/colcheia-executor` (planned; not built)
