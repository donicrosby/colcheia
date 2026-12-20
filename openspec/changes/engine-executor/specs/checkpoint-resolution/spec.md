# checkpoint-resolution Delta

## Purpose

Where the engine's checkpoints come from: one model home every registered
architecture resolves from, laid out so a single download serves every
consumer, pinned typed sources per architecture, a fetch at load when the
home is cold, and typed answers whenever the hub cannot serve — never a
fallback, never a resolution on a request path.

## ADDED Requirements

### Requirement: Every architecture resolves checkpoints from one shared model home

The engine SHALL resolve every registered architecture's checkpoint from
one directory tree — the model home — laid out in the hub's cache format,
so a tree fetched once is a hit for every consumer and for hub tooling.
The home SHALL be located by one precedence, named here and nowhere else:
the hub's own cache environment variables win when any is set; else the
server's model-home setting; else the hub's default location.

#### Scenario: A home tree laid by hub tooling is served without a request
- **WHEN** the home holds the pinned revision's tree in the hub's cache format — the repository folder with its content-addressed blobs, the revision's snapshot directory and its file pointers — as a fetch by hub tooling leaves it
- **THEN** resolution answers the snapshot directory with no network call, and the loader loads from it
- Proved by: host test `a_home_tree_laid_by_hub_tooling_is_served_without_a_request` in `crates/colcheia-executor` (planned; not built)

#### Scenario: One precedence locates the home
- **WHEN** any of the hub's cache environment variables (`HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_HOME`) is set
- **THEN** the home is the location the hub's own resolution derives from it, whatever the server's model-home setting says
- **WHEN** none of them is set and the server's model-home setting is
- **THEN** the home is the setting's directory
- **WHEN** neither is set
- **THEN** the home is the hub's default cache location
- Proved by: host tests `hub_environment_wins_over_the_server_setting`, `the_server_setting_names_the_home_when_the_environment_does_not` and `without_either_the_home_is_the_hub_default` in `crates/colcheia-executor`, over an injectable environment snapshot — the precedence never mutates the process environment (planned; not built)

#### Scenario: A second architecture shares the home
- **WHEN** a second registered architecture declares a different hub repository
- **THEN** its checkpoint resolves under the same home tree, and the first architecture's fetched files are untouched
- Proved by: host test `two_architectures_share_one_home_tree` in `crates/colcheia-executor` (planned; not built)

### Requirement: The resolved home is validated before any fetch or load

The home the precedence resolves — and a configured local checkpoint
directory — SHALL be validated before any fetch or load: a path inside the
repository's own tree, a world-writable path, or a symlink resolving to
either is a typed startup refusal naming the path.

#### Scenario: A planted tree under an unsafe home is refused, never loaded
- **WHEN** the precedence resolves a home that is world-writable, inside the repository's own tree, or a symlink into either, and that home holds a tree planted to look like the pinned revision
- **THEN** the startup answers a typed refusal naming the home path before any fetch or load, the planted tree never reaches the loader, and the resolution issues no request
- Proved by: host test `an_unsafe_home_is_refused_and_a_planted_tree_never_loads` in `crates/colcheia-executor` — the fake hub's request counter stays at zero and the loader is never entered (planned; not built)

#### Scenario: The local-directory escape gets the same validation
- **WHEN** the configuration names a local checkpoint directory that is world-writable, inside the repository's own tree, or a symlink into either
- **THEN** the startup answers the same typed refusal naming the path, and the loader takes no directory the validation refused
- Proved by: host test `the_local_directory_escape_gets_the_same_validation` in `crates/colcheia-executor` (planned; not built)

### Requirement: The engine resolves at load and the load is the proof of presence

The engine's startup SHALL resolve the architecture's checkpoint before
configure and load: a configured local directory wins and bypasses the
hub; else the home is consulted for the pinned revision, an absent
revision fetched first. A file's existence SHALL never prove
a usable checkpoint — the load is the proof — and a checkpoint present or
fetched that fails the load is a typed startup refusal. Resolution SHALL
run at startup and on explicit test paths only.

#### Scenario: A cold home fetches at startup and then loads
- **WHEN** the home lacks the pinned revision and the hub serves it
- **THEN** the engine's startup fetches the declared files into the home and loads from the landed snapshot directory, and the startup completes with the engine ready to serve
- Proved by: host test `a_cold_home_fetches_then_loads` in `crates/colcheia-executor` — a fake hub on a loopback endpoint the client's builder names serves the committed fixture checkpoint; no test reaches an endpoint it did not start (planned; not built)

#### Scenario: A warm home loads without a request
- **WHEN** the home holds the pinned revision
- **THEN** the startup loads from the snapshot directory and the resolution makes no HTTP request
- Proved by: host test `a_warm_home_loads_without_a_request` in `crates/colcheia-executor` — the fake hub's request counter stays at zero across the resolve (planned; not built)

#### Scenario: The local directory escape bypasses the hub
- **WHEN** the configuration names a local checkpoint directory
- **THEN** the loader takes that directory and the hub endpoint is never contacted, even when it is unreachable
- Proved by: host test `the_configured_directory_bypasses_the_hub` in `crates/colcheia-executor` (planned; not built)

#### Scenario: An unset local directory resolves instead of refusing
- **WHEN** the environment names no local checkpoint directory
- **THEN** the configuration settles and the engine's startup resolves from the home — the absent variable is neither a startup refusal nor a skipped load, and the real-checkpoint host tests take their directory the same way: the escape when set, else a cache-only resolve from the home that never touches the network, with their pass-without-assertions reserved for the typed answer that the home cannot produce the checkpoint
- Proved by: host test `an_unset_checkpoint_variable_resolves_from_the_home` in `crates/colcheia-audio-server`, and the rewritten checkpoint helpers of `crates/colcheia-whisper/tests` and `crates/colcheia-audio-server/tests` (planned; not built)

#### Scenario: Fetched bytes that fail the load are a typed refusal
- **WHEN** a checkpoint present in the home or freshly fetched fails the loader's header cross-check or its count assertions
- **THEN** the engine's startup answers a typed refusal naming the failed load; the refused start's exit and single metadata-only log line belong to the audio-serving requirement "The engine is loaded and warmed before serving starts", whose "A failed warm-up refuses to serve" scenario names the refused checkpoint
- Proved by: host test `a_corrupt_checkpoint_refuses_the_engine_start` in `crates/colcheia-executor` (planned; not built)

### Requirement: No resolution on a request path

A served request SHALL pay no resolution and no hub call: the loaded
engine carries the resolved directory and no hub client, and once the
startup has returned the hub endpoint sees no traffic.

#### Scenario: No resolution on a request path
- **WHEN** the engine's startup has returned and requests are served
- **THEN** the hub endpoint sees no further traffic and the served path holds no resolution call — the loaded engine carries the resolved directory and no hub client
- Proved by: host test `no_endpoint_traffic_after_start_returns` in `crates/colcheia-executor` (the fake hub's request counter is unchanged after the startup returns) and the executor's loaded-engine surface, which names no hub client (planned; not built)

### Requirement: Architectures declare pinned typed checkpoint sources

Every registered architecture SHALL declare its checkpoint source as typed
constants in its registry entry: the hub repository id, the full revision
commit sha — never a moving branch or tag name — and the exact files the
loader reads. The source SHALL be data the registry holds, never a string
parsed at runtime, and the registry SHALL refuse a revision that is not a
full commit sha.

#### Scenario: The Whisper entry pins a commit sha and the loader's files
- **WHEN** the Whisper architecture is registered
- **THEN** its source names its hub repository id, a 40-hex-digit revision commit sha, and the files its loader reads — the configuration record, the generation record and the weights file — published as constants by the model crate, which names no client
- Proved by: host test `the_registered_source_pins_a_commit_sha_and_the_loaders_files` in `crates/colcheia-audio-server` (planned; not built)

#### Scenario: A moving ref is refused at registration
- **WHEN** a registry entry declares a branch name or any revision that is not a 40-hex-digit commit sha
- **THEN** the registration answers a typed refusal
- Proved by: host test `a_moving_ref_is_refused_at_registration` in `crates/colcheia-executor` (planned; not built)

#### Scenario: Resolution fetches exactly the declared files
- **WHEN** the hub serves the pinned revision but lacks one declared file
- **THEN** resolution answers a typed missing-file refusal naming the repository, the revision and the file
- **WHEN** the hub serves every declared file
- **THEN** the landed snapshot directory holds exactly the declared files, byte-identical to what was served
- Proved by: host test `resolution_fetches_exactly_the_declared_files` in `crates/colcheia-executor` (planned; not built)

### Requirement: Fetches land atomically and survive interruption and concurrency

A fetch SHALL write outside the served path and SHALL land under its final
content-addressed name only when complete; a half-fetched or interrupted
download SHALL never load, and the next start SHALL replace or resume it.
Two processes fetching the same revision into one home SHALL not corrupt
it — the client's on-disk lock serializes the writers — and a lock wait
that times out is a typed answer, never corruption.

#### Scenario: An interrupted download never serves
- **WHEN** a transfer stops mid-body
- **THEN** the served snapshot path holds no file, the partial artifact stays outside it, and the next resolve replaces the partial and completes the fetch byte-identically
- Proved by: host test `an_interrupted_download_never_loads_and_is_replaced` in `crates/colcheia-executor` (the fake hub aborts the body mid-stream) (planned; not built)

#### Scenario: Concurrent fetches leave one valid home
- **WHEN** two concurrent fetches of one absent revision run against one home
- **THEN** both answer a valid snapshot directory holding identical bytes, and a lock-acquisition timeout, where one occurs, is a typed error — the home is never corrupted
- Proved by: host test `two_concurrent_fetches_leave_one_valid_home` in `crates/colcheia-executor` (planned; not built)

### Requirement: Hub failures answer as typed refusals

A hub that cannot serve the pinned revision — unreachable, silent past the
executor's fetch deadline, revision unknown, file missing, disk full, a
lock wait timed out — SHALL answer a typed error naming the repository id,
the revision and the home path. The engine SHALL never fall back to
another revision, another runtime or an empty router. Credentials SHALL
come only from the hub's standard environment variable and SHALL never
appear in a log line or an error text.

#### Scenario: An unreachable hub is a typed refusal
- **WHEN** the endpoint does not answer — or accepts the connection and the transfer does not finish within the executor's fetch deadline, which bounds the connect and the total transfer wall with bounded retries — and the home lacks the revision
- **THEN** the startup answers a typed error naming the repository id, the revision and the home path — a deadline expiry is that same typed refusal, never an open wait; the refused start's exit belongs to the audio-serving requirement "The engine is loaded and warmed before serving starts", whose "A failed warm-up refuses to serve" scenario names the refused checkpoint
- Proved by: host test `an_unreachable_hub_is_a_typed_refusal` in `crates/colcheia-executor` — both arms: a connection the fake hub refuses, and a body it accepts and never completes within the deadline (planned; not built)

#### Scenario: An unknown revision is refused, never rerouted
- **WHEN** the hub answers that it does not know the pinned revision
- **THEN** the answer is the typed unknown-revision refusal — never a fetch of a branch head or any other revision
- Proved by: host test `an_unknown_revision_is_refused_never_rerouted` in `crates/colcheia-executor` (planned; not built)

#### Scenario: The token never appears in a refusal or a log line
- **WHEN** a token is set in the hub's standard environment variable and any refusal happens
- **THEN** neither the rendered error text nor any log line carries the token's value
- Proved by: host test `the_token_never_appears_in_a_refusal_or_log_line` in `crates/colcheia-executor` (planned; not built)
