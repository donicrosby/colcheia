# Design: Detector weights from a remote source

## Context

The voice-activity detector's weights currently arrive as a `PathBuf` through
`VOICE_ACTIVITY_BASELINE_WEIGHTS` (or `--detector-weights`), read directly by
clap. The detector's loader (`colcheia-voice-activity/src/loader.rs`) accepts
bytes through `load_network_from_bytes` and proves every source tensor's key
(name and shape) before any tensor loads. The file's format (ONNX or
safetensors) is chosen by `DetectorConfig`'s constant default
(`WeightsFile::BaselineOnnx` for the default; the operator explicitly selects
the file). The loader's tensor-name check is a validation — the format is
decided before the loader sees the bytes. The crate bundles no weights; the
operator supplies the file.

The model's source already resolves from a local directory or a hub reference
(`org/name`) with an optional revision pin, through
`colcheia-executor/src/checkpoint.rs`'s `CheckpointSource` and the
`HubCheckpointLoader` over `hf-hub` 1.0.0. The hf-hub dependency is configured
with `blocking` and `rustls-tls` features, which bring in `reqwest` (an async
HTTP client with rustls) and `futures`. VERIFIED: workspace `Cargo.toml` line 7
and `Cargo.lock` entries for `hf-hub` 1.0.0 and `reqwest` 0.13.5, read at the
tip `2fb70a79`.

The measured detector file is the ONNX asset bundled in faster-whisper 1.2.1:
repository `SYSTRAN/faster-whisper` (MIT), tag `v1.2.1` → commit
`65882eee9f5cdbeeb2d877f1131d48cf241b327d`, path
`faster_whisper/assets/silero_vad_v6.onnx`, 1,245,151 bytes, sha256
`4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`. VERIFIED:
GitHub API at the tag and the contents endpoint; the recorded hash is in
`crates/colcheia-voice-activity/golden/PROVENANCE.json`.

## Goals / Non-Goals

**Goals:**
- Accept a remote reference (hub, git, or release) for the detector weights
- Pin the default to the measured file's upstream home at a commit — git's own
  content addressing is the integrity; no hash check is layered on top
- Fetch at startup before the detector is constructed; fail fast on any error
- Keep the local path as the operator's override

**Non-Goals:**
- No remote default for the safetensors export (see proposal)
- No fallback to a different file — the cache serves the same file from a successful earlier fetch
- No automatic format detection beyond what the key-proof loader already does

## Decisions

### The weights reference grammar

The variable `VOICE_ACTIVITY_BASELINE_WEIGHTS` accepts one of:

1. **A local path** — any value that is an existing file (not a directory).
   Detected by the absence of a scheme prefix and a colon before the first
   slash. Backward-compatible with today's behavior.

2. **A hub reference** — `org/name:file@<revision>` where `org/name` is the
   repository, `file` is the filename, and `@<revision>` is optional. An
   omitted revision selects the hub's latest. The reference splits at its
   first `:` — `org/name` (a repository id, which cannot contain `:`) is the
   repository, and everything after it is the file name and optional revision
   (so `org/name:a:b@v1` names file `a:b` at revision `v1`). The reference
   splits at its last `@`: the revision is everything after it, the file name
   may contain `@`, and a revision containing `@` is therefore impossible by
   construction. A reference whose last `@` is followed by nothing (an
   empty revision) is refused at parse with the existing malformed-source
   typed error. The parser extracts the revision from the reference and
   the composition layer passes it to the hub fetch.

3. **A git reference** — `git+<url>#<revision>:<path>` where `<url>` is an
   https git repository URL; `<revision>` names the commit, tag, or branch
   and runs to the first `:` of the fragment; `<path>` is the file path
   within the repository at that revision, everything after the first
   `:` of the fragment. The revision is required in the fragment.

4. **A release reference** — `release:<owner>/<repository>#<tag>:<asset>` where
   `<tag>` is a release tag and `<asset>` is the filename of the release asset.

The variable's default is a git reference carrying its commit. Its validation
passes the reference alone to the parser. The separate revision variable is
removed; the revision is part of the reference. The parser takes the reference
alone, and the startup line's fields come from its parsed source.

**Rationale:** The git form mirrors the `git clone` URL convention (scheme
prefix, fragment for the revision and path). The release form uses the GitHub
API convention (`owner/repo`). The hub form extends the existing `org/name`
pattern with a filename and an optional inline revision.

**Alternatives considered:**
- A single URL with content-type detection: ambiguous — `https://` could be a
  git repository, a release API, or a raw file. The scheme prefix disambiguates.
- Separate variables per source kind: proliferates configuration. One variable
  with a grammar is one decision for the operator.
- Using `:` as the revision separator in the git form (`git+<url>:<rev>:<path>`):
  colons appear in URLs (port numbers). The `#` fragment is the standard URL
  fragment and does not appear in https repository URLs.

### The git fetch — `gix` over the git CLI

The git reference form needs to fetch one file at one revision from a remote
repository. Two options:

| Criterion | `gix` (gitoxide) | `git` CLI subprocess |
|---|---|---|
| License | MIT / Apache 2.0 | GPLv2 only |
| Image footprint | Adds the `gix` crate (~2 MB compiled) | Requires `git` in the runtime image (~30 MB for `git` package) |
| Fetch strategy | Shallow fetch of one ref and one blob; no working tree | `git clone --depth=1 --filter=blob:none` then `git show` |
| Blob integrity | Content-addressed by blob id | Content-addressed by blob id |
| Maintenance | Pure Rust — no system dependency, no subprocess | Subprocess management, platform-specific path resolution, stderr parsing |
| Build time | Adds compile time to the executor crate | No compile-time cost |

**Recommendation: `gix`.** The license is permissive (MIT/Apache), the fetch
is shallow and single-purpose, the blob is content-addressed by its id — the
commit names the tree, the tree names the blob — and the image carries no
`git` binary. The `git` CLI is GPLv2 and
requires it in the runtime image — a 30 MB addition for one `git show` call.
The `gix` dependency enables the `blocking-network-client` and
`blocking-http-transport-reqwest-rust-tls` features with `gix`'s default
features on: the blocking reqwest transport over rustls — one HTTP/TLS stack,
the one `hf-hub` already brings.

**Integrity.** This project performs no hash check over the fetched bytes. The
git form identifies the blob by commit and path, and a commit is a content
address: it names its tree, the tree names the blob, so the pinned commit is
the file — any change to the file is a new commit, which the pin refuses. That
is git's own model, not a check layered on top of it. `gix` is not in the
local registry, so no claim about its internals is made here, and none is
needed: the commit is the anchor whether or not the library verifies object
ids itself. Transit is TLS. A mutable reference — a tag in the git or release
form, `latest` or a branch on the hub — is the operator's explicit choice of a
moving target, exactly as an unpinned hub reference is today. The measured
file's sha256 stays what it always was: a measurement fact recorded in
`crates/colcheia-voice-activity/golden/PROVENANCE.json`, not a runtime check.

### The release fetch — reuse `reqwest`

The release form fetches an asset from the GitHub releases API
(`GET /repos/{owner}/{repo}/releases/tags/{tag}` → the asset's
`browser_download_url` → download the asset). This needs an HTTP client.

The tree already carries `reqwest` through `hf-hub`'s `rustls-tls` feature.
VERIFIED: `Cargo.lock` lists `reqwest` 0.13.5 as a dependency of `hf-hub`.

**Decision:** Add `reqwest` as a direct dependency of `colcheia-executor` (or a
new small module), reusing the same TLS backend. The release fetch is a small
type — a function that takes `owner`, `repo`, `tag`, and `asset` and returns
bytes — behind the executor's own interface. No generic "downloader"
abstraction.

**Redirect policy.** `reqwest` 0.13.5's default redirect policy is
`Policy::limited(10)` — up to 10 hops, no scheme-downgrade refusal
(`https_only` is false by default). GitHub release assets redirect from
`github.com` to `objects.githubusercontent.com`. The client SHALL be
built with `https_only(true)` so that a redirect from HTTPS to HTTP is
refused (reqwest returns an error). The design allows at most 10 hops and
refuses any scheme downgrade. (Sources: `reqwest-0.13.5/src/redirect.rs:4-5`
for the default, `:160-164` for `Default`, `:273-291` for
`TowerRedirectPolicy`'s `https_only` flag.)

**Alternatives considered:**
- `ureq` (blocking HTTP): simpler but adds a second HTTP client. `reqwest` is
  already in the tree and compiled.
- `hf-hub`'s own API: `hf-hub` only speaks the HuggingFace Hub API, not the
  GitHub releases API.

### Integrity — the commit is the anchor; no hash check

The default is pinned by commit, and a commit is a content address: the file
cannot change under it. An operator-supplied reference is the operator's — a
commit pins it, a tag or a branch lets it move, and the operator chose which.

The key-proof loader (`load_network_from_bytes`) already checks tensor names
and shapes regardless of the source. VERIFIED: `crates/colcheia-voice-activity/src/loader.rs`
— the `KeyProof` type enumerates expected tensor keys, and `load_network_from_bytes`
refuses any file whose tensors do not match.

**Rationale:** A commit-pinned source cannot silently change the detector: any
change to the file is a new commit, which the pin refuses. A hash over the
bytes would add a variable, a dependency and an error path for no protection
the commit does not already give, so this project performs none. An operator
who names a tag, a branch or `latest` accepts a moving target by naming it.

### Fetch at startup, fail fast

All three remote forms are resolved in the model-load step at startup, before
the detector is constructed. A transient failure may use a cached copy as
specified by the cache requirement; a non-transient refusal, or a transient
failure without a cached copy, is a typed startup error (a new variant of
`StartupError` or a new error type in the executor) naming the source and
revision, and the process exits. The server never runs without its detector.

**Rationale:** The detector is not optional — the server cannot transcribe
without it. A silent fallback to a different file changes the detector's
behavior without the operator's knowledge.

### Where the machinery lives

The fetch machinery lives in `colcheia-executor/src/checkpoints/`, beside
the existing `hub/` module. The current single module
`checkpoints/detector_weights.rs` holds everything — the grammar, the git
fetch, the release fetch, the cache store, and the error variant constructors — all
returning `DetectorWeightsError`. The git, release and cache machinery is
specified as checkpoint modules any model composes, the
way the hub module is: one module per concern, each taking plain strings and
knowing no model. What follows is the module split, the error types, the
error mapping at the detector boundary, and the move rule the build follows.

#### The three new modules

The work extracts three modules from `detector_weights.rs`, placed under
`checkpoints/` beside the existing `hub/`:

- **`checkpoints/git.rs`** — The generic git fetch: the `GitFileFetch` trait
  (return type: `Result<Vec<u8>, GitFetchFailure>`) and its
  `GixGitFileFetch` implementation, `GitFetchFailure` (its three variants:
  `Transient { cause: TransientCause }`, `Refused { status: u16 }`, and
  `Failed { source }` — the `Failed` variant carries `GitFileError` after
  the move), `TransientCause`, the gix-error classification
  (`git_fetch_error`, `transport_failure`, `status_failure`,
  `revision_unknown`), `git_revision_is_pinned`, `git_host`, and
  the supporting functions `fetch_git_file_at`,
  `git_revision_candidates`, and `git_transport_error`.  The return type
  `GitFileRequest` is the module's request descriptor, private.  Every function
  takes plain strings and knows no model.  The module's own error type is
  `GitFileError` (below).

- **`checkpoints/release.rs`** — The generic release HTTP fetch: the
  `ReleaseHttp` trait and its `ReqwestReleaseHttp` implementation, the
  release status check (`check_release_status`), `release_api_url`,
  `release_asset_url`, `release_fetch_error`, and the response-parsing
  functions.  Every function takes plain owner/repo/tag/asset strings and
  knows no model.  The module's own error type is `ReleaseAssetError`.

- **`checkpoints/cache.rs`** — The generic cache store: the public
  constructor `cache_file_for(kind, repository_key, reference, file)`;
  `read_cached(path) -> Option<Vec<u8>>` (an absent or unreadable file is a
  cache miss — the composition layer re-fetches on a miss), and `store_cached`
  (the temp-file-and-rename atomic store).  Every function takes plain path
  strings and knows no model.  The module's own error type is
  `WeightsCacheError`.

The two component validators stay where their callers are:
`is_plain_component` (`checkpoints/home.rs:268`, `pub(crate)`, imported by
`detector_weights.rs:17`) is unmoved and stays in `home.rs`;
`has_plain_components` (`detector_weights.rs:203-210`) stays in
`detector_weights.rs` with the grammar parsers that call it.  `cache.rs`
imports neither.

`detector_weights.rs` keeps its grammar parser, its outcome types, its
repository-key constructor (`git_repository_key`), the composition functions
`fetch_git_weights`, `fetch_release_weights_cached`,
`fetch_release_weights` and `fetch_release_weights_with`, and the
`fetch_detector_weights*` top-level functions — every function that composes
two modules stays here,
and so do `git_cache_file` and `release_cache_file`, the per-source
cache constructors, each becoming a thin call on `cache_file_for` with the
same arguments they take today.  Their call sites (`fetch_git_weights:773`,
the tests module `:1253`, `:2264-2496`) and the three key tests
(`a_git_cache_key_names_its_host_and_repository`,
`cache_paths_for_accepted_sources_stay_within_root`,
`two_git_endpoints_differing_only_by_port_cache_two_files`) assert the
same behavior after the move, exactly as the hub module's composition is in its
consumer today.  `GitRefusal` and `RELEASE_HOST`, each used only by staying
functions, stay in `detector_weights.rs`.  The cache-first read and the transient-failure fallback
live in `detector_weights.rs`, not in `cache.rs`: matching
`GitFetchFailure::Transient` needs the git error, and the boundary forbids
`cache.rs` from learning one.  `startup.rs` is unchanged.
`checkpoints/mod.rs` re-exports the public symbols the server crate imports,
exactly as it does for `hub/`.

#### The error types

Each module owns one typed error.  `DetectorWeightsError` carries two as
`#[from]` variants: `ReleaseAsset(#[from] ReleaseAssetError)` and
`WeightsCache(#[from] WeightsCacheError)`, each marked
`#[error(transparent)]` so the startup line's error text does not change.
Git gets none — its four
variants on `DetectorWeightsError` are the carriers.

- **`GitFileError`** (`git.rs`) — what failed a git file fetch at the
  generic level.  Every variant the code already produces under the git error
  classification is a variant here, with the same field names and types:
  `RevisionUnknown { host, revision }` (the repository has no such revision),
  `PathAbsent { host, revision, path }` (the commit's tree has no file at the
  path), `Transport { host, revision, source }` (a transport failure not an
  unreachable repository or unknown revision), and `Unreachable { host,
  revision, source }` (the transport could not connect, or the URL names no
  repository).  `source` fields stay `Box<dyn std::error::Error + Send +
  Sync>`.  `GitFileFetch::fetch_file` returns `Result<Vec<u8>, GitFetchFailure>`.
  `GitFetchFailure::Failed` carries a `GitFileError` after the move (the
  manual mapping in `fetch_git_weights` extracts it).

- **`ReleaseAssetError`** (`release.rs`) — what failed a release asset
  fetch.  Every variant the code already has moves here: variant names drop
  the module's prefix (`Release`-), fields intact: `Status { owner, repo, tag, asset, status }` (was
  `ReleaseStatus` — a non-success HTTP status), `InvalidResponse { owner,
  repo, tag }` (was `InvalidReleaseResponse` — the release document is not a
  JSON object with an asset list), `AssetAbsent { owner, repo, tag, asset }`
  (was `ReleaseAssetAbsent` — no asset with the named file), `AssetDuplicated
  { owner, repo, tag, asset }` (was `ReleaseAssetDuplicated` — more than one
  asset with the same file name), and `Fetch { owner, repo, tag, asset,
  source }` (was `ReleaseFetch` — sending the request or reading the response
  failed; `source` stays `Box<dyn std::error::Error + Send + Sync>`).

- **`WeightsCacheError`** (`cache.rs`) — what failed a cache store.  One
  variant: `Store { path, source }` (variant name drops the module's prefix
  — was `CacheStore`; creating the
  directory, the temp file, writing or persisting failed; fields unchanged).

#### Error variant mapping: old `DetectorWeightsError` → where it lives now → how `detector_weights.rs` maps it

The table covers every variant of `DetectorWeightsError` at the base tip.
Parser variants stay where the parser is.  Fetch and store variants that no
other crate names move to their module errors.  Two outer git wrapper
variants stay on `DetectorWeightsError` because integration tests match them
by name; their `source` field carries the typed `GitFileError` where it
carried the old failure today.  Release and cache errors become `#[from]`
variants so the existing `?` sites in `fetch_detector_weights_by` compile
unchanged.

| Old variant (DetectorWeightsError) | Where it lives now | How detector_weights.rs maps it |
|---|---|---|
| `UnrecognizedReference` | Stays on `DetectorWeightsError` | Unchanged — the parser constructs it directly |
| `InvalidReleaseReference` | Stays on `DetectorWeightsError` | Unchanged |
| `InvalidHubReference` | Stays on `DetectorWeightsError` | Unchanged |
| `InvalidGitUrl` | Stays on `DetectorWeightsError` | Unchanged — stays in `detector_weights.rs` |
| `InvalidGitReference` | Stays on `DetectorWeightsError` | Unchanged — stays in `detector_weights.rs` |
| `MissingGitRevision` | Stays on `DetectorWeightsError` | Unchanged |
| `LocalRead` | Stays on `DetectorWeightsError` | Unchanged — local read is detector-specific |
| `HubFetch` | Stays on `DetectorWeightsError` | Unchanged — hub fetch is detector-specific |
| `GitUnreachable` | Stays on `DetectorWeightsError` | Mapped from `GitFetchFailure::Transient { .. }` in `fetch_git_weights`; fields unchanged |
| `GitRevisionUnknown` | Stays on `DetectorWeightsError` | Mapped from `GitFileError::RevisionUnknown` in `fetch_git_weights`; fields identical |
| `GitPathAbsent` | Stays on `DetectorWeightsError` | Mapped from `GitFileError::PathAbsent` in `fetch_git_weights`; fields identical |
| `GitTransport` | Stays on `DetectorWeightsError` | Mapped from `GitFetchFailure::Refused { .. }` and the transport failures in `fetch_git_weights`; fields unchanged |
| `ReleaseStatus` | Moves to `ReleaseAssetError::Status` | `#[from]` — `?` at the `fetch_release` call inside `fetch_release_weights_cached` (detector_weights.rs:835) converts it; the call site in `fetch_detector_weights_by` compiles unchanged |
| `InvalidReleaseResponse` | Moves to `ReleaseAssetError::InvalidResponse` | `#[from]` |
| `ReleaseAssetAbsent` | Moves to `ReleaseAssetError::AssetAbsent` | `#[from]` |
| `ReleaseAssetDuplicated` | Moves to `ReleaseAssetError::AssetDuplicated` | `#[from]` |
| `ReleaseFetch` | Moves to `ReleaseAssetError::Fetch` | `#[from]` |
| `CacheStore` | Moves to `WeightsCacheError::Store` | `#[from]` — `?` at the `store_cached` call sites in `fetch_git_weights` and `fetch_release_weights_cached` converts it automatically |

`DetectorWeightsError` gains one `From<ReleaseAssetError>` impl, one
`From<WeightsCacheError>` impl, and no `From<GitFileError>` impl — the four
inner git variants stay on `DetectorWeightsError` and are mapped back
manually in `fetch_git_weights`.  The manual mapping is a match on the `GitFetchFailure::Transient` and
`::Refused` arms and the inner four `GitFileError` variants under the
`::Failed` arm, returning the
corresponding `DetectorWeightsError` variants with their fields intact.  This
is one of the boundary changes the move rule sanctions.

#### The move rule

A moved function's body is identical to the base apart from:
- its module path,
- the error type's name in `Err(..)`, `?`, and return positions — the
  module's error replaces `DetectorWeightsError` there, variant for variant,
  with variant names that drop the module's prefix and fields intact, and
- the boundary changes this section lists: the `CopyOrigin` type (
  Exceptions, below), the duplicate segment removal, the
  `GitFileError`-to-`DetectorWeightsError` mapping in `fetch_git_weights`
  (the match on `GitFetchFailure` and `GitFileError` variants), the
  `ReleaseHttp` trait's return type (which becomes `ReleaseAssetError`),
  `fetch_release_weights`' return type (which becomes `ReleaseAssetError`),
  `GitFetchFailure::Failed`'s field type (which becomes `GitFileError`), and
  the `store_cached` return type (which becomes `WeightsCacheError`).

#### Exceptions to the identical-body rule

Three exceptions, written as such:

1. **The outcome type.**  `fetch_git_weights` and
   `fetch_release_weights_cached` return `DetectorWeightsOrigin` today.  The
   generic cache policy in `cache.rs` cannot name a detector type, so the
   origin enum is defined in `cache.rs` as `CopyOrigin { Fetched, Cached }`
   and `detector_weights.rs` keeps the old name alive as `pub type
   DetectorWeightsOrigin = CopyOrigin;`.  The server crate's
   `DetectorWeightsOrigin::Cached` paths compile unchanged.  The two fetch
   functions' bodies differ in that type's name only.

2. **The duplicate path-segment refusal.**  `git_repository_key`
   (detector_weights.rs:671-680, 689-695) — which stays in
   `detector_weights.rs` — scans path segments twice: once
   in the combined any-scan that also checks the host, and again in the build
   loop, and the second scan can never fire because the first returns the
   same error.  The function collapses them to one scan, one refusal.
   This is a behavior-identical simplification to a staying function.

3. **The git error wrapper variants.**  `DetectorWeightsError::GitTransport`
   and `DetectorWeightsError::GitUnreachable` stay on
   `DetectorWeightsError` with their names — the integration tests at
   `crates/colcheia-executor/tests/detector_weights_cache.rs:294,318` match
   them by name.  They carry the module error `GitFileError` (boxed) where
   they carry the old failure today.  Git therefore gets no `#[from]`
   variant; the boundary mapping is the manual match in `fetch_git_weights`.
   The integration tests' match arms
   at `crates/colcheia-executor/tests/detector_weights_cache.rs:294,318`
   destructure by field names and name no source type — they are unchanged.

The parser variants the server tests match — `UnrecognizedReference`,
`InvalidReleaseReference`, `MissingGitRevision`, `InvalidGitReference` at
`crates/colcheia-audio-server/tests/detector_weights_config.rs:370,391,412,436,460`
— stay on `DetectorWeightsError` because the parser stays.  The server's
startup code (`startup.rs:251`) holds the error as `Box<DetectorWeightsError>`
and has no named variant match — it compiles unchanged.

A reference scan at the base finds every use of `ReleaseStatus`,
`InvalidReleaseResponse`, `ReleaseAssetAbsent`, `ReleaseAssetDuplicated`,
`ReleaseFetch` and `CacheStore` inside `detector_weights.rs`
(`:709-734`, `:1085-1239`, tests `:1806-2120`); no construction or match site
outside the file uses them (their definition sites are in `error.rs`).

No module under `checkpoints/` other than `detector_weights.rs` names a
`DetectorWeights*` type.  `crates/colcheia-audio-server` compiles without a
change other than import paths (`git diff --stat -- crates/colcheia-audio-server`
shows `use` lines only, or nothing).  No new trait, generic parameter, or
abstraction is introduced beyond the traits that already exist.

## Risks / Trade-offs

- **`gix` compile time.** `gix` is a large crate. The manifest keeps its
  default features on with the `blocking-network-client` and
  `blocking-http-transport-reqwest-rust-tls` features enabled, so the build
  compiles the default feature tree as well as the transport. The
  compile-time cost is paid once per clean build.
- **GitHub API rate limits.** The release fetch hits the GitHub API
  unauthenticated (60 requests/hour/IP). Mitigation: the fetch happens once at
  startup. A git reference URL carries credentials the way git carries them
  (`https://user:token@host/owner/repo#commit:path`) — accepted as written,
  nothing to find or configure; the startup line never carries a URL, so they
  stay out of the log. The release path calls the API unauthenticated, so a
  private release asset answers not-found; a private repository is reached
  through the git form. For the hub path, `hf-hub` 1.0.0 reads the
  `HF_TOKEN` environment variable (priority: `HF_TOKEN` env → `HF_TOKEN_PATH`
  file → `$HF_HOME/token` file; `hf-hub-1.0.0/src/client.rs:559-592`).
- **Offline startup after the first fetch.** The cache removes the startup
  reach for the network after the first fetch. A pinned source (the default at a commit sha, a
  release at a tag) is cache-first — after the first successful fetch the
  server starts offline without any network request, exactly as hf-hub's
  pinned-revision path does (`hf-hub-1.0.0/src/repository/download.rs:408-413`:
  when the revision is a commit hash and `force_download` is false, the
  snapshot path is returned directly). A moving source (a branch, `latest`) is
  network-first but falls back to the cached copy on a transient failure
  defined by the detector weights cache requirement in `specs/audio-serving/spec.md`
  (`hf-hub-1.0.0/src/repository/download.rs:422-428`: a transient error with
  `force_download` false resolves from cache only). The startup log line names
  the source, the reference, and that the copy is cached.
- **Tag movement.** The default pins a commit sha, not a tag. An operator who
  names a tag in the git or release form accepts that tags move — a re-uploaded
  release asset is the release owner's change under the same tag, and no hash
  check catches it, by decision. The hub form's `latest` or a branch is the
  same choice.
- **The default uses the git form, not the release form.** The measured file
  lives in a git tree (faster-whisper's repository), so the git form is the
  natural home. The release form is for operators who prefer a release asset.

## Cache path and behavior

The cache model follows `hf-hub` 1.0.0: a pinned source is cache-first,
a moving source is network-first with a transient-error fallback. For the
git form, a pinned reference is either a full forty-hex commit id or a full
`refs/tags/<name>` reference, decided by `git_revision_is_pinned` in
`git.rs`. A short tag name is moving: it is checked on
the network at each start because it cannot be distinguished from a branch
when offline. The hub form uses hf-hub's own cache; the git and release forms
use this project's cache layout.

### Cache path

For the git and release forms, each cached file lives at:

```
<cache root>/<kind>/<host>/<owner>/<repository>/<reference>/<file>
```

- `<kind>`: `git` or `release`
- `<host>`: the hostname from the URL (e.g. `github.com`)
- `<owner>/<repository>`: the repository coordinates
- `<reference>`: the reference as named — a commit sha, a tag, or a branch
  name (so a branch keeps its last fetched copy at the branch's name)
- `<file>`: the filename within the repository or the release asset name

The reference is stored as named — a branch `main` has path component
`main`, a tag `v1.2.1` has `v1.2.1`, a commit sha has the full sha. The
operator names the reference and gets the cache under that name.

### Hit rules per form

- **Git at a commit sha.** Cache-first. If the file exists at the cache
  path for that commit sha, no network request is made at all
  (`hf-hub-1.0.0/src/repository/download.rs:408-413` — when the revision
  is a commit hash and `force_download` is false, the snapshot path is
  returned directly). The default source (unset) is a git reference at a
  commit sha, so the second startup is offline-capable.

- **Git at a full `refs/tags/<name>` reference.** Cache-first, like a release tag. If the file is already cached for that full reference, use it without a network request. A tag may move at
  the source; naming a short tag accepts that choice — the short tag is
  checked on the network at each start.

- **Git at a branch.** Network-first. The resolver fetches the branch
  tip; when a transient failure as defined by the detector weights cache
  requirement in `specs/audio-serving/spec.md` occurs and a cached copy exists
  from an earlier fetch, the cached copy is served
  (`hf-hub-1.0.0/src/repository/download.rs:422-428`: on transient error with
  `force_download` false, resolves from cache only). A non-transient refusal
  (not found, unauthorized, forbidden) is the typed error already defined.

- **Release at a tag.** Cache-first. Tags in the release form are pinned
  by convention (they live in the reference grammar as `<tag>`, not a
  branch resolution), so the hit rule matches the commit-sha rule: check
  the cache, serve if present, fetch and store only on miss.

- **The hub at a pinned revision.** A full forty-hex commit or a full tag name
  (`refs/tags/<name>`) is pinned and cache-first: once its file has been
  fetched and cached, startup makes no network request. The hub form uses the
  hub cache, without a second copy. VERIFIED: `hf-hub-1.0.0/src/repository/download.rs:408-413`
  gives this fast path for commits; tag cache-first handling is required here,
  not asserted as hf-hub behavior.

- **The hub at a branch, a short tag, or without a revision.** A branch, a short
  tag name, or an absent revision is moving: attempt the network first and use
  the matching cached copy on a transient failure; refuse with a typed error
  when no copy exists. A refusal does not fall back.

- **Local path.** Never cached. Never falls back.

### Fallback log line

When a transient failure causes the server to serve a cached
copy, the startup log line carries the source kind, the host (for git
and release), the repository, the reference, and the word `cached`:

```
detector weights: git github.com SYSTRAN/faster-whisper main (cached)
```

The log line reads the same for a network-first miss that found the cache
and for a cache-first hit — the `(cached)` suffix is the only difference
from a fresh fetch line. A refusal from the remote (not found,
unauthorized, forbidden) produces the typed error with no `(cached)` and
the cache is not consulted because a refusal from the source means the
file is gone from the source.

### Atomic store and partial download

The download lifecycle mirrors `hf-hub-1.0.0/src/repository/download.rs:550-576`:
the bytes land in a `<file>.incomplete` temporary file beside the cache
location; only after the fetch completed is the temporary file atomically
renamed into place (`std::fs::rename` on the same filesystem is atomic on
Unix). A fetch that errors or ends early removes the temporary file and
leaves no partial content behind — a missing cache file is treated the
same as a cold cache.

The project's cache takes no lockfile: each startup fetches into its own uniquely named incomplete file and atomically renames it, so two startups fetching the same reference each fetch and rename, the later rename wins, a reader sees one complete file or the other and never a partial file, and the duplicate fetch costs bandwidth only; unlike `hf-hub` 1.0.0, which takes a lock around a download (`hf-hub-1.0.0/src/repository/download.rs:549`), this project relies on the incomplete file and atomic rename as its only coordination because the rename already provides the complete-file invariant.

## Open Questions

None. The scope is set: the default is the measured file
from its upstream home, and the grammar covers the three source kinds.
