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

2. **A hub reference** — `org/name:file` where `org/name` is the repository
   and `:file` is the filename within it. Uses the executor's existing
   `HubCheckpointLoader` (hf-hub). The revision is taken from
   `VOICE_ACTIVITY_BASELINE_REVISION` (or `--detector-revision`).

3. **A git reference** — `git+<url>#<revision>:<path>` where `<url>` is an
   https git repository URL, `<revision>` is a commit sha, and `<path>` is the
   file path within the repository at that revision. The revision is a full
   commit sha (tags move; a commit sha is the pin). When the revision is
   omitted from the URL fragment, `VOICE_ACTIVITY_BASELINE_REVISION` supplies
   it.

4. **A release reference** — `release:<owner>/<repository>#<tag>:<asset>` where
   `<tag>` is a release tag and `<asset>` is the filename of the release asset.
   The tag is part of the reference itself (no separate revision variable for
   releases).

**Rationale:** The git form mirrors the `git clone` URL convention (scheme
prefix, fragment for the revision and path). The release form uses the GitHub
API convention (`owner/repo`). The hub form reuses the existing `org/name`
pattern from `MODEL` with a `:file` suffix to select one file.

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

### Where the fetch lives

The fetch logic lives in `colcheia-executor`, beside the existing
`HubCheckpointLoader`. A new module `checkpoints/detector_weights.rs` (or
similar) holds:

- A `DetectorWeightsSource` enum (local path, hub reference, git reference,
  release reference)
- A `fetch_detector_weights` function that resolves the source to bytes
- The hub path reuses `HubCheckpointLoader`'s API for fetching a single file
- The git path uses `gix` for a shallow fetch of one blob
- The release path uses `reqwest` for the GitHub releases API

The server's `startup.rs` calls this function and passes the bytes to
`load_network_from_bytes`. The config module parses the grammar into the enum.

**Rationale:** The executor already owns the hub client and the checkpoint
resolution. The detector weights fetch is the same shape — a remote source
resolved to bytes — and belongs in the same crate.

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
`refs/tags/<name>` reference. A short tag name is moving: it is checked on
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

- **Git at a tag.** Cache-first, like a release tag. If the file is already
  cached for that tag, use it without a network request. A tag may move at
  the source; naming it accepts that choice.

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

- **Hub at a pinned revision.** hf-hub's own cache handles it — the hub
  form delegates entirely to hf-hub, and hf-hub returns the cached
  snapshot for a commit-pinned revision without any network request
  (`hf-hub-1.0.0/src/repository/download.rs:408-413`). This project does
  not write a second copy.

- **Hub at `latest`.** hf-hub's own cache handles it — the hub form
  delegates entirely to hf-hub, and hf-hub's transient-error fallback
  serves the cached copy when the network is unreachable (same path as
  above, lines 422-428).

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

None. The owner's direction settles the scope: the default is the measured file
from its upstream home, and the grammar covers the three source kinds he named.
