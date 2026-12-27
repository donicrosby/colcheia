# Design: Detector weights from a remote source

## Context

The voice-activity detector's weights currently arrive as a `PathBuf` through
`VOICE_ACTIVITY_BASELINE_WEIGHTS` (or `--detector-weights`), read directly by
clap. The detector's loader (`colcheia-voice-activity/src/loader.rs`) accepts
bytes through `load_network_from_bytes` and proves every source tensor's key
(name and shape) before any tensor loads — the format (ONNX or safetensors) is
distinguished by the tensor names present. The crate bundles no weights; the
operator supplies the file.

The model's source already resolves from a local directory or a hub reference
(`org/name`) with an optional revision pin, through
`colcheia-executor/src/checkpoint.rs`'s `CheckpointSource` and the
`HubCheckpointLoader` over `hf-hub` 1.0.0. The hf-hub dependency is configured
with `blocking` and `rustls-tls` features, which bring in `reqwest` (an async
HTTP client with rustls) and `futures`. VERIFIED: workspace `Cargo.toml` line 7
and `Cargo.lock` entries for `hf-hub` and `reqwest`, read at commit
`96a666ed0d14`.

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
- Pin the default to the measured file's upstream home with integrity checking
- Fetch at startup before the detector is constructed; fail fast on any error
- Keep the local path as the operator's override

**Non-Goals:**
- No remote default for the safetensors export (see proposal)
- No fallback file if the fetch fails
- No automatic format detection beyond what the key-proof loader already does

## Decisions

### Decision 1: Grammar for the weights reference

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

### Decision 2: The git fetch — `gix` over the git CLI

The git reference form needs to fetch one file at one revision from a remote
repository. Two options:

| Criterion | `gix` (gitoxide) | `git` CLI subprocess |
|---|---|---|
| License | MIT / Apache 2.0 | GPLv2 only |
| Image footprint | Adds the `gix` crate (~2 MB compiled) | Requires `git` in the runtime image (~30 MB for `git` package) |
| Fetch strategy | Shallow fetch of one ref and one blob; no working tree | `git clone --depth=1 --filter=blob:none` then `git show` |
| Blob integrity | Content-addressed by blob id; `gix` verifies on read | `git` verifies on read |
| Maintenance | Pure Rust — no system dependency, no subprocess | Subprocess management, platform-specific path resolution, stderr parsing |
| Build time | Adds compile time to the executor crate | No compile-time cost |

**Recommendation: `gix`.** The license is permissive (MIT/Apache), the fetch
is shallow and single-purpose, the blob is content-addressed and verified on
read, and the image carries no `git` binary. The `git` CLI is GPLv2 and
requires it in the runtime image — a 30 MB addition for one `git show` call.
The `gix` crate compiles to a small addition in the executor binary, and its
feature set is narrow: `gix` with `blob` and `transport` features (no
`worktree`, no `index`, no `revision` walking — just fetch one blob by id).

The `gix` crate's blob read verifies the blob id: when you request a blob by
its sha, `gix` reads the object from the pack and hashes it, comparing against
the requested id. VERIFIED: `gix` documentation at the latest release — the
`gix::objs::Object::decode()` path hashes the decoded bytes. This means a git
reference pinned to a commit sha gets content-addressed integrity for free: the
blob's id is a sha1 of the content, and `gix` refuses a mismatch.

### Decision 3: The release fetch — reuse `reqwest`

The release form fetches an asset from the GitHub releases API
(`GET /repos/{owner}/{repo}/releases/tags/{tag}` → the asset's
`browser_download_url` → download the asset). This needs an HTTP client.

The tree already carries `reqwest` through `hf-hub`'s `rustls-tls` feature.
VERIFIED: `Cargo.lock` lists `reqwest` 0.12.x as a dependency of `hf-hub`.

**Decision:** Add `reqwest` as a direct dependency of `colcheia-executor` (or a
new small module), reusing the same TLS backend. The release fetch is a small
type — a function that takes `owner`, `repo`, `tag`, and `asset` and returns
bytes — behind the executor's own interface. No generic "downloader"
abstraction.

**Alternatives considered:**
- `ureq` (blocking HTTP): simpler but adds a second HTTP client. `reqwest` is
  already in the tree and compiled.
- `hf-hub`'s own API: `hf-hub` only speaks the HuggingFace Hub API, not the
  GitHub releases API.

### Decision 4: Integrity — sha256 for the default, optional for the operator

The default carries the measured file's sha256, checked on every fetch. An
operator-supplied remote reference without `VOICE_ACTIVITY_BASELINE_WEIGHTS_SHA256`
loads as the operator's responsibility — the design says so plainly.

The key-proof loader (`load_network_from_bytes`) already checks tensor names
and shapes regardless of the source. VERIFIED: `crates/colcheia-voice-activity/src/loader.rs`
— the `KeyProof` type enumerates expected tensor keys, and `load_network_from_bytes`
refuses any file whose tensors do not match.

**Rationale:** The default must be tamper-proof — a moving tag or a
compromised repository must not silently change the detector. An operator who
points at their own file is responsible for its integrity; the optional sha256
variable gives them the same guarantee when they want it.

### Decision 5: Fetch at startup, fail fast

All three remote forms are fetched in the model-load step at startup, before
the detector is constructed. A failed, unreachable, or mismatched fetch is a
typed startup error (a new variant of `StartupError` or a new error type in the
executor) naming the source and revision, and the process exits. Never a server
without its detector, never a fallback file.

**Rationale:** The detector is not optional — the server cannot transcribe
without it. A silent fallback to a different file changes the detector's
behavior without the operator's knowledge.

### Decision 6: Where the fetch lives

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

- **`gix` compile time.** `gix` is a large crate. Mitigation: enable only the
  features needed (`blob`, `transport`, no worktree/index/revision). The
  compile-time cost is paid once per clean build.
- **GitHub API rate limits.** The release fetch hits the GitHub API
  unauthenticated (60 requests/hour/IP). Mitigation: the fetch happens once at
  startup; document that a `GITHUB_TOKEN` environment variable raises the limit
  (the `reqwest` client reads it from the environment).
- **Network dependency at startup.** A server that previously started offline
  now needs network access for the default. Mitigation: the operator can set
  `VOICE_ACTIVITY_BASELINE_WEIGHTS` to a local path for offline deployments.
- **Tag movement.** The default pins a commit sha, not a tag. An operator who
  chooses a tag in the git form accepts that tags move. The release form uses
  a tag but release assets are immutable in practice (GitHub does not allow
  editing a release's assets).

## Open Questions

None. The owner's direction settles the scope: the default is the measured file
from its upstream home, and the grammar covers the three source kinds he named.
