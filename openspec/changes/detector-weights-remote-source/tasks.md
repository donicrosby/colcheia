# Tasks

- [x] 1. Add the detector-weights source types and the parse grammar to the executor
- [x] 2. Add `fetch_detector_weights` to the executor for the local and hub sources
- [x] 3. Add `fetch_detector_weights` to the executor for the git source
- [x] 4. Add `fetch_detector_weights` to the executor for the release source
- [x] 5. Parse the weights grammar in the server config
- [x] 6. Wire the fetch into startup
- [x] 7. Update the README and the config table
- [x] 8. Add host tests for the config parsing
- [x] 9. Add host tests for the fetch: the hub fake, a local file, and a failed fetch
- [x] 10. Add host tests for the fetch: the git path
- [x] 11. Add host tests for the fetch: the release client fake
- [x] 12. Run the gates

## 1. Add the detector-weights source types to the executor

Add a `DetectorWeightsSource` enum and a `fetch_detector_weights` function to
`colcheia-executor`, in a new module `checkpoints/detector_weights.rs`. The
enum carries:

- `Local(PathBuf)` — the file path as today
- `Hub { reference: String, file: String, revision: Revision }` — hub repo and
  filename
- `Git { url: String, revision: String, path: String }` — git repo URL, commit
  sha, file path within the repo
- `Release { owner: String, repo: String, tag: String, asset: String }` —
  release coordinates

The `fetch_detector_weights` function resolves each variant to `Vec<u8>`:

- **Hub:** delegate to `HubCheckpointLoader`'s single-file fetch (or add a
  method to it).
- **Git:** use `gix` to shallow-fetch the repository at the given commit and
  read the blob at the given path. The `gix` crate is added as a dependency of
  `colcheia-executor` with `blob` and `transport` features.
- **Release:** use `reqwest` (already in the tree via `hf-hub`) to call
  `GET /repos/{owner}/{repo}/releases/tags/{tag}`, extract the asset's
  `browser_download_url`, download the bytes.
- **Local:** read the file from disk.

Every error path returns a typed error (new variants in the executor's error
enum) naming the source and the failure.

**Gate:** `cargo check -p colcheia-executor` passes.

## 2. Parse the weights grammar in the server config

In `colcheia-audio-server/src/config.rs`:

- Change `detector_weights` from `PathBuf` to `String`.
- Add `detector_revision: Option<String>` (from
  `VOICE_ACTIVITY_BASELINE_REVISION` / `--detector-revision`).
- Add a `detector_weights_source()` method that parses the grammar:
  - `release:<owner>/<repo>#<tag>:<asset>` → `DetectorWeightsSource::Release`
  - `git+<url>#<rev>:<path>` → `DetectorWeightsSource::Git` (revision from the
    URL fragment or from `detector_revision`)
  - `org/name:file` (plain `org/name` with a `:file` suffix) →
    `DetectorWeightsSource::Hub` (revision from `detector_revision`, or the
    default pinned commit when both variables are unset)
  - Anything else that is an existing file → local path
  - Anything else that does not parse → `ConfigError` variant naming the value
- The default when both variables are unset: the git reference to
  faster-whisper 1.2.1's bundled ONNX, with the pinned commit sha.
- `VOICE_ACTIVITY_BASELINE_REVISION` set-but-empty refuses startup.

**Gate:** `cargo check -p colcheia-audio-server` passes.

## 3. Wire the fetch into startup

In `colcheia-audio-server/src/startup.rs`:

- Replace the direct `config.detector_weights` path read with a call to
  `fetch_detector_weights` → `load_network_from_bytes`.
- The fetch happens in the model-load step, before the detector is constructed.
- Log the resolution: source kind, repository, revision; "local" for a path.
  No local path with a user name in it.
- A fetch failure exits with a typed error naming the source and revision.

**Gate:** `cargo check -p colcheia-audio-server` passes.

## 4. Update the README and the config table

In `crates/colcheia-audio-server/README.md`:

- Add rows for `VOICE_ACTIVITY_BASELINE_WEIGHTS` (path or remote reference;
  default: the measured file's upstream reference — described in prose, not
  with the sha), `VOICE_ACTIVITY_BASELINE_REVISION` (default: the pinned commit
  — described as "the commit of the default weights file").
- The `docker run` line names only the token variable; the weights default
  works without configuration.
- Every identifier in the README is proved by a symbol lookup against the code.

In the root `README.md`:

- Add the three rows to the configuration table. The table must match
  `config.rs`'s constants — verify each variable name with `grep -n -F` against
  `config.rs`.

**Gate:** `cargo check` passes (README changes only, but the manifest test
proves the table's names against the code).

## 5. Add host tests for the config parsing

In `crates/colcheia-audio-server/tests/`:

- Test that the default (both variables unset) resolves to the git reference
  with the pinned commit.
- Test each grammar form: local path, hub reference, git reference, release
  reference.
- Test refusal cases: unparseable reference, `detector_revision` set-but-empty.
- Test that a local path that is not an existing file is not misinterpreted as
  a remote reference (it becomes a local-path error at fetch time, or the
  grammar rejects it).
- Test that the hub reference with `detector_revision` unset uses the default
  pinned commit — an operator-supplied hub reference resolves `latest` unless they pin it.

**Gate:** `cargo test -p colcheia-audio-server` passes.

## 6. Add host tests for the fetch (with fakes)

In `colcheia-executor`:

- Add a fake hub loader (or extend the existing test support) to test the hub
  path without network access.
- Add a fake HTTP client for the release path.
- For the git path: test the grammar parsing and the error paths; the actual
  `gix` fetch is tested with a real repository (or a local bundle) in an
  integration test, or deferred to a device-proof card when a network-isolated
  test is infeasible. Document which. Chosen: a bare git repository built in
  the test with `gix` is the local origin — the error paths (a directory that
  is not a repository, a missing path, an unknown revision, a missing commit)
  and a successful fetch resolve against it without network — and one
  network-dependent `#[ignore]`d test fetches the measured file from its
  upstream tag.

**Gate:** `cargo test -p colcheia-executor` passes (host tests only; network
tests may be `#[ignore]` with a reason).

## 7. Run the gates

- `bash scripts/openspec-validate.sh` — the change validates `--strict` with
  no warnings and no errors.
- `uvx --from pre-commit pre-commit run --all-files` — all commit-time checks
  pass (rustfmt, file hygiene, conventional commit message shape on the
  commits).
- `cargo test` — the full host test suite passes.
- `cargo clippy --all-targets -- -D warnings` — no warnings.

**Gate:** every command exits zero.

## 8. Cache-read for pinned git and release sources

In `crates/colcheia-executor/src/checkpoints/detector_weights.rs`, in the
git fetch path:

- Before any network request, check whether the cache file exists at the
  reference's cache path (`<cache root>/git/<host>/<owner>/<repo>/<reference>/<file>`).
- When the reference is a commit sha (40 hex digits, matching
  `hf-hub-1.0.0/src/cache/storage.rs:99-100`'s `is_commit_hash`) or a git
  tag, and the cached file exists, return the cached bytes without any network
  request. Git tags are cache-first like release tags.
- When the reference is a branch name, skip the cache-first check — proceed
  to fetch, then fall back to the cache on a transient failure (task 9).

In the release fetch path, check the matching release tag and asset's cache
file before any network request; if it exists, return its bytes without a
request. Otherwise fetch and cache the asset as specified by the design.

**Gate:** `cargo check -p colcheia-executor` passes.

- [x] 13. Add the cache-read for the git and release forms

## 9. Transient-error fallback for branch and hub latest sources

In the git fetch path, when the reference is a branch:

- After a network fetch fails, classify the failure. A transient failure is a request that fails by timeout or connect error (DNS, connect, TLS, timeout), or a server response of 500, 502, 503 or 504 (`hf-hub-1.0.0/src/error.rs:337-358`, `is_transient`).
- When the error is transient and a cached copy exists, serve the cached
  copy. The startup log line names the source, the reference, and the word
  `cached`.
- When the error is transient and no cached copy exists, refuse startup
  with a typed error naming the source, the reference, and the failure.
- When the error is non-transient (not found, unauthorized, forbidden),
  refuse startup with the typed error naming the source and the refusal
  reason — the cache is not consulted.

In the hub fetch path:

- When the error is transient, hf-hub may return a copy from its own cache.
  The startup line names the hub source and reference and reports the copy as
  fetched: the delegated fetch returns bytes without identifying whether they
  came from its cache or the network.
- When the error is non-transient, refuse startup with the typed error.

**Gate:** `cargo check -p colcheia-executor` passes.

- [x] 14. Add the transient-error fallback for branch and hub latest sources

## 10. Stop writing a second copy for the hub form, and remove the hub store_cached call

In the hub fetch path:

- The hub form delegates entirely to hf-hub 1.0.0 for both fetch and cache.
  hf-hub manages its own cache (blobs under `<hf cache>/<repo folder>/blobs/<etag>`
  and snapshots under `<hf cache>/<repo folder>/snapshots/<commit>` per
  `hf-hub-1.0.0/src/cache/storage.rs:114-120`).
- Remove any `store_cached` call for the hub path — the fetched bytes are
  returned to the caller, and the cache is hf-hub's responsibility.

**Gate:** `cargo check -p colcheia-executor` passes.

- [x] 15. Stop writing a second copy for the hub form

## Local paths do not write cache entries

In the local-path resolution path, read the configured file directly and
remove any cache write for that form. Reading a local path SHALL neither
create nor update a cache entry.

**Gate:** `cargo check -p colcheia-executor` passes.

- [x] Stop writing cache entries for the local form

## 11. Add host tests for cache behavior

In `crates/colcheia-executor/tests/`:

- Test cache-first for pinned git: create a cache file at the matching
  path in a temp directory, call the fetch function, assert the bytes match
  the file without any HTTP request (use a fake that panics on any HTTP
  call).
- Test cache-first for release: same pattern with the release cache path.
- Test cache-first for a git tag: use a matching cached copy and assert it is
  returned without a network request.
- Test fallback on a 503: configure a fake HTTP client to return 503 for a
  branch reference, write a cache file from an earlier start, and assert the
  cached bytes are returned.
- Test the local path: read a local file and assert that no cache entry is
  created or updated.
- Test fallback on transient error: configure a fake HTTP client that
  returns a connect error, write a cache file, call the fetch function,
  assert the cached bytes are returned.
- Test no-cache refusal: configure a fake HTTP client that returns a
  connect error, ensure no cache file exists, call the fetch function,
  assert the error is surfaced, naming the source and revision.
- Test non-transient refusal skips cache: configure a fake that returns
  HTTP 404, write a stale cache file, call the fetch function, assert the
  error is surfaced (not the stale cached bytes).

**Gate:** `cargo test -p colcheia-executor` passes (host tests).

- [x] 16. Add host tests for cache behavior

## 12. Run the gates

Same as task 7 — `openspec validate`, pre-commit, full test suite,
clippy. Every command exits zero.

- [x] 17. Run the gates

## A single detector weights reference

- [ ] Remove `VOICE_ACTIVITY_BASELINE_REVISION`, `--detector-revision`,
  `DETECTOR_REVISION_VAR`, `detector_revision`, their set-but-empty refusal,
  and any shim, alias, or deprecation. Gate: compile the server and verify the
  old identifiers are absent from its code.
- [ ] Change the config default and validation call to parse the weights
  reference alone. Gate: configuration tests prove the default is a git
  reference with its revision and that a missing git revision is refused.
- [ ] Parse the hub reference as `org/name:file@<revision>`, with the suffix
  optional; pass the parsed revision to the hub fetch. Require a git
  reference to supply its own revision. Gate: parser and fake-fetch tests
  cover inline commits, tags, branches, an omitted hub revision, a missing
  git revision, and a hub reference whose last `@` is followed by nothing
  (an empty revision — refused as malformed-source).
- [ ] Apply the hub cache policy to the parsed revision: a full commit or an
  explicit `refs/tags/<name>`-equivalent tag is cache-first; a branch or absent
  revision is network-first with transient fallback. Gate: fake-fetch tests
  prove each second-startup case, no-cache error, and refusal without fallback.
- [ ] Populate startup-line source fields from the parsed reference, without a
  separate revision field. Gate: source-field tests cover the four forms.
- [ ] Update the root and audio-server READMEs for the single weights
  reference and remove both revision rows. Gate: each configuration name in
  the tables matches the server configuration.

## The checkpoint modules

These tasks extract the git, release and cache machinery into their own
modules under `checkpoints/`, beside the existing `hub/`.  Every task is
unticked — the build has not been done.

- [x] 18. Extract `git.rs`: move the `GitFileFetch` trait (return type:
  `Result<Vec<u8>, GitFetchFailure>`), `GixGitFileFetch`, `GitFetchFailure`,
  `TransientCause`, the gix-error classification (`git_fetch_error`,
  `transport_failure`, `status_failure`, `revision_unknown`),
  `git_revision_is_pinned`, `git_host`, `fetch_git_file_at`,
  `git_revision_candidates`, and `git_transport_error` to their own module,
  along with the `GitFileRequest` return type.
  `GitFetchFailure::Failed` carries `GitFileError`.  No function names a
  `DetectorWeights*` type.  `detector_weights.rs` imports and composes the
  module; `git_repository_key` stays in `detector_weights.rs` (it constructs
  `DetectorWeightsError` refusals); the git `fetch_file` call site and the
  error mapping in `fetch_git_weights` are the boundary changes the move rule
  sanctions.

  **Gate:** `cargo check -p colcheia-executor` passes.

- [x] 19. Extract `release.rs`: move the `ReleaseHttp` trait,
  `ReqwestReleaseHttp`, `check_release_status`, `release_api_url`,
  `release_asset_url`, `release_fetch_error`, and the response-parsing
  functions to their own module.  Return type becomes `ReleaseAssetError`.
  `detector_weights.rs` imports and composes the module; `fetch_release_weights`
  returns `ReleaseAssetError`, converted by `#[from]` at the
  `fetch_detector_weights_by` call site.

  **Gate:** `cargo check -p colcheia-executor` passes.

- [x] 20. Extract `cache.rs`: move `read_cached`, `store_cached` (the
  temp-file-and-rename atomic store), `cache_file_for`, and `CopyOrigin`
  to their own module.  `cache_file_for(kind, repository_key, reference,
  file)` is the public constructor; `read_cached` has signature
  `Option<Vec<u8>>` (an absent or unreadable file is a cache miss — the
  composition layer re-fetches on a miss).  Return type becomes
  `WeightsCacheError`.  `detector_weights.rs` imports and composes the module;
  `store_cached` returns `WeightsCacheError`, converted by `#[from]` at the
  two `?` sites.  `git_cache_file` and `release_cache_file` stay in
  `detector_weights.rs`, each becoming a thin call on `cache_file_for`.

  **Gate:** `cargo check -p colcheia-executor` passes.

- [x] 21. Add the error types: `GitFileError` in `git.rs`,
  `ReleaseAssetError` in `release.rs`, `WeightsCacheError` in `cache.rs` —
  each carrying the variants the design's error mapping table names, with the
  same fields.  `DetectorWeightsError` loses its release and cache variants
  and gains `#[from] ReleaseAssetError` and `#[from] WeightsCacheError`.
  `DetectorWeightsError::GitTransport` and `::GitUnreachable` stay with their
  names; their `source` field carries the boxed `GitFileError`.  The manual
  `GitFileError`-to-`DetectorWeightsError` mapping lives in
  `fetch_git_weights` (detector_weights.rs).

  **Gate:** `cargo check -p colcheia-executor -p colcheia-audio-server` passes;
  `cargo test -p colcheia-executor -p colcheia-audio-server` passes (the
  integration tests' match arms destructure by field names and name no source
  type — they are unchanged).

- [x] 22. Update `checkpoints/mod.rs`: re-export the public symbols of `git`,
  `release`, and `cache` the way `hub` is re-exported today, so the server
  crate's imports compile unchanged.

  **Gate:** `cargo check -p colcheia-executor -p colcheia-audio-server` passes.

- [x] 23. Strengthen the containment test: compare normalized path components
  instead of `Path::starts_with`, so revision/tag-hostile references fail the
  containment test rather than passing through a literal prefix check
  (detector_weights.rs:2330-2336,2357; the cache module's test).

  **Gate:** the target test fails when the relevant refusal is removed (break
  proof), exactly as the host-check break already proves.

- [x] 24. Collapse the duplicate path-segment scan: `git_repository_key` has
  one scan, one refusal, instead of two
  (detector_weights.rs:671-680,689-695).

  **Gate:** the gate test that asserts the refusal still passes; no dead code
  remains at the site of the removed scan.

- [x] 25. Add a test for the URL path-segment validation: a hostile reference
  with a `..` URL segment is refused at parse or key-construction time, and
  the refusal is pinned by a test
  (detector_weights.rs:234-241,672-680).

  **Gate:** the new test passes; a neutralized validation line (commenting out
  the refusal) causes the test to fail (break proof).

- [x] 26. Run the gates: `bash scripts/openspec-validate.sh`, `uvx --from
  pre-commit pre-commit run --all-files`, `cargo test --workspace`,
  `cargo clippy --workspace --all-targets -- -D warnings`.

  **Gate:** every command exits zero.
