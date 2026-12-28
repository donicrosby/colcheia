# Tasks

- [x] 1. Add the detector-weights source types and the parse grammar to the executor
- [x] 2. Add `fetch_detector_weights` to the executor for the local and hub sources
- [x] 3. Add `fetch_detector_weights` to the executor for the git source
- [ ] 4. Add `fetch_detector_weights` to the executor for the release source
- [ ] 5. Parse the weights grammar in the server config
- [ ] 6. Wire the fetch into startup
- [ ] 7. Update the README and the config table
- [ ] 8. Add host tests for the config parsing
- [x] 9. Add host tests for the fetch: the hub fake, a local file, and a failed fetch
- [x] 10. Add host tests for the fetch: the git path
- [ ] 11. Add host tests for the fetch: the release client fake
- [ ] 12. Run the gates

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
- Add `detector_weights_sha256: Option<String>` (from
  `VOICE_ACTIVITY_BASELINE_WEIGHTS_SHA256`, environment-only).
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
  faster-whisper 1.2.1's bundled ONNX, with the pinned commit sha and the
  hard-coded sha256.
- `VOICE_ACTIVITY_BASELINE_REVISION` set-but-empty refuses startup.
- `VOICE_ACTIVITY_BASELINE_WEIGHTS_SHA256` set-but-empty refuses startup; a
  mismatch after fetch refuses startup naming both hashes.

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
  — described as "the commit of the default weights file"), and
  `VOICE_ACTIVITY_BASELINE_WEIGHTS_SHA256` (optional; unset means no integrity
  check for operator-supplied references).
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
  with the pinned commit and sha256.
- Test each grammar form: local path, hub reference, git reference, release
  reference.
- Test refusal cases: unparseable reference, `detector_revision` set-but-empty,
  `detector_weights_sha256` set-but-empty.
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
