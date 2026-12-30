# Tasks

## 1. License

- [x] 1.1 Add the Apache-2.0 LICENSE file, declare `license = "Apache-2.0"` in the workspace `Cargo.toml`, and add a License section to `README.md`. Verify every git-pinned dependency's license at its pinned commit is compatible (MIT OR Apache-2.0). Gate: `grep -q 'Apache License' LICENSE && grep -q 'license = "Apache-2.0"' Cargo.toml && grep -q 'Apache-2.0' README.md`.

## 2. CI workflow

- [x] 2.1 Add `.github/workflows/ci.yml`: a workflow triggered on pull requests and pushes to the default branch that runs `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` on the CPU runtime, `bash scripts/openspec-validate.sh`, the pre-commit hooks through `pre-commit/action`, the commit subjects through `webiny/action-conventional-commits` on pull requests, and `gh actions-lock --verify`. Least privilege (`permissions: contents: read`, `persist-credentials: false`), concurrency cancellation, a Rust cache keyed on the lockfile. Gate: `yamllint .github/workflows/ci.yml` (the workflow is valid YAML).

## 3. Action lockfile onboarding

- [x] 3.1 Install `gh actions-lock` (the `github/gh-actions-lock` CLI extension, pinned at v0.5.1) and run it to write `.github/workflows/actions.lock` from the workflows. Reference same-repository composite actions as `$/…`. The lock pins every action — `docker/build-push-action`, `softprops/action-gh-release`, `actions/attest-build-provenance`, and the verify action itself — to a verified commit SHA, regardless of whether the action is first-party or third-party (VERIFIED at https://github.com/github/gh-actions-lock/blob/v0.5.1/README.md: "pins every direct and transitive action your workflows use to a verified commit"; the delegated action `actions/attest` at `508db95d…` is locked by the same mechanism — the lockfile entry for `actions/attest-build-provenance` resolves the wrapper's `action.yml:95` to the delegated action's commit). Gate: `gh actions-lock --verify` exits 0 and prints no errors.

## 4. Dependabot configuration

- [x] 4.1 Add `.github/dependabot.yml` covering the `cargo`, `github-actions` and `docker` ecosystems, weekly, grouped per ecosystem, no auto-merge; the `github-actions` and `docker` updates carry a seven-day cool-down (`cooldown: default-days: 7`). Exclude git-pinned dependencies from the cargo configuration. Gate: `yamllint .github/dependabot.yml` (the configuration is valid YAML and matches Dependabot's schema).

## 5. Serving Dockerfile

- [x] 5.1 Add `docker/serving/Dockerfile`: a multi-stage build. The build stage carries the Rust toolchain, the workspace sources and the build tree, and compiles the audio server binary. The final stage carries a minimal ROCm runtime base image (pinned by digest), the binary, the ROCm runtime libraries the binary links against, and a non-root user. No toolchain, source, build directory or package cache ships in the final image. Gate: `docker build -f docker/serving/Dockerfile .` succeeds (the image builds; the image is not pushed).
- [ ] 5.2 Install `ca-certificates` in the final stage of `docker/serving/Dockerfile` so the running container has `/etc/ssl/certs/ca-certificates.crt`; the executor's fetch clients (gix's HTTP transport, the hub client, the release client) load the system root store through `rustls-native-certs` and require the bundle. Gate: `docker run --rm <image> test -f /etc/ssl/certs/ca-certificates.crt` succeeds.

## 6. Publish workflow

- [x] 6.1 Add `.github/workflows/publish.yml`: a workflow triggered on pushes to the default branch that builds the serving image with build-provenance attestation and pushes it to `ghcr.io/donicrosby/colcheia` tagged with the short sha and the branch name (never `latest`). Gate: `yamllint .github/workflows/publish.yml` (the workflow is valid YAML).

## 7. README

- [x] 7.1 Add the `docker run` command to the README: the pulled image, the required environment variables (`COLCHEIA_API_TOKEN`, the checkpoint path), the flags the audio server accepts, and a statement that a person who runs it gets a transcript. Gate: `grep -q 'docker run' README.md && grep -q 'COLCHEIA_API_TOKEN' README.md`.

## 8. Gates

- [ ] 8.1 Run `bash scripts/openspec-validate.sh` — must print `openspec: OK`.
- [ ] 8.2 Run `uvx --from pre-commit pre-commit run --all-files` — must pass.
- [ ] 8.3 Run the publication scan over `main..HEAD` — must print nothing refused.

## 9. Workspace version

- [x] 9.1 Add `[workspace.package] version = "0.1.0"` to the root `Cargo.toml` and set `version.workspace = true` in every member crate's `Cargo.toml`, replacing the existing `version = "0.1.0"`. Gate: `cargo metadata --no-deps --format-version 1` prints `"version": "0.1.0"` for every workspace member, and `cargo check --workspace` passes.

## 10. Release workflow: tag trigger and version check

- [x] 10.1 Add `.github/workflows/release.yml`: a workflow triggered on `push: tags: ['v*']` that checks the tagged commit is reachable from the default branch, reads the workspace version from `cargo metadata --no-deps --format-version 1`, compares it against the tag (stripped of the `v` prefix), and fails naming both when they disagree — before any image is built. Gate: `yamllint .github/workflows/release.yml` (valid YAML); a dry run of the version check against a mismatched tag proven failing.

## 11. Release workflow: versioned image and provenance

- [x] 11.1 Extend the release workflow to build and publish the image from the same `docker/serving/Dockerfile` as the branch workflow, tagged `ghcr.io/donicrosby/colcheia:v<version>`, with build-provenance attestation (`provenance: mode=max`, `sbom: true`), and generate a software bill of materials attached to the release. Gate: the workflow's build step references `docker/serving/Dockerfile` and carries `provenance: mode=max` and `sbom: true`.
- [x] 11.2 Extend the release workflow to attest the pushed image with `actions/attest-build-provenance` (locked at its exact tag in the lockfile), bound to the build step's `digest` output, with `push-to-registry: true` so the attestation is published to the registry. The attest step's `attestation-url` output is linked from the release notes. Gate: the attest step follows the image push and carries `subject-digest: ${{ steps.build.outputs.digest }}` and `push-to-registry: true`.

## 12. Release workflow: GitHub Release and notes

- [x] 12.1 Extend the release workflow to create a GitHub Release with `softprops/action-gh-release@v3` using `generate_release_notes: true` and `previous_tag` set to the previous release tag, and attach the SBOM as a release asset. Gate: the release step's action ref is pinned in the lockfile.

## 13. README: release section

- [x] 13.1 Add a `## Release` section to `README.md`: bump the workspace version in the root `Cargo.toml` by pull request, tag `v<version>` at the merged commit on the default branch, push the tag, and read the workflow's result. Evergreen — no version numbers in the procedure. Gate: `grep -q '## Release' README.md`.

## 14. Build cache in the publish workflow

- [ ] 14.1 Extend `.github/workflows/publish.yml` to add `cache-from: type=registry,ref=ghcr.io/donicrosby/colcheia-buildcache` and `cache-to: type=registry,ref=ghcr.io/donicrosby/colcheia-buildcache,mode=max` to the `docker/build-push-action` step, with the cache-to gated on the default branch only (`github.ref_name == github.event.repository.default_branch`). The login step already authenticates to `ghcr.io`, which the cache package lives under. Gate: `yamllint` on the workflow (valid YAML); the cache-from and cache-to lines are present.
- [ ] 14.2 Extend `.github/workflows/release.yml` with the same `cache-from` and `cache-to` configuration on its build step, so the release build also reads and writes the cache. Gate: `yamllint` on the workflow; the cache lines are present and reference the same package.

## 15. Dependency stage in the serving Dockerfile

- [ ] 15.1 Add a `base` stage to `docker/serving/Dockerfile` that installs the system packages (build-essential, ca-certificates, the ROCm runtime subset, the HIP runtime and development packages) and Rust (via `rustup`, pinned to the toolchain version in `rust-toolchain.toml`). This is the single stage whose layers are the base input to all later stages. Gate: `docker build --target base -f docker/serving/Dockerfile .` succeeds.
- [ ] 15.2 Add a `chef` stage extending `base` that installs `cargo-chef` (`cargo install cargo-chef --locked`) in the toolchain's cargo home. Gate: `docker build --target chef -f docker/serving/Dockerfile .` succeeds.
- [ ] 15.3 Add a `planner` stage extending `chef` that copies the workspace's manifests (`Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, and every crate's `Cargo.toml`), then runs `cargo chef prepare --recipe-path recipe.json`. The recipe file is the cache key for the dependency stage. Gate: `docker build --target planner -f docker/serving/Dockerfile .` succeeds.
- [ ] 15.4 Add a `cacher` stage extending `chef` that copies `recipe.json` from `planner` and runs `cargo chef cook --release --recipe-path recipe.json`, compiling every workspace dependency and writing the compiled artifacts to `target/`. Gate: `docker build --target cacher -f docker/serving/Dockerfile .` succeeds and the build log shows dependency compilation (not workspace crate compilation).
- [ ] 15.5 Refactor the `builder` stage to extend `chef` (not `base`) and copy the compiled `target/` and `$CARGO_HOME` from the `cacher` stage before compiling the workspace crates with `cargo build --release --locked --offline -p colcheia-audio-server`. Gate: `docker build -f docker/serving/Dockerfile .` succeeds and the builder stage's build log shows `Compiling colcheia-*` crates only, with no recompilation of dependencies.

## 16. Build cache retention

- [ ] 16.1 Add a scheduled workflow (`.github/workflows/prune-cache.yml`) that runs daily and deletes cache package versions older than 14 days through the GitHub REST API (`DELETE /orgs/{org}/packages/container/{package}/versions/{version_id}`). The run prints the count of versions deleted and the count kept; a failure (rate limit, transient network) logs and exits zero so it never blocks. Gate: `yamllint` on the workflow (valid YAML); a dry run with the API listing endpoint prints the versions that would be deleted.
