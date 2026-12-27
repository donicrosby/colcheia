# Tasks

## 1. License

- [ ] 1.1 Add the Apache-2.0 LICENSE file, declare `license = "Apache-2.0"` in the workspace `Cargo.toml`, and add a License section to `README.md`. Verify every git-pinned dependency's license at its pinned commit is compatible (MIT OR Apache-2.0). Gate: `grep -q 'Apache License' LICENSE && grep -q 'license = "Apache-2.0"' Cargo.toml && grep -q 'Apache-2.0' README.md`.

## 2. CI workflow

- [ ] 2.1 Add `.github/workflows/ci.yml`: a workflow triggered on pull requests and pushes to the default branch that runs `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` on the CPU runtime, `bash scripts/openspec-validate.sh`, `uvx --from pre-commit pre-commit run --all-files`, a commit-subject check (Conventional Commits format over the pull request's commits), and `gh actions-lock --verify`. Least privilege (`permissions: contents: read`, `persist-credentials: false`), concurrency cancellation, a Rust cache keyed on the lockfile. Gate: `yamllint .github/workflows/ci.yml` (the workflow is valid YAML).

## 3. Action lockfile onboarding

- [ ] 3.1 Install `gh actions-lock` (the `github/gh-actions-lock` CLI extension, pinned at an exact tag) and run it to write `.github/workflows/actions.lock` from the workflows. Reference same-repository composite actions as `$/…`. Gate: `gh actions-lock --verify` exits 0 and prints no errors.

## 4. Dependabot configuration

- [ ] 4.1 Add `.github/dependabot.yml` covering the `cargo`, `github-actions` and `docker` ecosystems, weekly, grouped per ecosystem, no auto-merge. Exclude git-pinned dependencies from the cargo configuration. Gate: `yamllint .github/dependabot.yml` (the configuration is valid YAML and matches Dependabot's schema).

## 5. Serving Dockerfile

- [ ] 5.1 Add `docker/serving/Dockerfile`: a multi-stage build. The build stage carries the Rust toolchain, the workspace sources and the build tree, and compiles the audio server binary. The final stage carries a minimal ROCm runtime base image (pinned by digest), the binary, the ROCm runtime libraries the binary links against, and a non-root user. No toolchain, source, build directory or package cache ships in the final image. Gate: `docker build -f docker/serving/Dockerfile .` succeeds (the image builds; the image is not pushed).

## 6. Publish workflow

- [ ] 6.1 Add `.github/workflows/publish.yml`: a workflow triggered on pushes to the default branch that builds the serving image with build-provenance attestation and pushes it to `ghcr.io/donicrosby/colcheia` tagged with the short sha and the branch name (never `latest`). Gate: `yamllint .github/workflows/publish.yml` (the workflow is valid YAML).

## 7. README

- [ ] 7.1 Add the `docker run` command to the README: the pulled image, the required environment variables (`COLCHEIA_API_TOKEN`, the checkpoint path), the flags the audio server accepts, and a statement that a person who runs it gets a transcript. Gate: `grep -q 'docker run' README.md && grep -q 'COLCHEIA_API_TOKEN' README.md`.

## 8. Gates

- [ ] 8.1 Run `bash scripts/openspec-validate.sh` — must print `openspec: OK`.
- [ ] 8.2 Run `uvx --from pre-commit pre-commit run --all-files` — must pass.
- [ ] 8.3 Run the publication scan over `main..HEAD` — must print nothing refused.
