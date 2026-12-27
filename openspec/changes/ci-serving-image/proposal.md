# Proposal: CI, serving image, locked actions, Dependabot, Apache-2.0, and release process

## Why

The repository has no CI, no container image, no license, and no dependency-update
automation. Every check — formatting, lint, the test suite, spec validation — runs
only when a person remembers to run it, and the audio server has no published
artifact a deployer can pull. The owner has chosen Apache-2.0 as the license, and
the serving image is the single published artifact. There is no way to cut a
release: no git tag triggers a release workflow, no tagged image carries a
version, and no GitHub Release records what shipped.

## What Changes

- The repository carries the Apache-2.0 license: a `LICENSE` file with the full
  text, `license = "Apache-2.0"` on the workspace manifest, and a License section
  in the README. The pinned dependencies' licenses (burn, cubecl, cubek: MIT OR
  Apache-2.0) are compatible — VERIFIED at their pinned commits.
- A multi-stage Docker image packages the `colcheia-audio-server` binary and its
  ROCm runtime userspace. The image is published to `ghcr.io/donicrosby/colcheia`
  on every push to the default branch, tagged with the short sha and the branch
  name, never `latest`. The build stage carries the toolchain, sources and build
  tree; the final stage carries only the runtime userspace, a non-root user and
  the binary. Base images are pinned by digest. BuildKit provenance is
  attested by the build action; a GitHub artifact attestation, generated after
  the push, is bound to the image's digest.
- A release workflow, triggered by a `v*` tag push, verifies the tag agrees with
  the workspace version in the root manifest, builds and publishes a versioned
  image (`ghcr.io/donicrosby/colcheia:v<version>`) from the same Dockerfile,
  attests it with a GitHub artifact attestation bound to the digest, generates a
  software bill of materials, and creates a GitHub Release with auto-generated
  notes. The README gains a release section that describes the
  procedure — evergreen, no version numbers.
- A GitHub Actions CI workflow runs on pull requests and pushes to the default
  branch on GitHub-hosted runners (the public repository's free minutes — never a
  billable resource). It runs `cargo fmt --check`, `cargo clippy --workspace
  --all-targets -- -D warnings`, `cargo test --workspace` on the CPU runtime (the
  default when `COLCHEIA_BACKEND` is unset), `openspec validate`, the pre-commit
  hooks, the commit-subject check, and `gh actions-lock --verify`. Least
  privilege (`permissions: contents: read`), `persist-credentials: false`,
  concurrency cancels superseded runs, and a Rust cache keyed on the lockfile.
  Suites that need an accelerator stay `#[ignore]` in CI and run on the device
  host.
- GitHub Actions dependencies are locked: `gh actions-lock` (the
  `github/gh-actions-lock` CLI extension) writes `.github/workflows/actions.lock`,
  and CI runs `gh actions-lock --verify` on every pull request and on `main`.
  Dependabot's `github-actions` ecosystem bumps the `uses:` reference only; the
  update lands with the verification failing until a person regenerates the lock
  with `gh actions-lock`, which is the control that keeps a human in the loop.
  Same-repository composite actions are referenced `$/…`, never `./…`. The
  extension's own version is pinned at an exact commit in CI.
- Dependabot keeps dependencies current: a configuration at the path Dependabot
  reads covers the `cargo`, `github-actions` and `docker` (base-image digests)
  ecosystems, weekly, grouped per ecosystem. No auto-merge — every update is a
  pull request the repository owner reviews. Git-pinned dependencies (cubecl,
  cubek, burn) are not Dependabot's to bump; they move only through the pin-bump
  record the performance spec carries.

## Capabilities

### New Capabilities

- `repository-license`: The Apache-2.0 license declared in the LICENSE file, the
  workspace manifest, and the README, with a verification that every pinned
  dependency's license is compatible.
- `serving-image`: A multi-stage Docker image that packages the audio server
  binary with the ROCm runtime userspace, published to GHCR on pushes to the
  default branch, tagged with the short sha and branch name, with pinned base
  images and build-provenance attestation.
- `ci-workflow`: A GitHub Actions workflow that runs on pull requests and pushes
  to the default branch on GitHub-hosted runners, exercising format, lint, the
  test suite on the CPU runtime, spec validation, pre-commit hooks, the
  commit-subject check, and action-lock verification, with least privilege and
  concurrency cancellation.
- `dependency-updates`: A Dependabot configuration that opens weekly grouped
  pull requests for the cargo, github-actions and docker ecosystems, with no
  auto-merge and with git-pinned dependencies excluded.
- `release-workflow`: A GitHub Actions workflow triggered by a `v*` tag push
  that verifies tag-manifest agreement, builds and publishes a versioned image,
  generates a software bill of materials, and creates a GitHub Release with
  auto-generated notes from the commits since the previous tag.

### Modified Capabilities

None. Every capability this change introduces is new.

## Impact

- New files: `LICENSE`, `.github/workflows/ci.yml`, `.github/workflows/publish.yml`,
  `.github/workflows/release.yml`, `.github/workflows/actions.lock`,
  `.github/dependabot.yml`, `docker/serving/Dockerfile`, and a `## License`
  section and a `## Release` section in `README.md`.
- The workspace `Cargo.toml` gains `license = "Apache-2.0"`.
- The `rust-toolchain.toml` is relied on by the CI workflow; the toolchain
  version is what the repository already pins.
- No code, test, or dependency change. No existing spec is modified.
