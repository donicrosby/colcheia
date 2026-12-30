# Design

## Context

The repository has no CI, no container image, no license and no
dependency-update automation. Every check runs only when a person remembers to
run it. The audio server binary exists in `crates/colcheia-audio-server` and is
the single artifact a deployer would pull. The test suite selects its runtime
through `COLCHEIA_BACKEND` (unset = CPU), so CI can exercise every test that
does not need an accelerator without a GPU.

The owner has decided:
- License: Apache-2.0.
- Images: the serving image only, published to `ghcr.io/donicrosby/colcheia`.
- Release process: a `v*` tag pushed to the repository starts the release; the
  tag must agree with the workspace version in `Cargo.toml`; the tagged image
  carries the version; a GitHub Release is created with auto-generated notes;
  the README documents the procedure.
- Action dependencies locked through `gh actions-lock`.
- Dependabot for cargo, github-actions and docker ecosystems, weekly grouped,
  no auto-merge.
- CI on GitHub-hosted runners, the public repository's free minutes.
- Public visibility is the owner's act after this change lands.

The image shape is fixed by `AGENTS.md` Images: multi-stage, build stage with
toolchain and sources, final stage with only the runtime userspace, non-root
user and binary.

## Goals / Non-Goals

**Goals:**
- Every check that can run on a CPU-only GitHub-hosted runner runs
  automatically on every pull request and push to the default branch.
- The audio server ships as a pullable container image on GHCR.
- A `v*` tag pushed to the repository triggers a release workflow: version
  agreement check, versioned image build from the same Dockerfile, software
  bill of materials, and GitHub Release with auto-generated notes.
- Action versions are locked and verified in CI.
- Dependency updates arrive as reviewable pull requests, weekly.
- The Apache-2.0 license is declared everywhere a person looks.

**Non-Goals:**
- GPU-accelerated CI. Test suites that need the device stay `#[ignore]` in CI
  and run on the device host.
- Auto-merge of Dependabot pull requests. Every update is reviewed.
- Bumping git-pinned dependencies (cubecl, cubek, burn). The pin-bump record in
  the performance-gate spec governs those.
- A `latest` image tag. Only the short sha and the branch name are pushed on
  branch builds; tagged images carry the version.
- Manual release creation or workflow dispatch. A release starts only from a
  `v*` tag pushed to the repository, never from a button or a hand-created
  release.
- Floating tags (e.g., `v1` tracking the newest `v1.x`). Every tag is exact.
- Cross-repository reusable workflows or container actions in the lockfile. The
  `gh actions-lock` extension covers same-repository composite actions
  (referenced `$/…`) and external actions by tag; cross-repository reusable
  workflows and container images are outside its scope.

## Decisions

### CI runs on GitHub-hosted runners, not self-hosted

The public repository's free minutes are the budget. Self-hosted runners would
need a machine the owner maintains; the device host already runs benchmarks and
device tests, and CI is a correctness gate, not a performance one. The runner
has no large disk to rely on: on the ephemeral-image runners `/mnt` is a
directory on the root disk, and the root disk is 72 GB or 145 GB
(`actions/runner-images`, `images/ubuntu/scripts/build/configure-environment.sh`:
"Ephemeral-OS VMs have no Azure resource disk, so cloud-init's default /mnt
mount waits ~90s at boot for a device that never appears"; issue #14492,
"Standard `ubuntu-latest` disk size inconsistent: 145 GB vs 72 GB on the same
image version"). The build directory is the workspace default `target/`,
already one of the `Swatinem/rust-cache` step's cache paths. A build directory
under `/mnt` filled during the workspace test build: workflow run 52346381386
failed with `collect2: fatal error: ld terminated with signal 7 [Bus error]`
linking the test binaries under `/mnt/target/cargo`. The job that builds frees
the runner's disk first: `lumbroso-commons/free-disk-space` runs as its first
step with `docker-images: false` (the job pulls no images) and every other
input at its default. The defaults, VERIFIED at
`lumbroso-commons/free-disk-space` v2.0.0 (`README.md`, `action.yml`), remove
the pre-installed Android SDK/NDK, .NET SDK, GHC toolchain and large packages
(azure-cli, Chrome, Firefox, PowerShell, mono, LLVM, PHP, MongoDB, MySQL, the
Google Cloud SDK/CLI), and leave the two options that default to false,
`preinstalled-runtimes` and `swap-storage`, off.

### `gh actions-lock` over `actionlint` or manual pinning

`gh actions-lock` (`github/gh-actions-lock`, a GitHub CLI extension) writes a
lockfile from the workflow files and verifies it. Alternatives:
- `actionlint`: lints workflow syntax and checks action references, but does
  not pin or lock. It is complementary, not a replacement.
- Manual commit-sha pinning: fragile without automation; a human must update
  every action reference on every bump. The lockfile separates the human-edited
  workflow (tag references) from the machine-written lock (commit shas), so a
  reviewer reads the tag and the machine verifies the sha.

The extension is installed at its release tag in CI: `gh extension install
github/gh-actions-lock --pin v0.5.1`, which peels to the commit
`d68b1a345a0aa02cf870cd0e0d78418d492d280d`. Although `gh extension install
--help` on `gh` 2.46.0 describes the flag as "`--pin string`   pin extension
to a release tag or commit ref", gh resolves `--pin` against the repository's
releases, so a commit sha is refused for a repository that publishes releases:
the command with `--pin d68b1a345a0aa02cf870cd0e0d78418d492d280d` fails with `X
Could not find a release of github/gh-actions-lock for
d68b1a345a0aa02cf870cd0e0d78418d492d280d`.

The tool keeps the references human-readable in the workflows and records what
each resolved to: `actions.lock` holds the commit a reference resolved to when
the lock was written, and `gh actions-lock --verify` proves the resolution has
not moved. VERIFIED at `github/gh-actions-lock` v0.5.1: the modes table gives
`gh actions-lock --verify` the use "CI: the same checks as a fix run"
(`README.md:57`), and the Limitations list says `--verify` "checks provenance
before merge, and the runner checks it again at job start" (`README.md:77`).
The verification therefore runs as a step after the checkout — the order the
tool's own example workflow prescribes (`checkout`, then `gh extension
install`, then `gh actions-lock --verify`; `.github/workflows/verify-lockfile.yml`
at v0.5.1). The window that leaves is stated plainly: a reference that moved
between the lock's write and the job's verification step runs once before the
check catches it.

Same-repository composite actions are referenced `$/…` (the extension's syntax
for actions in the same repository), never `./…` (a relative path, which the
extension does not lock).

### Hooks and commit subjects run through standard actions

The CI job runs the repository's `.pre-commit-config.yaml` hooks through
`pre-commit/action`, and checks pull-request commit subjects through
`webiny/action-conventional-commits`. Both are action tags that Dependabot's
`github-actions` updater keeps current; no workflow step installs a tool at a
version written inline.

### Dependabot over Renovate

Dependabot is built into GitHub, needs no external service or token, and covers
the three ecosystems this repository needs (cargo, github-actions, docker). The
configuration file lives at `.github/dependabot.yml`, the path GitHub reads.
Renovate offers more granular grouping and scheduling but needs a GitHub App or
a PAT; Dependabot's weekly grouped updates are sufficient for this repository's
size.

### Weekly grouped updates, not daily individual

One pull request per ecosystem per week keeps the review burden low. Individual
daily updates would flood the pull request list for a repository with a dozen
crates and several actions. The owner reviews every update under the standing
rule.

The `github-actions` and `docker` updates cool down for seven days
(`cooldown: default-days: 7`): a release younger than that is ignored, so a
poisoned action or image release is noticed before it is ever proposed. A
person can still bump a version by hand when needed; the `cargo` updates keep
their existing schedule.

### The serving image's final stage is a ROCm runtime base

The audio server links against the ROCm runtime (`libamdhip64.so`) through
cubecl-hip. The final image needs the ROCm runtime userspace — not the full
ROCm SDK, not the kernel driver. The base image is a minimal ROCm runtime image
pinned by digest. The CPU runtime path compiles in but is not the deployment
target; a CPU-only image is a future concern.

### The Dockerfile lives under `docker/serving/`

A single image, a single directory. If the repository later adds a second image
(e.g. a CPU-only variant or a different model), each lives in its own
subdirectory under `docker/`. `docker/serving/rocm-runtime-subset.sh` stages the
ROCm runtime subset the final stage copies — the audio server's `ldd` closure
and the ROCm seeds, plus the HIP headers, device bitcode and compiler headers —
and a person can run it against their own ROCm install.

### The final stage carries the system CA bundle

The executor's fetch clients — gix's HTTP transport through the
`blocking-http-transport-reqwest-rust-tls` feature in
`crates/colcheia-executor/Cargo.toml`, the hub client through `hf-hub` with the
`rustls-tls` feature in the workspace `Cargo.toml`, and the release client
through `reqwest` in `crates/colcheia-executor/Cargo.toml` — all load the
system root store through `rustls-native-certs`, which reads from
`/etc/ssl/certs/ca-certificates.crt`. Without the bundle, HTTPS fetches fail
with "No CA certificates were loaded from the system". The builder stage's base
image carries the distribution's `ca-certificates` bundle; the final stage
copies it to `/etc/ssl/certs/ca-certificates.crt`, growing the image by under
one megabyte; nothing else changes in the final stage.

### The Rust cache key includes the lockfile

`Cargo.lock` is the cache key for the Rust toolchain and target caches in CI.
When the lockfile changes, the cache misses and the build recompiles. When it
does not, the cache hits and the build is fast. The cache action is
`actions/rust-cache` (or the equivalent `Swatinem/rust-cache`), which keys on
the lockfile by default.

### Release process — binding owner decisions

**A release starts with a git tag.** A `v*` tag pushed to the repository
triggers the release workflow. Nothing else starts one: no manual workflow
dispatch, no release created by hand first.

**The tag must agree with the manifest.** The tag's version equals the workspace
`version` from `[workspace.package]` in the root `Cargo.toml`, read through
`cargo metadata --no-deps --format-version 1` at the tagged commit. Every member
crate inherits it with `version.workspace = true`, so the value is one. A
disagreement fails the release workflow before anything is built, and the failure
names both versions. The version is bumped in the manifest by an ordinary pull
request before the tag.

**The tagged image carries the version.** The image is published as
`ghcr.io/donicrosby/colcheia:v<version>` — one spelling, the tag's — built from
the tagged commit with the same multi-stage build, non-root final stage and
BuildKit provenance attestation (`provenance: mode=max`) as every image. After
the push, a GitHub artifact attestation is generated by
`actions/attest-build-provenance`, bound to the image's digest and signed with a
Sigstore certificate. A software bill of materials is attached to the release.
`latest` is never published.

**A GitHub Release is created by the workflow.** The release is titled with the
version and the release's name (the first, `v0.1.0`, is the speech-transcription
initial release). Notes are auto-generated by GitHub's release notes feature
through `softprops/action-gh-release` v3 with `generate_release_notes: true`,
which calls `repos.generateReleaseNotes()` and produces a "What's Changed" list
of merged pull requests, new contributors, a compare link, and the
attestation URL from the attest step's output —
VERIFIED at the action's v3 README, `generate_release_notes` input, which
delegates to the GitHub REST API's `repos.generateReleaseNotes()`. The
`previous_tag` input is set to the previous release tag so the comparison base
is deterministic. No hand-rolled changelog generator is written; GitHub's own is
the standard tool.

**The tagged commit must be on the default branch.** The release workflow checks
that the tagged commit is reachable from the default branch
(`git merge-base --is-ancestor`). A tag on a fork or on a branch that diverged
from the default branch fails the workflow before any image is built.

**The procedure is documented once.** The README gains a `## Release` section:
bump the version by pull request, tag `v<version>` at the merged commit, push
the tag, read the workflow's result. Evergreen — no version numbers in the
procedure, no dates, no digests.

### The build cache is a registry package separate from the image

The publish and release workflows compile the workspace from scratch on every
push. A GitHub-hosted runner's 72 GB root disk fills, and the build takes tens
of minutes even on a warm CI cache because the CI's `target/` directory is
restored from a GitHub Actions cache entry (capped at 10 GB) while the
release-mode workspace with ROCm dependencies is larger.

The build cache is a separate GHCR package — `ghcr.io/donicrosby/colcheia-buildcache`
— used as Docker Buildx's layer cache backend:
`cache-to: type=registry,ref=ghcr.io/donicrosby/colcheia-buildcache,mode=max`
and `cache-from: type=registry,ref=ghcr.io/donicrosby/colcheia-buildcache`.
A pull of the serving image never reads the cache package, and a cache write
never touches the image's tag history.

Why `mode=max`: the expensive stages are the builder's base layers, the
dependency compilation, and the ROCm-runtime subset staging — every stage
before the final copy. `mode=min` caches only the final stage's layers, which
are a `COPY --from=builder` of the binary; they change every build and add no
value. `mode=max` writes every stage's layers, so a commit that changes source
files only reuses the dependency stage, the toolchain layer and the base
layers. The registry has no per-package size cap; layers are stored and
resolved by digest. GitHub Actions' own cache (10 GB per entry, 10 GB per
repository) cannot hold the build cache; the registry package is the right
store for it.

### The Dockerfile gains a dependency-compilation stage with `cargo chef`

The current single `cargo fetch --locked && cargo build --release --locked
--offline` step recompiles every dependency on every build. The Dockerfile
gains a `cacher` stage that compiles only the workspace's dependencies, and the
`builder` stage reuses those compiled artifacts.

The chosen approach is `cargo chef` (the `cargo-chef` crate, by
LukeMathWalker). `cargo chef prepare` reads the workspace's manifests and
produces a recipe file (`recipe.json`) that describes every dependency's
source and build plan. `cargo chef cook --release` builds those dependencies
from the recipe, writing the compiled artifacts into `target/`. The recipe
file is the cache key: a commit that changes no dependency produces the same
recipe, `cargo chef cook` hits the layer cache, and only the workspace crates
are recompiled.

Why `cargo chef` over a manual stub approach: the manual approach copies
`Cargo.toml` and creates one-line `src/lib.rs` files for every crate,
recompiles dependencies, then replaces the stubs with the real sources and
recompiles. Every new crate, renamed module or moved directory needs a manual
Dockerfile update; `cargo chef` reads the workspace and adapts. `cargo chef`
is the standard tool for this pattern in the Rust Docker community and is
referenced in Docker's own Rust guide.

The cost: `cargo chef` is installed once per build (`cargo install cargo-chef
--locked`, a single binary) and adds two stage boundaries to the Dockerfile.
The build time saved is the difference between a full release compilation and
a workspace-only recompilation — tens of minutes per commit on the cold path,
and nearly the whole build on the cache-hit path where only source files changed.

### The build cache carries retention

Buildx cache manifests accumulate in the registry package over time; GitHub
Container Registry does not prune them automatically. A 14-day retention
window — long enough to span a development cycle, short enough to bound
storage — is enforced by a scheduled GitHub Action that lists the package's
versions through the REST API and deletes those older than the window. A
manual cleanup is also available through the package's settings page on
GitHub.

## Risks / Trade-offs

- **GitHub-hosted runners have no ROCm.** The test suite on CI runs on the CPU
  runtime only. Accelerator-gated tests carry `#[ignore]`. A defect that only
  surfaces on the GPU passes CI. Mitigation: the device host runs the full suite
  with the accelerator before a pull request is merged; CI is the portable gate,
  not the only one.
- **The serving image build is slow without a warm cache.** A cold `cargo build
  --release` of the workspace on a GitHub-hosted runner takes tens of minutes.
  Mitigation: the registry build cache and the `cargo chef` dependency stage
  reuse compiled layers across pushes; a commit that changes source files only
  recompiles the workspace crates, not the dependencies. The CI workflow's
  `Swatinem/rust-cache` step caches the workspace `target/` directory, keyed on
  `Cargo.lock`, for the CI checks only.
- **The build cache package incurs storage cost while the repository is
  private.** GitHub Container Registry bills $0.25 per gigabyte-month for
  private packages. With `mode=max` the cache is expected near 40 GB (the
  builder base layers, the toolchain layer, the `cargo chef cook` output, and
  the ROCm runtime subset stage) — roughly $10 per month. Mitigation: the
  repository's public visibility (the owner's act after this change lands)
  makes public packages free. A 14-day retention rule bounds growth further.
- **Dependabot cannot bump git-pinned dependencies.** Dependabot's `cargo`
  ecosystem bumps version-pinned crates; git dependencies are excluded by
  Dependabot's own design. Mitigation: the pin-bump record in the
  performance-gate spec governs those; the exclusion is explicit in the
  Dependabot configuration.
- **`gh actions-lock` is pre-1.0.** The extension's API may change. Mitigation:
  the version is pinned at an exact commit in CI. Dependabot's `github-actions`
  ecosystem bumps the `uses:` reference in the workflow only and cannot write
  `actions.lock`; the README's own instruction is to rerun the tool after such a
  change — "Rerun `gh actions-lock` after adding a workflow or changing any
  `uses:`" (`github/gh-actions-lock` v0.5.1, `README.md:28`) — so a Dependabot
  update lands with the action-lock verification failing until a person
  regenerates the lock. The failing check is the control: the update cannot
  merge without a human running the tool.

## Open Questions

None. Every decision the brief left open is resolved above; every owner
decision is binding.
