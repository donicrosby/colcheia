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
- Action versions are locked and verified in CI.
- Dependency updates arrive as reviewable pull requests, weekly.
- The Apache-2.0 license is declared everywhere a person looks.

**Non-Goals:**
- GPU-accelerated CI. Test suites that need the device stay `#[ignore]` in CI
  and run on the device host.
- Auto-merge of Dependabot pull requests. Every update is reviewed.
- Bumping git-pinned dependencies (cubecl, cubek, burn). The pin-bump record in
  the performance-gate spec governs those.
- A `latest` image tag. Only the short sha and the branch name are pushed.
- Cross-repository reusable workflows or container actions in the lockfile. The
  `gh actions-lock` extension covers same-repository composite actions
  (referenced `$/…`) and external actions by tag; cross-repository reusable
  workflows and container images are outside its scope.

## Decisions

### CI runs on GitHub-hosted runners, not self-hosted

The public repository's free minutes are the budget. Self-hosted runners would
need a machine the owner maintains; the device host already runs benchmarks and
device tests, and CI is a correctness gate, not a performance one.

### `gh actions-lock` over `actionlint` or manual pinning

`gh actions-lock` (`github/gh-actions-lock`, a GitHub CLI extension) writes a
lockfile from the workflow files and verifies it. Alternatives:
- `actionlint`: lints workflow syntax and checks action references, but does
  not pin or lock. It is complementary, not a replacement.
- Manual commit-sha pinning: fragile without automation; a human must update
  every action reference on every bump. The lockfile separates the human-edited
  workflow (tag references) from the machine-written lock (commit shas), so a
  reviewer reads the tag and the machine verifies the sha.

The extension's version is pinned at an exact tag in CI. Same-repository
composite actions are referenced `$/…` (the extension's syntax for actions in
the same repository), never `./…` (a relative path, which the extension does
not lock).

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

### The serving image's final stage is a ROCm runtime base

The audio server links against the ROCm runtime (`libamdhip64.so`) through
cubecl-hip. The final image needs the ROCm runtime userspace — not the full
ROCm SDK, not the kernel driver. The base image is a minimal ROCm runtime image
pinned by digest. The CPU runtime path compiles in but is not the deployment
target; a CPU-only image is a future concern.

### The Dockerfile lives under `docker/serving/`

A single image, a single directory. If the repository later adds a second image
(e.g. a CPU-only variant or a different model), each lives in its own
subdirectory under `docker/`.

### The Rust cache key includes the lockfile

`Cargo.lock` is the cache key for the Rust toolchain and target caches in CI.
When the lockfile changes, the cache misses and the build recompiles. When it
does not, the cache hits and the build is fast. The cache action is
`actions/rust-cache` (or the equivalent `Swatinem/rust-cache`), which keys on
the lockfile by default.

## Risks / Trade-offs

- **GitHub-hosted runners have no ROCm.** The test suite on CI runs on the CPU
  runtime only. Accelerator-gated tests carry `#[ignore]`. A defect that only
  surfaces on the GPU passes CI. Mitigation: the device host runs the full suite
  with the accelerator before a pull request is merged; CI is the portable gate,
  not the only one.
- **The serving image build is slow on first push.** A cold `cargo build
  --release` of the workspace on a GitHub-hosted runner takes tens of minutes.
  Mitigation: the Rust cache warms after the first build; subsequent pushes
  reuse cached compilation artifacts.
- **Dependabot cannot bump git-pinned dependencies.** Dependabot's `cargo`
  ecosystem bumps version-pinned crates; git dependencies are excluded by
  Dependabot's own design. Mitigation: the pin-bump record in the
  performance-gate spec governs those; the exclusion is explicit in the
  Dependabot configuration.
- **`gh actions-lock` is pre-1.0.** The extension's API may change. Mitigation:
  the version is pinned at an exact tag in CI, and Dependabot's
  `github-actions` ecosystem regenerates the lockfile entry on update.

## Open Questions

None. Every decision the brief left open is resolved above; every owner
decision is binding.
