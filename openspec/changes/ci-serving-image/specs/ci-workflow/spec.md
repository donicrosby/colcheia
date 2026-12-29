# Spec Delta

## Purpose

Defines the GitHub Actions CI workflow that runs on pull requests and pushes to
the default branch, exercising formatting, lint, the test suite on the CPU
runtime, spec validation, the pre-commit hooks through `pre-commit/action`, the
commit-subject check through `webiny/action-conventional-commits`, and
action-lock verification.

## ADDED Requirements

### Requirement: CI runs on pull requests and pushes to the default branch

A GitHub Actions workflow SHALL run on every pull request and every push to the
default branch on GitHub-hosted runners. The workflow SHALL exercise: `cargo
fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo
test --workspace` on the CPU runtime, `openspec validate`, the pre-commit hooks
through `pre-commit/action`, on pull requests the commit-subject check through
`webiny/action-conventional-commits`, and `gh actions-lock --verify`.

#### Scenario: A pull request triggers the CI workflow

- **WHEN** a pull request is opened or updated
- **THEN** the workflow runs every check on a GitHub-hosted runner; a failing
  check fails the workflow and the pull request shows the failure.

#### Scenario: A push to the default branch triggers the CI workflow

- **WHEN** a commit is pushed to the default branch
- **THEN** the workflow runs every check on a GitHub-hosted runner; a failing
  check fails the workflow.

### Requirement: The test suite runs on the CPU runtime in CI

The `cargo test --workspace` step SHALL run on the CPU runtime, the default
when `COLCHEIA_BACKEND` is unset. Test suites that need an accelerator SHALL
carry `#[ignore]` in CI and run on the device host.

#### Scenario: CPU tests pass without an accelerator

- **WHEN** the CI workflow runs `cargo test --workspace`
- **THEN** the tests run on the CPU runtime (the default when
  `COLCHEIA_BACKEND` is unset), and tests gated on an accelerator are
  `#[ignore]`d.

### Requirement: CI runs with least privilege

The workflow SHALL declare `permissions: contents: read`, SHALL set
`persist-credentials: false` on the checkout action, and SHALL cancel
superseded runs through concurrency grouping. The Rust cache SHALL be keyed on
the lockfile.

#### Scenario: The workflow permissions are minimal

- **WHEN** the CI workflow is read
- **THEN** it declares `permissions: contents: read`, the checkout step carries
  `persist-credentials: false`, and concurrency cancels in-progress runs of the
  same group.

### Requirement: Action dependencies are locked and verified

The `gh actions-lock` CLI extension SHALL write `.github/workflows/actions.lock`
with the pinned versions of every action the workflows use. CI SHALL run `gh
actions-lock --verify` and fail when the lockfile is out of date.
Same-repository composite actions SHALL be referenced `$/…`, never `./…`.

#### Scenario: The lockfile is verified in CI

- **WHEN** the CI workflow runs
- **THEN** `gh actions-lock --verify` checks the lockfile against the
  workflows; a mismatch fails the workflow.

### Requirement: The commit-subject format is checked

On pull requests, a commit-subject check running through
`webiny/action-conventional-commits` SHALL verify that every commit subject in
the pull request conforms to the Conventional Commits format. A non-conforming
subject SHALL fail the check.

#### Scenario: A conventional subject passes

- **WHEN** a commit subject reads `feat(ci): add the CI workflow`
- **THEN** the check passes.

#### Scenario: A non-conventional subject fails

- **WHEN** a commit subject reads `add CI workflow`
- **THEN** the check fails and names the expected format.
