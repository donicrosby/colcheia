# Spec Delta

## Purpose

Defines the Dependabot configuration that opens weekly grouped pull requests
for the cargo, github-actions and docker ecosystems, with no auto-merge and
with git-pinned dependencies excluded from Dependabot's scope.

## ADDED Requirements

### Requirement: Dependabot is configured for cargo, github-actions and docker ecosystems

A Dependabot configuration at `.github/dependabot.yml` SHALL cover the `cargo`,
`github-actions` and `docker` ecosystems. Updates SHALL be weekly, grouped per
ecosystem. No auto-merge SHALL be enabled — every update SHALL be a pull
request the repository owner reviews.

#### Scenario: A cargo dependency update opens a pull request

- **WHEN** a new version of a cargo dependency is published
- **THEN** Dependabot opens a single grouped pull request with the updates,
  weekly.

#### Scenario: A GitHub Actions update opens a pull request

- **WHEN** a new version of a GitHub Action is published
- **THEN** Dependabot opens a single grouped pull request with the updates and
  regenerates the `actions.lock` entry in the same pull request, weekly.

#### Scenario: A Docker base-image digest update opens a pull request

- **WHEN** a new digest is available for a pinned base image
- **THEN** Dependabot opens a pull request updating the digest, weekly.

### Requirement: Git-pinned dependencies are excluded from Dependabot

Git-pinned dependencies (cubecl, cubek, burn) SHALL not be bumped by
Dependabot. They SHALL move only through the pin-bump record the performance
spec carries.

#### Scenario: A git-pinned dependency is not bumped

- **WHEN** a new commit is pushed to a git-pinned dependency's repository
- **THEN** Dependabot does not open a pull request for it; the pin-bump
  record in the performance-gate spec governs when the pin moves.
