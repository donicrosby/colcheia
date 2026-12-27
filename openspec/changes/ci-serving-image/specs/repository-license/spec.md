# Spec Delta

## Purpose

Declares the Apache-2.0 license as the repository's license, verifies every
pinned dependency is compatible, and states the license in the workspace
manifest and the README.

## ADDED Requirements

### Requirement: The repository is licensed under Apache-2.0

The repository SHALL be licensed under the Apache License, Version 2.0.
The `LICENSE` file at the repository root SHALL carry the full license text.
The workspace manifest SHALL declare `license = "Apache-2.0"`. The README
SHALL carry a License section naming the license.

#### Scenario: A reader finds the license

- **WHEN** a person reads the repository root
- **THEN** the `LICENSE` file carries the full Apache-2.0 text, `Cargo.toml`
  declares `license = "Apache-2.0"`, and `README.md` has a License section
  naming the license.

### Requirement: Every pinned dependency's license is compatible

Every dependency pinned by git revision in the workspace SHALL carry a
license compatible with Apache-2.0. The compatibility SHALL be verified at
the pinned commit before the change lands.

#### Scenario: Dependency licenses are verified

- **WHEN** the change is proposed
- **THEN** the license of every git-pinned dependency (burn, cubecl, cubek)
  is read at its pinned commit, and every one is MIT OR Apache-2.0 —
  compatible with Apache-2.0.

- **VERIFIED**: burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
  `Cargo.toml` line 5: `license = "MIT OR Apache-2.0"`.
- **VERIFIED**: cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`,
  `Cargo.toml` line 5: `license = "MIT OR Apache-2.0"`.
- **VERIFIED**: cubek `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`,
  `Cargo.toml` line 5: `license = "MIT OR Apache-2.0"`.
