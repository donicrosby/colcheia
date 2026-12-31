## MODIFIED Requirements

### Requirement: Every module has one crate home and dependencies point only upward

The workspace SHALL place every module in exactly one crate. Crate dependencies
SHALL flow from foundations to applications: a shared crate MUST NOT depend on a
model crate or carry a model's name, and the serving crate MUST NOT depend on a
model crate. The root `colcheia` package SHALL be the facade's home.

- Proved by: a `cargo metadata --no-deps --format-version 1` edge read over
  the workspace, checked against the layout map (planned; not built).

#### Scenario: The workspace edges follow the layout map

- **WHEN** the workspace dependency edges are read from the build metadata
- **THEN** no shared crate lists a model crate among its dependencies, the
  serving crate reaches model code only through the root `colcheia` package,
  and the engine crate lists no model crate (planned; not built)

#### Scenario: A shared crate names no model

- **WHEN** the sources of a shared crate are searched, case-insensitively,
  for the identifiers of the model crates the workspace ships
  (`colcheia-whisper`, `colcheia-voice-activity` today) and the architecture
  names their checkpoints use
- **THEN** the search prints nothing (planned; not built)

#### Scenario: The stages of the engine have named homes

- **WHEN** the workspace members are listed after the move
- **THEN** the engine crate holds startup, the decode loop and the
  long-form pipeline stages; the layers crate holds the key-value cache and
  the direct kernels; the audio decode crate holds decode, resample and
  feature extraction; a model crate holds its graph, tokenizer, loader and
  model configuration; the root `colcheia` package holds the architecture
  registry and the server binary entry point;
  `crates/colcheia-audio-server` holds the server's internal library (routing,
  configuration, admission, transcription); the harness crate holds the
  conformance and timing binaries; and the serving crate holds the wire
  surface (planned; not built)

### Requirement: An architecture name resolves through one explicit registry

The root `colcheia` package SHALL hold the only list mapping a checkpoint's
architecture name to a model implementation. The list SHALL be explicit at
compile time — no auto-registration crate, no dynamic loading, no
build-script side effect — and an unknown architecture name SHALL fail
closed, naming the unknown name and the registered set.

- Proved by: host tests in the root package: a registered name resolves, an
  unregistered name fails closed (planned; not built).

#### Scenario: A registered architecture resolves

- **WHEN** startup reads a checkpoint whose configuration names a registered
  architecture
- **THEN** the registry resolves the name to that model's implementation and
  startup proceeds (planned; not built)

#### Scenario: An unknown architecture fails closed

- **WHEN** startup reads a checkpoint whose configuration names an
  architecture the registry does not list
- **THEN** the load does not fall back to any model, and the answer names
  the unknown architecture and the registered set (planned; not built)

#### Scenario: The list is explicit and spelled once

- **WHEN** the root `colcheia` package's registry is read
- **THEN** every entry pairs an architecture-name constant, defined once in
  the model crate that owns it, with that model's implementation factory,
  and the root package's dependencies include no registration-mechanism crate
  (planned; not built)

## ADDED Requirements

### Requirement: The installable package, the binary and the facade carry one name

The workspace SHALL ship exactly one package named `colcheia`. That package
SHALL build a library target (the facade) and a binary target (the server).
`cargo install colcheia --locked` SHALL install the server binary as
`colcheia`. No other crate in the workspace SHALL carry the name `colcheia`.
No symlink, alias or shim SHALL carry the previous binary name.

#### Scenario: The root package builds both targets

- **WHEN** `cargo build --workspace` is run at the repository root
- **THEN** the root `colcheia` package builds a library and a binary, and
  exactly one package in the workspace is named `colcheia`
- **AND** `crates/colcheia-audio-server` builds a library only, with no
  binary target

#### Scenario: Installing the package yields the server binary

- **WHEN** `cargo install colcheia --locked` completes
- **THEN** the binary `colcheia` is on `PATH`, `colcheia --help` prints the
  server's help text, and `colcheia` (with required flags) starts the server
  and serves `/health`

#### Scenario: No second crate carries the name

- **WHEN** the workspace's package names are enumerated from
  `cargo metadata --no-deps --format-version 1`
- **THEN** the name `colcheia` appears exactly once
