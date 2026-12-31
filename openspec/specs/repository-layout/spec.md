# repository-layout Specification

## Purpose

The structure of the repository itself: which crate each kind of code calls
home, the direction crate dependencies may point, how a checkpoint's
architecture name resolves to a model implementation, and how a name that
crosses a boundary — an environment variable, a wire field, a tensor, a
flag — is spelled in code. It exists so a reader can find any behavior in
one predicted place and so a new model, entry point or harness joins the
workspace without editing crates it does not own.

## Requirements

### Requirement: Every module has one crate home and dependencies point only upward

The workspace SHALL place every module in exactly one crate, and crate
dependencies SHALL flow from foundations to applications: a shared crate
MUST NOT depend on a model crate or carry a model's name. The root
`colcheia` package SHALL hold the facade library, the server internals,
and the server binary. No crate named `colcheia-audio-server` SHALL exist.

#### Scenario: The workspace edges follow the layout map

- **WHEN** the workspace dependency edges are read from the build metadata
- **THEN** no shared crate lists a model crate among its dependencies, the
  root `colcheia` package's binary reaches model code through the crate's
  own library, and the engine crate lists no model crate (planned; not built)

#### Scenario: A shared crate names no model

- **WHEN** the sources of a shared crate are searched, case-insensitively,
  for the identifiers of the model crates the workspace ships
  (`colcheia-whisper`, `colcheia-voice-activity` today) and the architecture
  names their checkpoints use
- **THEN** the search prints nothing (planned; not built)

#### Scenario: The stages of the engine have named homes

- **WHEN** the workspace members are listed after the migration's last slice
- **THEN** the engine crate holds startup, the decode loop and the
  long-form pipeline stages; the layers crate holds the key-value cache and
  the direct kernels; the audio decode crate holds decode, resample and
  feature extraction; a model crate holds its graph, tokenizer, loader and
  model configuration; the root `colcheia` package holds the facade (the
  registry), the server internals, and the server binary; the harness
  crate holds the conformance and timing binaries (planned; not built)

#### Scenario: The root package is the only home for facade and server

- **WHEN** `cargo metadata --no-deps` is run
- **THEN** exactly one package is named `colcheia` with `lib` and `bin`
  targets and no package is named `colcheia-audio-server` (planned; not built)

#### Scenario: The server binary reaches model code through the crate's library

- **WHEN** the root `colcheia` binary's dependency edges are read
- **THEN** it depends on model crates through the crate's own library
  modules, not through a direct dependency on a model crate, and the crate
  dependency graph contains no cycle (planned; not built)

### Requirement: An architecture name resolves through one explicit registry

The facade crate SHALL hold the only list mapping a checkpoint's
architecture name to a model implementation. The list SHALL be explicit at
compile time — no auto-registration crate, no dynamic loading, no
build-script side effect — and an unknown architecture name SHALL fail
closed, naming the unknown name and the registered set.

- Proved by: host tests in the facade crate: a registered name resolves, an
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

- **WHEN** the facade crate's registry is read
- **THEN** every entry pairs an architecture-name constant, defined once in
  the model crate that owns it, with that model's implementation factory,
  and the facade's dependencies include no registration-mechanism crate
  (planned; not built)

### Requirement: A name that crosses a boundary is a typed constant in the crate that owns it

Every literal that is a name SHALL be a typed constant or enum in the crate
that owns it, spelled as a string literal exactly once, at its definition.
Error types and their wire mapping are excluded — they belong to the
error-handling change.

- Proved by: per-crate host tests pinning the constant values (planned;
  not built).

#### Scenario: Environment names are constants

- **WHEN** a crate reads an environment variable
- **THEN** the variable's name is a constant of that crate and the literal
  appears only at the constant's definition (planned; not built)

#### Scenario: Wire field names and headers are constants

- **WHEN** the serving crate parses a request body, writes a response body
  or sets a response header
- **THEN** every JSON key, field name and header name comes from a constant
  or a serialization-renamed enum field of that crate, and the wire-names
  test pins them to the documented surface (planned; not built)

#### Scenario: Checkpoint tensor and token names are constants

- **WHEN** a model crate reads a tensor or a special token from a
  checkpoint by name
- **THEN** the name is a constant of that crate (planned; not built)

#### Scenario: Harness flags are constants and the surface is unchanged

- **WHEN** a harness binary parses its command line
- **THEN** every flag, subcommand and result key it accepts is a constant
  or enum variant of the harness crate, and the accepted surface is the one
  the move preserved (planned; not built)

### Requirement: Harness binaries are workspace members outside model crates

A model crate SHALL hold no binary target. The conformance and timing
harnesses SHALL live in their own workspace member and keep the flags,
subcommands and output formats they had inside the model crate.

- Proved by: a workspace target listing, and a golden conformance run
  invoked with the pre-move flags (planned; not built).

#### Scenario: No binary target inside a model crate

- **WHEN** the workspace's binary targets are listed
- **THEN** none lives under a model crate's `src/bin`, and the conformance
  and timing harnesses are binaries of the harness crate (planned; not built)

#### Scenario: The documented invocation runs unchanged

- **WHEN** the conformance harness is invoked with the flags the
  documented device invocation used before the move
- **THEN** it accepts the same flags and subcommands and its golden output
  is bitwise-identical to the committed golden on the committed fixtures
  (planned; not built)
