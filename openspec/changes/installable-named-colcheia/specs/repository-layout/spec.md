## MODIFIED Requirements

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
