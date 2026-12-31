# Tasks

## 1. Root package setup

- [x] 1.1 Add `[package]`, `[lib]`, and `[[bin]]` to root `Cargo.toml`.
  `name = "colcheia"`, `[lib]` path `"src/lib.rs"`, `[[bin]]` name `"colcheia"`
  path `"src/main.rs"`. Keep the existing `[workspace]` and
  `[workspace.dependencies]` sections.
- [x] 1.2 Remove `crates/colcheia` and `crates/colcheia-audio-server` from
  `[workspace.members]` and from `[workspace.dependencies]`.

## 2. Move the facade to the root

- [x] 2.1 Copy `crates/colcheia/src/lib.rs` → `src/lib.rs`. Add
  `pub mod server;` to `src/lib.rs` to declare the server module (moved in
  task 3).
- [x] 2.2 Copy `crates/colcheia/src/architecture/` → `src/architecture/`.
- [x] 2.3 Copy `crates/colcheia/src/error.rs` → `src/error.rs`.
- [x] 2.4 Delete `crates/colcheia/` (Cargo.toml, src/, README.md).

## 3. Move the server internals to the root

- [x] 3.1 Create `src/server/`. Copy
  `crates/colcheia-audio-server/src/lib.rs` → `src/server/mod.rs`.
- [x] 3.2 Copy every other source file from
  `crates/colcheia-audio-server/src/` to `src/server/` keeping relative
  paths (`config.rs`, `startup.rs`, `transcriber.rs`, `routes/mod.rs`,
  `routes/transcribe.rs`, `server.rs`).
- [x] 3.3 Copy `crates/colcheia-audio-server/src/main.rs` → `src/main.rs`.
  Rewire: `use colcheia_audio_server::*` → `use colcheia::server::*`;
  `#[command(name = "colcheia-audio-server")]` →
  `#[command(name = "colcheia")]`; `PROGRAM: &str = "colcheia-audio-server"`
  → `"colcheia"`.
- [x] 3.4 Copy integration tests from `crates/colcheia-audio-server/tests/`
  → `tests/`. Rewire: `use colcheia_audio_server::*` →
  `use colcheia::server::*`.
- [x] 3.5 Delete `crates/colcheia-audio-server/` (Cargo.toml, src/, tests/,
  and any other files).

## 4. Update publish artefacts

- [x] 4.1 `docker/serving/Dockerfile`: `colcheia-audio-server` → `colcheia`
  in every occurrence (cargo build `-p`, `COPY --from=builder`, CMD).
- [x] 4.2 `docker/serving/rocm-runtime-subset.sh`:
  `colcheia-audio-server` → `colcheia` in the example comment.
- [x] 4.3 `compose.yaml`: binary path in healthcheck `CMD-SHELL` →
  `/usr/local/bin/colcheia`.
- [x] 4.4 `README.md`: every `colcheia-audio-server` → `colcheia`; update
  install and run sections.

## 5. Update the repository-layout spec

- [x] 5.1 In `openspec/specs/repository-layout/spec.md`, retire the
  serving-crate clause ("the serving crate reaches model code only through
  the facade crate") — the serving code and the facade are in the same
  package. Add a scenario: the root `colcheia` package's binary reaches
  model code through the crate's own library, and no shared crate depends on
  a model crate.
- [x] 5.2 In the change's delta spec
  (`openspec/changes/installable-named-colcheia/specs/repository-layout/spec.md`),
  MODIFY the requirement to state the new shape and retire the
  serving-crate clause.

## 6. Validate and gate

- [x] 6.1 `cargo check --workspace` passes with the shared build directory.
- [x] 6.2 `cargo metadata --no-deps --format-version 1 | jq '.packages[] |
  {name, targets: [.targets[].name]}'` lists exactly one package named
  `colcheia` with `bin` and `lib` targets and no package named
  `colcheia-audio-server`.
- [x] 6.3 `git grep -n colcheia-audio-server -- . ':!openspec'
  ':!crates/colcheia-whisper/results' ':!README.md'` prints nothing. Two
  exemptions: the records of past runs under `crates/colcheia-whisper/results/`,
  which capture what ran at the time and are not edited; and the README's
  release notes, which name the retired package.
- [x] 6.4 `bash scripts/openspec-validate.sh` → `openspec: OK`.
- [x] 6.5 `git status --porcelain` prints nothing.
