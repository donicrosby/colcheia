# Design

## Context

The workspace today has a virtual root manifest with no `[package]`, a
facade crate at `crates/colcheia/` (library, re-exports model glue and an
architecture registry), and a server crate at
`crates/colcheia-audio-server/` (library + binary). The binary is the
published entry point and the Docker image's CMD. The facade is the one
crate the server depends on to reach model code — the serving crate names
the facade and never a model crate (`repository-layout` spec).

**The two-package design is a Cargo cycle.** If the root package `colcheia`
(holding the facade's `[lib]` and the server's `[[bin]]`) depends on
`crates/colcheia-audio-server` for the server library, and
`colcheia-audio-server` path-depends on `colcheia` for the facade, Cargo
rejects the workspace: `error: cyclic package dependency: package colcheia
depends on itself`. This was reproduced in a minimal workspace under
`target/tmp/cycle-repro/` (evidence file line 1).

**The cycle-free shape is one package.** The root `colcheia` holds the
facade's re-exports (`[lib]`), the server's internals as library modules,
and the `colcheia` binary (`[[bin]]`). The crate `colcheia-audio-server`
dissolves; its name survives nowhere. The dependency graph after the move:

- Root `colcheia` (lib + bin): depends on model crates (colcheia-whisper,
  colcheia-executor, colcheia-voice-activity, colcheia-layers,
  colcheia-audio-decode, colcheia-beam-search, colcheia-speech-windowing)
  and shared crates — no cycle, no separate server crate.

A minimal reproduction of this shape at `target/tmp/one-package-repro/`
passes `cargo check` (evidence file line 3).

## Goals / Non-Goals

**Goals:**
- One name `colcheia` for the installable package, the binary and the facade
  library.
- `cargo install colcheia` installs the server binary.
- No cycle in the Cargo dependency graph.
- All existing `colcheia` crate dependencies continue to resolve to the
  facade's symbols through the root package.

**Non-Goals:**
- No symlink or alias from the old binary name.
- No `cargo-install` feature changes.
- No versioning change: the root package version follows the workspace
  version (`v<version>` release rule unchanged).

## Decisions

### The root package gains `[lib]` and `[[bin]]` targets

The root `Cargo.toml` adds a `[package]` section with `name = "colcheia"`,
a `[lib]` section pointing at `src/lib.rs`, and a `[[bin]]` section pointing
at `src/main.rs`. The workspace manifest still carries `[workspace]` and
`[workspace.dependencies]`; the root package is itself a workspace member
(implicit — the root directory always is).

**Alternative:** keep the root virtual and rename only the facade crate.
Rejected because `cargo install` names the root package; a virtual root has
no package to install.

### Facade modules move to root `src/`, not a subdirectory

The entire `crates/colcheia/src/` tree — `lib.rs`, `architecture/mod.rs`,
`architecture/whisper.rs`, `error.rs` and any modules added later — moves
to `src/` at the repository root, under the same relative structure. No
namespace prefix is added: `src/architecture/whisper.rs` declares
`pub mod architecture` from `src/lib.rs` as it does today.

**Alternative:** keep `crates/colcheia/` and turn it into a re-export of
the root library. Rejected: the one-variable rule forbids a second crate
named `colcheia`.

### The server crate dissolves into the root package

The crate `crates/colcheia-audio-server/` is removed entirely. Its source
files move into the root package:

- Library modules move to `src/server/` — `lib.rs` becomes `src/server/mod.rs`,
  each other module of the serving crate moves under `src/server/` with the
  same relative path, and the move list below names every one of them. The
  server library is now a public module of the root package: `pub mod server`
  in `src/lib.rs`.
- Integration tests move to `tests/` at the repository root, keeping their
  file names. They reference the server through `use colcheia::server::*`
  and the facade through `use colcheia::*` (crate-internal).
- The binary entry (`main.rs`) moves to `src/main.rs` at the root, using
  `use colcheia::server::*` for server internals and `use colcheia::*` for
  facade symbols — both are crate-internal paths in a single package.

**Alternative:** keep the server crate as a library-only crate. Rejected
because it creates the cycle described above.

### Server binary entry moves to root `src/main.rs`

The server's `fn main()` moves from
`crates/colcheia-audio-server/src/main.rs` to root `src/main.rs`. Every
`use colcheia_audio_server::` becomes `use colcheia::server::`, and every
`use colcheia::` stays (it is now crate-internal). The `#[command(name)]`
attribute changes from `"colcheia-audio-server"` to `"colcheia"`.

### `crates/colcheia-audio-server/` is removed entirely

The directory `crates/colcheia-audio-server/` is deleted — its
`Cargo.toml`, `src/`, `tests/`, and any other files. The workspace
`[workspace.members]` list drops `crates/colcheia-audio-server`. The
workspace `[workspace.dependencies]` section drops the
`colcheia-audio-server` entry.

### `crates/colcheia/` is removed entirely

The directory `crates/colcheia/` is deleted — its `Cargo.toml`, `src/`,
and `README.md`. The workspace `[workspace.members]` list drops
`crates/colcheia`. The workspace `[workspace.dependencies]` section drops
the `colcheia` entry (the root package is not listed as a workspace
dependency — it is the root).

### Module path for server internals: `src/server/`

The server crate's library modules land under `src/server/` in the root
package, declared as `pub mod server;` in `src/lib.rs`. This keeps the
server's module tree self-contained under one namespace. The module is
public so integration tests can reach it, and the binary reaches it through
`use colcheia::server::*`.

### Integration tests move to root `tests/`

The server crate's integration tests under
`crates/colcheia-audio-server/tests/` move to `tests/` at the repository
root. Each test file's `use colcheia_audio_server::` imports become
`use colcheia::server::`. No test logic changes.

### Image compatibility

The Dockerfile's `COPY --from=builder … colcheia-audio-server` and
`CMD ["colcheia-audio-server"]` become `colcheia`. The ROCm runtime helper's
example comment (which names the binary) is updated. No symlink from the old
path is created: the one-variable rule forbids it. The README's install and
run sections name `colcheia` and document that the binary name changed from
`colcheia-audio-server`.

### The repository-layout spec's serving-crate rule is retired as trivially true

The main spec's requirement "the serving crate reaches model code only
through the facade crate" names a serving crate that no longer exists
separately. The root `colcheia` package holds both the facade and the
server binary; the binary's use of model code goes through the crate's own
library (the facade). The existing dependency-direction rule — a shared
crate MUST NOT depend on a model crate — covers every other crate in the
workspace. The serving-crate clause is retired with no replacement.

### Move list

Every file that moves — the 43 renames `git diff --name-status -M` prints:

```text
R100	crates/colcheia/src/architecture/mod.rs	src/architecture/mod.rs
R100	crates/colcheia/src/architecture/whisper.rs	src/architecture/whisper.rs
R100	crates/colcheia/src/error.rs	src/error.rs
R095	crates/colcheia/src/lib.rs	src/lib.rs
R091	crates/colcheia-audio-server/src/main.rs	src/main.rs
R097	crates/colcheia-audio-server/src/admit.rs	src/server/admit.rs
R098	crates/colcheia-audio-server/src/auth.rs	src/server/auth.rs
R099	crates/colcheia-audio-server/src/config.rs	src/server/config.rs
R100	crates/colcheia-audio-server/src/device.rs	src/server/device.rs
R100	crates/colcheia-audio-server/src/encode.rs	src/server/encode.rs
R098	crates/colcheia-audio-server/src/error.rs	src/server/error.rs
R100	crates/colcheia-audio-server/src/intake.rs	src/server/intake.rs
R099	crates/colcheia-audio-server/src/log.rs	src/server/log.rs
R100	crates/colcheia-audio-server/src/lib.rs	src/server/mod.rs
R100	crates/colcheia-audio-server/src/models.rs	src/server/models.rs
R099	crates/colcheia-audio-server/src/startup.rs	src/server/startup.rs
R095	crates/colcheia-audio-server/src/stream.rs	src/server/stream.rs
R097	crates/colcheia-audio-server/src/transcriber.rs	src/server/transcriber.rs
R098	crates/colcheia-audio-server/src/validate.rs	src/server/validate.rs
R098	crates/colcheia-audio-server/tests/admit.rs	tests/admit.rs
R094	crates/colcheia-audio-server/tests/auth.rs	tests/auth.rs
R099	crates/colcheia-audio-server/tests/detector_weights_config.rs	tests/detector_weights_config.rs
R098	crates/colcheia-audio-server/tests/encode.rs	tests/encode.rs
R097	crates/colcheia-audio-server/tests/endpoint.rs	tests/endpoint.rs
R097	crates/colcheia-audio-server/tests/error.rs	tests/error.rs
R100	crates/colcheia-audio-server/tests/fixtures/README.md	tests/fixtures/README.md
R100	crates/colcheia-audio-server/tests/fixtures/librispeech.flac	tests/fixtures/librispeech.flac
R100	crates/colcheia-audio-server/tests/fixtures/passage.m4a	tests/fixtures/passage.m4a
R100	crates/colcheia-audio-server/tests/fixtures/passage.mp3	tests/fixtures/passage.mp3
R100	crates/colcheia-audio-server/tests/fixtures/passage.mp4	tests/fixtures/passage.mp4
R100	crates/colcheia-audio-server/tests/fixtures/passage.mpeg	tests/fixtures/passage.mpeg
R100	crates/colcheia-audio-server/tests/fixtures/passage.mpga	tests/fixtures/passage.mpga
R100	crates/colcheia-audio-server/tests/fixtures/passage.ogg	tests/fixtures/passage.ogg
R100	crates/colcheia-audio-server/tests/fixtures/passage.opus	tests/fixtures/passage.opus
R100	crates/colcheia-audio-server/tests/fixtures/passage.wav	tests/fixtures/passage.wav
R100	crates/colcheia-audio-server/tests/fixtures/passage.webm	tests/fixtures/passage.webm
R099	crates/colcheia-audio-server/tests/intake.rs	tests/intake.rs
R097	crates/colcheia-audio-server/tests/limits.rs	tests/limits.rs
R098	crates/colcheia-audio-server/tests/models.rs	tests/models.rs
R098	crates/colcheia-audio-server/tests/startup.rs	tests/startup.rs
R096	crates/colcheia-audio-server/tests/startup_load_order.rs	tests/startup_load_order.rs
R098	crates/colcheia-audio-server/tests/stream.rs	tests/stream.rs
R099	crates/colcheia-audio-server/tests/validate.rs	tests/validate.rs
```

Every use path that changes:

- `use colcheia_audio_server::*` → `use colcheia::server::*` in the binary
  and in integration tests.
- `use colcheia::*` stays (now crate-internal in the root package).
- `colcheia_audio_server::` prefix anywhere → `colcheia::server::`.
- `crate::` references in the moved server modules stay `crate::` — they
  now refer to the root package instead of `colcheia-audio-server`.

Every publish artefact naming the binary:

- `docker/serving/Dockerfile`: `-p colcheia-audio-server` → `-p colcheia`;
  `target/release/colcheia-audio-server` → `target/release/colcheia`;
  `/usr/local/bin/colcheia-audio-server` → `/usr/local/bin/colcheia`;
  `CMD ["colcheia-audio-server"]` → `CMD ["colcheia"]`
- `docker/serving/rocm-runtime-subset.sh`: `colcheia-audio-server` → `colcheia`
  in the example comment
- `compose.yaml`: no binary path — the healthcheck opens a socket to the
  HTTP port and probes `GET /health`; no change
- `README.md`: every `cargo build -p colcheia-audio-server`,
  `colcheia-audio-server --model`, `colcheia-audio-server --help`,
  `/usr/local/bin/colcheia-audio-server` → `colcheia`
- `src/server/config.rs`: `PROGRAM: &str = "colcheia-audio-server"` → `"colcheia"`;
  `#[command(name = "colcheia-audio-server")]` → `#[command(name = "colcheia")]`
- `src/main.rs`: the doc comment and log messages that print the program name
- `crates/colcheia/README.md`: removed with the crate
- Every other README that names `colcheia-audio-server` as the binary:
  changed to `colcheia`, or updated to say the root package is the
  installable
- Test `PROGRAM` constants and fixture strings under `tests/` that reference
  the binary name
- `.github/workflows/ci.yml`: `--test-threads` lines that name
  `-p colcheia-audio-server` → `-p colcheia` (none found — the CI runs
  `--workspace`; verify at implementation)
- Results files under `crates/colcheia-whisper/results/`: records of past
  runs — not to be edited (they capture what ran at the time).

Every manifest change:

- Root `Cargo.toml`: adds `[package]`, `[lib]`, `[[bin]]`; removes
  `crates/colcheia-audio-server` from `[workspace.members]` and
  `[workspace.dependencies]`; removes `crates/colcheia` from
  `[workspace.members]` and `[workspace.dependencies]`.
- `crates/colcheia-audio-server/Cargo.toml`: removed.
- `crates/colcheia/Cargo.toml`: removed.

Every openspec main spec mention that changes:

- `openspec/specs/audio-serving/spec.md`: 27 "Proved by:" lines reference
  `crates/colcheia-audio-server/tests/<file>` — each becomes `tests/<file>`.
  3 "Proved by:" lines reference `crates/colcheia-audio-server` bare (for unit
  tests inside the serving crate) — each becomes the package root. A delta spec
  at `openspec/changes/installable-named-colcheia/specs/audio-serving/spec.md`
  carries every path edit; at archive time it edits the main spec.

### Version and publish

The root package version stays the workspace version; `cargo install
colcheia --locked` is the documented install command. The release workflow's
tag-version check (`jq` that reads all package versions) already expects
uniform versions across workspace members — the root package joins that set.
No `cargo-install` features change.

## Risks / Trade-offs

- **Operators who pin the old binary name in their own scripts will see a
  failure on upgrade.** Mitigation: the README's release notes section names
  the rename and the new binary path. No shim is provided — the one-variable
  rule forbids it.
- **The root `src/` and `tests/` directories did not exist before.**
  Creating them does not conflict with any existing file at the repository
  root. Verified: `src/` and `tests/` are not in `.gitignore` and no file
  named `src` or `tests` exists at the root.
- **The server library's public surface changes from
  `colcheia_audio_server::` to `colcheia::server::`.** Callers outside the
  workspace that used the server as a library (unlikely — it is a binary
  crate) would need to update their imports. The README documents the
  rename.
