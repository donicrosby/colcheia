# Design

## Context

The workspace today has a virtual root manifest with no `[package]`, a
facade crate at `crates/colcheia/` (library, re-exports model glue and an
architecture registry), and a server crate at
`crates/colcheia-audio-server/` (library + binary). The binary is the
published entry point and the Docker image's CMD. The facade is the one
crate the server depends on to reach model code — the serving crate names
the facade and never a model crate (`repository-layout` spec).

All workspace members that depend on the facade do so through the crate
name `colcheia` in their `Cargo.toml`. Cargo resolves that name from
the workspace's `[workspace.members]` list first, so renaming the root
package to `colcheia` and keeping the crate name `colcheia-audio-server` as
the library crate means `colcheia` resolves to the root package in all
existing `Cargo.toml` entries — no manifest dependency path changes needed.

## Goals / Non-Goals

**Goals:**
- One name `colcheia` for the installable package, the binary and the facade
  library.
- `cargo install colcheia` installs the server binary.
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

### Server binary entry moves to root `src/main.rs`

The server's `fn main()` and its module tree under
`crates/colcheia-audio-server/src/main.rs` move verbatim to root
`src/main.rs`, with one change: the dependency on the facade becomes a
crate-internal use (the binary and the library live in the same package,
so the binary reaches the facade's symbols through `use colcheia::…`).
The server's library — `crates/colcheia-audio-server/src/lib.rs` and every
module it re-exports — stays in `crates/colcheia-audio-server/` and the
root binary depends on it through `colcheia-audio-server` in its
`[dependencies]`.

**Alternative:** merge the server's library into the root package too.
Rejected because `colcheia-audio-server` is a well-bounded internal module
that says what it does; the rename's scope ends at the public surface.

### `crates/colcheia-audio-server` drops its `[[bin]]` target

The server crate's `Cargo.toml` removes the `[[bin]]` section and the file
`crates/colcheia-audio-server/src/main.rs` is deleted. Its `[lib]` section
stays unchanged. Every other source file under that crate stays.

### Image compatibility

The Dockerfile's `COPY --from=builder … colcheia-audio-server` and
`CMD ["colcheia-audio-server"]` become `colcheia`. The ROCm runtime helper's
example comment (which names the binary) is updated. No symlink from the old
path is created: the one-variable rule forbids it. The README's install and
run sections name `colcheia` and document that the binary name changed from
`colcheia-audio-server`.

### Move list

Every file that moves:

1. `src/lib.rs` ← `crates/colcheia/src/lib.rs`
2. `src/architecture/mod.rs` ← `crates/colcheia/src/architecture/mod.rs`
3. `src/architecture/whisper.rs` ← `crates/colcheia/src/architecture/whisper.rs`
4. `src/error.rs` ← `crates/colcheia/src/error.rs`
5. `src/main.rs` ← `crates/colcheia-audio-server/src/main.rs`
6. `crates/colcheia-audio-server/src/main.rs` → removed

Every use path that changes (the `crate::` prefix in `src/main.rs` for
symbols that lived in `colcheia-audio-server`'s own crate):

- The root binary's use of `colcheia_audio_server::*` stays through
  `colcheia-audio-server = { workspace = true }` in root `[dependencies]`.
- The root binary's use of the facade's symbols (`colcheia::*`) is now
  crate-internal: `use crate::architecture`, `use crate::DetectorWeights`,
  etc. — but only when the binary already imported from `colcheia`. The move
  does not rewire the binary's own internal imports (the symbols it reaches
  through `colcheia_audio_server` stay on that path).

Every publish artefact naming the binary:

- `docker/serving/Dockerfile`: `-p colcheia-audio-server` → `-p colcheia`;
  `target/release/colcheia-audio-server` → `target/release/colcheia`;
  `/usr/local/bin/colcheia-audio-server` → `/usr/local/bin/colcheia`;
  `CMD ["colcheia-audio-server"]` → `CMD ["colcheia"]`
- `docker/serving/rocm-runtime-subset.sh`: `colcheia-audio-server` → `colcheia`
  in the example comment
- `compose.yaml`: the healthcheck `CMD-SHELL` line names the binary path
  — change it to `colcheia`
- `README.md`: every `cargo build -p colcheia-audio-server`,
  `colcheia-audio-server --model`, `colcheia-audio-server --help`,
  `/usr/local/bin/colcheia-audio-server` → `colcheia`
- `crates/colcheia-audio-server/src/config.rs`:
  `PROGRAM: &str = "colcheia-audio-server"` → `"colcheia"`;
  `#[command(name = "colcheia-audio-server")]` → `#[command(name = "colcheia")]`
- `crates/colcheia-audio-server/src/main.rs` (moved to root):
  the doc comment and log messages that print the program name
- `crates/colcheia/README.md`: removed with the crate
- Every other README that names `colcheia-audio-server` as the binary:
  changed to `colcheia`, or updated to say the root package is the
  installable
- Test `PROGRAM` constants and fixture strings under
  `crates/colcheia-audio-server/tests/` that reference the binary name
- `.github/workflows/ci.yml`: `--test-threads` lines that name
  `-p colcheia-audio-server` → `-p colcheia` (none found — the CI runs
  `--workspace`; verify at implementation)
- Results files under `crates/colcheia-whisper/results/`: records of past
  runs — not to be edited (they capture what ran at the time).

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
- **The root `src/` directory did not exist before.** Creating it does not
  conflict with any existing file at the repository root. Verified: `src/`
  is not in `.gitignore` and no file named `src` exists at the root.
