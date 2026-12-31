# Proposal: The installable is `colcheia` — the product name is the package, the binary and the facade

## Why

`cargo install colcheia-audio-server` is the only way to install the server
today, the binary is `colcheia-audio-server`, and the root package carries
that name while a separate facade crate is `crates/colcheia`. An end user
having to know `cargo install colcheia-audio-server` is needless friction:
the product is colcheia, and the installable, the binary and the facade
should all carry that one name. `cargo install colcheia` installs a
`colcheia` binary that runs the server; the facade's re-exports live in the
root library so every downstream crate that currently depends on
`crates/colcheia` reaches the same symbols through the root package.

One variable: the name `colcheia`. No alias, no shim binary, no second name.

## What Changes

- The root workspace manifest gains a `[package]` named `colcheia` that ships
  both a library (the facade's modules) and a binary (the server's entry
  point). `cargo install colcheia` installs the server; `cargo build --lib`
  builds the facade.
- The facade crate at `crates/colcheia/` is removed; its modules move to the
  root `src/`.
- The server crate at `crates/colcheia-audio-server/` becomes a library-only
  crate — it keeps its name (it says what it does) and the root binary calls
  into it. Its `main.rs` moves to the root.
- The Dockerfile entrypoint, the ROCm runtime helper, the Compose file
  command, the README install and run sections, and the CI workflows name
  the new binary and package.
- The serving-deployment and repository-layout specs are updated.

## Impact

- **serving-deployment spec**: MODIFIED to name the new binary path and
  install command; scenarios updated accordingly.
- **repository-layout spec**: MODIFIED to record the root package as the
  facade home and `crates/colcheia-audio-server` as a library-only crate.

## Non-goals

- No runtime behaviour change: the server starts, serves and transcribes as
  it does today. Symlink or backward-compatibility shim for the old binary
  name is explicitly excluded — the old `docker run … colcheia-audio-server`
  invocation breaks on the next image. Operators read the new name from the
  README and the Compose file.
