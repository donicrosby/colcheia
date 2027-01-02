# Proposal: installable-named-colcheia

## Why

The workspace has a root virtual manifest and a facade crate at
`crates/colcheia/`. An operator who wants the server binary must install
`colcheia-audio-server` — a name that names the server surface, not the
project. The binary, the facade and the project all share the same purpose
and should share the same name: `colcheia`.

`cargo install colcheia` can only install a package whose `Cargo.toml`
defines `[package]` and `name = "colcheia"` with a `[[bin]]` target. The
two-package design — root `colcheia` (lib + bin) depending on
`crates/colcheia-audio-server`, which in turn depends on the facade
`colcheia` — creates a Cargo cycle (`colcheia` → `colcheia-audio-server` →
`colcheia`). The cycle-free shape is one package: the root `colcheia` holds
the facade (`[lib]`), the server internals as library modules
(`src/server/`), and the binary (`[[bin]]`). The crate
`colcheia-audio-server` dissolves.

## What Changes

- **Root `Cargo.toml` gains a `[package]` section, `[lib]`, and `[[bin]]`**
  — one package named `colcheia` with a library and a binary target.
- **The facade moves to root `src/`** — `crates/colcheia/src/` becomes
  `src/` at the repository root. The crate `crates/colcheia/` is removed.
- **The server crate dissolves into the root package** —
  `crates/colcheia-audio-server/src/` moves to `src/server/` in the root
  package, its integration tests move to `tests/`, and the crate is removed
  from the workspace.
- **Every surface that names `colcheia-audio-server` is renamed** —
  the Dockerfile, compose.yaml, README, ROCm runtime helper, clap command
  name, and program constant all use `colcheia`.

## Impact

- **One install command:** `cargo install colcheia --locked`.
- **One name in every surface:** the binary, the facade, the image
  entrypoint, and the package are all `colcheia`.
- **No cycle:** the one-package shape has no package that depends on itself
  directly or transitively.
- **The repository-layout spec's serving-crate clause is retired** — the
  serving code and the facade live in the same package, so the rule that the
  serving crate must reach model code only through the facade is trivially
  satisfied.
- **Operators who pin the old binary name must update their scripts.** No
  shim or alias is provided — the one-variable rule forbids it.
- **`cargo metadata --no-deps` lists exactly one package named `colcheia`
  with `bin` and `lib` targets and no package named `colcheia-audio-server`.**
- **`git grep -n colcheia-audio-server -- . ':!openspec' ':!crates/colcheia-whisper/results' ':!README.md'`
  prints nothing.** Two exemptions: the records of past runs under
  `crates/colcheia-whisper/results/`, which capture what ran at the time and
  are not edited; and the README's release notes, which name the retired
  package.
