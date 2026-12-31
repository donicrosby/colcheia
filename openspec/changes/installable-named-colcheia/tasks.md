# Tasks

## 1. Move the facade to the root package

- [ ] 1.1 Move `crates/colcheia/src/` (and all subdirectories) to `src/` at the repository root, preserving the internal structure. Delete `crates/colcheia/` and its `Cargo.toml`. Remove `crates/colcheia` from the workspace members list in root `Cargo.toml`.
- [ ] 1.2 Add a `[package]` section to root `Cargo.toml` with `name = "colcheia"`, carrying the existing workspace version, edition, and `[lib]` pointing at `src/lib.rs`. Move the facade's dependencies from `crates/colcheia/Cargo.toml` into the root `[dependencies]`. Keep `[workspace]` and `[workspace.dependencies]` as they are; the root package is an implicit workspace member. Gate: `cargo check --workspace` compiles.

## 2. Move the server binary to the root package

- [ ] 2.1 Add a `[[bin]]` section to root `Cargo.toml` with `name = "colcheia"` pointing at `src/main.rs`. Add `colcheia-audio-server = { workspace = true }` to root `[dependencies]` so the binary can call the server library.
- [ ] 2.2 Move `crates/colcheia-audio-server/src/main.rs` to `src/main.rs`. Change the `PROGRAM` constant and the `#[command(name = "colcheia-audio-server")]` attribute in `crates/colcheia-audio-server/src/config.rs` from `"colcheia-audio-server"` to `"colcheia"`. Rewire internal use paths: the binary's use of its own crate's symbols (`colcheia_audio_server::*`) stays through the external dependency; the binary's use of the facade's symbols becomes crate-internal (`use crate::*` for architecture, DetectorWeights, etc.). Gate: `cargo check --workspace` compiles.

## 3. Turn the server into a library-only crate

- [ ] 3.1 Remove `crates/colcheia-audio-server/src/main.rs` and the `[[bin]]` section from `crates/colcheia-audio-server/Cargo.toml`. Gate: `cargo check -p colcheia-audio-server` (the lib target) compiles.

## 4. Update the publish artefacts

- [ ] 4.1 Update `docker/serving/Dockerfile`: change `-p colcheia-audio-server` to `-p colcheia`, `target/release/colcheia-audio-server` to `target/release/colcheia`, `/usr/local/bin/colcheia-audio-server` to `/usr/local/bin/colcheia`, and `CMD ["colcheia-audio-server"]` to `CMD ["colcheia"]`.
- [ ] 4.2 Update `docker/serving/rocm-runtime-subset.sh`: change the example comment's binary name from `colcheia-audio-server` to `colcheia`.
- [ ] 4.3 Update `compose.yaml`: change the healthcheck's `CMD-SHELL` line to use `/usr/local/bin/colcheia` (if it directly names the binary path; otherwise verify the CMD from the image matches).
- [ ] 4.4 Update `crates/colcheia-audio-server/src/config.rs`: change `PROGRAM` from `"colcheia-audio-server"` to `"colcheia"` and the `#[command(name = "colcheia-audio-server")]` attribute to `#[command(name = "colcheia")]`.
- [ ] 4.5 Update every `colcheia-audio-server` reference in `src/main.rs` (the moved server entry point) — doc comments, log messages — to `colcheia`.
- [ ] 4.6 Search the workspace for `colcheia-audio-server` in README files and update install/run commands to use `colcheia`. Gate: `git grep -n colcheia-audio-server -- . ':!openspec' ':!target' ':!.git'` returns only the crate definition (`crates/colcheia-audio-server/Cargo.toml` name field) and results records (which capture what ran — not to edit).

## 5. Document and gate

- [ ] 5.1 Update `README.md`: the install section documents `cargo install colcheia --locked`; the run section uses `colcheia --model …` and `colcheia --help`; the Running with Compose section names `colcheia` as the binary. The old name `colcheia-audio-server` is stated once as the former name for operators upgrading.
- [ ] 5.2 Verify the release workflow: the tag version check (`jq` that reads all package versions) still expects uniform versions; the root `colcheia` package's version field matches the workspace version.
- [ ] 5.3 Run the gates: `bash scripts/openspec-validate.sh` prints `openspec: OK`; `pre-commit run --all-files` is clean.
