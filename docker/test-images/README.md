# Dedicated test images

The test images carry a pinned Rust toolchain and the runtime libraries the
kernels' run-time compilation needs, so a test run is reproducible and needs
no network. Each runtime has its own image, built from that runtime's official
base image. The CPU image is the portable test environment; the GPU test and
benchmark images are documented here as they are built.

## CPU image

Base tag rule: the official Rust image at the `rust-toolchain.toml` channel on
the base's Debian release, `rust:<channel>-slim-bookworm`, so the compiler is
exactly the pinned channel and a channel change moves the tag with it. The tag
is pinned by manifest-list digest. Read from the registry on 2026-12-17:

- manifest list: `sha256:ff521445a372125ed4f76e1453a1f8098f2d05332d1601d30db1c1f62757e730`
  (the value the `FROM` line pins)
- `linux/amd64` manifest: `sha256:dacc9e51f252243eb59d2fb4cb4ad8b0d3f607b6a82c398cf8a321e59ff778a7`

The `FROM` tag and `rust-toolchain.toml` must name one channel; this gate holds
them together:

```sh
test "$(sed -n 's/^FROM rust:\([^-]*\)-slim-bookworm@sha256:.*/\1/p' docker/test-images/cpu.Dockerfile)" \
  = "$(sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)"
```

Build from the repository root:

```sh
docker build -f docker/test-images/cpu.Dockerfile -t colcheia-tests-cpu docker/test-images/
```

Built image: `sha256:8a640e23891a4f3e6cb35f85d9a32ac0bde252c3c8bae15f654fd81548c7b7c4`.
Scan of the added layers — the credential anchor and the publication rules'
patterns over the toolchain, the home directory and the image's `/etc`, in a
container with no network: none found.

Inventory as built: `rustc 1.98.1`, `cargo 1.98.1`, `rustfmt 1.8.0-stable`,
`clippy 0.1.90`, `git 2.39.5`; the runtime user is
`uid=1000(tester) gid=1000(tester)`.

Packages added on the base, each with its reason:

- `git` — the workspace pins framework dependencies to Git revisions, and the
  fetch step checks those revisions out of their repositories.
- `g++` — the native build scripts in the dependency tree (`ring`, `simsimd`,
  `liblzma-sys`, `rav1e`, `llvm-sys`, `aegis`) compile C sources; the package
  installs the C compiler those scripts call and the C++ front end with it.
- `rustfmt`, `clippy` — the toolchain file's `components`, because the
  workspace's format and lint gates run inside the image.

## Running a suite

The run contract has two steps. Dependencies are fetched first, with network
on, the repository mounted read-only and `CARGO_HOME` and the target directory
on a writable cache owned by uid 1000:

```sh
docker run --rm --memory=6g --user 1000:1000 \
  -v "$PWD:/repo:ro" -v "$CACHE/cargo:/cargo" -v "$CACHE/target:/target" \
  -e CARGO_HOME=/cargo -e CARGO_TARGET_DIR=/target -w /repo \
  colcheia-tests-cpu cargo fetch --locked
```

The measured run then has no network and no device nodes, and passes
`--offline` so no fetch can hide in it:

```sh
docker run --rm --network none --memory=6g --user 1000:1000 \
  -v "$PWD:/repo:ro" -v "$CACHE/cargo:/cargo" -v "$CACHE/target:/target" \
  -e CARGO_HOME=/cargo -e CARGO_TARGET_DIR=/target -w /repo \
  colcheia-tests-cpu cargo test -p colcheia-voice-activity --locked --offline
```

The memory cap is set per purpose by the invocation, not baked into the image:
6 GiB for the unit and smoke suites, 12 GiB for the conformance run. The
Dockerfile resets `ENTRYPOINT` to empty and leaves `CMD ["bash"]`, so the
command above is the command that runs.

## Base updates

A base update is a change of its own: re-apply the tag rule, re-read both
digests from the registry and re-pin them in the Dockerfile and here, rebuild
and re-prove the inventory, and re-baseline in the same session any figure a
record quotes from the old base.
