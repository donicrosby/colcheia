# syntax=docker/dockerfile:1
#
# NVIDIA CUDA test image: a build stage on NVIDIA's official CUDA devel base
# compiles the workspace's test binaries, and the matching official runtime
# variant carries the CUDA runtime libraries and the compiled binaries. The
# driver is not bundled: the NVIDIA container runtime injects it at run time,
# and its absence is the loud-failure proof the record carries. See this
# directory's README.

# Build stage: the devel base carries NVRTC and the toolkit. The workspace's
# CUDA path resolves the driver library at run time (cudarc's dynamic-loading),
# so nothing CUDA links at build time; the base is the build stage only.
# Minimum driver for the CUDA 13.x series: >= 580 (driver branch R620 for
# 13.5; the toolkit does not bundle the driver on Linux since CUDA 13.4).
FROM nvidia/cuda:13.5.1-devel-ubuntu24.04@sha256:eb219cfc50a7073426a21de46fdd8756394ca71ed115b6a33963536ceb199971 AS tests-build
ENTRYPOINT []

ARG RUST_TOOLCHAIN=1.98.1

ENV CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH=/usr/local/cargo/bin:${PATH}

# Git fetches the workspace's pinned framework revisions (Cargo.toml's git
# pins), and curl fetches the pinned rustup-init below; the base ships
# neither. build-essential holds the distro C/C++ toolchain Rust's build
# scripts and nvcc's host compilation link through — the base's compiler
# comes with the CUDA component set, not the distro build set. The Rust
# toolchain is the channel rust-toolchain.toml names; rustup-init 1.29.1 is
# fetched from its release URL and checked against the published sha256 of
# the x86_64 binary.
ARG RUSTUP_INIT_SHA256=dda7234360b7f578ca8b0ddcb80145646fa61a67c1720a5abc7051b35c9fcb71
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSLO https://static.rust-lang.org/rustup/archive/1.29.1/x86_64-unknown-linux-gnu/rustup-init \
    && echo "${RUSTUP_INIT_SHA256}  rustup-init" | sha256sum -c - \
    && chmod 0755 rustup-init \
    && ./rustup-init -y --no-modify-path --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" --component rustfmt,clippy \
    && rm rustup-init

# The base reserves uid and gid 1000 for ubuntu; retain the identity. The
# final stage starts from a base with the same reservation and renames it too.
RUN usermod --login tester --home /home/tester --move-home ubuntu \
    && groupmod --new-name tester ubuntu \
    && chown -R 1000:1000 /usr/local/cargo

# The build context is the repository's tracked tree (see this directory's
# README): the build stage carries the sources and the build tree, and the
# fetch and the compile run here with the network on.
WORKDIR /repo
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates

# cudarc's build script takes the CUDA version from nvcc by default, and
# cudarc 0.19.10's version table ends at CUDA 13.4; the version is named
# explicitly so nvcc is not probed. The driver API is backward compatible:
# the driver the NVIDIA container runtime injects at run time serves the
# 13.4 bindings.
ENV CUDARC_CUDA_VERSION=13040

# Autotune stays off for the GPU tests. The suite compiles here with the
# network on; the binaries land in /opt/tests in the closure step below.
RUN cargo fetch --locked \
    && cargo test --workspace --no-run --locked --offline --no-default-features \
        --message-format=json > /tmp/cargo-test-artifacts.json

# One directory per crate of stripped test binaries, and a manifest listing
# them: they are run, not debugged.
RUN mkdir -p /opt/tests \
    && : > /opt/tests/manifest \
    && grep '"reason":"compiler-artifact"' /tmp/cargo-test-artifacts.json \
        | grep '"test":true' \
        | sed -n 's/.*"executable":"\([^"]*\)".*/\1/p' > /tmp/test-executables \
    && while IFS= read -r executable; do \
        package=$(grep -F "\"executable\":\"${executable}\"" /tmp/cargo-test-artifacts.json \
            | sed -n 's/.*"package_id":"[^"]*#\([^@"]*\)@.*/\1/p' | head -n 1); \
        mkdir -p "/opt/tests/${package}"; \
        name=$(basename "${executable}"); \
        cp "${executable}" "/opt/tests/${package}/${name}"; \
        strip "/opt/tests/${package}/${name}"; \
        printf '%s\n' "/opt/tests/${package}/${name}" >> /opt/tests/manifest; \
    done < /tmp/test-executables \
    && chown -R 1000:1000 /opt/tests

# Runs every compiled test binary of one crate (or all of them). Arguments
# after the crate name go to each binary's harness.
RUN cat > /opt/tests/run <<'SH'
#!/bin/sh
set -u
crate=${1:-}
if [ $# -gt 0 ]; then shift; fi
status=0
while IFS= read -r binary; do
    case "$crate" in
    "" | all) ;;
    *) case "$binary" in /opt/tests/"$crate"/*) ;; *) continue ;; esac ;;
    esac
    printf '\n== %s\n' "$binary"
    "$binary" "$@" || status=1
done < /opt/tests/manifest
exit "$status"
SH
RUN chmod 0755 /opt/tests/run

# Final stage: the matching official runtime variant of the chosen devel tag
# carries the CUDA runtime libraries the test binaries link against. The
# driver (libcuda.so.1) is deliberately absent: the NVIDIA container runtime
# injects it at run time, and the image's loud failure is the proof of the
# absence. The toolchain, the sources and the build tree stay in the build
# stage. The reset clears the base's driver-querying entrypoint: without an
# injected driver the image must start, not fail to start.
FROM nvidia/cuda:13.5.1-runtime-ubuntu24.04@sha256:3cc4d3a61405857af7a8454514808b8b7b54ff5382a0aeab99eeabe1b2512b5e AS tests
ENTRYPOINT []

# The base reserves uid and gid 1000 for ubuntu; retain the identity.
RUN usermod --login tester --home /home/tester --move-home ubuntu \
    && groupmod --new-name tester ubuntu

WORKDIR /repo
COPY --from=tests-build --link /opt/tests /opt/tests

USER tester
CMD ["bash"]
