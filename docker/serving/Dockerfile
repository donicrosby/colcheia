# syntax=docker/dockerfile:1
#
# The serving image. The `builder` stage compiles the audio server binary on
# AMD's ROCm development base; the `serving` stage carries only the binary and
# the ROCm runtime userspace it loads, on a minimal Ubuntu base.
#
# The build stages the workspace's dependencies apart from its sources, so a
# commit that changes no dependency reuses the compiled dependencies from the
# build cache: `base` carries the toolchain and the system packages, `chef`
# installs cargo-chef, `planner` reduces the workspace to a dependency recipe,
# and `cacher` compiles the dependencies the recipe names into `target/`. The
# `builder` stage starts from the cacher's compiled output and recompiles the
# workspace crates plus the cubecl/burn units above the vendored LLVM bundler,
# whose install marker is written after the build output fingerprinted against it.
#
# Base images, each pinned by the digest the Docker Hub registry API reports
# for its tag (`docker-content-digest` on the manifest HEAD):
#   rocm/dev-ubuntu-24.04:10.2.0-full  sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86
#   ubuntu:24.04                       sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
#
FROM rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86 AS base

ENV ROCM_PATH=/opt/rocm \
    HIP_PATH=/opt/rocm \
    HIP_PLATFORM=amd \
    LD_LIBRARY_PATH=/opt/rocm/lib \
    CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850 \
    CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH=/opt/rocm/bin:/usr/local/cargo/bin:${PATH}

RUN printf '%s\n' /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf \
    && ldconfig

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain none --profile minimal

WORKDIR /workspace

FROM base AS chef

# The toolchain file lets the install below resolve the toolchain rustup has
# not downloaded yet.
COPY rust-toolchain.toml ./

RUN cargo install cargo-chef --locked

FROM chef AS planner

COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates

RUN cargo chef prepare --recipe-path recipe.json

FROM chef AS cacher

COPY --from=planner /workspace/recipe.json recipe.json

RUN cargo chef cook --release --recipe-path recipe.json

FROM chef AS builder

# The cacher's compiled dependencies, and the registry it fetched them into.
COPY --from=cacher /workspace/target ./target
COPY --from=cacher /usr/local/cargo /usr/local/cargo

COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates

RUN cargo build --release --locked --offline -p colcheia-audio-server \
    && strip target/release/colcheia-audio-server

# The binary loads the HIP runtime and the runtime compiler by soname at run
# time, and the kernel loader runs hipconfig and reads the HIP headers, the
# device bitcode and the compiler's builtin headers under ROCM_PATH. Stage the
# `ldd` closure of the binary, libamdhip64, libhiprtc and hipconfig, plus those
# trees, under /rocm-subset with their original absolute paths.
COPY docker/serving/rocm-runtime-subset.sh /usr/local/bin/
RUN /usr/local/bin/rocm-runtime-subset.sh /opt/rocm /workspace/target/release/colcheia-audio-server /rocm-subset

FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd AS serving

ENV ROCM_PATH=/opt/rocm \
    HIP_PATH=/opt/rocm \
    HIP_PLATFORM=amd \
    LD_LIBRARY_PATH=/opt/rocm/lib \
    PATH=/opt/rocm/bin:${PATH}

# The executor's fetch clients load the system root store from
# /etc/ssl/certs/ca-certificates.crt through rustls-native-certs. The builder
# stage's base image carries the distribution's bundle; copy it rather than
# installing the package here.
COPY --from=builder /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt

COPY --from=builder /rocm-subset/opt /opt

RUN printf '%s\n' /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf \
    && ldconfig

COPY --from=builder /workspace/target/release/colcheia-audio-server /usr/local/bin/colcheia-audio-server

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin colcheia

USER colcheia

EXPOSE 8000

CMD ["colcheia-audio-server"]
