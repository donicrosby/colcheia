# syntax=docker/dockerfile:1
#
# The serving image. The `builder` stage compiles the audio server binary on
# AMD's ROCm development base; the `serving` stage carries only the binary and
# the ROCm runtime userspace it loads, on a minimal Ubuntu base.
#
# Base images, each pinned by the digest the Docker Hub registry API reports
# for its tag (`docker-content-digest` on the manifest HEAD):
#   rocm/dev-ubuntu-24.04:10.2.0-full  sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86
#   ubuntu:24.04                       sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09

FROM rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86 AS builder

ARG RUST_TOOLCHAIN=1.98.1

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

ARG RUSTUP_INIT_VERSION=1.29.1
ARG RUSTUP_INIT_SHA256=dda7234360b7f578ca8b0ddcb80145646fa61a67c1720a5abc7051b35c9fcb71

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -fsSLo /tmp/rustup-init \
        "https://static.rust-lang.org/rustup/archive/${RUSTUP_INIT_VERSION}/x86_64-unknown-linux-gnu/rustup-init" \
    && echo "${RUSTUP_INIT_SHA256}  /tmp/rustup-init" | sha256sum -c - \
    && chmod 0755 /tmp/rustup-init \
    && /tmp/rustup-init -y --no-modify-path --profile minimal \
        --default-toolchain "${RUST_TOOLCHAIN}" \
        --component rustfmt --component clippy \
    && rm /tmp/rustup-init

WORKDIR /workspace

COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates

RUN cargo fetch --locked \
    && cargo build --release --locked --offline -p colcheia-audio-server \
    && strip target/release/colcheia-audio-server

# The binary loads the HIP runtime and the runtime compiler by soname at run
# time, and the kernel loader runs hipconfig and reads the HIP headers, the
# device bitcode and the compiler's builtin headers under ROCM_PATH. Stage the
# `ldd` closure of the binary, libamdhip64, libhiprtc and hipconfig, plus those
# trees, under /rocm-subset with their original absolute paths.
RUN python3 - <<'PY'
import os
import shutil
import subprocess

stage = "/rocm-subset"
seen = set()


def add(path):
    if not os.path.exists(path):
        return
    real = os.path.realpath(path)
    if real in seen:
        return
    seen.add(real)
    dest = stage + path
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copy2(real, dest)


def add_deps(obj):
    out = subprocess.run(["ldd", obj], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        if "=>" not in line:
            continue
        lib = line.split("=>", 1)[1].split("(")[0].strip()
        if lib.startswith("/"):
            add(lib)


BINARIES = ["/workspace/target/release/colcheia-audio-server"]
SEEDS = [
    "/opt/rocm/lib/libamdhip64.so",
    "/opt/rocm/lib/libhiprtc.so",
    "/opt/rocm/bin/hipconfig",
]
for obj in BINARIES + SEEDS:
    add(obj)
    add_deps(obj)

# One more pass: each copied library has its own dependencies.
for obj in list(seen):
    add_deps(obj)

for tree in (
    "/opt/rocm/include",
    "/opt/rocm/amdgcn/bitcode",
    "/opt/rocm/lib/llvm/amdgcn/bitcode",
    "/opt/rocm/lib/llvm/lib/clang/24",
    "/opt/rocm/share/hip",
):
    shutil.copytree(tree, stage + tree, symlinks=True, dirs_exist_ok=True)

print("staged", len(seen), "closure entries and 5 trees")
PY

FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 AS serving

ENV ROCM_PATH=/opt/rocm \
    HIP_PATH=/opt/rocm \
    HIP_PLATFORM=amd \
    LD_LIBRARY_PATH=/opt/rocm/lib \
    PATH=/opt/rocm/bin:${PATH}

COPY --from=builder /rocm-subset/opt /opt

RUN printf '%s\n' /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf \
    && ldconfig

COPY --from=builder /workspace/target/release/colcheia-audio-server /usr/local/bin/colcheia-audio-server

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin colcheia

USER colcheia

EXPOSE 8000

CMD ["colcheia-audio-server"]
