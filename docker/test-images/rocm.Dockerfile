# syntax=docker/dockerfile:1
#
# AMD ROCm test image: a build stage on AMD's full development base compiles
# the workspace's test binaries, and a slim final stage carries only the
# runtime userspace those binaries load, the non-root user and the binaries.

FROM rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86 AS tests-build

ARG RUST_TOOLCHAIN=1.98.1

ENV ROCM_PATH=/opt/rocm \
    HIP_PATH=/opt/rocm \
    HIP_PLATFORM=amd \
    LD_LIBRARY_PATH=/opt/rocm/lib \
    CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850 \
    CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH=/opt/rocm/bin:/usr/local/cargo/bin:${PATH}

# The base carries no ldconfig entry for /opt/rocm/lib, so the cache is
# written here: a loader that opens libamdhip64.so or libhiprtc.so by soname
# resolves it without depending on LD_LIBRARY_PATH.
RUN printf '%s\n' /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf && ldconfig

# Git fetches the workspace's pinned framework revisions. rustup installs the
# channel rust-toolchain.toml names; rustup-init 1.29.1 is fetched from its
# release URL and checked against the published sha256 of the x86_64 binary.
ARG RUSTUP_INIT_SHA256=dda7234360b7f578ca8b0ddcb80145646fa61a67c1720a5abc7051b35c9fcb71
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSLO https://static.rust-lang.org/rustup/archive/1.29.1/x86_64-unknown-linux-gnu/rustup-init \
    && echo "${RUSTUP_INIT_SHA256}  rustup-init" | sha256sum -c - \
    && chmod 0755 rustup-init \
    && ./rustup-init -y --no-modify-path --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" --component rustfmt,clippy \
    && rm rustup-init

# The base already reserves uid and gid 1000 for ubuntu; retain the identity.
# The final stage starts from a base without one and creates its own.
RUN usermod --login tester --home /home/tester --move-home ubuntu \
    && groupmod --new-name tester ubuntu \
    && chown -R 1000:1000 /usr/local/cargo

# The build context is the repository's tracked tree (see this directory's
# README): the build stage carries the sources and the build tree, and the
# fetch and the compile run here with the network on.
WORKDIR /repo
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates

# Autotune stays off for the GPU tests. The workspace's test binaries land in
# /opt/tests, one directory per crate, stripped: they are run, not debugged.
RUN cargo fetch --locked \
    && cargo test --workspace --no-run --locked --offline --no-default-features \
        --message-format=json > /tmp/cargo-test-artifacts.json
RUN python3 - <<'PY'
import json
import os
import shutil
import subprocess

ARTIFACTS = "/tmp/cargo-test-artifacts.json"
TESTS = "/opt/tests"

executables = []
with open(ARTIFACTS, encoding="utf-8") as artifacts:
    for line in artifacts:
        if not line.strip():
            continue
        message = json.loads(line)
        if message.get("reason") != "compiler-artifact":
            continue
        if not message.get("profile", {}).get("test"):
            continue
        executable = message.get("executable")
        if not executable:
            continue
        package = message["package_id"].split("#", 1)[0].rstrip("/").rsplit("/", 1)[-1]
        destination = os.path.join(TESTS, package, message["target"]["name"])
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.copy2(executable, destination)
        subprocess.run(["strip", destination], check=True)
        executables.append(destination)

with open(os.path.join(TESTS, "manifest"), "w", encoding="utf-8") as manifest:
    for executable in sorted(executables):
        manifest.write(executable + "\n")
print("test binaries:", len(executables))
PY

# The runtime subset: the ldd-resolved closure of every test binary, of the
# HIP runtime and RTC libraries the binary loads by soname, and of the
# hipconfig probe, plus the HIP headers, the compiler's device libraries and
# its builtin headers, and the version file hipconfig reads. Paths are kept
# as the loader asks for them: the kernel loader probes amdgcn/bitcode under
# the ROCm path, and the compiler's own lookup reads the lib/llvm spelling.
RUN python3 - <<'PY'
import os
import shutil
import subprocess

SUBSET = "/rocm-subset"
SEEDS = ["/opt/rocm/lib/libamdhip64.so", "/opt/rocm/lib/libhiprtc.so", "/opt/rocm/bin/hipconfig"]
with open("/opt/tests/manifest", encoding="utf-8") as manifest:
    SEEDS.extend(line.strip() for line in manifest if line.strip())


def dependencies(path):
    result = subprocess.run(["ldd", path], capture_output=True, text=True, check=False)
    for line in result.stdout.splitlines():
        line = line.strip()
        if "=>" in line:
            target = line.split("=>", 1)[1].strip().split(" ")[0]
        else:
            target = line.split(" ")[0]
        if target.startswith("/"):
            yield target


seen = set()
queue = list(SEEDS)
while queue:
    current = queue.pop()
    if current in seen:
        continue
    seen.add(current)
    queue.extend(dependency for dependency in dependencies(current) if dependency not in seen)

for path in sorted(seen):
    if not path.startswith("/opt/rocm/"):
        continue
    destination = os.path.join(SUBSET, path.lstrip("/"))
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    shutil.copy2(os.path.realpath(path), destination)

for tree in [
    "/opt/rocm/include",
    "/opt/rocm/amdgcn/bitcode",
    "/opt/rocm/lib/llvm/amdgcn/bitcode",
    "/opt/rocm/lib/llvm/lib/clang/24",
    "/opt/rocm/share/hip",
]:
    destination = os.path.join(SUBSET, tree.lstrip("/"))
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    shutil.copytree(tree, destination, symlinks=False)
print("staged", len(seen), "closure entries and 4 trees")
PY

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

# The final stage: the smallest official base that provides the runtime
# userspace. It carries the subset, the tester user and the binaries; the
# toolchain, the sources, the build tree and the package caches stay behind.
FROM ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18 AS tests

# HIP_PLATFORM=amd keeps the hipconfig probe quiet: it runs the HIP
# compiler's version query and treats any stderr as a failure, and the image
# carries no clang binary (the runtime compiler lives inside libhiprtc).
ENV ROCM_PATH=/opt/rocm \
    HIP_PATH=/opt/rocm \
    HIP_PLATFORM=amd \
    LD_LIBRARY_PATH=/opt/rocm/lib \
    PATH=/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

COPY --from=tests-build /rocm-subset/opt /opt
COPY --from=tests-build /opt/tests /opt/tests

# The base carries no ldconfig entry for /opt/rocm/lib; the loader resolves
# the HIP runtime and RTC libraries by soname through this cache.
RUN printf '%s\n' /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf && ldconfig

# The base reserves uid and gid 1000 for ubuntu; rename the identity to the
# run contract's tester and move its home, as the build stage does.
RUN usermod --login tester --home /home/tester --move-home ubuntu \
    && groupmod --new-name tester ubuntu \
    && mkdir -p /repo \
    && chown 1000:1000 /repo

WORKDIR /repo
USER tester

ENTRYPOINT []
CMD ["bash"]

# The benchmark build stage: the benchmark arms' baseline stack built on the
# test build stage. The CTranslate2 source build, the venv creation, cmake and
# the compiler stay here. Only a runtime whose benchmark is wired carries a
# bench stage.
FROM tests-build AS bench-build

USER root

# python3-venv builds the stack's virtualenv — Ubuntu 24.04's system Python is
# externally managed (PEP 668) — and cmake configures and installs
# CTranslate2; the base carries neither.
RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake python3-venv \
    && rm -rf /var/lib/apt/lists/*

# CTranslate2 is built from its tag with the official HIP backend for this
# device's architecture: its Python package ships no HIP build. pybind11==2.11.1
# is the tag's exact build pin; setuptools and wheel are the PEP 517 build
# backend a Python 3.12 venv does not carry. The install runs a second time
# under a staging root: the final stage copies that tree, so it carries the
# install exactly as the build installed it rather than a listed subset of it.
RUN python3 -m venv /opt/bench-venv \
    && /opt/bench-venv/bin/pip install --no-cache-dir \
        pybind11==2.11.1 setuptools wheel numpy==2.5.2 \
    && git clone --depth 1 --branch v4.8.2 --recurse-submodules \
        --shallow-submodules https://github.com/OpenNMT/CTranslate2 \
        /tmp/CTranslate2 \
    && cmake -S /tmp/CTranslate2 -B /tmp/CTranslate2/build \
        -DCMAKE_C_COMPILER=amdclang \
        -DCMAKE_CXX_COMPILER=amdclang++ \
        -DWITH_HIP=ON \
        -DWITH_MKL=OFF \
        -DWITH_DNNL=OFF \
        -DOPENMP_RUNTIME=COMP \
        -DBUILD_CLI=OFF \
        -DBUILD_TESTS=OFF \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
    && cmake --build /tmp/CTranslate2/build -j"$(nproc)" \
    && cmake --install /tmp/CTranslate2/build \
    && DESTDIR=/bench-ctranslate2 cmake --install /tmp/CTranslate2/build \
    && printf '%s\n' /usr/local/lib > /etc/ld.so.conf.d/ctranslate2.conf \
    && ldconfig \
    && CTRANSLATE2_ROOT=/usr/local /opt/bench-venv/bin/pip install \
        --no-cache-dir --no-build-isolation /tmp/CTranslate2/python \
    && /opt/bench-venv/bin/pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/rocm10.2 \
        torch==2.16.0+rocm10.2 \
    && /opt/bench-venv/bin/pip install --no-cache-dir \
        faster-whisper==1.2.1 \
    && rm -rf /tmp/CTranslate2 /root/.cache/pip

# The runtime subset the installed stack loads: the ldd-resolved closure of
# the CTranslate2 library and of the venv's extension modules, limited to the
# ROCm tree and kept at the paths the loader asks for; and the GEMM
# libraries' kernel data, which the loader never names — rocBLAS keeps one
# file set per architecture beside its library and hipBLASLt one directory
# per architecture, for the architecture the CTranslate2 build targets, and
# hipBLASLt's run-time kernel generator (`rocisa`) with its TensileLite data
# under `share/hipblaslt`. The test final stage carries the rest of the
# runtime userspace; the torch wheel bundles its own ROCm core inside the venv
# and resolves nothing from the ROCm tree.
RUN python3 - <<'PY'
import glob
import os
import shutil
import subprocess

SUBSET = "/bench-rocm-subset"
ARCH = "gfx1151"
SEEDS = ["/usr/local/lib/libctranslate2.so.4"]
SEEDS += sorted(glob.glob("/opt/bench-venv/lib/python3.12/site-packages/ctranslate2/*.so"))
SEEDS += sorted(glob.glob("/opt/bench-venv/lib/python3.12/site-packages/torch/lib/lib*hip*.so"))


def dependencies(path):
    result = subprocess.run(["ldd", path], capture_output=True, text=True, check=False)
    for line in result.stdout.splitlines():
        line = line.strip()
        if "=>" in line:
            target = line.split("=>", 1)[1].strip().split(" ")[0]
        else:
            target = line.split(" ")[0]
        if target.startswith("/"):
            yield target


seen = set()
queue = list(SEEDS)
while queue:
    current = queue.pop()
    if current in seen:
        continue
    seen.add(current)
    queue.extend(dependency for dependency in dependencies(current) if dependency not in seen)

def stage(source, destination):
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    shutil.copy2(os.path.realpath(source), destination)


for path in sorted(seen):
    if path.startswith("/opt/rocm/"):
        stage(path, os.path.join(SUBSET, path.lstrip("/")))

rocblas_library = "/opt/rocm/lib/rocblas/library"
os.makedirs(os.path.join(SUBSET, rocblas_library.lstrip("/")), exist_ok=True)
for name in sorted(os.listdir(rocblas_library)):
    if ARCH not in name:
        continue
    source = os.path.join(rocblas_library, name)
    destination = os.path.join(SUBSET, source.lstrip("/"))
    if os.path.isdir(source):
        shutil.copytree(source, destination, symlinks=False)
    else:
        stage(source, destination)
hipblaslt_library = "/opt/rocm/lib/hipblaslt/library"
os.makedirs(os.path.join(SUBSET, hipblaslt_library.lstrip("/")), exist_ok=True)
shutil.copytree(
    os.path.join(hipblaslt_library, ARCH),
    os.path.join(SUBSET, hipblaslt_library.lstrip("/"), ARCH),
    symlinks=False,
)
for tree in ["/opt/rocm/lib/hipblaslt/rocisa", "/opt/rocm/share/hipblaslt",
             "/opt/rocm/lib/llvm/lib/x86_64-unknown-linux-gnu"]:
    shutil.copytree(tree, os.path.join(SUBSET, tree.lstrip("/")), symlinks=False)
rocblas_real = os.path.realpath("/opt/rocm/lib/librocblas.so.5")
kpack = os.path.join(os.path.dirname(rocblas_real), "..", ".kpack", f"blas_lib_{ARCH}.kpack")
stage(kpack, os.path.join(SUBSET, "opt/rocm/.kpack", os.path.basename(kpack)))
print("staged", sum(1 for path in seen if path.startswith("/opt/rocm/")),
      "ROCm closure entries, the GEMM data trees and the rocBLAS kernel pack for", ARCH)
PY

USER tester

# The benchmark final stage: the test final stage plus the installed stack —
# the venv, the CTranslate2 install tree, the ROCm libraries the stack loads
# and the python3 interpreter the venv's symlinks resolve to. The build tree,
# the build tools, cmake and the package caches stay behind.
FROM tests AS bench

USER root

# python3 is the interpreter /opt/bench-venv/bin/python3 resolves to: the venv
# symlinks the base's interpreter instead of copying it, and the final stage's
# base carries none (the Ubuntu archive is the fetch).
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=bench-build /opt/bench-venv /opt/bench-venv
COPY --from=bench-build /bench-ctranslate2/usr/local/ /usr/local/
COPY --from=bench-build /bench-rocm-subset/opt /opt

# The loader resolves the stack's libraries by soname through this cache: the
# ROCm directories the subsets span, and the CTranslate2 install prefix.
RUN find /opt/rocm -type f -name '*.so*' -printf '%h\n' | sort -u > /etc/ld.so.conf.d/rocm.conf \
    && echo /usr/local/lib > /etc/ld.so.conf.d/ctranslate2.conf \
    && ldconfig

USER tester
