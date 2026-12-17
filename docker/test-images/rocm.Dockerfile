# AMD ROCm test image for host-side builds and ROCm test runs.
FROM rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86 AS tests

ARG RUST_TOOLCHAIN=1.98.1

ENV ROCM_PATH=/opt/rocm \
    HIP_PATH=/opt/rocm \
    LD_LIBRARY_PATH=/opt/rocm/lib \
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
RUN usermod --login tester --home /home/tester --move-home ubuntu \
    && groupmod --new-name tester ubuntu \
    && chown -R 1000:1000 /usr/local/cargo

WORKDIR /repo
USER tester

ENTRYPOINT []
CMD ["bash"]

# The benchmark stage: the benchmark arms' baseline stack on the test image.
# Only a runtime whose benchmark is wired carries a bench stage.
FROM tests AS bench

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
# backend a Python 3.12 venv does not carry.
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

USER tester
