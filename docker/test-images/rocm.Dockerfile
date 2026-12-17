# AMD ROCm test image for host-side builds and ROCm test runs.
FROM rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86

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
