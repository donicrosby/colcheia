# Dedicated test images

The test images are built from each runtime's official base image, pinned by
registry digest, and run without a network at test time. Each image carries the
repository's Rust toolchain at the channel `rust-toolchain.toml` names, git
(the workspace pins its framework revisions by git), and the non-root user
`tester` (uid 1000, gid 1000). The images hold no repository code: the run
contract mounts a checkout read-only at `/repo`.

## ROCm image

Base:
`rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86`
— AMD's official ROCm development image, tag pushed 2026-11-18 (`latest` at
the same digest when read).

The tag rule: the newest stable release tag on Ubuntu 24.04 whose
compatibility matrix lists this GPU with the inbox kernel driver, and whose
userspace the machine's driver supports. AMD's ROCm 10.2.0 compatibility
matrix (published 2026-08-27, read 2026-12-17) lists the Ryzen AI Max 300
Series (Strix Halo, gfx1151) on Ubuntu 24.04.5 with the HWE kernel 7.0. The
host's `7.3.0-1007-oem` kernel is newer than the listed HWE kernel, and the
matrix names GA/HWE kernels rather than every OEM kernel; the support step
rests on AMD's one-year driver/userspace compatibility window and on the live
ROCm 10.1.0 service already running on this driver, and the device session is
its proof. Should the device session fail on 10.2.0, the base falls back to
`10.1.0-full@sha256:5ed1362ea542a928651e4c710b44024ebe98870f74159cb70f0265aec8ef0abe`
(the release the live service runs) in a change that records the failure and
re-pins the digest — the rule applied on the record, not a silent downgrade.

Build (`docker/test-images/rocm.Dockerfile`, built 2026-12-17):

    docker build -t colcheia-tests-rocm \
        -f docker/test-images/rocm.Dockerfile docker/test-images/

Built image:
`sha256:50b7837c4afdf55d1cb3e7d9c0dfe794c57004fc89aafe0b1f280814be4c9641`
(33.6 GB).

Added packages, each with its reason: git, because the workspace pins burn,
cubecl and cubek by git revision and cargo fetches them over HTTPS (the base
carries no git); the Rust toolchain at the channel `rust-toolchain.toml`
names, installed by rustup-init 1.29.1 (x86_64 sha256
`dda7234360b7f578ca8b0ddcb80145646fa61a67c1720a5abc7051b35c9fcb71`, verified
against the downloaded binary in the build) with `--profile minimal
--default-toolchain 1.98.1 --component rustfmt,clippy`, so all three images
share one toolchain pin. Nothing else: the base carries the ROCm 10.2.0
stack.

The image sets `LD_LIBRARY_PATH=/opt/rocm/lib` and also registers that
directory with the loader — the base carries no `/etc/ld.so.conf.d` entry for
it — so a binary that opens `libamdhip64.so` or `libhiprtc.so` by soname
resolves it without depending on the environment:

    printf '%s\n' /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf && ldconfig

Scan of the added layers — the credential anchor and the publication rules'
forbidden forms over `/usr/local`, `/etc`, `/home` and the ROCm version file,
in a container with no network: none found.

Inventory (2026-12-17, no device, no network): `/opt/rocm` is a real
directory whose `bin`, `lib` and `llvm` entries are symlinks through
`/etc/alternatives` into `/opt/rocm/core-10.2`; the ROCm version file is
`/opt/rocm/core-10.2/.info/version` (`10.2.0`); `hipconfig --version` prints
`7.17.26434-0000000`; `/opt/rocm/lib` holds
`libamdhip64.so.7.17.26434-0000000`, `libhiprtc.so.7.17.26434-0000000` and
`libamd_comgr.so`, with no `librocclr.so`; `ldconfig -p` lists
`libamdhip64.so` and `libhiprtc.so`; the HIP compiler is
`/opt/rocm/bin/hipcc`; the device libraries are in
`/opt/rocm/lib/llvm/amdgcn/bitcode`.

## Running a suite

The run contract is two steps, both as `tester` (uid 1000): first
`cargo fetch --locked` with the network on and `CARGO_HOME` on a mounted cache
owned by uid 1000, then the suite or the benchmark with `--network none`. The
image's entrypoint is empty, so the command runs directly.

ROCm run form:

    docker run --rm --network none --memory 12g \
        --device=/dev/kfd --device=/dev/dri \
        --group-add video --group-add render \
        --group-add "${WHISPER_GPU_GID}" \
        -v "$PWD":/repo:ro -v "$CARGO_CACHE":/usr/local/cargo \
        colcheia-tests-rocm <command>

`/dev/kfd` and `/dev/dri` are the runtime's documented minimum; the video and
render groups and `WHISPER_GPU_GID` — the host group that owns the device
nodes, in the crate README's invocation pattern — grant access to them. The
memory cap belongs to the invocation: 6 GiB for a smoke, 12 GiB for
conformance, 12 GiB and 4 CPUs for the measurement arms.

Builds inside the image set `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850`: the
pinned `cubecl-hip-sys` derives its bindings selection from
`hipconfig --version`, and the image's HIP patch `26434` is not in the crate's
supported set (`41134` through `60850`), so the override selects the highest
supported binding set instead of one the crate has no bindings for.

## Base updates

A base-image update is its own change with its own review: the tag rule
re-applied, the digest re-pinned, the inventory and the device session
re-proven, and the record re-baselined in-session. Reason: the base is the
environment's largest single choice, so moving it changes every figure
measured in it and moves only through the same gate as any other behaviour
change.
