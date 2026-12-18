# Dedicated test images

The test images build in stages and run without a network, so a test run is
reproducible. Each runtime has its own image, built from that runtime's
official base image, pinned by registry digest in the `FROM` line. A build
stage on the runtime's full development base fetches the workspace's
dependencies and compiles the test binaries with the network on; the final
stage on the smallest official base that provides what the run needs carries
the compiled test binaries, the libraries the run needs and the non-root user
`tester` (uid 1000, gid 1000) — never the Rust toolchain, the package caches,
the repository sources or a build tree. The CPU image is the portable test
environment; the GPU test and benchmark images are documented here as they are
built. The images hold no repository code: the run contract mounts a checkout
read-only at `/repo`.

## CPU image

Base tag rule: the build stage runs the official Rust image at the
`rust-toolchain.toml` channel on the base's Debian release,
`rust:<channel>-slim-bookworm`, so the compiler is exactly the pinned channel
and a channel change moves the tag with it; the final stage runs
`debian:bookworm-slim`, the official base beneath it, which carries the C
library the compiled test binaries link against. Both tags are pinned by
manifest-list digest in their `FROM` lines. Read from the registry on
2026-12-17:

- `rust:1.98.1-slim-bookworm` manifest list:
  `sha256:ff521445a372125ed4f76e1453a1f8098f2d05332d1601d30db1c1f62757e730`
  (the value the build stage's `FROM` line pins)
- `rust:1.98.1-slim-bookworm` `linux/amd64` manifest:
  `sha256:dacc9e51f252243eb59d2fb4cb4ad8b0d3f607b6a82c398cf8a321e59ff778a7`
- `debian:bookworm-slim` manifest list:
  `sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e`
  (the value the final stage's `FROM` line pins; the `linux/amd64` image
  measured 113552730 bytes on the host, 2026-12-17)

The `FROM` tag and `rust-toolchain.toml` must name one channel; this gate holds
them together:

```sh
test "$(sed -n 's/^FROM rust:\([^-]*\)-slim-bookworm@sha256:.*/\1/p' docker/test-images/cpu.Dockerfile)" \
  = "$(sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)"
```

Build from the repository root — the build stage copies the workspace:

```sh
docker build -f docker/test-images/cpu.Dockerfile -t colcheia-tests-cpu .
```

Built image:
`sha256:6ad56e8933b4ec416baaeb6889299145299f0112148e5a78973497f841760c97`
(1398294100 bytes; the `debian:bookworm-slim` base it carries measures
113552730 bytes, both on the host, 2026-12-17).

Scan of the added layers — the credential anchor and the publication rules'
patterns over `/tests`, the home directory and the image's `/etc`, in a
container with no network: none found.

Inventory as built: `/tests` holds the detector crate's four test binaries —
`colcheia_voice_activity` (254647656 bytes), `batched_encoder_framing`
(253363400), `device_default` (253408712) and `device_f16` (253440136); the
runtime user is `uid=1000(tester) gid=1000(tester)`; `cargo`, `rustc`, `cc`,
`gcc`, `g++`, `git`, `pip3`, `cmake` and `python3` are all absent —
`command -v` prints nothing for each.

Packages added on the build stage, each with its reason:

- `git` — the workspace pins framework dependencies to Git revisions, and the
  build stage checks those revisions out of their repositories.
- `g++` — the native build scripts in the dependency tree (`ring`, `simsimd`,
  `liblzma-sys`, `rav1e`, `llvm-sys`, `aegis`) compile C sources; the package
  installs the C compiler those scripts call and the C++ front end with it.
- `jq` — reads the compiler's JSON artifact messages, so each test executable
  is copied under its target name.

The final stage adds no packages: it carries the base, the compiled binaries
and the `tester` user.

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

The target is a multi-stage build: `tests-build` starts from the ROCm base
above and carries the toolchain, the repository sources and the build tree,
and compiles the workspace's test binaries with autotune off. The final
`tests` stage starts from `ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18`,
the ROCm base's own userspace distribution without the development stack, and
carries only the runtime userspace the binaries load, the `tester` user and
the stripped test binaries.

Build (from the repository root; the build context is the tracked tree, so
the build stage compiles exactly what is committed):

    git archive HEAD | docker build --target tests -t colcheia-tests-rocm \
        -f docker/test-images/rocm.Dockerfile -

Builds inside the image set `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850`,
the crate's own pin for an ROCm whose `hipconfig --version` patch has no
pre-generated bindings.

Built image:
`sha256:a03a1994538ab8cf7f4d94aeccb2a9e6643534af0a88fcd34dfc9a602c30557b`
(5,590,121,043 bytes; its base `ubuntu:24.04@sha256:b70dd3c4…` measures
117,452,701 bytes; both measured on the host, 2026-12-17).

Build log: the build that produced this image ran with its standard output
and standard error sent to `/dev/null`, so no log of that build was kept — a
defect of the run, not of the image. A replay from the same committed tree
and the same Dockerfile (2026-12-17) built a different image
(`sha256:e5de92a3…`) whose rootfs differs from the pinned image's in three of
its six layers; its log stands as a replay's log, never as that build's, and
reproducibility of the pinned image is not claimed. The layer scan recorded
below and the device suite recorded in `crates/colcheia-whisper/results/rtf.md`
were both run against `sha256:a03a1994…`.

Added packages, each with its reason: git, because the workspace pins burn,
cubecl and cubek by git revision and cargo fetches them over HTTPS (the base
carries no git); the Rust toolchain at the channel `rust-toolchain.toml`
names, installed by rustup-init 1.29.1 (x86_64 sha256
`dda7234360b7f578ca8b0ddcb80145646fa61a67c1720a5abc7051b35c9fcb71`, verified
against the downloaded binary in the build) with `--profile minimal
--default-toolchain 1.98.1 --component rustfmt,clippy`, so all three images
share one toolchain pin. Nothing else: the base carries the ROCm 10.2.0
stack.

The final stage carries the ROCm userspace subset the test binaries load at
run time, each piece with its reason: the `ldd`-resolved closure of every
compiled test binary, of `libamdhip64`, `libhiprtc` and `hipconfig` — the HIP
runtime, RTC and COMGR libraries, the HSA runtime and the ROCm sysdeps
libraries; `/opt/rocm/include`, the HIP headers the kernel loader passes to
the runtime compiler; `/opt/rocm/amdgcn/bitcode` and
`/opt/rocm/lib/llvm/amdgcn/bitcode`, the compiler's device libraries (the
kernel loader probes the first spelling, the compiler's own lookup reads the
second); `/opt/rocm/lib/llvm/lib/clang/24`, the compiler's builtin headers;
`/opt/rocm/bin/hipconfig` and `/opt/rocm/share/hip/version`, the probe the
kernel loader runs to locate the HIP headers and the version file it reads.
`HIP_PLATFORM=amd` keeps the probe quiet: it runs the HIP compiler's version
query and treats output on stderr as a failure, and the runtime compiler
lives inside `libhiprtc`, so the image carries no clang binary.

The final stage also carries the `tester` user (uid 1000, gid 1000), `/repo`,
and `/opt/tests`: one directory per crate of stripped test binaries, a
`manifest` listing them, and a `run` script that runs one crate's binaries
(or all of them) and exits nonzero when a binary fails. The toolchain, the
sources, the build tree and the package caches stay in the build stage; the
toolchain check prints nothing in a `--network none` container:

    docker run --rm --network none colcheia-tests-rocm \
        sh -c 'for b in cargo rustc cc gcc g++ git pip3 cmake python3; do command -v "$b"; done'

A suite runs the compiled binaries — no fetch step, no compile, no network:

    docker run --rm --network none --user 1000:1000 \
        --device /dev/kfd --device /dev/dri \
        --group-add video --group-add render \
        -v <checkout>:/repo:ro -v <models>:/models:ro \
        colcheia-tests-rocm /opt/tests/run colcheia-voice-activity --nocapture

The checkout stays mounted read-only at `/repo`: the suites read their
committed golden data through the path they were compiled with.

Both stages set `LD_LIBRARY_PATH=/opt/rocm/lib` and register that
directory with the loader — the base carries no `/etc/ld.so.conf.d` entry for
it — so a binary that opens `libamdhip64.so` or `libhiprtc.so` by soname
resolves it without depending on the environment:

    printf '%s\n' /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf && ldconfig

Scan of the added layers, in a container with no network: the stage's own
files — the Dockerfile, this README and the record, and in the image the
runner, the manifest, the loader configuration and `/etc/passwd`/`/etc/group`
— report no match under the publication rules' form list. The added paths
carry two candidates under its credential-marker, host-path, service-leftover
and tracking-identifier patterns, each judged by its context, recorded and
none repaired: `rocm_smi/rocm_smi.h` line 1856 reads a DRM/GPU device index
in AMD's API comment; and a bare `AKIA` credential-anchor token in
`libamd_comgr.so.3` sits inside AMD's Unicode character-name table (`FORM
AKIA TELOUS ICHIMATOSVERY HEAVY BARBARROW`), not a credential. Both are stock
vendor text, class-exempt; every other file under the added paths reports no
match.

Inventory of the ROCm base (2026-12-17, no device, no network): `/opt/rocm`
is a real directory whose `bin`, `lib` and `llvm` entries are symlinks
through `/etc/alternatives` into `/opt/rocm/core-10.2`; the ROCm version file
is `/opt/rocm/core-10.2/.info/version` (`10.2.0`); `hipconfig --version`
prints `7.17.26434-0000000`; `/opt/rocm/lib` holds
`libamdhip64.so.7.17.26434-0000000`, `libhiprtc.so.7.17.26434-0000000` and
`libamd_comgr.so`, with no `librocclr.so`; the HIP compiler is
`/opt/rocm/bin/hipcc`; the device libraries are in
`/opt/rocm/lib/llvm/amdgcn/bitcode`.

In the final stage the subset's directories are real directories at the
paths above (`/opt/rocm/include`, `/opt/rocm/amdgcn/bitcode`,
`/opt/rocm/lib/llvm/...`), `hipconfig -p` prints `/opt/rocm` with nothing on
stderr, `ldconfig -p` lists `libamdhip64.so` and `libhiprtc.so`, and `ldd`
resolves every library of all 19 test binaries. A device-free compile of a
trivial kernel through `libhiprtc` (`#include <hip/hip_runtime.h>`,
`--offload-arch=gfx1151`) returns 0 in the final image.

The previous image
`sha256:50b7837c4afdf55d1cb3e7d9c0dfe794c57004fc89aafe0b1f280814be4c9641`
(33,616,462,173 bytes, inspected before the rebuild) is gone from the host:
the new image took the tag and the image store leaves no dangling object, so
the old image was reclaimed at that point rather than by a separate removal.
The benchmark image `sha256:eb541f05…` still references its layers until its
own rework.

### Benchmark stage

The `bench` target (`FROM tests-build AS bench`) carries the benchmark arms'
baseline stack in a virtualenv at `/opt/bench-venv`: CTranslate2 built from
its `v4.8.2` tag (commit `d44d2d0`) with the official HIP backend for gfx1151,
torch `2.16.0+rocm10.2` from the official ROCm 10.2 wheel index,
`faster-whisper` 1.2.1 and `numpy` 2.5.2.

Build:

    git archive HEAD | docker build --target bench -t colcheia-bench-rocm \
        -f docker/test-images/rocm.Dockerfile -

Built image:
`sha256:eb541f058e27119844403edac9522050d63cf3f883bbe7c6cb3a1c3652b0b557`
(66.1 GB; the torch wheel declares the ROCm SDK runtime wheels —
`rocm[device-all,libraries]` — so the stage is close to the tests image's
size again). Its base is the tests stage's,
`rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86`.

Scan of the added layers — the publication rules' form list (sha256
`ec0ac78ec0f9b90f6ab9e489fed2317efcc6600a956668af2bd45a5b156eda1d`) over the
stage's own files (this Dockerfile, this README and the record), the
credential-marker, host-path, service-leftover and tracking-identifier
patterns over the stage's added paths (`/opt/bench-venv`, `/usr/local`, `/etc`
and the added apt payload), and credential-marker candidates in binary
payloads judged by context, in a container with no network. Own files: none
found. Added paths: none under the credential, host-path, service-leftover or
tracking-identifier patterns. Stock third-party forms, class-exempt and
listed by file and pattern with their contexts:

- `huggingface_hub`'s `cli/models.py`, `cli/datasets.py`, `cli/spaces.py`,
  `repocard.py` and `repocard_data.py` — the two phrases `the … card` and
  `this … card`, in their model-card sense in documentation and command help.
- `torch`'s `_inductor/config.py` and `_inductor/analysis/device_info.py` —
  the same phrases, GPU-card sense.
- `torch`'s bundled `share/cmake/Caffe2/Modules_CUDA_fix/upstream/FindCUDA.cmake`
  and the added apt payload's `cmake-3.28/Modules/FindCUDA.cmake` — the same
  phrases, GPU-card sense.
- `_rocm_sdk_core`'s `bin/rocm-smi`, `libexec/rocm_smi/rocm_smi.py` and
  `libexec/amdsmi_cli/amdsmi_rocm_smi_compat.py` — the same phrases, GPU-card
  sense.
- `_rocm_sdk_libraries/share/miopen/db/gfx942_ConvHipImplicitGemmGroupFwdXdlops_kernel_config_encoder.tn.model`
  — an `AKIA` prefix followed by sixteen `A` characters, twice, inside a
  base64 tuning blob.
- `av.libs/libunistring-b7e520e1.so.5.2.2` — an `AKIA` prefix followed by
  sixteen mixed-case letters inside a concatenated dictionary word list, with
  no digits.
- `av.libs/libgnutls-516e24db.so.30.43.0` — twelve PEM private-key markers of
  the stock wheel's RSA, EC and DSA test material, beside its cipher and
  object identifier name tables.
- `onnxruntime/capi/libonnxruntime.so.1.32.0` and
  `onnxruntime/capi/onnxruntime_pybind11_state.cpython-312-x86_64-linux-gnu.so`
  — PEM private-key markers and an encrypted test vector in the stock wheel,
  beside its PEM and cipher name tables.

The stack, read from the image with the network off (2026-12-17):

    Bench stack: ctranslate2 4.8.2 (HIP), torch 2.16.0+rocm10.2 (HIP 7.17.26434), faster-whisper 1.2.1, numpy 2.5.2

Added packages, each with its reason: `cmake`, because the base carries none
and CTranslate2 is configured and installed from source; `python3-venv`,
because the system Python is externally managed and the stack lives in a
virtualenv; `pybind11==2.11.1` in the virtualenv, the tag's exact build pin
for CTranslate2's Python extension; `setuptools` and `wheel` in the
virtualenv, the PEP 517 build backend a Python 3.12 virtualenv does not carry.

The CPU and CUDA Dockerfiles carry no bench stage: a benchmark stage is added
to a runtime's Dockerfile when a benchmark on that runtime is wired, under the
same later-stage rule.

## Running a suite

The CPU image carries the detector crate's compiled test binaries, so its run
is one step: no network, no toolchain, and the checkout mounted read-only at
`/repo` supplies the fixtures and the sources the unit tests scan:

```sh
docker run --rm --network none --memory=6g \
  -v "$PWD:/repo:ro" colcheia-tests-cpu \
  sh -c 'for t in /tests/*; do "$t" || exit 1; done'
```

`COLCHEIA_BACKEND` names the runtime the tests select; leave it unset or set it
to `cpu` for the CPU runtime. The memory cap is set per purpose by the
invocation, not baked into the image: 6 GiB for the unit and smoke suites,
12 GiB for the conformance run. The Dockerfile resets `ENTRYPOINT` to empty
and leaves `CMD ["bash"]`, so the command above is the command that runs.

The images that carry no compiled test binaries run the contract in two steps,
both as `tester` (uid 1000): first `cargo fetch --locked` with the network on
and `CARGO_HOME` on a mounted cache owned by uid 1000, then the suite or the
benchmark with `--network none`. The image's entrypoint is empty, so the
command runs directly.

The ROCm test image carries its test binaries: its suite is one step, with no
fetch and no compile —

    docker run --rm --network none --user 1000:1000 \
        --device /dev/kfd --device /dev/dri \
        --group-add video --group-add render \
        -v <checkout>:/repo:ro -v <models>:/models:ro \
        colcheia-tests-rocm /opt/tests/run colcheia-voice-activity --nocapture

— and it reads the checkout's committed golden data through the path the
binaries were compiled against. `/dev/kfd` and `/dev/dri` are the runtime's
documented minimum; the video and render groups grant access to them. The
memory cap belongs to the invocation: 6 GiB for a smoke, 12 GiB for
conformance, 12 GiB and 4 CPUs for the measurement arms.

Builds inside the image set `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850`: the
pinned `cubecl-hip-sys` derives its bindings selection from
`hipconfig --version`, and the image's HIP patch `26434` is not in the crate's
supported set (`41134` through `60850`), so the override selects the highest
supported binding set instead of one the crate has no bindings for.

## Base updates

A base update is a change of its own: re-apply the tag rule, re-read both
digests from the registry and re-pin them in the Dockerfile and here, rebuild
and re-prove the inventory, and re-baseline in the same session any figure a
record quotes from the old base.

A base-image update is its own change with its own review: the tag rule
re-applied, the digest re-pinned, the inventory and the device session
re-proven, and the record re-baselined in-session. Reason: the base is the
environment's largest single choice, so moving it changes every figure
measured in it and moves only through the same gate as any other behaviour
change.
