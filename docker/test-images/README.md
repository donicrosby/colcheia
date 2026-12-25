# Dedicated test images

The test images build in stages and run without a network. Each runtime has
its own image, built from that runtime's official base image. A build stage on
the runtime's full development base fetches the workspace's dependencies and
compiles the test binaries with the network on; the final stage on the smallest
official base that provides what the run needs carries the compiled test
binaries, the libraries the run needs and the non-root user `tester` (uid 1000,
gid 1000) — never the Rust toolchain, package caches, repository sources or a
build tree. The CPU image is the portable test environment; the GPU test and
benchmark images are documented here as they are built. The images hold no
repository code: the run contract mounts a checkout read-only at `/repo`.

## CPU image

Base tag rule: the build stage runs the official Rust image at the
`rust-toolchain.toml` channel on the base's Debian release,
`rust:<channel>-slim-bookworm`, so the compiler is exactly the pinned channel
and a channel change moves the tag with it. The final stage runs
`debian:bookworm-slim`, which provides the C library linked by the compiled test
binaries.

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

The `/tests` directory holds compiled test executables organized by crate.
The runtime user is `uid=1000(tester) gid=1000(tester)`. The final image
contains no compiler or build tools.

Layer scan rule: scan the image's added files and payloads for credentials,
host paths, service leftovers and tracking identifiers, and the full list of
the stage's own added files, scanned first. Check text and binary candidates in context; record and exempt stock
third-party text or non-credential structures, and stop on unexplained matches.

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

Base: AMD's official ROCm development image
`rocm/dev-ubuntu-24.04:10.2.0-full`.

The tag rule: use the newest stable release on Ubuntu 24.04 whose
compatibility matrix includes the target GPU and supported kernel/userspace
combination. AMD's compatibility matrix lists the Ryzen AI Max 300 Series
(Strix Halo, gfx1151) on Ubuntu 24.04.5 with the HWE kernel 7.0.

The target is a multi-stage build: `tests-build` starts from the ROCm base
above and carries the toolchain, the repository sources and the build tree,
and compiles the workspace's test binaries with autotune off. The final
`tests` stage starts from the ROCm base's own userspace distribution without
the development stack and carries only the runtime userspace the binaries
load, the `tester` user and the stripped test binaries.

Build (from the repository root; the build context is the tracked tree, so
the build stage compiles exactly what is committed):

    git archive HEAD | docker build --target tests -t colcheia-tests-rocm \
        -f docker/test-images/rocm.Dockerfile -

Builds inside the image set `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850`,
the crate's own pin for an ROCm whose `hipconfig --version` patch has no
pre-generated bindings.

The test image is built by the multi-stage recipe above. Its final stage carries
the HIP runtime, RTC and COMGR libraries, HSA runtime, ROCm system libraries,
HIP headers and device bitcode, compiler builtin headers, and the `hipconfig`
and version files required by the kernel loader. The build and run procedures
above show how the image is produced and exercised.

Added packages, each with its reason: git, because the workspace pins burn,
cubecl and cubek by git revision and cargo fetches them over HTTPS (the base
carries no git); the Rust toolchain at the channel `rust-toolchain.toml`
names, installed by rustup-init with `--profile minimal --component
rustfmt,clippy`, so all three images share the workspace's toolchain pin.
Nothing else: the base carries the ROCm stack.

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

    docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges \
        colcheia-tests-rocm \
        sh -c 'for b in cargo rustc cc gcc g++ git pip3 cmake python3; do command -v "$b"; done'

A suite runs the compiled binaries — no fetch step, no compile, no network:

    docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges --user 1000:1000 \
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

The layer scan examines the added layers' Dockerfile, README, record and
image files — the full list of the stage's own added files, scanned first —
then checks dependency text and binary payloads for credential markers,
host paths, service leftovers and tracking identifiers. Candidate matches are
judged in context: stock vendor text and non-credential structures are recorded
and exempted; unexplained candidates stop the scan. The staged kernel pack (`blas_lib_gfx1151.kpack`, both copies: the ROCm subset's and the bench venv's twin) is in this scope — its bytes are scanned for the same markers with `grep -a`, never `strings(1)`; the scan's output and the size-delta accounting are in the build's evidence.

### Benchmark stage

The `bench` target (`FROM tests-build AS bench`) carries the benchmark arms'
baseline stack in a virtualenv at `/opt/bench-venv`: CTranslate2 built from
its `v4.8.2` tag (commit `d44d2d0`) with the official HIP backend for gfx1151,
torch `2.16.0+rocm10.2` from the official ROCm 10.2 wheel index,
`faster-whisper` 1.2.1 and `numpy` 2.5.2.

Build:

    git archive HEAD | docker build --target bench -t colcheia-bench-rocm \
        -f docker/test-images/rocm.Dockerfile -

Built image: `colcheia-bench-rocm`. The image's size is recorded beside
its base's size in the build's evidence, never here.

The final stage stages rocBLAS's per-architecture kernel pack, `/opt/rocm/.kpack/blas_lib_<gfx>.kpack`, which the loader never names and the first kernel launch needs. Without it, the decoder's vocabulary projection (51872 by 1 by 1280, half in, single out) fails with `hipErrorInvalidKernelFile`.

Stack smoke (`--network none`, no device): ctranslate2 4.8.2, torch
2.16.0+rocm10.2, faster-whisper 1.2.1, numpy 2.5.2; every
library the CTranslate2 library and its python extension name resolves
(24 from `/opt/rocm`), none missing.

The audio-decoder gap: faster-whisper 1.2.1's `decode_audio` calls PyAV with
`metadata_errors=`, which the unpinned `av` 19.1.0 rejects, so probes feed
features directly; the baseline stack must correct the `av` pin. The baseline
harness has no bench target at this tip.

The benchmark image's stack is defined by its build recipe and dependency
pins. The tests image and benchmark image each add runtime-specific libraries
needed by their binaries; see the relevant Dockerfile and run commands above.

## CUDA image

Base: NVIDIA's official CUDA images — the devel variant for the build stage,
`nvidia/cuda:13.5.1-devel-ubuntu24.04`, and the matching runtime variant for
the final stage, `nvidia/cuda:13.5.1-runtime-ubuntu24.04` — each pinned by
digest in the `FROM` lines.

The tag rule: pin the current CUDA Toolkit release's devel tag and take the
runtime variant of the same tag for the final stage. The devel variant
carries the CUDA toolkit and NVRTC; the CUDA driver library (`libcuda.so.1`)
is deliberately in neither stage — the host's driver is injected at run time
by the NVIDIA container runtime, and the base's driver-querying entrypoint is
reset so the image starts without a driver. A machine running the suite with
the selector naming CUDA needs an NVIDIA driver meeting CUDA 13.x
minor-version compatibility (at least 580; the 13.5 branch is R620): the
toolkit does not bundle the driver on Linux since CUDA 13.4.

The target is a multi-stage build: `tests-build` starts from the devel base
and carries the toolchain, the repository sources and the build tree, and
compiles the workspace's test binaries with autotune off. The final `tests`
stage starts from the runtime variant and carries the CUDA runtime userspace,
the `tester` user and the stripped test binaries.

Build (from the repository root; the build context is the tracked tree, so
the build stage compiles exactly what is committed):

    git archive HEAD docker/test-images/cuda.Dockerfile Cargo.toml Cargo.lock rust-toolchain.toml crates \
        | docker build --target tests -t colcheia-tests-cuda -f docker/test-images/cuda.Dockerfile -

Builds inside the image set `CUDARC_CUDA_VERSION=13040`, the crate's own
pin for a cudarc whose build script otherwise probes `nvcc` and whose
version table ends at CUDA 13.4; the driver API is backward compatible, so
the driver the NVIDIA container runtime injects at run time serves the 13.4
bindings.

Added packages, each with its reason: git, because the workspace pins burn,
cubecl and cubek by git revision and cargo fetches them over HTTPS (the base
carries no git); curl, because the pinned rustup-init is fetched over HTTPS
(the base carries no curl); python3, because the closure step that groups
the stripped test binaries by package parses cargo's
`--message-format=json` artifact stream (the step the ROCm image's build
stage runs with the same script); the Rust toolchain at the channel
`rust-toolchain.toml` names, installed by rustup-init with
`--profile minimal --component rustfmt,clippy`, so all three images share
the workspace's toolchain pin. Nothing else: the devel base carries the
distro C/C++ toolchain, the CUDA toolkit and NVRTC.

The final stage carries the CUDA runtime userspace, the `tester` user (uid
1000, gid 1000), `/repo`, and `/opt/tests`: one directory per crate of
stripped test binaries, a `manifest` listing them, and a `run` script that
runs one crate's binaries (or all of them) and exits nonzero when a binary
fails. The toolchain, the sources, the build tree and the package caches
stay in the build stage; the toolchain check prints nothing in a
`--network none` container:

    docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges \
        colcheia-tests-cuda \
        sh -c 'for b in cargo rustc cc gcc g++ git pip3 cmake python3; do command -v "$b"; done'

A CUDA suite run names the runtime in the `COLCHEIA_BACKEND` variable and
receives its driver and device nodes from the NVIDIA container runtime; a
selector naming a runtime the run cannot serve fails loudly with what to
install or set — never a skip:

    docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges --user 1000:1000 \
        --gpus all -e COLCHEIA_BACKEND=cuda \
        -v <checkout>:/repo:ro -v <models>:/models:ro \
        colcheia-tests-cuda /opt/tests/run colcheia-whisper-harness --nocapture

CUDA execution is recorded as not measured: the image's build environment
has no NVIDIA device. The first `--gpus` run records its result in the
harness record.

The layer scan examines the added layers' Dockerfile, README and image files
— the full list of the stage's own added files, scanned first — then checks
dependency text and binary payloads for credential markers, host paths,
service leftovers and tracking identifiers. Candidate matches are judged in
context: stock vendor text (`nvidia/cuda`, `/usr/local/nvidia`) and
non-credential structures are recorded and exempted; unexplained candidates
stop the scan. The scan's output and the size accounting are in the build's
evidence.

Built image: `colcheia-tests-cuda`. The image's size is recorded beside its
base's size in the build's evidence, never here.

## Running a suite

The CPU image builds the tests with the Rust channel in `rust-toolchain.toml`.
The CPU image carries the detector crate's compiled test binaries, so its run
is one step: no network, no toolchain, and the checkout mounted read-only at
`/repo` supplies the fixtures and the sources the unit tests scan:

```sh
docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges --memory=6g \
  -v "$PWD:/repo:ro" colcheia-tests-cpu \
  sh -c 'for t in /tests/*; do "$t" || exit 1; done'
```

`COLCHEIA_BACKEND` names the runtime the tests select; leave it unset or set it
to `cpu` for the CPU runtime. The memory cap is set per purpose by the
invocation, not baked into the image. The Dockerfile resets `ENTRYPOINT` to
empty and leaves `CMD ["bash"]`, so the command above is the command that runs.

The images that carry no compiled test binaries run the contract in two steps,
both as `tester` (uid 1000): first `cargo fetch --locked` with the network on
and `CARGO_HOME` on a mounted cache owned by uid 1000, then the suite or the
benchmark with `--network none`. The image's entrypoint is empty, so the
command runs directly.

The ROCm test image carries its test binaries: its suite is one step, with no
fetch and no compile —

    docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges --user 1000:1000 \
        --device /dev/kfd --device /dev/dri \
        --group-add video --group-add render \
        -v <checkout>:/repo:ro -v <models>:/models:ro \
        colcheia-tests-rocm /opt/tests/run colcheia-voice-activity --nocapture

— and it reads the checkout's committed golden data through the path the
binaries were compiled against. `/dev/kfd` and `/dev/dri` are the runtime's
documented minimum; the video and render groups grant access to them. The
memory cap belongs to the invocation: 6 GiB for a smoke, 12 GiB for
conformance, 12 GiB and 4 CPUs for the measurement arms.

The CUDA test image carries its test binaries too: the NVIDIA container
runtime injects the host's driver and the device nodes, and the suite names
the runtime with `COLCHEIA_BACKEND=cuda`:

    docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges --user 1000:1000 \
        --gpus all -e COLCHEIA_BACKEND=cuda \
        -v <checkout>:/repo:ro -v <models>:/models:ro \
        colcheia-tests-cuda /opt/tests/run colcheia-whisper-harness --nocapture

`--gpus all` (or a device string naming the GPUs) is the runtime's documented
form. A run without an injected driver fails every test with the selector's
missing-driver message, never a skip; CUDA execution is recorded as not
measured until a machine with an NVIDIA device runs it.

Builds inside the image set `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850`: the
pinned `cubecl-hip-sys` derives its bindings selection from
`hipconfig --version`, and the image's HIP patch `26434` is not in the crate's
supported set (`41134` through `60850`), so the override selects the highest
supported binding set instead of one the crate has no bindings for.

## Base updates

When updating a base, apply the tag rule, pin the selected image in the
Dockerfile, rebuild, re-prove the inventory and device behavior, and
re-baseline in the same session any result that depends on the base. A base
update is reviewed like any other behavior change because it can affect every
measurement taken in that image.
