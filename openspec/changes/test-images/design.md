# Design: test-images

## Context

Facts read for this design. Registry and documentation reads are dated
2026-12-17 (UTC); repository and tooling reads are at the change's base commit.
Every external-behaviour claim is marked VERIFIED (source named, read at the
date or tag) or ASSUMED (needs a run to confirm).

**What runs where today.**

- The measurement runner's candidate arm defaults to the service image
  `ghcr.io/beecave-homelab/insanely-fast-whisper-rocm` at digest
  `sha256:f1c38750…` and its baseline arm to
  `ghcr.io/donicrosby/speakeasy:rocm`; the session record pins both by full
  digest. VERIFIED (`crates/colcheia-whisper/results/rtf.md`, the session
  metadata and image lines; the runner's `IMAGE_CANDIDATE` / `IMAGE_BASELINE`
  constants in the measurement tooling outside the repository).
- The candidate container exports `LD_LIBRARY_PATH=/opt/rocm/core-7.13/lib` —
  the service image's preferred toolkit of the two it carries — and reads the
  HIP version from that toolkit's `hipconfig`; the baseline service runs
  `/app/.venv/bin/python3`, the service image's venv. VERIFIED (the runner's
  `container_command` and `rocm_userspace.py` in the measurement tooling; the
  crate README's "Running on the GPU" smoke invocation exports the same
  loader path).
- The runner already runs both arms with `--network none`, the GPU device
  nodes, the video and host GPU groups, read-only repo/checkpoint/tooling
  mounts and a per-arm memory cap (12 GiB, no swap, 4 CPUs for the baseline
  service). VERIFIED (the runner's `container_command` and `Service` call
  sites). The crate README's documented caps: 6 GiB for the smoke container,
  12 GiB for the conformance runs. VERIFIED (crate README, "Running on the
  GPU").
- The box's kernel is `7.3.0-1007-oem` and its GPU is the Strix Halo APU
  (gfx1151, Radeon 8060S). VERIFIED (`uname -r` on the box; the crate README's
  device line; AMD's compatibility matrix codename row, below). The live
  baseline service runs ROCm 10.1.0 userspace on this driver today
  (`torch 2.14.0+rocm10.1.0`, HIP 7.16.26385). VERIFIED (the session record's
  userspace lines).
- The workspace pins the framework crates by git revision (burn
  `b4c723732f2819c5952df1a54b9f587b6a3e477a`, cubecl
  `1f933c32852973c052e2eac3ae08eb62235aa725`, cubek
  `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`), so a build fetches them with
  git over HTTPS. VERIFIED (the workspace and crate manifests at the base).
  `rust-toolchain.toml` pins channel `1.98.1`, profile minimal, components
  rustfmt and clippy. VERIFIED (the file at the base).

**How the runtimes resolve their libraries at the pins.**

- HIP: `cubecl-hip-sys` 7.14.6085002 (the version `Cargo.lock` resolves)
  loads `libamdhip64` and `libhiprtc` through libloading at run time, searching
  `$ROCM_PATH/lib`, `$ROCM_PATH`, `$HIP_PATH/lib`, `$HIP_PATH`, then the bare
  library names; the failure message is "Could not load HIP library `<name>`.
  Install ROCm or set ROCM_PATH/HIP_PATH." No ROCm is needed at build time.
  VERIFIED (`src/dynamic.rs` lines 43–99 of the crate source at the lock pin).
- The HIP compiler has two backends, both always compiled: HIP C++ through
  HIP RTC, and pliron/LLVM to a linked AMD code object (the default without the
  `cpp` feature). Both need the ROCm runtime and compilation stack present at
  run time. VERIFIED (`crates/cubecl-hip/src/compiler.rs` at the cubecl pin).
- CUDA: cudarc 0.19.10 (the lock's resolution of the cubecl workspace's
  `cudarc 0.19.6` requirement) under `dynamic-loading` resolves the driver
  library (`cuda` / `nvcuda` name candidates, `libcuda.so.1` on Linux) through
  libloading at run time and panics naming the library when absent; the cubecl
  workspace enables `fallback-dynamic-loading` and `nvrtc`. Kernel compilation
  uses NVRTC. VERIFIED (`src/driver/sys/mod.rs` `is_culib_present` / `culib` in
  the cudarc source at the lock pin; the cubecl workspace `Cargo.toml`
  `[workspace.dependencies] cudarc` at the cubecl pin). The driver library
  comes from the host at run time; the image supplies NVRTC and the toolkit.

**The official bases (registry reads, 2026-12-17 UTC).**

- `rocm/dev-ubuntu-24.04:10.2.0-full` — AMD's official ROCm development image
  repository; tag pushed 2026-11-18, manifest digest
  `sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86`;
  `latest` points at the same digest. VERIFIED (Docker Hub tag API and the
  registry manifest/config for the tag). Its layer history: `ubuntu:24.04`
  base, ROCm 10.2.0 installed from AMD's stable package repository by the
  TheRock install scripts (`INSTALL_METHOD=packages`, `RELEASE_TYPE=stable-staging`,
  `ROCM_PATH=/opt/rocm`, `USER root`), installing the `amdrocm` runtime and
  `amdrocm-core-sdk` meta-packages ("a complete ROCm installation"). VERIFIED
  (the image config history; `ROCm/TheRock` `dockerfiles/rocm_runtime.Dockerfile`,
  `install_rocm_deps.sh`, `install_rocm_packages.sh`, blobs
  `6495659819f4…`, `4528266f1469…`, `c1145615c156…` read 2026-12-17). The deps
  script installs ca-certificates, curl, gpg, build-essential, libelf1,
  libnuma1, libunwind8, libncurses6, perl, file, python3, python3-dev,
  python3-pip, kmod, libdw1t64, libssl3 — and no git, no cmake, no Rust.
  VERIFIED (the script text).
- ROCm 10.2.0 components: HIP 7.17.0, ROCr Runtime 1.21.0, LLVM 24.0.0,
  hipBLAS 3.8.0, hipRAND 3.4.0, rocPRIM 4.8.0, rocThrust 4.7.0, hipCUB 4.7.0,
  ROCprofiler-SDK 1.4.2, ROCm Compute Profiler 3.10.0. VERIFIED (AMD ROCm
  10.2.0 compatibility matrix, "ROCm Core SDK components",
  rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html,
  published 2026-08-27, read 2026-12-17).
- The same matrix lists the Ryzen AI Max 300 Series (Strix Halo, gfx1151,
  Radeon 8060S) as supported on Ubuntu 26.04.1 (GA kernel 7.0) and 24.04.5
  (HWE kernel 7.0), with "Inbox kernel driver in supported Ubuntu version" as
  the supported kernel driver. VERIFIED (the matrix's APU table). The box's
  `7.3.0-1007-oem` is an Ubuntu OEM kernel newer than the listed HWE 7.0; the
  matrix names GA/HWE kernels, not every OEM kernel. That 10.2.0 userspace
  runs on this box's inbox driver is ASSUMED until the device session proves
  it; the anchors are the live ROCm 10.1.0 service on this driver (above) and
  AMD's driver/userspace compatibility window — "Starting from ROCm 6.4.0,
  forward and backward compatibility between the AMD GPU Driver (amdgpu) and
  ROCm is provided up to a year apart". VERIFIED (AMD GPU Driver compatibility
  matrix, instinct.docs.amd.com/projects/amdgpu-docs/en/develop/compatibility/
  compatibility-matrix.html, read 2026-12-17). The fallback base is
  `10.1.0-full`, digest
  `sha256:5ed1362ea542a928651e4c710b44024ebe98870f74159cb70f0265aec8ef0abe`,
  pushed 2026-10-05 — the release the live service runs. VERIFIED (the tag
  API).
- `nvidia/cuda:13.5.1-devel-ubuntu24.04` — NVIDIA's official CUDA image
  repository ("CUDA and cuDNN images from gitlab.com/nvidia/container-images/cuda");
  tag pushed 2026-12-09, manifest digest
  `sha256:eb219cfc50a7073426a21de46fdd8756394ca71ed115b6a33963536ceb199971`.
  VERIFIED (Docker Hub repository description, tag API, registry config). The
  devel layer installs `cuda-minimal-build-13-5` (→ `cuda-compiler-13-5`:
  nvcc, crt, nvvm, nvptxcompiler), `cuda-libraries-dev-13-5` (→
  `cuda-nvrtc-dev-13-5` ≥ 13.5.37 → `cuda-nvrtc-13-5`: NVRTC; and
  `cuda-driver-dev-13-5`: the link-time driver stub),
  `cuda-command-line-tools-13-5` (CUPTI, cuda-gdb, compute-sanitizer),
  `cuda-cudart-dev-13-5`, nsight-compute; the base layers carry curl,
  ca-certificates, gnupg2 — and no gcc/build-essential, no git, no Rust.
  VERIFIED (the image config history; the CUDA apt repository `Packages`
  index for ubuntu2404/x86_64, dependency chains read 2026-12-17). The image
  sets `NVIDIA_VISIBLE_DEVICES=all`, `NVIDIA_DRIVER_CAPABILITIES=compute,utility`,
  `LD_LIBRARY_PATH` including `/usr/local/nvidia/lib64` (the container
  runtime's driver mount point), and `ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh"]`.
  VERIFIED (the config).
- CUDA driver rule: CUDA 13.5 corresponds to driver branch R620; CUDA 13.x
  applications run under minor-version compatibility on drivers ≥ 580; the
  driver is not bundled with the toolkit (Linux, since CUDA 13.4). VERIFIED
  (CUDA Toolkit 13.5 Update 1 release notes, tables 2 and 3 and section 2.2,
  docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html, published
  2026-12-09, read 2026-12-17). This box has no NVIDIA driver; the CUDA image
  is built here and its loud failure proven, and CUDA execution is recorded as
  not measured on this box.
- `rust:1.98.1-slim-bookworm` — the official Rust image (source
  github.com/rust-lang/docker-rust); tag pushed 2026-09-19, manifest digest
  `sha256:ff521445a372125ed4f76e1453a1f8098f2d05332d1601d30db1c1f62757e730`.
  VERIFIED (Docker Hub tag API, registry config). Debian bookworm slim;
  rustup-init 1.29.1 (x86_64 sha256
  `dda7234360b7f578ca8b0ddcb80145646fa61a67c1720a5abc7051b35c9fcb71`,
  verified by the image's own build) installs toolchain 1.98.1 with
  `--profile minimal` (rustc, cargo, rust-std — no rustfmt/clippy); the image
  carries gcc, libc6-dev, ca-certificates, and no git. VERIFIED (the config
  history).
- The runtime's device-access contract: ROCm containers run with
  `--device=/dev/kfd --device=/dev/dri` and the video/render groups (AMD's
  PyTorch-on-ROCm install page and the ROCm-docker README both document this
  run form; the TheRock Dockerfile's header repeats it and states the kernel
  driver is not part of the image). VERIFIED (rocm.docs.amd.com
  projects/install-on-linux …/3rd-party/pytorch-install.html, read 2026-12-17
  via its redirect target content; github.com/ROCm/ROCm-docker README and
  TheRock `rocm_runtime.Dockerfile` header). CUDA containers receive the
  driver library and devices through the NVIDIA container runtime
  (`--gpus`), per the base image's `NVIDIA_*` environment and
  `/usr/local/nvidia` loader path. VERIFIED (the base config above).

**The baseline arm's stack (reads 2026-12-17 UTC).**

- The baseline service script imports ctranslate2, faster_whisper, numpy and
  torch; torch is a compute dependency — the timed regions synchronize with
  `torch.cuda.synchronize()` — and its `torch.version.hip` is part of the
  session's userspace evidence. VERIFIED (the tooling's `rtf_baseline.py`).
- CTranslate2 v4.8.2 has an official HIP backend: `option(WITH_HIP "Compile
  with AMD HIP GPU backend" OFF)`; the HIP branch requires hiprand, hipblas,
  rocprim, rocthrust, hipcub (all in the ROCm core-sdk component list above)
  and reads `ROCM_PATH` (default `/opt/rocm`); the CPU primitives are always
  compiled, so MKL/DNNL are optional optimizations. The Python build requires
  `pybind11==2.11.1` exactly; the package requires numpy and pyyaml. VERIFIED
  (`CMakeLists.txt` lines 17, 687–705, `python/pyproject.toml`,
  `python/setup.py` at tag v4.8.2, github.com/OpenNMT/CTranslate2). The PyPI
  wheels are not the HIP build (the library's installation notes direct GPU
  users to CUDA; the ROCm build is from source). VERIFIED (the library's
  installation notes at the tag; the service's own ROCm build was from
  source).
- faster-whisper 1.2.1 requires ctranslate2 ≥4.0,<5, huggingface-hub ≥0.21,
  tokenizers ≥0.13,<1, onnxruntime ≥1.14,<2, av ≥11, tqdm. VERIFIED (PyPI
  JSON for 1.2.1).
- The official PyTorch wheel index for ROCm 10.2
  (download.pytorch.org/whl/rocm10.2/torch/) carries torch 2.16.0+rocm10.2,
  including `cp312` manylinux_2_28 x86_64 — matching Ubuntu 24.04's Python
  3.12 and the base's ROCm. The rocm10.1 index likewise carries only 2.16.0
  today; the service's 2.14.0 wheels are no longer on the official indexes.
  VERIFIED (both index pages read 2026-12-17). numpy 2.5.2 exists on PyPI
  (uploaded 2026-08-09). VERIFIED (PyPI JSON).
- That the CT2 v4.8.2 HIP build completes for gfx1151 with the chosen flags,
  and that the torch 2.16.0+rocm10.2 wheel's HIP runtime works on this box's
  driver, are ASSUMED until the benchmark-stage build and the device session
  prove them.

## Decisions

### The directory and the image names

`docker/test-images/` at the repository root: `docker/` is the home for
container recipes, `test-images/` names what it holds. Files: `cpu.Dockerfile`,
`rocm.Dockerfile`, `cuda.Dockerfile`, `README.md`. Image names:
`colcheia-tests-cpu`, `colcheia-tests-rocm`, `colcheia-tests-cuda` (the tests
target, the default), and `colcheia-bench-rocm` (the ROCm Dockerfile's bench
target). Reason: a contributor on any machine with Docker builds the test
environment and runs the suite — the admission question for a committed
recipe — and the names say what each image is for. The Dockerfiles are
committed with that justification (who: a contributor or the measurement
operator; on which system: any Linux with Docker and, for the device runs, the
runtime's driver; for what: building the repository's test and benchmark
environments). The run contract's device nodes and groups are the runtime's
own documented requirements, not one machine's tuning; no machine path,
account, container name or box-specific limit enters the recipes.

### The bases and the tag rules

One image per runtime, each FROM the runtime vendor's official base pinned by
registry digest in the FROM line:

- ROCm: `rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc…` (full digest
  in the Context). Rule: the newest stable release tag on Ubuntu 24.04 whose
  compatibility matrix lists this GPU with the inbox kernel driver, and whose
  userspace the box's driver supports. 10.2.0 is the newest stable tag
  (`latest` equals it); the matrix lists Strix Halo on Ubuntu 24.04 with the
  inbox driver; the box's OEM kernel is newer than the listed HWE kernel, so
  the support step rests on the one-year compatibility window and the live
  10.1.0 service, and the device session is its proof. If the device session
  fails on 10.2.0, the base falls back to `10.1.0-full` (the empirically
  running release) in a fix commit that records the failure and re-pins the
  digest — the rule's outcome on the record, not a silent downgrade.
- CUDA: `nvidia/cuda:13.5.1-devel-ubuntu24.04@sha256:eb219cfc50a7…`. Rule:
  the newest stable `X.Y.Z-devel-ubuntu24.04` tag; the devel variant carries
  the compiler and NVRTC the kernels' run-time compilation needs. A machine
  that runs it needs an NVIDIA driver meeting CUDA 13.x minor-version
  compatibility (≥ 580; 13.5's own branch is R620), cited in the README beside
  the base. This box has no NVIDIA driver: the image is built here, the suite's
  loud failure is the proof, and CUDA execution is recorded as not measured.
- CPU: `rust:1.98.1-slim-bookworm@sha256:ff521445a372…`. Rule: the official
  Rust image at the exact channel `rust-toolchain.toml` pins, slim Debian
  variant; the toolchain is the base itself, so the pin cannot drift from the
  repository's toolchain file without a visible tag change. The CPU image is
  the default test environment: no accelerator, no SDK, always available.

A base-image update is its own change with its own review: the tag rule
re-applied, the digest re-pinned, the inventory and the device session
re-proven, and the record re-baselined in-session. Reason: the base is the
environment's largest single choice; moving it changes every figure measured
in it, so it moves only through the same gate as any other behaviour change.

### What each image contains

The tests target of every image carries:

- The Rust toolchain at 1.98.1 with rustfmt and clippy (the toolchain file's
  components). The CPU base already carries the toolchain (minimal profile);
  the image adds the two components. The ROCm and CUDA images install it with
  rustup-init 1.29.1 at the sha256 the official Rust image verifies,
  `--profile minimal --default-toolchain 1.98.1 --component rustfmt,clippy`.
  Reason: one toolchain pin across the three images, matching the repository's
  toolchain file; the rustup pin and hash are public reproducibility, the same
  pattern the official image uses.
- git, in all three. Reason: the workspace pins burn, cubecl and cubek by git
  revision; cargo fetches them over HTTPS in the fetch step. None of the
  three bases carries git (VERIFIED above).
- ROCm: nothing beyond git and the toolchain for the tests target. The base
  already carries the full ROCm 10.2.0 stack — the HIP runtime
  (`libamdhip64`), HIP RTC (`libhiprtc`), the code-object manager and device
  libraries, the HIP compiler (amdclang), the math libraries the CT2 HIP
  branch finds, and the profiling tools (rocprofv3 / ROCprofiler-SDK) — plus
  build-essential, python3 with pip and headers, curl and ca-certificates.
  The image sets `LD_LIBRARY_PATH=/opt/rocm/lib` so libraries that link the
  HIP runtime directly (the baseline stack) resolve it; the cubecl loader
  already searches `$ROCM_PATH/lib`, which the base sets. The base carries no
  loader entry for `/opt/rocm/lib`, so the image also writes
  `/etc/ld.so.conf.d/rocm.conf` and runs `ldconfig`, and `ldconfig -p` lists
  both names. The built image's layout, read from it on 2026-12-17:
  `/opt/rocm` is a real directory whose `bin`, `lib` and `llvm` entries are
  symlinks through `/etc/alternatives` into `/opt/rocm/core-10.2`; the ROCm
  version file is `/opt/rocm/core-10.2/.info/version` (`10.2.0`);
  `hipconfig --version` prints `7.17.26434-0000000`; `/opt/rocm/lib` holds
  `libamdhip64.so.7.17.26434-0000000`, `libhiprtc.so.7.17.26434-0000000` and
  `libamd_comgr.so`, with no `librocclr.so`; the HIP compiler is
  `/opt/rocm/bin/hipcc`; the device libraries are in
  `/opt/rocm/lib/llvm/amdgcn/bitcode`. VERIFIED (the image's inventory,
  2026-12-17).
- CUDA: build-essential (gcc — the base lacks it, and Rust build scripts and
  nvcc's host compilation need a C/C++ compiler), git, the toolchain. NVRTC
  and the toolkit come from the devel base; the CUDA driver library
  (`libcuda.so.1`) is deliberately not in the image — it is the host driver's,
  injected at run time by the NVIDIA container runtime, and its absence is
  what the loud-failure proof exercises.
- The non-root user `tester`, uid 1000, gid 1000, in all three. Reason: the
  repository owner's uid is 1000 and the run contract mounts worktrees and
  caches owned by it; a root container would write root-owned files into the
  mounted cache. `WORKDIR /repo`, the mount point the run contract uses.

Nothing else: no service leftovers, no credentials, no host paths, no extra
tooling. Every added package above names its reason; the inventory gate lists
what the built image actually carries.

### The benchmark stage

The ROCm Dockerfile's `bench` target is `FROM tests` — a later stage of the
same image, never a second lineage — and adds the baseline arm's stack in a
venv at `/opt/bench-venv` (Ubuntu 24.04's system Python is externally managed;
a venv at a fixed path is the clean install target and the tooling's
interpreter reference):

- CTranslate2 v4.8.2 built from source with the official HIP backend:
  `WITH_HIP=ON`, `WITH_MKL=OFF`, `WITH_DNNL=OFF`, `OPENMP_RUNTIME=COMP`,
  `BUILD_CLI=OFF`, `BUILD_TESTS=OFF`, `CMAKE_BUILD_TYPE=Release`,
  `CMAKE_HIP_ARCHITECTURES=gfx1151`, the base's amdclang as the HIP compiler.
  Reason: the PyPI wheels are not the HIP build; the source build at the tag
  is the official route. MKL and DNNL are optional CPU-primitive
  optimizations — dropping them removes the MKL/oneDNN/OpenMPI dependency
  chain the service's build carried, and the generic CPU primitives are
  always compiled; the timed region is GPU encode. `OPENMP_RUNTIME=COMP` uses
  the compiler's OpenMP runtime (libgomp, from build-essential). One
  architecture (gfx1151) keeps the build bounded; another device's build adds
  its architecture in its own change. Build deps added: cmake (absent from
  the base) and `pybind11==2.11.1` (the tag's exact build pin).
- `torch==2.16.0+rocm10.2` from the official PyTorch ROCm 10.2 wheel index
  (cp312). Reason: torch is a compute dependency of the baseline service
  (device syncs) and its HIP version is session evidence; the official index
  for the base's ROCm version is the reproducible source, and 2.16.0 is the
  version it carries today. This differs from the service's
  2.14.0+rocm10.1.0 — the baseline userspace changes, so the record
  re-baselines in-session (below).
- `faster-whisper==1.2.1` (its ctranslate2 requirement is satisfied by the
  source-built 4.8.2 installed first; its other declared deps arrive with it)
  and `numpy==2.5.2` (the baseline script's direct import, pinned).

The bench stage's proof is a host smoke (imports and version report) at build
time and the baseline ready probe on the device in the device session. CUDA
and CPU get no bench target in this change: a benchmark stage is added to a
runtime's Dockerfile when a benchmark on that runtime is wired, under the same
later-stage rule. Reason: least contents — an unexercised stage is weight
without evidence.

### How the image runs

- Non-root: the container runs as `tester` (uid 1000). The run contract adds
  the host groups that own the device nodes — for ROCm the video and render
  groups and the host GPU group the crate README's `WHISPER_GPU_GID` pattern
  names; the runner's `--group-add video --group-add <gpu gid>` form is
  unchanged.
- Devices: ROCm passes `/dev/kfd` and `/dev/dri` (the runtime's documented
  minimum); CUDA uses the NVIDIA container runtime (`--gpus`), which injects
  the device nodes and the driver library into the base's
  `/usr/local/nvidia` loader path. The CUDA Dockerfile resets the base's
  `ENTRYPOINT` to empty: the stock `nvidia_entrypoint.sh` queries the driver
  at start, which fails on a driver-less machine before any test runs.
- No network at test time: the run contract uses `--network none` (the runner
  already does). The benchmark stage's wheels are installed at image build
  time; the workspace's cargo git and registry dependencies are fetched in
  the run contract's fetch step, before the offline run — so the test run
  itself needs no network; the offline gate runs the suite with `--offline`
  to prove it.
- The fetch step: before the offline run, the run contract runs
  `cargo fetch --locked` in the image with network on, the repository mounted
  read-only at `/repo`, and `CARGO_HOME` and the target directory on the
  mounted cache owned by uid 1000. The lockfile comes from the mounted
  repository — the recipes carry no repository files, so cargo's fetch cannot
  run at image build time. The git-revision framework pins and the registry
  crates land in the mounted cache; the offline run resolves them from there
  with no network.
- Memory: the cap is set per purpose by the run invocation, not baked into the
  image — the documented caps stay as they are (6 GiB smoke, 12 GiB
  conformance, the runner's 12 GiB / 4 CPU arms). The memory watchdog stays
  the measurement tooling's, mounted read-only as today; the measurement
  entrypoint is the tooling's watchdog-wrapped command, the test entrypoint is
  the test command.
- Entrypoint, explicit: all three images set `ENTRYPOINT []` and `CMD
  ["bash"]`. The image is a toolchain environment; the caller supplies the
  command (`docker run … colcheia-tests-rocm cargo test --offline`), and an
  interactive shell is the deliberate default — this design says so, and
  `--entrypoint` overrides it by the operator's choice. The run contract's
  non-root, network-less, device-minimal form bounds what a shell can do.

### Build and pin

The README carries one line per runtime and stage, build context
`docker/test-images/` (the recipes need no repository files). The ROCm and
CUDA Dockerfiles take `ARG RUST_TOOLCHAIN` defaulting to the toolchain file's
channel, and a gate holds each default equal to `rust-toolchain.toml`; the
CPU image's FROM tag is the channel itself, held equal by the same extraction.

```
docker build -f docker/test-images/cpu.Dockerfile  -t colcheia-tests-cpu  docker/test-images/
docker build -f docker/test-images/rocm.Dockerfile -t colcheia-tests-rocm docker/test-images/
docker build -f docker/test-images/cuda.Dockerfile -t colcheia-tests-cuda docker/test-images/
docker build -f docker/test-images/rocm.Dockerfile --target bench -t colcheia-bench-rocm docker/test-images/
```

Digest discipline: the base is pinned by registry digest in the FROM line; a
document names a built image by its tag, never by its image ID or digest. The
build's evidence carries the built image's digest, its size beside its base's,
its build time and its layer-scan output; a test gate that uses an image
prints the digest it ran on, and the run's output is saved in the build's
evidence, so the record's figures stay traceable to one environment. A locally
built image has no registry digest until pushed; a future push re-pins by
registry digest in its own change. The rtf-measurement spec's digest
requirements are not document carriage: its probe loads the converted model in
the baseline image pinned by digest, a run input, and its loader-path constant
cites the image layout it names at the pinned digest, the provenance of a path
constant.

### What is replaced

The replacement removes what it replaces:

- The crate README's "Running on the GPU" invocation names the dedicated ROCm
  bench image (by tag) as `WHISPER_IMAGE`'s value and drops the
  `/opt/rocm/core-7.13/lib` loader override — the dedicated image sets its own
  loader path, and the base carries one ROCm, not two. The mounts, caps,
  watchdog and device-group form are unchanged.
- The measurement tooling's references, named in the record as the tooling's
  to change on landing (outside the repository): `IMAGE_CANDIDATE` and
  `IMAGE_BASELINE` (both service images today) become the dedicated bench
  image, pinned by the digest the build's evidence carries — a run input of
  the class the rtf-measurement spec pins, never a value a document names;
  `ROCM_CORE_LIB` and the `HIP_VERSION_COMMAND` derived from
  it become the dedicated base's `/opt/rocm/lib` and its `hipconfig`, cited at
  the base's pinned digest as the rtf-measurement spec requires; the baseline
  interpreter `/app/.venv/bin/python3` becomes `/opt/bench-venv/bin/python3`.
  The runner keeps the container contract, the watchdog, the quiet window,
  the co-tenant snapshots and the interleave.
- Later record figures are measured on the dedicated images. The baseline
  userspace changes (source-built CT2 4.8.2 HIP, torch 2.16.0+rocm10.2), so
  the first session on the new images re-baselines: ratios are against the
  baseline measured in the same session on the same GPU, never against the
  service-image figures. The record marks the environment beside every figure
  from then on.
- The service images remain what the services run; the live service
  containers are never referenced as targets and never touched.

### Image size

Measured on the host's docker on 2026-12-17, each image is a single-stage build
on a full development base, so the final image carries the toolchain, the
package caches and everything the build installed:

| Image | Size (bytes) | Base | Base size (bytes) |
|---|---|---|---|
| `colcheia-tests-rocm` | 33610156036 | `rocm/dev-ubuntu-24.04:10.2.0-full` | 32674500768 |
| `colcheia-bench-rocm` | 66070663125 | `FROM tests` (same Dockerfile) | — |
| `colcheia-tests-cpu` | 1470004182 | `rust:1.98.1-slim-bookworm` | 1231934221 |

A toolchain-presence check run the same day in a `--network none` container
from each image prints the installed tools' paths: cargo, rustc, cc, gcc, g++,
git, pip3, python3 on the ROCm test image, cmake additionally on the benchmark
image, and cargo, rustc, cc, gcc, g++, git on the CPU image. The check is a
POSIX loop, one `command -v` per tool: `/bin/sh` is dash on these images, and
dash's `command -v` with several operands reports only the first, so a
multi-argument form passes falsely when the first tool is absent and a later
one is present.

**The stage split.** Every Dockerfile becomes multi-stage. The build stage is
today's full development base with the toolchain and the build dependencies;
it carries the repository sources and the build tree and compiles the test
binaries at image build time, so the fetch and the compile run there with the
network on. The final stage is the smallest official base that provides what
the run needs: it copies from the build stage the runtime libraries the
kernels' run-time compilation needs, the non-root `tester` user, and the
compiled test binaries. The recorded runs execute those binaries in the final
image with `--network none`. Never in the final stage: the toolchain, the
repository sources, the build directory, the package caches. Because the
compiled binaries ship in the final image, a code change rebuilds it; the
reworked images compile in the build stage at image build time rather than
under the run-time fetch-and-compile contract above.

**Choosing the final base.** The smallest official image that provides the
run's needs, cited at a tag and pinned by registry digest in the `FROM` line;
the `-full` development base is never the final stage.

- **CPU** — `debian:bookworm-slim`, the official base beneath
  `rust:1.98.1-slim-bookworm`: glibc and libgcc-s1, which the Rust test binaries
  link. Measured 113552730 bytes on the host, 2026-12-17, digest
  `sha256:5b6c15a777668848d93e56d844a2c7d0a557f79f43d5c65d443e8eb64d79e1bf`.
- **ROCm** — no official runtime-only ROCm image exists at the pinned version:
  the Docker Hub tag listing for `rocm/dev-ubuntu-24.04` read 2026-12-17 carries
  only `10.2.0-full` in the 10.2 series. The final stage therefore starts from
  `ubuntu:24.04` (measured 117452701 bytes on the host, 2026-12-17, digest
  `sha256:cc6dd9620a95eb9eb57ab16a59b012fcbf3e10eb3b772987eb5153451b40c152`) and
  copies from the build stage the ROCm userspace the binaries link against —
  the `ldd`-resolved closure plus the device libraries under
  `/opt/rocm/lib/llvm/amdgcn/bitcode`. The exact subset is ASSUMED until the
  device suite passes in the final image; that pass is its proof.
- **CUDA** — `nvidia/cuda:13.5.1-runtime-ubuntu24.04`, the official runtime
  variant of the devel base (tag listing read 2026-12-17; the tag exists, its
  size is not measured on this host). It arrives with the CUDA image item.

**The benchmark stage.** The bench target stays a later stage of the same
Dockerfile: its build stage extends the tests build stage (the CTranslate2
source build, the venv creation, cmake and the compiler stay there), and its
final stage extends the tests final stage, copying only the installed artifacts
— the CTranslate2 install tree and `/opt/bench-venv` — plus the python3
interpreter the venv needs. The build tree and the build tools never reach the
bench final stage.

**The budget.** The final image adds to its base only what the run needs. Every
recorded image size sits beside its base's size, in bytes, with the date and the
host measured on. When a smaller rebuild replaces an image, the previous one is
removed from the host and the removal recorded beside the new size. The
benchmark image is layered on the ROCm test image, so its rework follows the
test image's: removing the old test image's tag frees its layers only once the
benchmark image no longer references them.

### The proofs

- CPU: build the image, run the detector suite in it as `tester` with
  `--network none` and `--offline`; record the exit status and the image ID.
  The suite runs as it stands at implementation time (the run-time selector
  when the declared-backends change has landed, the host-backend suite
  otherwise); the gate reads the recorded evidence, not a test count that
  moves with the selector change.
- ROCm: the host inventory gate lists the runtime libraries, the compiler, the
  version file and the toolchain in the built image; the device session runs
  the detector suite with the selector naming `hip` in the tests image and the
  baseline ready probe (model load, one encode, version report) in the bench
  image, under the AGENTS.md Benchmarks discipline and the archived long-form
  design's section 5 (one GPU container at a time, quiet window, watchdog,
  co-tenant state with every number, autotune off). The session re-records the
  test gates' image digests. The device item carries its blast radius and the
  GO for the session before its first device container; a failing test on a
  healthy device is a code defect cleared by the standing authority, not a
  device fault.
- CUDA: build the image on this box (no NVIDIA driver, no GPU at build time —
  the devel base and rustup need neither), then run the suite with the
  selector naming `cuda`: every test fails loudly with the declared-backends
  change's driver-library-absent message naming the runtime and the remedy,
  never a skip or a CPU fallback. Record the message as printed and the image
  ID. This proves both the loud-failure design and the image's portability:
  the environment builds and runs where its accelerator is absent, and says
  so. The run happens after the declared-backends change's implementation
  lands; the message is the one its driver-library-absent requirement names.

## Coordination with the sibling changes

- The declared-backends test change (`test-backends`): its build-only gate
  (a container with no GPU and no ROCm/CUDA running `cargo check --tests`)
  runs in `colcheia-tests-cpu`; its device suite runs in `colcheia-tests-rocm`;
  its CUDA loud-failure case is proven in `colcheia-tests-cuda`. This change
  cites its driver-library-absent requirement for the message and designs no
  selector of its own. Its capability is not edited here.
- The benchmark-harness change (`bench-harness`, active on `main`): its
  candidate and baseline arms run in `colcheia-bench-rocm`; the runner keeps
  the container contract and the session discipline, and its delta already
  requires the runner to pass the backend selector into the container — the
  dedicated images set no selector of their own; the caller passes it. Its
  task 9.1 names the tooling's call-site change; this change's record section
  names the tooling's image, loader and interpreter references — the two
  lists are complementary tooling changes on landing. The rtf-measurement
  capability is not edited here: its loader-constant requirement already
  demands the re-citation at the new pinned digest, and its probe requirement
  already runs the probe in whatever baseline image is pinned.
- Ordering: this change lands active on its review. The CUDA loud-failure
  proof and the ROCm device session run after the declared-backends change's
  implementation lands (the selector must exist); the bench stage's device
  use follows the benchmark-harness wiring. The close-out's store-wide marker
  sweep waits on the other active changes clearing their markers. No two
  active changes edit one capability: this change adds `test-images` alone.

## Discarded alternatives

- Keeping the service images for tests and benchmarks: the borrowed layout is
  the defect — two ROCm builds, a service venv, a loader path into the
  service's preferred toolkit — and a figure measured in a service image
  cannot be read apart from that service.
- `rocm/pytorch` or another framework image as the ROCm base: a framework
  image is a pre-built stack for someone else's purpose; the directive is the
  runtime's official base, and the baseline stack is pinned explicitly in the
  bench stage instead.
- A separate baseline image lineage: a second lineage doubles the pin and
  review surface for one runtime; the bench stage is a later stage of the same
  Dockerfile.
- Installing the PyPI ctranslate2 wheel: the wheels are not the HIP build;
  the source build at the tag with `WITH_HIP` is the official ROCm route.
- Building torch from source in the bench stage: hours of build for a wheel
  the official ROCm index publishes; the wheel at the base's ROCm version is
  the reproducible source.
- Baking the memory watchdog or a fixed memory cap into the image: the
  watchdog is the measurement tooling's (outside the repository), and the cap
  is per purpose; baking either couples the environment to one machine's
  discipline.
- A non-shell default entrypoint that hides the command: the image is a
  toolchain environment; an explicit shell default with the caller supplying
  the command is simpler to audit than a wrapper script, and the design states
  the override position outright.

## Open items

- The ROCm 10.2.0-on-this-driver step is ASSUMED until the device session;
  the fallback to 10.1.0-full and its re-pinning are the stated rule above.
- The base's exact file layout (libraries, version file, hipconfig) is
  ASSUMED until the inventory gate lists it.
- The CT2 gfx1151 build and the torch wheel's device behaviour are ASSUMED
  until the bench-stage build and the ready probe; a failure there is a fix
  commit on the record, not a silent flag change.
