# Proposal: test-images

## Why

The GPU tests and the benchmarks run in borrowed environments. The measurement
runner's candidate arm defaults to a service image built for a whisper service,
and its baseline arm runs in the baseline service's own image; both are pinned
by digest in the measurement record, and both carry a service's layout — two
ROCm builds side by side, a service venv, a loader path into the service's
preferred toolkit. The test suites run in whatever sandbox is at hand. A
test or a benchmark in a service image inherits that service's choices, and a
reader of a figure cannot tell the environment apart from the engine.

The directive is dedicated environments: one image per runtime, built from that
runtime's official base image, for the things that need testing. This change
specifies those images — their bases, their contents, their run contract, their
pins, and the replacement of the borrowed images — as documents. Nothing is
built by this change; the implementation follows as stages cut from `tasks.md`.

## What Changes

- Add `docker/test-images/`: one Dockerfile per runtime — `rocm.Dockerfile` on
  AMD's official ROCm image, `cuda.Dockerfile` on NVIDIA's official CUDA devel
  image, `cpu.Dockerfile` on the official Rust image at the toolchain pin — each
  base pinned by registry digest, each with a stated tag rule. The CPU image is
  the default test environment.
- Settle each image's contents: the Rust toolchain at the `rust-toolchain.toml`
  pin with its components, the runtime libraries the kernels' run-time
  compilation needs, and only the build dependencies the crates need, each
  added package naming its reason.
- Settle the run contract: a non-root user at uid 1000, no network at test time,
  the runtime's device nodes and host groups for ROCm, the NVIDIA container
  runtime's driver injection for CUDA, the memory cap set per purpose by the
  run invocation, and an explicit entrypoint decision.
- Add the ROCm benchmark stage as a later stage of the same Dockerfile: the
  baseline arm's pinned Python stack (CTranslate2 built from source at its tag
  with the HIP backend, faster-whisper, torch from the official ROCm wheel
  index, numpy). A benchmark stage is never a second lineage.
- Record the build instruction (one line per runtime and stage) and the digest
  discipline: the base by registry digest in the Dockerfile, the built image
  named by its tag in documents, its digest, its size beside its base's, its
  build time and its layer-scan output carried in the build's evidence; a base
  update is its own reviewed change.
- Replace the borrowed images: the crate README's GPU invocation names the
  dedicated image, and the measurement tooling's image, loader and interpreter
  references are named in the record as the tooling's to change on landing.
  Later figures are measured on the dedicated images and re-baselined in the
  same session. The service containers are never touched.
- Prove the images where they run: the CPU suite offline in the CPU image; the
  ROCm inventory on the host and the suite on the device; the CUDA image built
  on a machine with no NVIDIA driver, its named-runtime tests failing loudly
  with the declared-backends selector's driver-library-absent message.

## Capabilities

### New Capabilities

- `test-images`: one dedicated image per runtime from the runtime's official
  base, the base tag rule, the pinned toolchain and compilation libraries, the
  non-root network-less run contract, the build instruction and digest record,
  the benchmark stage as a later stage of the same image, the replacement of
  the service images, and the proofs where the images run.

### Modified Capabilities

- None. The `rtf-measurement` requirements that govern the loader-path constant
  and the baseline probe already cover the transition to a new pinned image;
  the declared-backends test change and the benchmark-harness change own their
  own capabilities and can cite this one for the container.

## Non-goals

- No Dockerfile, image or container is built by this change; it is documents
  only. The implementation follows as stages cut from `tasks.md`.
- No benchmark stage for CUDA or CPU in this change: a benchmark stage is added
  to a runtime's Dockerfile when a benchmark on that runtime is wired, under
  the same later-stage rule. The CUDA image exists for the test suite and the
  loud-failure proof; CUDA execution is not measured on this box.
- The measurement tooling itself — the runner, the memory watchdog, the
  baseline service script, the quiet-window discipline — stays outside the
  repository where the measurement-automation change placed it. This change
  names the tooling's references to change on landing; it does not move the
  tooling back into the repository.
- The service images and the live service containers are untouched: the
  replacement changes what tests and benchmarks use, never what the services
  run.
- No engine behaviour changes: no tolerance, no fixture, no production feature
  contract. The images are environments, not engine code.
- The engine crate's suite conversion to the run-time selector stays with the
  declared-backends follow-up it names; this change's device proof runs the
  detector suite the selector change migrates.

## Impact

- New directory `docker/test-images/` (three Dockerfiles and a README) at
  implementation; the crate README's "Running on the GPU" invocation updated to
  the dedicated image; a record section in
  `crates/colcheia-whisper/results/rtf.md` naming the images by their tags and
  carrying the inventory, the proofs and the tooling reference list, the image
  digests in the builds' and runs' evidence.
- The store: the new `test-images` capability. No existing capability's spec is
  edited.
- Dependencies: none added to the workspace. The images carry the toolchain and
  the runtime libraries; the benchmark stage's Python stack is pinned in the
  Dockerfile, not in the workspace manifests.
- Coordination: the declared-backends test change's build-only gate and device
  suite run in these images; the benchmark-harness change (active on `main`)
  runs its arms in the ROCm benchmark image. The CUDA loud-failure proof and
  the ROCm device session run after the declared-backends change's
  implementation lands.
