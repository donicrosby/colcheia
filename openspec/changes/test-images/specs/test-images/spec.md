# test-images Specification

## Purpose

The dedicated test images give the GPU tests and the benchmarks one
purpose-built environment per runtime, each built from the runtime vendor's
official base image: a pinned toolchain, the runtime's compilation libraries,
a non-root network-less run, and a digest recorded wherever the image is
used. They replace the service images the tests and the measurements borrowed,
without touching the services.

## ADDED Requirements

### Requirement: One test image per runtime from the runtime's official base image

The repository SHALL carry one Dockerfile per supported runtime — ROCm, CUDA
and CPU — under `docker/test-images/`, each built FROM the runtime vendor's
official base image pinned by registry digest. The CPU image SHALL be the
default test environment; a runtime image names its runtime as a fact and
excludes no other.

#### Scenario: The three Dockerfiles are pinned to official bases

- **WHEN** the directory is read
- **THEN** `rocm.Dockerfile` is FROM AMD's `rocm/dev-ubuntu-24.04` at a
  registry digest, `cuda.Dockerfile` is FROM NVIDIA's `nvidia/cuda` devel
  image at a registry digest, and `cpu.Dockerfile` is FROM the official
  `rust` image at a registry digest
- Proved by: the CPU `FROM` line and the CPU inventory in
  `docker/test-images/README.md` (built 2026-12-17); the ROCm and CUDA `FROM`
  lines and inventories follow in the same file
- Proved by: the ROCm `FROM` line and the ROCm inventory in
  `docker/test-images/README.md` (built 2026-12-17); the CPU and CUDA `FROM`
  lines and inventories follow in the same file.

#### Scenario: No service image in any lineage

- **WHEN** any stage's FROM line of the three Dockerfiles is read
- **THEN** no service image and no third-party image appears in the lineage
- Proved by: the FROM sweep recorded in `docker/test-images/README.md`
  (planned; not built)

### Requirement: The base tag follows a stated compatibility rule

Each base tag SHALL be chosen by a stated rule: the ROCm base is the newest
stable release whose compatibility matrix lists the device with the inbox
kernel driver and whose userspace the driver supports; the CUDA base is the
newest stable devel tag on the supported Ubuntu LTS with its minimum driver
cited; the CPU base is the official Rust image at the exact channel
`rust-toolchain.toml` pins.

#### Scenario: The ROCm rule applied

- **WHEN** the ROCm base is chosen
- **THEN** it is the newest stable release tag on Ubuntu 24.04 whose
  compatibility matrix lists the device with the inbox kernel driver; the
  matrix, its date and the driver-support evidence are recorded beside the
  digest, and the device session proves the userspace on the box's driver,
  with the empirically running release as the stated fallback
- Proved by: the tag-rule record in `docker/test-images/README.md` (read
  2026-12-17); the device session's record section extends it.

#### Scenario: The CUDA rule applied

- **WHEN** the CUDA base is chosen
- **THEN** it is the newest stable devel tag on the supported Ubuntu LTS, and
  the minimum driver for its CUDA series is cited beside the digest; a box
  without the driver builds the image and records the runtime as not measured
- Proved by: the tag-rule record in `docker/test-images/README.md`
  (planned; not built)

#### Scenario: The CPU rule applied

- **WHEN** the CPU base is chosen
- **THEN** its tag is the exact channel `rust-toolchain.toml` pins, and a gate
  holds the Dockerfile's toolchain default equal to the file's channel
- Proved by: the toolchain-default gate in `docker/test-images/README.md`'s
  build instructions (gate printed there, 2026-12-17)

#### Scenario: A base update is a reviewed change

- **WHEN** a base image's tag or digest moves
- **THEN** the move rides its own change: the tag rule re-applied, the digest
  re-pinned, the inventory and the device session re-proven, and the record
  re-baselined in-session
- Proved by: the base-update rule in `docker/test-images/README.md`
  (stated there, 2026-12-17)

### Requirement: The image carries the pinned toolchain and the runtime's compilation libraries

The build stage SHALL carry the Rust toolchain at the `rust-toolchain.toml`
pin with the file's components; the final stage SHALL carry the runtime
libraries the kernels' run-time compilation needs — the HIP runtime and HIP
RTC for ROCm, NVRTC for CUDA with the CUDA driver library resolved at run
time — but not the toolchain. Every package the image adds SHALL name its
reason; the image carries no service leftovers, credentials or host paths.

#### Scenario: The ROCm compilation stack is present

- **WHEN** the built ROCm image is inventoried on the host
- **THEN** the build stage carries the HIP compiler and the toolchain at the
  pinned channel, and the final stage carries the HIP runtime library, the HIP
  RTC library, the code-object manager and device libraries and the ROCm
  version file, listed at their paths
- Proved by: the inventory lines in `docker/test-images/README.md` (the ROCm
  image's, built 2026-12-17; the CPU and CUDA images' follow); the build/final
  stage split, proved for the CPU image (built 2026-12-17: the build stage
  compiles the detector crate's test binaries, the final stage carries them
  and prints nothing for the toolchain check), and recorded for the ROCm test
  image in the `ROCm test image (multi-stage rebuild):` line of the
  `Dedicated test images` record (2026-12-17), and for the benchmark image in
  the `Benchmark image (multi-stage rebuild):` line of the same record
  (2026-12-17).

#### Scenario: The CUDA compilation stack is present and the driver is not

- **WHEN** the built CUDA image is inventoried on the host
- **THEN** the final stage carries NVRTC and the toolkit, and the CUDA driver
  library is absent from every stage — it is the host driver's, injected at run
  time
- Proved by: the inventory lines in `docker/test-images/README.md`
  (planned; not built)

#### Scenario: Every added package names its reason

- **WHEN** a Dockerfile's added packages are read
- **THEN** each names its reason in the Dockerfile or the image README, and
  the reason is a build or run need of the repository's crates or baseline
  stack
- Proved by: the package-reason lines in the Dockerfiles and
  `docker/test-images/README.md` (the CPU image's packages and reasons there,
  2026-12-17; the ROCm and CUDA images follow)
- Proved by: the package-reason lines in the Dockerfiles and
  `docker/test-images/README.md` (the ROCm image's and its bench stage's, built
  2026-12-17; the CPU and CUDA images' follow).

#### Scenario: The added layers carry nothing forbidden

- **WHEN** the built image's added layers are scanned for credential markers,
  host path forms and service leftovers
- **THEN** the scan reports none
- Proved by: the scan lines beside the image IDs in
  `docker/test-images/README.md` — the CPU image
  `sha256:6ad56e8933b4ec416baaeb6889299145299f0112148e5a78973497f841760c97`,
  the ROCm image
  `sha256:a03a1994538ab8cf7f4d94aeccb2a9e6643534af0a88fcd34dfc9a602c30557b`
  and the benchmark image
  `sha256:eb541f058e27119844403edac9522050d63cf3f883bbe7c6cb3a1c3652b0b557`

### Requirement: The image runs non-root with no network at test time

The image SHALL run as a non-root user at uid 1000, and the test and
measurement run contract SHALL give the container no network. The run
contract SHALL pass the runtime's device nodes and the host groups that own
them for ROCm, and the NVIDIA container runtime's driver injection for CUDA.
The memory cap SHALL be set per purpose by the run invocation, not baked into
the image.

#### Scenario: The suite passes offline

- **WHEN** the CPU suite runs in the CPU image as the non-root user with
  `--network none` — the compiled test binaries run directly, the final
  image carrying no cargo and the dependencies resolved at build time
- **THEN** it passes, and the record carries the exit status beside the
  image ID
- Proved by: the offline-run line in the record section of
  `crates/colcheia-whisper/results/rtf.md` (the `CPU offline suite:` line on
  image `sha256:8a640e23891a4f3e6cb35f85d9a32ac0bde252c3c8bae15f654fd81548c7b7c4`,
  exit 0, 2026-12-17); the CPU rework's record line extends it.

#### Scenario: The ROCm run passes the devices and groups

- **WHEN** a ROCm test or measurement container starts
- **THEN** it holds `/dev/kfd` and `/dev/dri`, the video and render groups and
  the host GPU group the documented invocation names, and runs as uid 1000
- Proved by: the run-contract lines in `docker/test-images/README.md` (the
  ROCm devices and groups, read 2026-12-17); the device session's record
  section extends it.

#### Scenario: The CUDA run receives the driver injection

- **WHEN** a CUDA container starts on a machine with the NVIDIA driver
- **THEN** the NVIDIA container runtime injects the devices and the driver
  library into the base's loader path, and the image's own entrypoint does
  not query the driver before the test command
- Proved by: the run-contract lines in `docker/test-images/README.md`
  (planned; not built)

#### Scenario: The entrypoint decision is explicit

- **WHEN** the image's entrypoint and default command are read
- **THEN** the entrypoint is empty and the default command is a shell, the
  design states this is deliberate, and the caller supplies the test or
  measurement command
- Proved by: the ENTRYPOINT and CMD lines of the three Dockerfiles
  (the CPU Dockerfile's lines, built 2026-12-17; the ROCm and CUDA Dockerfiles
  follow)
- Proved by: the ENTRYPOINT and CMD lines of the ROCm Dockerfile (built
  2026-12-17); the CPU and CUDA Dockerfiles' lines follow.

### Requirement: The build instruction is one line per runtime and the digest is recorded where the image is used

The repository's test instructions SHALL carry one build line per runtime and
per stage. The base SHALL be pinned by registry digest in the Dockerfile, and
the built image by its image ID wherever it is used — the image directory's
README and the measurement record. A test gate that uses an image SHALL print
the digest it ran on.

#### Scenario: The build lines exist

- **WHEN** the image README is read
- **THEN** it carries one build line per runtime and one for the ROCm
  benchmark stage, each naming the Dockerfile, the target and the image name
- Proved by: the build lines in `docker/test-images/README.md` (the CPU
  build line there, 2026-12-17; the ROCm build line and its bench build line,
  built 2026-12-17; the CUDA build line follows).

#### Scenario: The digests are recorded

- **WHEN** an image is built and used
- **THEN** the README and the record carry its image ID beside the base's
  registry digest, and a gate that runs in the image prints the digest it ran
  on
- Proved by: the digest lines in `docker/test-images/README.md` and the record
  section of `crates/colcheia-whisper/results/rtf.md` (the CPU base digests
  there, read 2026-12-17; the ROCm and CUDA digests follow)
- Proved by: the digest lines in `docker/test-images/README.md` and the record
  section of `crates/colcheia-whisper/results/rtf.md` (the ROCm image's and its
  bench image's, built 2026-12-17; the CPU and CUDA images' follow).

### Requirement: The benchmark stage is a later stage of the same image

A benchmark stage SHALL be a later stage of the same runtime's Dockerfile,
never a second lineage. The ROCm benchmark stage SHALL carry the baseline
arm's pinned Python stack: CTranslate2 built from source at its pinned tag
with the HIP backend, faster-whisper, torch from the official ROCm wheel index
at the base's ROCm version, and numpy, each at an exact pin.

#### Scenario: The bench target extends the tests target

- **WHEN** the ROCm Dockerfile is read
- **THEN** the bench stage is FROM the tests stage of the same Dockerfile, and
  the build line names the target
- Proved by: the bench stage's FROM line and the build line in
  `docker/test-images/README.md` (built 2026-12-17)

#### Scenario: The baseline stack is pinned

- **WHEN** the bench stage's installs are read
- **THEN** CTranslate2 is built from source at its tag with the HIP backend
  for the device's architecture, and torch, faster-whisper and numpy are
  installed at exact pins from the stated sources, in the venv the tooling's
  interpreter reference names
- Proved by: the bench stage's install lines and the stack-version line in
  the record section of `crates/colcheia-whisper/results/rtf.md`
  (built 2026-12-17)

#### Scenario: A runtime without a wired benchmark has no bench stage

- **WHEN** the CUDA or CPU Dockerfile is read
- **THEN** it carries no bench stage until a benchmark on that runtime is
  wired, and the later-stage rule governs the addition
- Proved by: the Dockerfiles and the later-stage rule in
  `docker/test-images/README.md` (built 2026-12-17)

### Requirement: The service images stop being used for tests and benchmarks

The service images SHALL stop being used for tests and benchmarks: the crate
README's GPU invocation SHALL name the dedicated image, and the measurement
tooling's image and loader references SHALL be named in the record as the
tooling's to change on landing. Later record figures SHALL be measured on the
dedicated images and re-baselined in the same session. The service containers
SHALL never be touched.

#### Scenario: The crate README names the dedicated image

- **WHEN** the crate README's GPU invocation is read
- **THEN** its image is the dedicated ROCm benchmark image by digest, and the
  service image's loader-path override is gone
- Proved by: the invocation in `crates/colcheia-whisper/README.md`
  (planned; not built)

#### Scenario: The tooling's references are named

- **WHEN** the record section is read
- **THEN** it names the tooling's candidate-image, baseline-image,
  loader-path and interpreter references as the tooling's to change on
  landing, with the dedicated image's values beside them
- Proved by: the tooling-reference list in the record section of
  `crates/colcheia-whisper/results/rtf.md` (planned; not built)

#### Scenario: The first session on the new images re-baselines

- **WHEN** a measurement runs on the dedicated images for the first time
- **THEN** its ratio is against the baseline measured in the same session on
  the same GPU, the environment is marked beside every figure, and no figure
  is compared against a service-image session
- Proved by: the re-baselining rule in the record section of
  `crates/colcheia-whisper/results/rtf.md` (planned; not built)

#### Scenario: The services are untouched

- **WHEN** the change's implementation lands
- **THEN** no live service container is stopped, restarted or reconfigured,
  and the service images remain what the services run
- Proved by: the replacement scope in the record section of
  `crates/colcheia-whisper/results/rtf.md` (planned; not built)

### Requirement: The images are proven where they run

Each image SHALL be proven where it runs: the CUDA image SHALL build on a
machine with no NVIDIA driver and its named-runtime tests SHALL fail loudly
with the declared-backends selector's driver-library-absent message, never a
skip or a fallback; the ROCm image's tests SHALL pass on the device; the CPU
suite SHALL pass offline. Each proof SHALL be recorded with the image digest
it ran on.

#### Scenario: The CUDA image fails loudly where its driver is absent

- **WHEN** the suite runs in the CUDA image on a machine with no NVIDIA
  driver, the selector naming `cuda`
- **THEN** every test fails with the driver-library-absent message naming the
  runtime and the remedy, and the record carries the message as printed
  beside the image ID
- Proved by: the CUDA loud-failure line in the record section of
  `crates/colcheia-whisper/results/rtf.md` (planned; not built)

#### Scenario: The ROCm tests pass on the device

- **WHEN** the device session runs the suite in the ROCm tests image with the
  selector naming `hip`, and the baseline ready probe in the bench image
- **THEN** the suite passes on the device, the ready probe reports the
  stack's versions, and the record carries the counts and the image digests
- Proved by: the device-session line in the record section of
  `crates/colcheia-whisper/results/rtf.md` (planned; not built)

#### Scenario: The CPU suite passes offline

- **WHEN** the CPU suite runs in the CPU image with no network
- **THEN** it passes as the non-root user, and the record carries the exit
  status beside the image ID
- Proved by: the offline-run line in the record section of
  `crates/colcheia-whisper/results/rtf.md` (the `CPU offline suite:` line on
  image `sha256:8a640e23891a4f3e6cb35f85d9a32ac0bde252c3c8bae15f654fd81548c7b7c4`,
  exit 0, 2026-12-17); the CPU rework's record line extends it.

### Requirement: Images are minimal
Every test and benchmark image SHALL be a multi-stage build whose final stage
carries only what the run needs — never the toolchain, the sources, the build
directory or package caches. Each image's size SHALL be recorded beside its
base's size, and a smaller rebuild SHALL remove the image it replaces from the
host.

#### Scenario: Every image is a multi-stage build

- **WHEN** an image's Dockerfile is read
- **THEN** it declares a build stage on the full development base that carries
  the toolchain and a final stage on a smaller official base cited at a tag and
  pinned by digest, and the development base is never the final stage
- Proved by: the reworked Dockerfiles under `docker/test-images/`, each read for
  its stage split — the CPU image's `cpu.Dockerfile` (built 2026-12-17: a
  `rust:1.98.1-slim-bookworm` build stage and a `debian:bookworm-slim` final
  stage), the ROCm test image's in the `ROCm test image (multi-stage
  rebuild):` line of the `Dedicated test images` record (2026-12-17), and the
  benchmark image's in the `Benchmark image (multi-stage rebuild):` line of
  the same record (2026-12-17).

#### Scenario: The final stage carries no build tooling

- **WHEN** a container from the final image runs with `--network none` the
  check `for b in cargo rustc cc gcc g++ git pip3 cmake; do command -v "$b";
  done`, with `python3` added to the list for all three test images
- **THEN** it prints nothing — the list covers what the build stage installs,
  and the benchmark final image's python3 is the baseline venv's interpreter, a
  runtime dependency, not a build tool; the same check on the pre-rework images
  prints paths (measured 2026-12-17: cargo, rustc, cc, gcc, g++, git, pip3,
  python3 on the ROCm test image, cmake additionally on the benchmark image,
  cargo, rustc, cc, gcc, g++, git on the CPU image), and the check is a loop
  because dash's multi-argument `command -v` reports only its first operand
- Proved by: each rework's toolchain-check output, saved with its record — the
  CPU image's prints nothing for `cargo`, `rustc`, `cc`, `gcc`, `g++`, `git`,
  `pip3`, `cmake` and `python3` (2026-12-17); the ROCm test image's is in its
  `ROCm test image (multi-stage rebuild):` line (2026-12-17); the benchmark
  image's, its loop without `python3`, is in its `Benchmark image (multi-stage
  rebuild):` line (2026-12-17).

#### Scenario: Sizes are recorded beside their bases

- **WHEN** an image is built or rebuilt
- **THEN** its size is recorded beside its base's size in the change's measured
  records, in bytes, with the date and the host measured on
- Proved by: the reworks' record lines in the `Dedicated test images` record
  section of `crates/colcheia-whisper/results/rtf.md` and the image README —
  the CPU image's carry 1398294100 bytes beside its base's 113552730 bytes
  (host, 2026-12-17); the ROCm test image's `ROCm test image (multi-stage
  rebuild):` line records its size beside its base's (2026-12-17); the
  benchmark image's `Benchmark image (multi-stage rebuild):` line records its
  size beside its base's (2026-12-17).

#### Scenario: A replaced image is removed from the host

- **WHEN** a smaller rebuild replaces an image
- **THEN** the previous image is removed from the host and the removal is
  recorded beside the new size
- Proved by: each rework's removal record — the CPU image's new line records
  the previous `sha256:8a640e23891a4f3e6cb35f85d9a32ac0bde252c3c8bae15f654fd81548c7b7c4`
  image removed from the host after its gates passed (2026-12-17); the ROCm
  test image's line records the previous image's ID and size beside the new
  one (2026-12-17); the benchmark image's line records the previous image's
  ID and size beside the new one, and what the removal step found
  (2026-12-17).
