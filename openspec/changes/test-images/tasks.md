# Tasks: test-images

Every item ends in a `Gate:` — a host command that fails on `main` today and
passes once the item is built; run it at your tip with `HEAD` in `main`'s
place. No timing figure is a gate; a record item's gate names the text the
record must carry. A device run is never a gate. Each item clears the
`(planned; not built)` markers of the proofs it builds, in its own commit; a
proof several items satisfy is cleared by the first and extended by every
later one — the later item's record names itself beside the earlier pointer,
kept word for word. The close-out gates on no marker remaining under
`openspec/specs` or `openspec/changes`. Items are sized under an hour except
the device session and the two reworks that carry a device-run cap (8.1,
8.3).

The record section this change writes is headed `## Dedicated test images` in
`crates/colcheia-whisper/results/rtf.md`; the heading carries no date. It
carries one line per
proof, each naming the image it ran on by its tag: `CPU offline suite:` (exit status,
`--network none` and `--offline`, uid), `ROCm inventory:` (the runtime
libraries at their paths, the HIP compiler, the version file's reading, the
toolchain channel), `CUDA loud failure:` (the message as printed), `Bench
stack:` (ctranslate2, torch, faster-whisper, numpy versions), `Tooling
references:` (the candidate-image, baseline-image, loader-path and interpreter
references with the dedicated image's values), `Device session:` (the suite
counts with the runtime, the ready probe's versions and the images by their
tags), `Replacement scope:` (the services untouched), and
`Re-baselining rule:` (the same-session ratio rule). The image directory's
README carries the build lines, the base tag rules, the image names, the
inventory and the run contract. Each build's evidence carries the image's
digest, its size beside its base's, its build time, its layer-scan output and
that scan's size-delta accounting; each run's evidence carries the digests it
ran on and the co-tenant state, recorded once per run and never written into
a document. The layer scan covers every added path of the built image's
final stage and, where the final stage stages one, the kernel pack in both
its copies. No document carries a timing figure, an image digest or ID, a
size, a build time or a date; a rework of any stage adds its own lines, and
no line is overwritten. The gates below read the record section with this
extractor:

```
awk '/^## Dedicated test images/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md
```

## 1. The CPU test image

- [x] 1.1 Write `docker/test-images/cpu.Dockerfile`: FROM the official Rust
  image at the exact `rust-toolchain.toml` channel, pinned by registry digest;
  add git (the workspace's git-revision framework dependencies) and the
  toolchain file's components (rustfmt, clippy), each with its reason; the
  non-root user at uid 1000, `WORKDIR /repo`, `ENTRYPOINT []`, `CMD ["bash"]`.
  Build `colcheia-tests-cpu`; run the detector suite in it as the non-root
  user with `--network none` and cargo's `--offline`, the suite as it stands
  at implementation time (the run-time selector once the declared-backends
  change has landed, the host-backend suite otherwise). Write the image
  README's build line, base tag rule, image name, package reasons and run
  contract, and the record section's `CPU offline suite:` line; the build's
  evidence carries the base's registry digest, the built image's digest and
  size beside the base's, and its build time. Clears the markers of: one image per runtime (first
  pointer), the CPU tag rule, the base-update rule, added-package reasons
  (first pointer), the offline suite, the explicit entrypoint (first pointer),
  the build lines (first pointer), the digest record (first pointer), the CPU
  offline proof.
  Files: `docker/test-images/cpu.Dockerfile`, `docker/test-images/README.md`,
  `crates/colcheia-whisper/results/rtf.md`.
  Gate: `test -f docker/test-images/cpu.Dockerfile && ch=$(sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml) && grep -q "^FROM rust:${ch}-slim-bookworm@sha256:[0-9a-f]\{64\}" docker/test-images/cpu.Dockerfile && awk '/^## Dedicated test images/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -q 'CPU offline suite:'`
  Scan gate: every added path of the image's final stage is scanned network-less (`docker run --rm --network none --entrypoint sh colcheia-tests-cpu -c 'grep -rIl -E "PRIVATE KEY" /repo /usr/local; test $? -eq 1'` is the credential-marker anchor) for the publication rules' forbidden forms — credential markers, host path forms and service leftovers, whose literal pattern list stays with the publication tooling outside the repository — and the scan reports none; the build's evidence carries the scan's output and its size-delta accounting, and the record's line names the image by its tag.

## 2. The ROCm test image

- [x] 2.1 Write `docker/test-images/rocm.Dockerfile`: FROM AMD's official
  ROCm image at the tag the design's rule picks, pinned by registry digest;
  add git and the Rust toolchain at the toolchain file's channel (rustup's
  installer), each with its reason; set
  `LD_LIBRARY_PATH=/opt/rocm/lib`; the same non-root user, workdir and
  entrypoint decision. Build `colcheia-tests-rocm`; run the host inventory
  (the HIP runtime and HIP RTC libraries, the code-object manager and device
  libraries, the HIP compiler, the ROCm version file, the toolchain channel,
  the user's uid) and record the `ROCm inventory:` line naming the image by
  its tag;
  extend the README's build lines, image names, tag-rule record (the matrix
  and the driver-support evidence, the build's evidence carrying the
  matrix's date and the capture beside the pinned digest) and run contract
  (the device nodes and groups). If the base's file layout differs from the
  design's assumption, the inventory records what is actually there and the
  design's assumption is corrected in the same commit. Clears the markers of:
  one image per runtime (extends), the ROCm tag rule (first pointer; the
  device session extends), the ROCm compilation stack, added-package reasons
  (extends), the ROCm devices-and-groups run contract (first pointer; the
  device session extends), the explicit entrypoint (extends), the build lines
  (extends), the digest record (extends).
  Files: `docker/test-images/rocm.Dockerfile`, `docker/test-images/README.md`,
  `crates/colcheia-whisper/results/rtf.md`.
  Gate: `test -f docker/test-images/rocm.Dockerfile && grep -qE '^FROM rocm/dev-ubuntu-24\.04:[0-9]+\.[0-9]+\.[0-9]+-full@sha256:[0-9a-f]{64}' docker/test-images/rocm.Dockerfile && grep -qF 'sh.rustup.rs | sh -s -- -y --default-toolchain none --profile minimal' docker/test-images/rocm.Dockerfile && ! grep -q 'RUST_TOOLCHAIN' docker/test-images/rocm.Dockerfile && awk '/^## Dedicated test images/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -q 'ROCm inventory:'`
  Scan gate: every added path of the image's final stage — the staged kernel pack's both copies among them — is scanned network-less (`docker run --rm --network none --entrypoint sh colcheia-tests-rocm -c 'grep -rIl -E "PRIVATE KEY" /repo /usr/local; test $? -eq 1'` is the credential-marker anchor) for the publication rules' forbidden forms — credential markers, host path forms and service leftovers, whose literal pattern list stays with the publication tooling outside the repository — and the scan reports none; the build's evidence carries the scan's output and its size-delta accounting, and the record's line names the image by its tag.

## 3. The CUDA test image and its loud failure

- [ ] 3.1 Write `docker/test-images/cuda.Dockerfile`: FROM NVIDIA's official
  CUDA devel image at the newest stable devel tag on the supported Ubuntu LTS,
  pinned by registry digest in the `FROM` line, the minimum driver for its
  CUDA series cited in the tag-rule record; add build-essential (the base lacks gcc) and git and the Rust
  toolchain, each with its reason; reset the base's driver-querying entrypoint
  (`ENTRYPOINT []`, `CMD ["bash"]`); the same non-root user and workdir. Build
  `colcheia-tests-cuda` on this box (no NVIDIA driver, no GPU at build time).
  This item runs after the declared-backends test change's implementation has
  landed: run the suite in the image with the selector naming `cuda` and
  record the `CUDA loud failure:` line — the driver-library-absent message as
  printed, naming the runtime and the remedy, every test failing, no skip and
  no CPU fallback — naming the image by its tag, the run's evidence carrying
  the digest; record CUDA execution as not
  measured on this box. Extend the README's build lines, image names, tag-rule
  record and run contract (the NVIDIA container runtime's driver injection).
  Clears the markers of: one image per runtime (extends), the CUDA tag rule,
  the CUDA compilation stack, added-package reasons (extends), the CUDA
  driver-injection run contract, the explicit entrypoint (extends), the build
  lines (extends), the digest record (extends), the CUDA loud-failure proof.
  Files: `docker/test-images/cuda.Dockerfile`, `docker/test-images/README.md`,
  `crates/colcheia-whisper/results/rtf.md`.
  Gate: `test -f docker/test-images/cuda.Dockerfile && grep -qE '^FROM nvidia/cuda:[0-9]+\.[0-9]+\.[0-9]+-devel-ubuntu24\.04@sha256:[0-9a-f]{64}' docker/test-images/cuda.Dockerfile && grep -qF 'sh.rustup.rs | sh -s -- -y --default-toolchain none --profile minimal' docker/test-images/cuda.Dockerfile && ! grep -q 'RUST_TOOLCHAIN' docker/test-images/cuda.Dockerfile && awk '/^## Dedicated test images/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -q 'CUDA loud failure:'`
  Scan gate: every added path of the image's final stage is scanned network-less (`docker run --rm --network none --entrypoint sh colcheia-tests-cuda -c 'grep -rIl -E "PRIVATE KEY" /repo /usr/local; test $? -eq 1'` is the credential-marker anchor) for the publication rules' forbidden forms — credential markers, host path forms and service leftovers, whose literal pattern list stays with the publication tooling outside the repository — and the scan reports none; the build's evidence carries the scan's output and its size-delta accounting, and the record's line names the image by its tag. The image is a multi-stage build
  under the Images are minimal requirement: the devel base is the build stage
  only, and the final stage is the matching official `-runtime-` variant of the
  chosen devel tag (for the pinned 13.5.1 devel base,
  `nvidia/cuda:13.5.1-runtime-ubuntu24.04`, the tag listing's read in the
  build's evidence),
  carrying the runtime libraries and the compiled binaries; the toolchain check
  with `python3` in the list, the size-beside-base evidence and the old-image
  removal gates hold as for the other images.

## 4. The ROCm benchmark stage

- [x] 4.1 Add the `bench` target to `docker/test-images/rocm.Dockerfile`
  (`FROM tests AS bench`): the venv at `/opt/bench-venv`; CTranslate2 built
  from source at the design's pinned tag with the HIP backend for gfx1151
  (the design's flags, the base's HIP compiler), cmake and the tag's exact
  pybind11 build pin added with their reasons; torch at the exact pin from the
  official ROCm wheel index for the base's ROCm version, faster-whisper and
  numpy at their exact pins. Build `colcheia-bench-rocm`; run the host smoke
  (the stack imports and reports its versions in the venv) and record the
  `Bench stack:` line naming the image by its tag, the build's evidence
  carrying its digest; extend the README's build lines
  and image names. The CUDA and CPU Dockerfiles carry no bench stage; the README
  states the later-stage rule for adding one. Clears the markers of: the
  bench target extends the tests target, the baseline stack pins (first
  pointer; the device session extends), no bench stage without a wired
  benchmark, added-package reasons (extends), the build lines (extends), the
  digest record (extends).
  Files: `docker/test-images/rocm.Dockerfile`, `docker/test-images/README.md`,
  `crates/colcheia-whisper/results/rtf.md`.
  Gate: `grep -q 'FROM tests AS bench' docker/test-images/rocm.Dockerfile && awk '/^## Dedicated test images/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -q 'Bench stack:'`
  Scan gate: every added path of the image's final stage is scanned network-less (`docker run --rm --network none --entrypoint sh colcheia-bench-rocm -c 'grep -rIl -E "PRIVATE KEY" /opt/bench-venv /usr/local /etc; test $? -eq 1'` is the credential-marker anchor) under the publication rules' three-rule scope — the full form list over the stage's own files (the Dockerfile, the README and the record), the credential-marker, host-path, service-leftover and tracking-identifier patterns over its added paths with dependencies included, and binary payloads judged by context with the context recorded, the literal form list staying with the publication tooling outside the repository; stock third-party forms inside dependency payloads are class-exempt and listed, never repaired — and the scan reports nothing else; the build's evidence carries the scan's output and its size-delta accounting, and the record's line names the image by its tag.

## 5. The crate README's GPU invocation moves to the dedicated image

- [ ] 5.1 Update `crates/colcheia-whisper/README.md`'s "Running on the GPU":
  `WHISPER_IMAGE`'s documented value is the dedicated ROCm benchmark image by
  name; the service image's `/opt/rocm/core-7.13/lib` loader override is
  removed from both invocations (the dedicated image sets its own loader
  path); the mounts, caps, watchdog and device-group form are unchanged.
  Clears the marker of: the crate README names the dedicated image.
  Files: `crates/colcheia-whisper/README.md`.
  Gate: `grep -q 'colcheia-bench-rocm' crates/colcheia-whisper/README.md && ! grep -q 'core-7.13' crates/colcheia-whisper/README.md`

## 6. The tooling's reference change, named for the tooling

- [ ] 6.1 Write the record section's `Tooling references:` list — the
  measurement tooling's candidate-image and baseline-image constants, its
  loader-path constant and the version command derived from it, and its
  baseline interpreter path — each with its current service-image value and
  the dedicated image's value, named as the tooling's to change on landing
  (outside the repository); the `Replacement scope:` line (the service images
  remain what the services run, no live container touched) and the
  `Re-baselining rule:` line (the first session on the dedicated images
  re-baselines; ratios against the same-session baseline only; the
  environment marked beside every figure). Clears the markers of: the
  tooling's references named, the services untouched, the re-baselining rule
  (first pointer; the device session extends).
  Files: `crates/colcheia-whisper/results/rtf.md`.
  Gate: `awk '/^## Dedicated test images/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -o -E 'IMAGE_CANDIDATE|IMAGE_BASELINE|ROCM_CORE_LIB|/opt/bench-venv/bin/python3' | sort -u | wc -l` prints 4;
  `awk '/^## Dedicated test images/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -c -E 'Replacement scope:|Re-baselining rule:'` prints 2.

## 7. The device session on the ROCm images

- [ ] 7.1 The device session (its own run, its own cap): run the detector
  suite in `colcheia-tests-rocm` with the selector naming `hip`, and the
  baseline ready probe (model load, one encode, the stack's version report) in
  `colcheia-bench-rocm`, under the AGENTS.md Benchmarks discipline and the
  archived long-form design's section 5 — one GPU container at a time,
  nothing live touched, the quiet-window predicate, the memory watchdog with
  its interval beside every peak, autotune off, co-tenant state with every
  number. The item carries its blast radius and the GO for the session
  before its first device container; a failing test on a healthy device is a
  code defect cleared by the standing authority, not a device fault. This
  item runs after the declared-backends test change's implementation has
  landed. Record the `Device session:` line — the suite counts with the
  runtime, the ready
  probe's versions and both images by their tags, the run's evidence carrying
  the digests and the co-tenant state — and extend the
  ROCm tag-rule proof (the userspace on this box's driver, or the stated
  fallback's re-pin and the failure recorded), the devices-and-groups run
  contract, the baseline-stack pins and the re-baselining rule. If the ROCm
  base fails on this driver, the fallback re-pin rides a fix commit that
  records the failure and re-runs the session. Clears the markers of: the
  ROCm tests pass on the device; extends the ROCm tag rule, the ROCm
  devices-and-groups run contract, the baseline stack pins, the
  re-baselining rule, the digest record.
  Files: `crates/colcheia-whisper/results/rtf.md`, and on the fallback path
  `docker/test-images/rocm.Dockerfile` and `docker/test-images/README.md`.
  Gate: `awk '/^## Dedicated test images/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -c -E 'Device session:|ready probe'` prints at least 2 (the session line and the probe's versions; fails on `main` today; a device run is never a gate — the gate reads the record).

## 8. Minimal multi-stage rebuilds

Rework each image as a multi-stage build under the Images are minimal
requirement: the build stage keeps the toolchain and compiles, the final stage
carries only what the run needs. Each item's gate: the toolchain loop check
(`for b in cargo rustc cc gcc g++ git pip3 cmake; do command -v "$b"; done`,
plus `python3` for the test images) prints nothing in a `--network none`
container from the final image, its output saved in the build's evidence; the
record carries the final image's
suite-or-benchmarks-pass line (a device run is never a gate — the gate reads
the record); the build's evidence carries the
final image's digest and its size beside its base's (in bytes, with the date
and the host measured on); the previous image is
removed from the host, the record names the removal and the evidence carries
it beside the new size. The rework adds its own
record lines; the landed record lines are kept, and no line or heading
carries a date. Clears the markers of:
Images are minimal (all four scenarios) and the toolchain requirement's
stage split.

- [x] 8.1 Rework the ROCm test image (the `tests` target of
  `docker/test-images/rocm.Dockerfile`) as a multi-stage build: the build stage
  on `rocm/dev-ubuntu-24.04:10.2.0-full` carries the toolchain and compiles the
  test binaries; the final stage on `ubuntu:24.04` carries the ROCm userspace
  subset the binaries link (the `ldd` closure plus the device libraries under
  `/opt/rocm/lib/llvm/amdgcn/bitcode`), the `tester` user and the compiled
  binaries. Gate: the toolchain check (with python3) prints nothing, its
  output saved in the build's evidence; the
  record carries the detector device-suite-pass line for the final image
  (selector hip, watchdog, quiet window), proving the subset; the build's
  evidence carries the size beside the
  base's and the removed old image beside the new size. Device-run cap (a full build inside
  the image).
- [x] 8.2 Rework the CPU test image (`docker/test-images/cpu.Dockerfile`) as a
  multi-stage build: the build stage on `rust:1.98.1-slim-bookworm` compiles;
  the final stage on `debian:bookworm-slim` carries the `tester` user and the
  compiled binaries. Gate: the toolchain check (with python3) prints nothing,
  its output saved in the build's evidence;
  the record carries the CPU-suite-pass line for the final image under
  `COLCHEIA_BACKEND=cpu`; the build's evidence carries the size beside the
  base's and the removed old image beside the new size.
  Independent of 8.1 (disjoint files).
- [ ] 8.3 Rework the benchmark image (the `bench` target of
  `docker/test-images/rocm.Dockerfile`) as a multi-stage build, after 8.1 (the
  benchmark image is layered on the test image, same Dockerfile): the bench
  build stage extends the tests build stage — the CTranslate2 source build, the
  venv creation, cmake and the compiler stay there — and the bench final stage
  extends the tests final stage, copying only the installed artifacts (the
  CTranslate2 install tree and `/opt/bench-venv`) plus the python3 interpreter.
  Gate: the toolchain check prints nothing (python3 present as the venv's
  interpreter), its output saved in the build's evidence; the record carries
  the baseline-and-harness-run line for the
  final image; the build's evidence carries the size beside the base's and
  the removed old image beside the new size. Device-run cap (a full build
  inside the image).

## 9. Close-out

- [ ] 9.1 Run `bash scripts/openspec-validate.sh` and the commit-time checks
  (`uvx --from pre-commit pre-commit run --all-files`); sweep `openspec/specs`
  and `openspec/changes` for `(planned; not built)` and clear; then archive
  through the CLI once every item above is ticked and the implementation has
  landed (`openspec archive test-images --yes`, the pinned release the gate
  script names, `TZ=UTC`). The sweep is store-wide: a sibling change's unbuilt
  proof markers block this close-out until that change's implementation
  clears them. Gate:
  `bash scripts/openspec-validate.sh && ! grep -rn -F '(planned; not built)' --include='spec.md' openspec/specs openspec/changes && ls openspec/changes/archive/ | grep -q 'test-images'`

## Ordering and dependencies

- 1.1, 2.1 and 4.1 are host builds; 3.1's build is a host build and its
  loud-failure run needs no device. They run in parallel where their files
  are disjoint; the README and the record section are shared, so their
  commits serialize on the branch in the order above.
- 3.1's loud-failure run and 7.1 wait on the declared-backends test change's
  implementation landing (the selector must exist). A worker that finds
  another of this board's items building or measuring on the device when it
  would build waits on it by dependency, after re-checking that it is still
  running; a completed item is no reason to wait. A read-only or
  documents-only item never waits.
- 5.1 and 6.1 wait on 4.1 (the bench image exists before the invocation and
  the references name it).
- 7.1 waits on 2.1, 4.1 and the declared-backends implementation; it is the
  only device item and carries its own cap and authority.
- 8.1 and 8.2 are the multi-stage rebuilds of the test images (8.2 independent,
  disjoint files); 8.3 follows 8.1 (the benchmark image is layered on the test
  image, same Dockerfile). They run after the images they rework exist (1.1,
  2.1, 4.1) and before the close-out.
- 9.1 runs last, after the implementation lands. The sweep is store-wide, so
  the close-out waits on the other active changes clearing their markers —
  the benchmark-harness change (active on `main`) and the declared-backends
  test change once it lands active archive their own implementations first.
  Other changes active at the close-out that have cleared their markers are
  unaffected: the archive check reads this change's archive directory.
