# Design — test-backends

## Context

Facts read at the pins (burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`, cubecl-hip-sys
`7.14.6085002`, cudarc resolved to `0.19.10` by the workspace lockfile); every
external-behaviour claim is marked VERIFIED (file read at the pin) or ASSUMED
(needs a run to confirm).

- A Cargo feature is build-time: Cargo resolves the feature graph before any
  build script runs, so no build script can add one. The device variant, by
  contrast, is chosen at run time. VERIFIED (`crates/burn-tensor/src/device.rs`
  at the burn pin: `Device::cpu()`, `Device::cuda(index)`, `Device::rocm(index)`
  are run-time constructors, each gated on its feature; `Device::flex()` is the
  portable host device).
- The device constructors the pin provides: `cpu`, `cuda`, `rocm`, `flex`,
  `wgpu`, `vulkan`, `metal`, `wgpu_msl`, `webgpu`. VERIFIED
  (`crates/burn-tensor/src/device.rs`). The value vocabulary of the selector is
  drawn from these runtime names; `hip` is the runtime name for the device the
  framework constructs with `Device::rocm`.
- The HIP and CUDA runtimes build WITHOUT their SDKs and resolve their driver
  libraries at run time. VERIFIED:
  - cubecl-hip-sys `src/dynamic.rs` loads the HIP library through `libloading`,
    exposes `is_available()`, and searches the paths named by `ROCM_PATH` /
    `HIP_PATH`; its `build.rs` compiles the bindings even when no HIP
    installation is present.
  - cubecl declares cudarc with the `fallback-dynamic-loading` feature
    (`Cargo.toml`); cudarc's driver layer loads the CUDA library through
    `libloading` at run time (`src/driver/sys`, cudarc `0.19.10`).
  - A machine without the driver reports zero devices rather than faulting:
    `crates/cubecl-hip/src/runtime.rs` guards `init` on `is_available()` and its
    device enumeration returns zero devices when the runtime is absent.
- The CPU cube runtime needs no SDK. VERIFIED: burn-cubecl's `cpu` feature
  forwards to `cubecl/cpu` (`crates/burn-cubecl/Cargo.toml`); cubecl-cpu compiles
  against a bundled LLVM toolchain (`crates/cubecl-llvm` links the bundle through
  `tracel-llvm-bundler`, which fetches a prebuilt toolchain at build time), so no
  system LLVM or accelerator SDK is required. The build therefore needs the
  bundle available (network or a warm cache), but no installed SDK.
- The wgpu cube runtime also builds without an SDK when its `spirv` feature is
  off: `crates/cubecl-wgpu/build.rs` only requires the Vulkan SDK on macOS with
  `spirv` enabled. VERIFIED. The reference test build still compiles CPU, HIP
  and CUDA (the set the benchmark change compiles); a build that compiles wgpu,
  metal or vulkan knows those names too.
- The framework's runtime features forward to cubecl backends for CPU, HIP and
  CUDA: `burn/cpu`, `burn/rocm`, `burn/cuda` reach `burn-cpu`, `burn-rocm`,
  `burn-cuda`, each the cubecl backend under its runtime's name (`burn-rocm`'s
  `Rocm` is `burn_cubecl::Cube`). VERIFIED (`crates/burn-core/Cargo.toml`,
  `crates/burn-rocm/src/lib.rs`). The fused cell therefore takes the cube path
  on a device these constructors create.
- Device settings initialize once per device: a device cannot be both
  default-configured and F16-configured in one process, so the default-configured
  and F16-configured golden bodies stay separate test binaries. VERIFIED
  (`crates/burn-tensor/src/device.rs`, `Device::configure`).
- The detector crate today builds on the framework's `flex` backend; its
  accelerator feature is the runtime-free `accel`, and a test-only
  `device-tests` feature adds the accelerator runtime. The fused parity test
  picks its device by feature cfg (`device-tests` → the ROCm device, otherwise
  the host device); the three integration test binaries are plain targets that
  run on the host device and skip without their fixture variables. No test
  target carries `required-features`. VERIFIED (the crate sources at the
  change's base).

## Decisions

### The selector variable, shared with the benchmark harness

One environment variable, `COLCHEIA_BACKEND`, selects the backend for the
integration tests and for the benchmarks alike. Unset or empty selects the CPU
runtime — always available, no SDK, the default on every machine. The value
vocabulary is the runtime names the pin's device constructors provide (`cpu`,
`hip`, `cuda`, `wgpu`, `metal`, `vulkan`); the known set is exactly what the
build compiles, and `hip` maps to the framework's ROCm/HIP device constructor.
A value the build does not know is rejected the same way as a runtime not
compiled in. The benchmark-harness change reads the same variable with the same
default and the same failure cases, so one setting drives both.

Reason: the directive is portability — a developer on any runtime sets one
variable and the suite runs there, with no build flags. A feature is build-time
and cannot be added by a build script, so the selection must be a run-time
variable over runtimes already compiled in. Sharing the name with the benchmark
change keeps one contract across tests and measurements.

### One test per body on the selected runtime, the runtime reported

Each integration test has one body that runs on the runtime the variable names.
The per-runtime stamping macro is gone: there is one test per body, not one per
compiled-in runtime. The test reports its name with the runtime it ran on, so
the output says what ran.

The default test harness fixes its test names at compile time, while the
selector is read at run time; a run-time choice therefore cannot be a
compile-time name suffix. The runtime rides the test's reported identity — its
first output line, its name with the runtime — which the documented `--nocapture`
invocation shows. This keeps the selection at run time (build once, run on any
compiled-in runtime by setting the variable) instead of baking a name that a
rebuild would be needed to change.

Reason: the directive's purpose is that the output says what ran, on the runtime
the developer chose, without a rebuild per runtime. A reported identity satisfies
that while honoring run-time selection; a compile-time name suffix would force a
rebuild to switch runtimes and contradict the run-time selection.

### The three loud failure cases

A named runtime either runs every test or fails loudly; only unset/empty selects
the CPU. The earlier `COLCHEIA_REQUIRE_ACCELERATOR` flag is replaced by naming
the runtime: a named runtime is required by name. The three cases, each a
requirement with a scenario:

- A value that is not a known runtime name — a misspelling, a name the pin does
  not provide, or a runtime this build did not compile in — fails every test
  with one message listing the known names. Never a silent CPU fallback.
- A named runtime whose driver library cannot load fails every test naming the
  runtime and the remedy: install the driver, or set the path variable the
  runtime reads (`ROCM_PATH`/`HIP_PATH` for HIP, the CUDA driver for CUDA).
  Never a skip, never a fallback.
- A named runtime whose driver loads but whose device enumeration answers zero
  devices fails every test naming the runtime and the absence. Never a skip,
  never a fallback.

Reason: a silent fallback or skip hides what ran and lets a machine without the
named runtime pass as if it had run there. Requiring the runtime by name makes
the absence a visible failure, which is what a device gate needs.

### The probe boundary and the selector's API

The shared crate `colcheia-test-backends` exposes:

- `BACKEND_VAR`, the variable's name (`COLCHEIA_BACKEND`).
- `enum Backend { Cpu, Hip, Cuda }` with `Backend::KNOWN_NAMES` (`cpu`, `hip`,
  `cuda`), `Backend::name()`, `Backend::resolve(value: Option<&str>) ->
  Result<Backend, BackendError>`, `Backend::selected() -> Backend` (the
  environment read once per process), `Backend::try_device() -> Result<Device,
  BackendError>` and `Backend::device() -> Device` (which panics with the same
  message a failing test prints).
- `enum BackendError { UnknownValue { value }, DriverUnavailable { runtime,
  detail }, NoDevice { runtime } }`, whose `Display` is the run's one failure
  message.
- `fn report(test_name: &str) -> Backend`, which prints `<test name>
  [<runtime>]` and returns the selected runtime.

The probe runs before any tensor exists, each step a typed outcome, and this
crate is the one place the runtimes are named:

1. Driver library load. HIP: `cubecl_hip_sys::is_available()` (VERIFIED:
   cubecl-hip-sys 7.14.6085002 at CubeCL `1f933c32852973c052e2eac3ae08eb62235aa725`,
   `src/dynamic.rs:12`, re-exported at `src/lib.rs:13`; it loads the HIP runtime
   libraries and searches `ROCM_PATH` and `HIP_PATH`). CUDA:
   `cudarc::driver::sys::is_culib_present()` (VERIFIED: cudarc 0.19.10,
   `src/driver/sys/mod.rs:16868`, the dynamic loader's own answer for
   `libcuda`, compiled because the tree enables cudarc's
   `fallback-dynamic-loading`, whose build script sets the `dynamic-loading`
   cfg). The message: `<runtime> driver library could not be loaded: install
   ROCm or set ROCM_PATH/HIP_PATH` for HIP, `install the CUDA driver (libcuda)
   or set LD_LIBRARY_PATH to the directory that holds it` for CUDA.
2. Device count. HIP: `hipGetDeviceCount` (VERIFIED: the call cubecl-hip's
   `enumerate_devices` makes, `crates/cubecl-hip/src/runtime.rs:279-302` at the
   same pin, where a failing call answers zero devices). CUDA:
   `cudarc::driver::result::device::get_count()` after
   `cudarc::driver::result::init()` (VERIFIED: cudarc 0.19.10,
   `src/driver/result.rs:119` and `:88`; `cuInit` precedes any other driver
   call). The message: `<runtime> device absent: 0 devices`.
3. The framework device, by index, and only now: `Device::rocm(0)` or
   `Device::cuda(0)` (VERIFIED: burn b4c723732f2819c5952df1a54b9f587b6a3e477a,
   `crates/burn-tensor/src/device.rs:367-381`).

A panic from a constructor after both probes have passed is a defect and
surfaces as one: no `catch_unwind` wraps a constructor, because a constructor
that panics there means the probe lied, and turning it into a message about a
missing driver would hide that.

Reason: the failure cases are distinguishable only at the runtime's own API.
Burn's `Device::cuda` and `Device::rocm` construct a device and cannot report
why one is absent, so the probe reads the runtime's loader and device count
directly, and the constructor runs once both have answered.

### The compiled-in set, and the build-only gate

The test build compiles in every runtime that builds without its SDK — CPU, HIP
and CUDA at the pin — unconditionally, so the variable alone selects and no
developer on these runtimes needs a `--features` step. The dynamic-loading facts
above are why this is possible: the driver libraries are resolved at run time,
not link-time. A runtime whose backend needs its SDK to compile would stay a
build feature; at the pin there is none among CPU, HIP and CUDA, and the design
says so with the citations. The one gate for this is a build-only container with
no GPU and no ROCm or CUDA installed running `cargo check --tests` of the crate
with CPU, HIP and CUDA compiled in, and succeeding (a host container, no device).

Reason: compiling the SDK-free runtimes in unconditionally is what makes the
variable alone sufficient. The build-only gate proves the claim on a machine
that has none of the accelerators, which is exactly the portable developer the
directive addresses.

### Parity on the selected runtime by the same oracle

The fused-cell parity test runs on the selected runtime against the same oracle;
the candidate takes the fused path on a cube runtime rather than silently
falling back to the portable expression. Running the suite once per runtime by
setting the variable each time proves parity on each.

Reason: the selector picks one runtime per run, so parity is proven on the
selected runtime; covering the set is one run per runtime, not one test per
runtime in a single run.

### The golden suite on the selected runtime

The golden probability bodies run on the selected runtime against the unchanged
oracle. The two bodies stay separate test binaries — the default-configured one
and the F16-configured one — because a device's settings initialize once. The
F16 body configures the selected runtime's device before its first tensor.

Reason: the oracle is unchanged; only the device the bodies run on becomes the
selected runtime. The process-isolation of the two dtype configurations is a
device fact, not a test-harness choice.

### Remove the interim device-tests arrangement

The test-only `device-tests` feature and the feature-cfg device pick in the fused
parity test are removed, replaced by the shared selector. No test target carries
`required-features` (none does today). The removal is an item of this change, not
a hope.

Reason: the interim arrangement picked one runtime by feature; the selector
replaces it with the run-time variable. Leaving both would give two ways to pick
the device.

### The suite's device use is bounded and separate from measurement

The integration suite's device use is a correctness check with a bounded blast
radius (its own process); it claims no timing figure about the machine. The
measurement-by-harness change owns the timing discipline.

Reason: collapsing correctness and measurement would either strangle the suite
or weaken the measurements. The selector is shared, but the disciplines stay
separate.

### The spec shape and the rebase

The new capability `test-backends` carries the behavior requirements, each with a
scenario per rule and proof lines carrying the `(planned; not built)` marker the
items clear. Two `voice-activity-detection` requirements ride MODIFIED for their
proof lines only, every scenario carried forward word for word. The blocks are
re-based against the store as the detector-cost change's archive folded it: they
cite the store's text at this change's tip, not the archived change's delta. The
intended proof-line edits are the selected-runtime wording (the tests run on the
selected runtime, not host-only) and one named exception — the recurrence proof
line's pointer into the archived detector-cost task list is dropped, its
parenthetical gate content kept word for word, because a main spec carries no
pointer into a task list the earlier archive moves. The device re-measure proof
lines the archive folded (with their figures) are carried word for word; their
unbuilt markers were cleared by the earlier implementation. The
archive-would-refuse INFO line about a MODIFIED header is gone now that the store
holds the dispatch-count requirement.

### The work order

The tasks run: the build-only gate and the shared selector crate; the manifest
declaration and the framing test; the golden bodies; the fused parity; the
interim arrangement's removal; the README and the boundary's documentation; the
suite's device run and its record; the close-out archive. Each item's gate fails
on today's `main`.

Reason: the order is forced by what each stage consumes. The shared selector and
the build-only gate precede every migration that takes its device from the
selector; the interim arrangement's removal follows the migrations because it
deletes what they replaced; the device run follows the suite it runs; the archive
closes the change once every proof is built.

## Discarded alternatives

- Per-runtime stamping with a skip-and-require rule: refused — the directive
  replaces it with one run-time selector; a named runtime runs or fails loudly,
  and a skip would hide what ran.
- Baking the runtime into a compile-time test-name suffix: refused — it forces a
  rebuild to switch runtimes and contradicts the run-time selection the directive
  asks for; the runtime rides the test's reported identity instead.
- A `--features` step per runtime: refused — the SDK-free runtimes are compiled in
  unconditionally, so the variable alone selects.
- A silent CPU fallback when a named runtime is absent: refused — it lets a
  machine without the named runtime pass as if it had run there.
- Placing the selector inside the detector crate: refused — model-independent
  logic in a model crate violates the code-layout rule, and the benchmark change
  shares it.

## Risks / trade-offs

- The test build compiles more runtimes than the production build, so test builds
  pay a longer first compile; the CPU runtime's bundled LLVM toolchain must be
  available (network or a warm cache). Nothing in production changes.
- The reported identity is visible under the documented `--nocapture` invocation;
  under default capture a passing test's output is hidden by the harness, but the
  test exists, runs on the selected runtime, and a named-but-absent runtime is a
  visible failure.
- The device-construction wiring for the selector (the framework's run-time
  constructors over the compiled-in runtimes) is settled by the machinery stage's
  gate; if a runtime cannot be constructed as expected, the stage reports back
  rather than improvising a second mechanism.

## Open questions

None. The benchmark-harness change's autotune and timing decisions are its own,
named here so they are not silently inherited.
