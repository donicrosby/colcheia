# Design — test-backends

## Context

Facts read at the pins (burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`); every claim is marked
VERIFIED (file read at the pin) or ASSUMED (needs a run to confirm).

- The detector crate builds on the framework's `flex` backend
  (`features = ["flex", "std"]`): one device API whose variant picks the
  runtime at run time. VERIFIED (`crates/colcheia-voice-activity/Cargo.toml`
  at the change's base; `crates/burn-tensor/src/device.rs`: `Device::flex()`
  is the flex-backend device, `Device::rocm(index)` the ROCm/HIP device at a
  hardware index, `Device::cpu()` the default CPU device backed by CubeCL's
  CPU backend, each constructor gated on its feature).
- The cube dispatch is compiled only when a runtime feature is enabled:
  `crates/burn-dispatch/build.rs` emits `cfg(cube_backend)` exactly when one
  of `cuda`, `rocm`, `cpu`, `metal`, `wgpu-msl`, `vulkan`, `webgpu`, `wgpu`
  is on; `flex` alone does not emit it. VERIFIED. The fused cell's conversions
  into the cube backend need that cfg, which is why the rename's runtime-free
  accelerator feature compiles only in a build whose consumer enables some
  runtime.
- The cube backend has a CPU runtime at the pin: `crates/burn-cubecl/Cargo.toml`
  declares `cpu = ["cubecl/cpu", "burn-backend/cubecl-cpu"]` beside
  `hip = ["cubecl/hip", "burn-backend/cubecl-hip"]`; `crates/burn/Cargo.toml`
  forwards `cpu` and `rocm` to `burn-core`. VERIFIED. The CPU runtime's
  supported float kinds include F16 (`crates/cubecl-cpu/src/runtime.rs`).
  VERIFIED.
- Device settings initialize once per device: `Device::configure` returns
  `UnsupportedDType` for an unsupported dtype and `AlreadyInitialized` after
  the first tensor or configuration (`crates/burn-tensor/src/device.rs`);
  the settings registry is keyed by the device's id and type
  (`crates/burn-backend/src/backend/device.rs`, `DeviceSettingsRegistry::key`).
  VERIFIED. Distinct runtimes are distinct devices with distinct settings
  cells; the same device cannot be both default-configured and F16-configured
  in one process.
- A runtime's presence is probed without faulting: the cube runtime trait's
  `is_available()` answers whether the machine has hardware of its kind
  (`crates/cubecl-runtime/src/runtime.rs`), and the HIP runtime's enumeration
  returns zero devices when the runtime or device is absent rather than
  erroring (`crates/cubecl-hip/src/runtime.rs`). VERIFIED. The framework
  re-exports cubecl under its `cubecl` feature (`crates/burn/src/lib.rs`),
  and cubecl re-exports its `hip` and `cpu` runtimes under the matching
  features (`crates/cubecl/src/lib.rs`). VERIFIED.
- Today the fused-cell parity test picks one device by feature cfg
  (`src/recurrent.rs`): the accelerator runtime when the feature is on, the
  portable host backend otherwise; the weights-backed device proofs are
  separate test binaries that skip without their fixture variables; the
  engine's device tests are `#[ignore]` one-offs and its golden conformance is
  a binary. VERIFIED (the crate sources at the change's base).
- The rename landing now leaves the detector with a runtime-free accelerator
  feature `accel` and a test-only `device-tests` feature enabling the
  accelerator runtime, with the device test targets behind
  `required-features`. This is the in-flight contract, re-read at the first
  stage; the interim feature's exact name follows whatever lands.

## Decisions

### 1. Test targets always build and run; the runtimes are declared in the dev-dependencies

No test target carries `required-features`. The runtimes compiled into the
test build come from the crate's dev-dependencies: the crate declares one
feature per cube runtime, forwarding to the framework's runtime feature
(`runtime-cpu = ["burn/cpu", "burn/cubecl"]`, `runtime-rocm = ["burn/rocm",
"burn/cubecl"]`, and the rest of the catalog the pin declares), and its
dev-dependency on itself enables the accelerator feature plus the declared
runtimes. The self-dev-dependency is the documented way to enable a crate's
features for its test build under resolver 2 (the Cargo book, Dependency
Resolution, "Feature resolver version 2": dev-dependency features unify when
tests are built; the idiom is recorded in rust-lang/cargo#2911). ASSUMED at
this toolchain until the machinery stage's gate runs it; the workspace root
already sets `resolver = "2"`. The manifest states beside that line: "the
runtimes the tests run on" — a consumer on another runtime changes that one
line. The self-dev-dependency carries `default-features = false` so
`--no-default-features` keeps its meaning.

Reason: a feature-gated test target is invisible to plain `cargo test` — the
silent non-run the directive refuses. Declaring the runtimes in the
dev-dependency keeps the production build untouched (the features are enabled
only when tests are built) and puts the declaration in one editable place.
The crate's own features are the macro's compile-time handle: a dependency's
features are not visible to the dependent's `cfg`, so the forwarding features
are what the generated tests gate on.

### 2. One body, one test per runtime, the runtime in the test name

The `runtime_tests!` macro in the shared crate `colcheia-test-backends` takes
one body and stamps out one test per compiled-in runtime, each named
`<body>_<runtime>`.
The portable host backend (`flex`) is always compiled in and always stamped;
the cube runtimes are stamped under their forwarding features. CPU runs
everywhere: the flex backend and the cube CPU runtime need no device. A
compiled-in GPU runtime's tests are attempted whenever it is compiled in;
with the device absent each reports `skipped: <runtime> device absent` and
passes — never a silent non-run — and fails when
`COLCHEIA_REQUIRE_ACCELERATOR=1`, which every device gate sets, so a missing
device can never pass a device gate. The runner reads the flag once per test;
the skip line is printed per test, and the documented invocation runs with
`--nocapture` so the lines are visible (the default harness captures a passing
test's output; under the require flag the absence is a failure, whose output
the harness always shows).

Reason: one body keeps the oracle single; the runtime in the name makes the
run legible in the test list and in any failure. The shared crate names no
model and depends on no model crate, so the engine's follow-up reuses the same
machinery (the repository's code-layout rule). The macro's runtime-to-device
mapping is the pin's constructors (`Device::cpu()`, `Device::rocm(0)`, …);
presence is probed through the cube runtime enumeration before any tensor is
created, so an absent device is answered, not faulted.

### 3. Parity on each runtime, the same oracle

The fused-cell parity test runs once per compiled-in cube runtime (the CPU
runtime and the accelerator runtime): the candidate calls the fused step
directly and must succeed — a decline is a failure, not a fallback to the
portable expression — and matches the framework's own step within the stated
bound on the same constructed inputs. On the CPU runtime the fused kernel is
proven by the same test that proves it on the device: backend-agnostic in
practice, not only by construction. The portable recurrence parity test stays
as it is (host, no weights). The batched versus per-frame framing test runs
once per declared backend (flex, cube CPU, accelerator) with the same
fixtures and the same per-frame oracle. The dtype a runtime supports is
stated beside the test: F16 where the runtime has it; a runtime that refuses
the F16 configuration reports `skipped: <runtime> does not support f16` with
the reason, never a silent pass.

Reason: the fused path is eligible on any cube device (the adoption rule
already made its eligibility runtime-agnostic); proving it on the CPU runtime
catches a kernel that only works on one vendor's compiler. The parity body's
weights-backed cases keep their fixture-variable skip (an absent fixture is
not an absent device); the device-absent skip is checked first.

### 4. The golden conformance suite

The detector's weights-backed golden tests (the default-configured device and
the F16-configured device) run once per declared backend with the fixtures'
oracle unchanged: the same waveforms, the same reference arrays, the same
agreement rule. The two conditions stay in separate test binaries — the
default-configured binary sorts before the F16-configured one, which reads the
arrays the first wrote — because one device cannot carry both configurations
in one process (the settings lock above). Within a binary the per-backend
tests touch distinct devices, whose settings cells are distinct (verified
above), so they may run in the harness's parallel threads. The engine crate's
weights-backed golden suite keeps its current invocation and oracle in this
change; its per-runtime conversion is the follow-up's (decision 5).

Reason: the golden oracle is the numeric truth; moving it to more runtimes
must not move its tolerances or its inputs. Process isolation is the existing
requirement's shape and stays.

### 5. The engine crate follows in a named change

`colcheia-whisper`'s suite takes the same pattern in the named follow-up
change `engine-test-backends`, not in this change. Reasons: the engine's
golden conformance is a scoring binary (golden / frontend / property /
per-layer) rather than test targets, so its conversion is a design step of its
own; its three device tests are `#[ignore]` one-offs whose process-isolation
requirement cites the current invocation and must be re-pointed deliberately;
and its default autotune feature means a plain `cargo test` builds with
autotune on while the house device convention builds with it off — a decision
the follow-up settles before wiring. The shared macro is model-agnostic from
this change, so the follow-up is application, not redesign. The detector is
where the directive's acute problems live (the interim feature, the
one-runtime parity, the one-off device proofs), and this change stays small
enough to review as one unit.

### 6. The interim test feature goes

This change removes the `device-tests` feature the rename introduces, every
`required-features` gate on a test target, and the feature's cfg uses in test
code; the self-dev-dependency's declared runtimes replace it. The removal is
an item of this change, and its commit names what was removed. If the rename's
landed contract names the interim feature differently, the item removes what
actually landed — the obligation is on the interim arrangement, not on a
spelling.

Reason: a replacement removes what it replaces; leaving a test-only runtime
feature beside the declared dev-dependency runtimes would give the suite two
sources of truth for the same fact.

### 7. Tests on the device versus measurements

The boundary, stated in one place (the `test-backends` capability's
requirement): `cargo test` may use the device in a build sandbox — that is how
the suite's GPU tests run, with no announcement and no container discipline,
as the cards before this change have run them. A test run's device use is
bounded by the suite: it never unloads a model, never touches a live
container, never reconfigures the device. Measurements and recorded proofs
keep the archived long-form design's device discipline (section 5: the
watchdog inside the container, the co-tenant snapshot, the quiet window, the
announcement, the fault rule) and the repository's benchmark rules. The
suite's own device run is recorded (the run's test counts per runtime, the
require-flag behavior, the device named beside them) — a test record, not a
timing figure.

Reason: the suite's device use is a correctness check with a bounded blast
radius (its own process), while a measurement claims a figure about the
machine and owes the full discipline. Collapsing the two would either strangle
the suite or weaken the measurements.

### 8. The spec shape

The new capability `test-backends` carries the behavior requirements, each
with a scenario per rule and proof lines carrying the `(planned; not built)`
marker the items clear. Two `voice-activity-detection` requirements ride
MODIFIED for their proof lines only (the renamed tests), every scenario
carried forward word for word. The blocks are composed against the
detector-cost change's delta as it stands today: they are provisional until
that change archives, and the first stage regenerates them from the folded
store, keeping only the intended proof-line changes, with one named
exception: the recurrence proof line's pointer into the detector-cost task
list is dropped, its parenthetical gate content kept word for word — a main
spec carries no pointer into a task list the earlier archive moves. One
modified requirement
("The detector's per-frame dispatch count is bounded") is added by the
detector-cost change and exists in the store only after its archive — this
change lands ACTIVE after that archive, so its own archive folds a block whose
header then exists.

### 9. The work order

The tasks run: rebase the provisional deltas; the shared crate, the manifest
declaration and the macro with the framing test; the golden bodies per
backend; the fused parity per cube runtime; the interim arrangement's removal;
the README and the boundary's documentation; the suite's device run and its
record; the close-out archive. Each item's gate fails on today's `main`.

Reason: the order is forced by what each stage consumes. The rebase runs
first because the blocks are provisional until the detector-cost change
archives (decision 8); the shared crate, the manifest declaration and the
macro precede every migration that stamps tests through them; the interim
arrangement's removal follows the migrations, because it deletes what they
replaced; the device run follows the suite it runs; the archive closes the
change once every proof is built.

## Discarded alternatives

- Keeping `required-features` with a documented `--features` invocation:
  refused — the target is invisible to plain `cargo test`, the silent non-run
  the directive refuses.
- A macro that stamps every known runtime and skips the uncompiled ones at run
  time: refused — tests would exist for runtimes the build never declared, and
  the test list would misstate the build. The forwarding features make the
  compiled-in set the test set.
- Placing the macro inside the detector crate: refused — model-independent
  logic in a model crate violates the code-layout rule, and the engine
  follow-up would have to move it.
- Converting the engine suite in this change: refused for the reasons in
  decision 5 (the golden binary, the process-isolation proof lines, the
  autotune default).
- Keeping the old test names beside the per-runtime families: refused — two
  names for one body, and the old names name no runtime.

## Risks / trade-offs

- The self-dev-dependency unification is ASSUMED at this toolchain. The
  machinery stage's gate proves it (the CPU-runtime tests build and run under
  plain `cargo test`); if it fails, the stage reports back rather than
  improvising a second mechanism.
- The provisional MODIFIED blocks can drift if the detector-cost change's
  delta moves before its archive. The rebase stage regenerates them from the
  folded store and validates `--strict`; the review diffs them against the
  delta as it stands.
- The test build compiles more runtimes than the production build (the cube
  CPU runtime among them), so test builds pay a longer first compile. The
  declaration is the one line to trim; nothing in production changes.
- The skip lines are visible under the documented `--nocapture` invocation;
  under default capture a passing skip's text is hidden by the harness, but
  the test exists, runs and reports, and the require flag turns any absence
  into a visible failure at every device gate.

## Open questions

None. The engine follow-up's autotune decision is the follow-up's own, named
here so it is not silently inherited.
