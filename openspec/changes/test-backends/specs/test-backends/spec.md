## Purpose

The tests declare the backends they run on: the test build names the runtimes
it compiles in, every test names the runtime it runs on, and a compiled-in
accelerator runtime is always attempted — loudly skipped when its device is
absent, failed when the device is required. Parity and golden conformance run
on each declared runtime with unchanged oracles, and test device use stays
bounded by the suite while measurements keep their own discipline.

## ADDED Requirements

### Requirement: Test targets build and run under plain cargo test
Every test target SHALL build and run under plain `cargo test`: no test
target carries `required-features`. The runtimes compiled into the test build
SHALL come from the crate's dev-dependencies, stated in the manifest beside
the enabling line as the runtimes the tests run on — one place a consumer on
another runtime changes.

#### Scenario: Plain cargo test runs every target
- **WHEN** `cargo test` runs on the crate with no feature flags
- **THEN** every test target builds and runs, and no target is excluded by a
  required feature
- Proved by: the suite run under plain `cargo test` (planned; not built)

#### Scenario: The runtimes are declared in one place
- **WHEN** a consumer reads the crate's manifest
- **THEN** the dev-dependency line states the runtimes the tests run on, and
  changing that line changes the set the test build compiles in
- Proved by: the manifest's dev-dependency declaration (planned; not built)

### Requirement: One test per compiled-in runtime, the runtime in the test name
The same test body SHALL run once per compiled-in runtime through the shared
macro, each generated test function named for its runtime. The CPU runtimes
SHALL run everywhere, without a device. The shared machinery SHALL live in a
crate that names no model and depends on no model crate.

#### Scenario: The body runs once per runtime
- **WHEN** the suite runs with the CPU runtime and the accelerator runtime
  compiled in
- **THEN** the body's test exists once per runtime, named `<body>_<runtime>`,
  and each runs on its own runtime's device
- Proved by: the per-runtime test list of the framing and golden bodies
  (planned; not built)

#### Scenario: CPU runs without a device
- **WHEN** the suite runs on a machine with no accelerator device
- **THEN** the portable-host and cube-CPU tests run and pass
- Proved by: the CPU-only suite run (planned; not built)

### Requirement: A compiled-in accelerator runtime is attempted, never silently not run
A compiled-in accelerator runtime's tests SHALL be attempted on every suite
run. With the device absent, each SHALL report `skipped: <runtime> device
absent` and pass — never a silent non-run. With
`COLCHEIA_REQUIRE_ACCELERATOR=1`, which every device gate sets, an absent
device SHALL fail the test instead.

#### Scenario: The absent device is reported per test
- **WHEN** the suite runs with the accelerator runtime compiled in and no
  device present
- **THEN** each accelerator test prints `skipped: <runtime> device absent`
  and passes
- Proved by: the CPU-only environment run's output (planned; not built)

#### Scenario: The require flag fails an absent device
- **WHEN** `COLCHEIA_REQUIRE_ACCELERATOR=1` and the device is absent
- **THEN** the accelerator tests fail, so a missing device can never pass a
  device gate
- Proved by: the require-flag run in the CPU-only environment (planned; not
  built)

#### Scenario: The present device runs
- **WHEN** the device is present
- **THEN** the accelerator tests run on it
- Proved by: the suite's device run record (planned; not built)

### Requirement: Parity is proven on every compiled-in runtime by the same oracle
The fused-cell parity test SHALL run once per compiled-in cube runtime with
the same oracle, and its candidate SHALL take the fused path — a decline is a
failure, not a fallback to the portable expression. The batched versus
per-frame framing test SHALL run once per declared backend with the same
fixtures and oracle. A runtime that refuses a dtype SHALL report the skip
with the reason.

#### Scenario: The fused cell is proven per cube runtime
- **WHEN** the parity test runs on the CPU runtime and on the accelerator
  runtime
- **THEN** the fused step matches the framework's own step within the stated
  bound on the same constructed inputs, on each runtime
- Proved by: the per-runtime fused parity tests (planned; not built)

#### Scenario: The framing matches per backend
- **WHEN** the framing test runs on each declared backend
- **THEN** the batched path matches the per-frame path on every committed
  fixture
- Proved by: the per-backend framing tests (planned; not built)

#### Scenario: An unsupported dtype is reported
- **WHEN** a runtime refuses the F16 configuration
- **THEN** its F16 test reports `skipped: <runtime> does not support f16`
  with the reason, never a silent pass
- Proved by: the F16 golden test's dtype handling (planned; not built)

### Requirement: The golden suite runs on the declared runtimes with its oracle unchanged
The detector's weights-backed golden tests SHALL run once per declared
backend with the fixtures' oracle unchanged. The default-configured and
F16-configured conditions SHALL stay in separate test binaries, the default
first. The engine crate's golden suite keeps its current invocation and
oracle until the named follow-up change `engine-test-backends`.

#### Scenario: The goldens run per backend
- **WHEN** the golden tests run with their fixture variables set
- **THEN** each declared backend scores the same waveforms against the same
  reference arrays under the same agreement rule
- Proved by: the per-backend golden tests (planned; not built)

#### Scenario: The two conditions stay isolated
- **WHEN** the suite runs
- **THEN** the default-configured binary runs before the F16-configured one,
  and no device carries both configurations in one process
- Proved by: the two golden binaries and their order (planned; not built)

#### Scenario: The engine goldens are unchanged
- **WHEN** this change lands
- **THEN** the engine's golden suite runs as before, its per-runtime
  conversion named as `engine-test-backends`
- Proved by: the engine crate's test invocation, untouched by this change's
  diff (planned; not built)

### Requirement: Test device use is bounded by the suite; measurements keep their discipline
`cargo test` MAY use the device in a build sandbox, with no announcement and
no container discipline, bounded by the suite: a test run SHALL never unload
a model, touch a live container or reconfigure the device. Measurements and
recorded proofs SHALL keep the archived long-form design's device discipline
(section 5) and the repository's benchmark rules.

#### Scenario: The suite uses the device in the build sandbox
- **WHEN** the suite's GPU tests run under `cargo test`
- **THEN** they run in the build sandbox without an announcement or a
  container, as the cards before this change ran them
- Proved by: the suite's device run record (planned; not built)

#### Scenario: A test run never touches a live service
- **WHEN** any test runs
- **THEN** no model is unloaded, no live container touched, no device
  reconfigured
- Proved by: the suite's bounded device use in its run record (planned; not
  built)

#### Scenario: Measurements keep the discipline
- **WHEN** a measurement or recorded proof runs
- **THEN** the archived long-form design's section-5 discipline and the
  repository's benchmark rules apply unchanged
- Proved by: the measurement capability's requirements, untouched by this
  change's diff (planned; not built)

### Requirement: The interim test feature is removed
The change SHALL remove the interim test-only feature the accelerator rename
introduces, every `required-features` gate on a test target, and the
feature's cfg uses in test code; the declared dev-dependency runtimes replace
it. The removal's commit SHALL name what was removed.

#### Scenario: No test-only runtime feature remains
- **WHEN** the change lands
- **THEN** the detector manifest carries no test-only runtime feature and no
  test target carries `required-features`, and plain `cargo test` attempts
  the accelerator runtime's tests
- Proved by: the manifest and the plain-`cargo-test` run (planned; not built)
