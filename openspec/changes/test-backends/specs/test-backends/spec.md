# test-backends — backend selection for the integration tests

## Purpose

The integration tests run on the backend one environment variable names, so a
developer on any runtime selects it without build flags and a machine with no
accelerator still runs the whole suite on the CPU. The variable is shared with
the benchmark harness change, the default is the CPU runtime, and a named
runtime either runs every test or fails loudly — never a silent fallback and
never a silent skip.

## ADDED Requirements

### Requirement: Test targets build and run under plain cargo test

No test target SHALL carry `required-features`, and the test build SHALL
compile in every runtime that builds without its SDK, so that plain
`cargo test` builds and runs every integration test with no `--features` step
on any of those runtimes.

#### Scenario: A plain cargo test builds and runs every target

- **WHEN** a developer runs `cargo test` in the detector crate with no feature flags
- **THEN** every integration test target builds and runs, and none is skipped for want of a build flag
- Proved by: the detector manifest carries no `required-features` and its test build compiles the CPU, HIP and CUDA runtimes in unconditionally (`crates/colcheia-voice-activity/Cargo.toml`) (planned; not built)

#### Scenario: A build with no GPU and no SDK still compiles the tests

- **WHEN** a build-only container with no GPU and no ROCm or CUDA installed runs `cargo check --tests` of the detector crate with CPU, HIP and CUDA compiled in
- **THEN** the check succeeds, because those runtimes resolve their driver libraries at run time, not at build time
- Proved by: the build-only container gate, a host container with no device (planned; not built)

### Requirement: One environment variable selects the backend

One environment variable, `COLCHEIA_BACKEND`, SHALL select the backend for the
integration tests and for the benchmarks alike; unset or empty SHALL select the
CPU runtime, which is always available and needs no SDK.

#### Scenario: Unset or empty selects the CPU runtime

- **WHEN** `COLCHEIA_BACKEND` is unset or empty
- **THEN** every integration test runs on the CPU runtime, the default on every machine
- Proved by: the shared selector resolves an unset or empty value to the CPU device (`crates/colcheia-test-backends`) (planned; not built)

#### Scenario: The value vocabulary is the runtime names the pin provides

- **WHEN** the selector reads a value
- **THEN** it accepts a runtime name the build compiles — `cpu`, `hip`, `cuda` at the pin, where `hip` maps to the framework's ROCm/HIP device constructor — and the known set is exactly what the build compiles
- Proved by: the shared selector's value vocabulary and its device mapping (`crates/colcheia-test-backends`) (planned; not built)

#### Scenario: The variable is shared with the benchmark harness

- **WHEN** the benchmark harness change selects its backend
- **THEN** it reads the same `COLCHEIA_BACKEND` variable with the same default and the same failure cases, so one setting drives both
- Proved by: the bench-harness change's selector decision names `COLCHEIA_BACKEND` (planned; not built)

### Requirement: Every integration test runs on the selected runtime and reports it

Each integration test SHALL have one body that runs on the runtime the variable
names, and SHALL report its name with that runtime, so the output says what
ran.

#### Scenario: A named runtime that is present runs every test on it

- **WHEN** `COLCHEIA_BACKEND` names a runtime that is compiled in and present
- **THEN** every integration test runs its body on that runtime, and each test's output carries its name with the runtime it ran on
- Proved by: the migrated test bodies take their device from the shared selector and print their name with the runtime (`crates/colcheia-voice-activity/tests/`, `crates/colcheia-voice-activity/src/recurrent.rs`) (planned; not built)

#### Scenario: The runtime is reported, not baked into a compile-time name

- **WHEN** the suite is built once and run with different values of the variable
- **THEN** the same test binary runs on each named runtime without a rebuild, because the selector is read at run time and the default harness's test names are fixed at compile time
- Proved by: the shared selector reads the variable at run time and the test bodies report the runtime per test (`crates/colcheia-test-backends`) (planned; not built)

### Requirement: An unknown runtime name fails every test with the known names

A value that is not a known runtime name SHALL fail every test with one message
listing the known names; it SHALL never fall back to the CPU silently.

#### Scenario: A value the build does not know is rejected loudly

- **WHEN** `COLCHEIA_BACKEND` holds a value that is not a runtime name the build compiles — a misspelling, a name the pin does not provide, or a runtime this build did not compile in
- **THEN** every test fails with one message listing the known runtime names, and no test runs on a fallback
- Proved by: the shared selector rejects an unknown value with the known-names message (`crates/colcheia-test-backends`) (planned; not built)

### Requirement: A named runtime whose driver library is absent fails every test

A named runtime whose driver library cannot load SHALL fail every test naming
the runtime and what to install or which path variable to set; it SHALL never
skip and never fall back.

#### Scenario: The driver library is missing

- **WHEN** `COLCHEIA_BACKEND` names a compiled-in runtime whose driver library does not load on this machine
- **THEN** every test fails naming the runtime and the remedy — install the driver, or set the path variable the runtime reads (`ROCM_PATH`/`HIP_PATH` for HIP, the CUDA driver for CUDA)
- Proved by: the shared selector probes the driver library before any tensor is created and fails with the runtime and the remedy (`crates/colcheia-test-backends`) (planned; not built)

### Requirement: A named runtime whose device is absent fails every test

A named runtime whose driver loads but whose device is absent SHALL fail every
test naming the runtime and the absence; it SHALL never skip and never fall
back.

#### Scenario: The driver loads but there is no device

- **WHEN** `COLCHEIA_BACKEND` names a compiled-in runtime whose driver loads but whose device enumeration answers zero devices
- **THEN** every test fails naming the runtime and the absence, and no test is skipped
- Proved by: the shared selector probes device enumeration before any tensor is created and fails with the runtime and the absence (`crates/colcheia-test-backends`) (planned; not built)

#### Scenario: Naming a runtime replaces the require-accelerator flag

- **WHEN** a device gate names its runtime through the variable
- **THEN** the named runtime is required by name, and the earlier `COLCHEIA_REQUIRE_ACCELERATOR` flag is no longer read
- Proved by: the shared selector requires a named runtime by name and the crate no longer reads `COLCHEIA_REQUIRE_ACCELERATOR` (`crates/colcheia-test-backends`, `crates/colcheia-voice-activity`) (planned; not built)

### Requirement: Parity is proven on the selected runtime by the same oracle

The fused-cell parity test SHALL run on the selected runtime against the same
oracle, and the candidate SHALL take the fused path on a cube runtime rather
than silently falling back to the portable expression.

#### Scenario: The fused cell matches the reference on the selected runtime

- **WHEN** the parity test runs with the variable naming a cube runtime that is present
- **THEN** the fused cell's output matches the reference step within the stated bound on that runtime, and the candidate took the fused path
- Proved by: the fused parity test takes its device from the shared selector (`crates/colcheia-voice-activity/src/recurrent.rs`, `the_fused_cell_matches_burn_s_step_within_bound`) (planned; not built)

#### Scenario: Running the suite on each runtime proves parity on each

- **WHEN** the suite is run once per runtime by setting the variable each time
- **THEN** parity is proven on each of those runtimes by the same oracle
- Proved by: the parity test runs on the selected runtime, so one run per runtime covers the set (planned; not built)

### Requirement: The golden suite runs on the selected runtime with its oracle unchanged

The golden probability tests SHALL run on the selected runtime against the
unchanged oracle, and the F16-configured test SHALL configure the selected
runtime's device before its first tensor.

#### Scenario: The golden bodies run on the selected runtime

- **WHEN** the golden tests run with the variable naming a present runtime
- **THEN** the default-configured and the F16-configured bodies run on that runtime against the same oracle, and the F16 body configures the device before its first tensor
- Proved by: the migrated golden bodies take their device from the shared selector (`crates/colcheia-voice-activity/tests/device_default.rs`, `tests/device_f16.rs`) (planned; not built)

### Requirement: The interim device-tests arrangement is removed

The test-only `device-tests` feature and the feature-cfg device pick in the
fused parity test SHALL be removed, replaced by the shared selector.

#### Scenario: The interim feature and cfg pick are gone

- **WHEN** the change is built
- **THEN** the detector manifest declares no `device-tests` feature and the fused parity test no longer picks its device by feature cfg; it takes the device from the shared selector
- Proved by: the detector manifest and the fused parity test after the removal (`crates/colcheia-voice-activity/Cargo.toml`, `src/recurrent.rs`) (planned; not built)

### Requirement: The suite's device use is bounded and separate from measurement

The integration suite's device use SHALL be a correctness check with a bounded
blast radius, separate from the measurement discipline the benchmark harness
owes.

#### Scenario: A suite run does not claim a timing figure

- **WHEN** the integration suite runs on the selected runtime
- **THEN** it asserts correctness against the oracle and claims no timing figure about the machine; the measurement-by-harness change owns the timing discipline
- Proved by: the suite's tests assert parity and golden agreement, not timing (planned; not built)

### Requirement: The repository's test instructions show the one step

The crate's test instructions SHALL show the one step: set the variable to the
runtime and run `cargo test`.

#### Scenario: The instructions name the variable and the one command

- **WHEN** a developer reads the crate's test instructions
- **THEN** they show setting `COLCHEIA_BACKEND` to the runtime and running `cargo test`, with the CPU default when the variable is unset
- Proved by: the crate README's test section (`crates/colcheia-voice-activity/README.md`) (planned; not built)
