# Proposal

## Why

The detector's integration tests give a developer no portable way to choose the
backend they run on. The fused-cell parity test picks one runtime by feature cfg
(the accelerator runtime when the test-only `device-tests` feature is enabled,
the portable host backend otherwise), and the weights-backed integration
binaries run on the host device and skip without their fixture variables. A
developer on another runtime has no single switch, and a reader of `cargo test`
cannot tell which runtime was exercised. The directive is portability: one
environment variable names the backend, the tests run on it, and a machine with
no accelerator still runs the whole suite on the CPU. A named runtime either
runs every test or fails loudly — never a silent fallback and never a silent
skip.

This change is written against the post-rename tree: the detector's accelerator
feature is the runtime-free `accel`, the interim test feature is `device-tests`,
and no test target carries `required-features`. The detector-cost change is
archived, so the two `voice-activity-detection` MODIFIED blocks are re-based
against the store as the archive folded it.

## What Changes

- Add a shared test-support crate, `colcheia-test-backends`: the selector that
  reads one environment variable, `COLCHEIA_BACKEND`, resolves unset/empty to
  the CPU runtime, accepts the runtime names the build compiles, and fails
  loudly in the three cases — an unknown value with one message listing the
  known names; a named runtime whose driver library cannot load, naming the
  runtime and the remedy; a named runtime whose device is absent, naming the
  runtime and the absence. It probes presence before any tensor is created and
  never falls back or skips. The crate names no model and depends on no model
  crate. The benchmark-harness change reads the same variable.
- Compile the CPU, HIP and CUDA runtimes into the test build unconditionally —
  they build without their SDKs and resolve their driver libraries at run time —
  so the variable alone selects and no developer on these runtimes needs a
  `--features` step. The one gate for this is a build-only container with no GPU
  and no ROCm or CUDA installed running `cargo check --tests` and succeeding.
- Migrate the detector's integration bodies to the selector, one body per test:
  the batched versus per-frame framing test and the weights-backed golden tests
  (default-configured and F16-configured) run on the selected runtime, the
  fixtures' oracle unchanged, the default-versus-configured process isolation
  kept. Each test reports its name with the runtime it ran on.
- Run the fused-cell parity test on the selected runtime with the same oracle;
  the candidate takes the fused path on a cube runtime, never silently falling
  back to the portable expression. Running the suite once per runtime proves
  parity on each. The portable recurrence parity test stays.
- Remove the interim `device-tests` feature and the feature-cfg device pick: the
  replacement removes what it replaces, in this change, its commit naming what
  was removed.
- State the boundary between test device use and measurement: the suite's device
  use is a correctness check with a bounded blast radius; the
  measurement-by-harness change owns the timing discipline.
- Add the detector crate's README test section: the one step — set
  `COLCHEIA_BACKEND` to the runtime and run `cargo test` — the CPU default, the
  three loud failure cases, the fixture variables.
- Re-point the proof lines of two `voice-activity-detection` requirements to the
  selected-runtime execution. The blocks are re-based against the folded store,
  every scenario carried word for word; the device re-measure proof lines carry
  the archived figures.

## Capabilities

### New Capabilities

- `test-backends`: one environment variable selects the backend for the
  integration tests and the benchmarks alike, the CPU default, the run-time
  selection with the runtime reported per test, the three loud failure cases,
  parity and golden conformance on the selected runtime with unchanged oracles,
  and the boundary between test device use and measurement discipline.

### Modified Capabilities

- `voice-activity-detection`: the proof lines of "The detector is independent of
  the device's default float dtype" and "The detector's per-frame dispatch count
  is bounded" state that the tests run on the selected runtime rather than
  host-only. No scenario changes.

## Non-goals

- The engine crate's suite does not take the pattern in this change. Its
  conversion is the named follow-up change `engine-test-backends`: the engine's
  golden conformance is a binary rather than test targets, its device tests are
  `#[ignore]` one-offs whose process-isolation requirement cites the current
  invocation, and its default autotune feature interacts with the
  plain-`cargo test` build in a way that needs its own decision. The shared
  selector is model-agnostic from this change, so the follow-up applies the
  pattern without redesigning it.
- No new runtime is added to the engine's production build, and no production
  feature contract changes: the accelerator feature stays as the rename leaves
  it.
- No measurement, no timing figure, no device proof beyond the suite's own test
  runs. This change proves correctness on the selected runtime, not speed.
- The fixture oracles, the golden arrays and the conformance tolerance rules are
  untouched.

## Impact

- New crate `crates/colcheia-test-backends` (workspace member); the detector
  crate's manifest, `tests/` and the parity test in `src/recurrent.rs`; a new
  detector crate README; a results record for the suite's device run.
- The store: the new `test-backends` capability and two proof-line MODIFIED
  blocks under `voice-activity-detection`.
- Dependencies: none added beyond the pinned framework already in the workspace;
  the test build compiles in the CPU, HIP and CUDA runtimes through the shared
  crate.
