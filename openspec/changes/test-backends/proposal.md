# Proposal

## Why

The detector's integration tests do not declare the backends they run on. The
fused-cell parity test runs on one runtime (the accelerator runtime when its
feature is enabled, the portable host backend otherwise), the weights-backed
device proofs are one-off container runs, and the accelerator-feature rename
landing now parks the device tests behind a test-only `device-tests` feature
that plain `cargo test` neither builds nor runs. A reader of `cargo test`
cannot tell which runtimes were exercised, and a missing device can pass
silently. The tests must state their runtimes: the test build declares the
runtimes it compiles in, every test names the runtime it runs on, and a
compiled-in accelerator runtime is always attempted — loudly skipped when its
device is absent, failed when the device is required.

This change is written against today's tree, where the detector's accelerator
feature is still named `rocm` and no test target carries `required-features`.
The rename to `accel` (with the interim `device-tests` feature) lands ahead of
this change; the end state below is defined on the post-rename tree, and the
first implementation stage re-reads the manifest and follows the rename's
landed contract. This change lands ACTIVE only after the detector-cost change
is archived, whose close-out requires `openspec/changes/` to hold `archive`
alone.

## What Changes

- Add a shared test-support crate, `colcheia-test-backends`: a small macro
  that runs one test body once per compiled-in runtime, each generated test
  named for its runtime, and the runner that attempts a compiled-in
  accelerator runtime, reports `skipped: <runtime> device absent` per test
  when the device is absent, and fails instead when
  `COLCHEIA_REQUIRE_ACCELERATOR=1`. The crate names no model and depends on no
  model crate.
- Declare the detector crate's test runtimes in its manifest: runtime features
  forwarding to the pinned framework's runtime features, enabled for the test
  build by the crate's dev-dependencies, stated beside the enabling line as
  "the runtimes the tests run on" — the one place a consumer on another
  runtime changes. The declared set is the portable host backend, the cube
  CPU runtime, and the accelerator runtime the project measures on.
- Migrate the detector's integration bodies to the macro: the batched versus
  per-frame framing test and the weights-backed golden tests (default-configured
  and F16-configured) run once per declared backend, the fixtures' oracle
  unchanged, the default-versus-configured process isolation kept.
- Run the fused-cell parity test once per compiled-in cube runtime with the
  same oracle; the candidate must take the fused path, never silently fall
  back to the portable expression. The portable recurrence parity test stays.
- Remove the interim `device-tests` feature and every `required-features`
  gate on a test target: the replacement removes what it replaces, in this
  change, its commit naming what was removed.
- State the boundary between test device use and measurement: `cargo test`
  may use the device in a build sandbox, bounded by the suite; measurements
  and recorded proofs keep the archived long-form design's device discipline
  (section 5) and the repository's benchmark rules.
- Add the detector crate's README: how to run the suite, the declared
  runtimes, the skip-and-require rule, the fixture variables.
- Re-point the proof lines of two `voice-activity-detection` requirements that
  name the renamed tests. These MODIFIED blocks are composed against the
  detector-cost change's delta as it stands today and are provisional until
  that change archives; the first stage regenerates them from the folded
  store. One of them modifies a requirement the detector-cost change adds, so
  it is archivable only after that change's archive — the ordering this
  change already keeps. The detector-cost change's own task list also names
  the renamed tests; those citations are its built items, archived before this
  change lands, and are left as history rather than re-worded.

## Capabilities

### New Capabilities

- `test-backends`: the runtimes the test build declares, one test per
  compiled-in runtime with the runtime in the test name, the attempt /
  skip / require rule for accelerator runtimes, per-runtime parity and golden
  conformance with unchanged oracles, and the boundary between test device use
  and measurement discipline.

### Modified Capabilities

- `voice-activity-detection`: the proof lines of "The detector is independent
  of the device's default float dtype" and "The detector's per-frame dispatch
  count is bounded" name the per-runtime test families that replace the
  single-runtime test names they cite today. No scenario changes.

## Non-goals

- The engine crate's suite does not take the pattern in this change. Its
  conversion is the named follow-up change `engine-test-backends`: the
  engine's golden conformance is a binary rather than test targets, its
  device tests are `#[ignore]` one-offs whose process-isolation requirement
  cites the current invocation, and its default autotune feature interacts
  with the plain-`cargo test` build in a way that needs its own decision. The
  shared macro is model-agnostic from this change, so the follow-up applies
  the pattern without redesigning it. The engine's weights-backed golden
  suite keeps its current invocation and oracle until then.
- No new runtime is added to the engine's production build, and no production
  feature contract changes: the accelerator feature stays as the rename
  leaves it.
- No measurement, no timing figure, no device proof beyond the suite's own
  test runs. This change proves correctness on the declared runtimes, not
  speed.
- The fixture oracles, the golden arrays and the conformance tolerance rules
  are untouched.

## Impact

- New crate `crates/colcheia-test-backends` (workspace member); the detector
  crate's manifest, `tests/` and the parity test in `src/recurrent.rs`; a new
  detector crate README; a results record for the suite's device run.
- The store: the new `test-backends` capability and two proof-line MODIFIED
  blocks under `voice-activity-detection`.
- Dependencies: none added beyond the pinned framework already in the
  workspace; the test build compiles in the cube CPU runtime through the
  declared dev-dependency features.
