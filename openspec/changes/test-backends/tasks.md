# Tasks — test-backends

Each item is one independently verifiable stage, ending in a `Gate:` that is a
host command failing on `main` today and passing once the item is built (run it
at your tip with `HEAD` in `main`'s place), or, for a record item, the text the
record must carry. No number is a gate; a device run is never a gate (a device
item's gate is its record's text). Every item clears the unbuilt-proof markers
of the proofs it builds, in its own commit — the parenthesized phrase the
deltas' proof lines carry; the close-out sweeps for it. Test-existence gates
use `cargo test … -- --list`, which builds and lists the tests without running
them, so no gate touches the device.

This change lands ACTIVE only after the detector-cost change is archived; item
1 runs after that archive and before this change's own landing. The accelerator
feature is named `accel` below as the rename leaves it; if the landed contract
spells the interim test feature differently, item 5 removes what actually
landed.

## 1. Rebase the provisional deltas onto the folded store — store

- [ ] Regenerate the two MODIFIED blocks in
  `openspec/changes/test-backends/specs/voice-activity-detection/spec.md` from
  the folded `voice-activity-detection` spec (the store after the detector-cost
  change's archive), keeping only the intended proof-line changes — the
  per-runtime test names — and carrying every scenario word for word, with
  one named exception: the recurrence proof line's pointer into the
  detector-cost task list is dropped, its parenthetical gate content kept
  word for word — a main spec carries no pointer into a task list the earlier
  archive moves (decision 8). The blocks as authored carry the detector-cost
  delta's wording and its unbuilt
  markers; the folded store is the truth, and the earlier archive has cleared
  those markers and re-pointed its proof lines. Validate `--strict`. Clears the
  unbuilt markers the as-authored MODIFIED blocks copied from the detector-cost
  delta. Gate:
  `git grep -n -F 'the_fused_cell_matches_burn_s_step_within_bound_cpu' main -- openspec/changes/test-backends/specs/voice-activity-detection/spec.md`
  prints nothing today (exit 1; the path is absent on `main`), at the tip at
  least one line;
  `git grep -n -F '(planned; not built)' HEAD -- openspec/changes/test-backends/specs/voice-activity-detection/spec.md`
  prints nothing at the tip (it prints lines before the rebase, because the
  as-authored blocks carry the earlier change's markers);
  `bash scripts/openspec-validate.sh` prints `openspec: OK`.

## 2. The shared crate, the declared runtimes, and the framing test per backend — host

- [ ] Create `crates/colcheia-test-backends` (a workspace member): the
  `runtime_tests!` macro that stamps one test per compiled-in runtime, each
  named `<body>_<runtime>` (the portable host backend always; the cube runtimes
  under their forwarding features), and the runner that attempts a compiled-in
  accelerator runtime, probes presence through the cube runtime enumeration
  before any tensor is created, reports `skipped: <runtime> device absent` per
  test when the device is absent, and fails instead when
  `COLCHEIA_REQUIRE_ACCELERATOR=1`. The crate names no model and depends on no
  model crate. In `crates/colcheia-voice-activity/Cargo.toml` declare the
  runtime features forwarding to the pinned framework's runtimes
  (`runtime-cpu = ["burn/cpu", "burn/cubecl"]`, `runtime-rocm = ["burn/rocm",
  "burn/cubecl"]`, and the rest of the catalog the pin declares), and the
  dev-dependency on the crate itself (`default-features = false`) enabling the
  accelerator feature plus the declared runtimes, stated beside that line as
  "the runtimes the tests run on"; dev-depend on `colcheia-test-backends`.
  Migrate the framing body in
  `crates/colcheia-voice-activity/tests/batched_encoder_framing.rs` to the
  macro. Clears the unbuilt markers of "Test targets build and run under plain
  cargo test", "One test per compiled-in runtime, the runtime in the test
  name", "A compiled-in accelerator runtime is attempted, never silently not
  run", and the framing scenario of "Parity is proven on every compiled-in
  runtime by the same oracle". Gate:
  `git grep -n -F 'the runtimes the tests run on' main -- crates/colcheia-voice-activity/Cargo.toml`
  prints nothing today, at the tip at least one line;
  `git grep -n -F 'colcheia-test-backends' main -- Cargo.toml` prints nothing
  today, at the tip at least one line;
  `cargo test -p colcheia-voice-activity --no-default-features -- --list`
  output contains `the_batched_detector_reproduces_the_per_frame_framing_cpu`
  and `the_batched_detector_reproduces_the_per_frame_framing_flex` at the tip
  (on `main` neither name is listed, so the gate fails).

## 3. The golden suite per backend — host

- [ ] Migrate the two golden bodies in
  `crates/colcheia-voice-activity/tests/device_default.rs` and
  `tests/device_f16.rs` to the macro (flex, cube CPU, accelerator), the
  fixtures' oracle unchanged; keep the two binaries, the default-configured
  one sorting before the F16-configured one. The F16 body configures each
  backend's device before its first tensor; a runtime that refuses the F16
  configuration reports `skipped: <runtime> does not support f16`. Tag the
  per-backend arrays in `tests/support/mod.rs` by runtime so each F16 test
  compares against its own backend's default arrays. Clears the unbuilt
  markers of "The golden suite runs on the declared runtimes with its oracle
  unchanged" and the unsupported-dtype scenario of "Parity is proven on every
  compiled-in runtime by the same oracle". Gate:
  `git grep -n -F 'runtime_tests!' main -- crates/colcheia-voice-activity/tests/device_default.rs`
  prints nothing today, at the tip at least one line;
  `cargo test -p colcheia-voice-activity --no-default-features -- --list`
  output contains `the_default_device_probabilities_are_recorded_cpu` and
  `the_detector_is_the_same_on_a_device_configured_for_f16_cpu` at the tip
  (absent on `main`).

## 4. The fused-cell parity per cube runtime — host

- [ ] Replace the single-runtime fused parity test in
  `crates/colcheia-voice-activity/src/recurrent.rs` with one test per
  compiled-in cube runtime (cube CPU, accelerator) through the macro; the
  candidate calls the fused step directly and must succeed — a decline is a
  failure, not a fallback to the portable expression — on the same constructed
  inputs within the stated bound. The portable recurrence parity test stays.
  Clears the unbuilt marker of the fused-cell scenario of "Parity is proven on
  every compiled-in runtime by the same oracle". Gate:
  `git grep -n -F 'runtime_tests!' main -- crates/colcheia-voice-activity/src/recurrent.rs`
  prints nothing today, at the tip at least one line;
  `cargo test -p colcheia-voice-activity --no-default-features -- --list`
  output contains `the_fused_cell_matches_burn_s_step_within_bound_cpu` at the
  tip (absent on `main`).

## 5. Remove the interim test arrangement — host

- [ ] Remove the interim test-only feature the accelerator rename introduces
  (`device-tests` as the rename leaves it), every `required-features` gate on a
  test target, and the feature's cfg uses in test code; the declared
  dev-dependency runtimes replace it. The commit names what was removed.
  Clears the unbuilt marker of "The interim test feature is removed". Gate:
  `git grep -n -F 'device-tests' HEAD -- crates/colcheia-voice-activity/`
  prints nothing at the tip;
  `git grep -n -F 'required-features' HEAD -- crates/colcheia-voice-activity/Cargo.toml`
  prints nothing at the tip;
  `cargo test -p colcheia-voice-activity --no-default-features -- --list`
  output contains `the_batched_detector_reproduces_the_per_frame_framing_rocm`
  at the tip (on `main` the accelerator test is not listed, so the gate fails).

## 6. The detector crate's README — docs

- [ ] Add `crates/colcheia-voice-activity/README.md`: how to run the suite
  (plain `cargo test`, `--nocapture` to see the skip lines,
  `--no-default-features`), the declared runtimes and the one manifest line
  that changes them, the skip-and-require rule
  (`COLCHEIA_REQUIRE_ACCELERATOR=1`), the fixture variables, the boundary
  between the suite's bounded device use and the measurements' discipline, and
  the engine follow-up `engine-test-backends` named. Clears no unbuilt-proof
  marker (documentation). Gate:
  `git grep -n -F 'COLCHEIA_REQUIRE_ACCELERATOR' main -- crates/colcheia-voice-activity/README.md`
  prints nothing today (the file is absent on `main`), at the tip at least one
  line;
  `git grep -n -F 'engine-test-backends' main -- crates/colcheia-voice-activity/README.md`
  prints nothing today, at the tip at least one line.

## 7. The suite's device run and its record — DEVICE

- [ ] Run the suite on the device under `COLCHEIA_REQUIRE_ACCELERATOR=1` (the
  accelerator tests run on the accelerator runtime; the fused parity holds),
  and in a CPU-only build environment with no device (the per-test
  `skipped: <runtime> device absent` lines, and the require-flag failures).
  Write `crates/colcheia-voice-activity/results/test-backends.md`: the
  per-runtime test counts and outcomes, the skip and require behavior observed
  in both environments, the device named beside the device run, the date, and
  the statement that no model was unloaded and no live container touched. A
  test record, not a timing figure; the suite's device use is bounded by the
  suite (the boundary requirement), under the standing authority the cards
  before this change ran under. Clears the unbuilt markers of "The present
  device runs", "The absent device is reported per test", "The require flag
  fails an absent device", "CPU runs without a device", and the device-use
  scenarios of "Test device use is bounded by the suite; measurements keep
  their discipline". Gate (the record's text): the record carries, per
  declared runtime, the test count and outcome; the CPU-only environment's
  `skipped: <runtime> device absent` lines and the require-flag failure; the
  device named beside the device run; and the no-model-unloaded /
  no-live-container-touched statement. Absent on `main` today.

## 8. Close-out: the gates and the archive — store

- [ ] Run `bash scripts/openspec-validate.sh` (the whole store, `openspec:
  OK`) and `uvx --from pre-commit pre-commit run --all-files`; sweep the
  change's deltas for any remaining unbuilt-proof marker and clear it only
  when its proof is built; then archive through the CLI
  (`openspec archive test-backends --yes`), never by hand, and run the
  whole-store gate again after the fold. Re-point any proof line the fold
  moves. Gate: `bash scripts/openspec-validate.sh` prints `openspec: OK`;
  `git grep -n -F '(planned; not built)' HEAD -- openspec/changes/test-backends/specs/`
  prints nothing at the tip; the archive prints its own
  `Change 'test-backends' archived as …` line. On `main` today the change is
  not archived, so the gate fails.
