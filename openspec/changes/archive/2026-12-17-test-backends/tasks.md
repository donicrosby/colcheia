# Tasks — test-backends

Each item is one independently verifiable stage, ending in a `Gate:` that is a
host command failing on `main` today and passing once the item is built (run it
at your tip with `HEAD` in `main`' place), or, for a record item, the text the
record must carry. No number is a gate; a device run is never a gate (a device
item's gate is its record's text). Every item clears the unbuilt-proof markers
of the proofs it builds, in its own commit — the parenthesized phrase the
deltas' proof lines carry; the close-out sweeps for it. A test-existence gate,
where used, is `cargo test … -- --list`, which builds and lists the tests without
running them, so no gate touches the device.

The two `voice-activity-detection` MODIFIED blocks are already re-based against
the store as the detector-cost change's archive folded it; they cite the store's
text, carry every scenario word for word, and their device re-measure proof lines
carry the archived figures with no unbuilt marker. The accelerator feature is
named `accel` as the rename leaves it; the interim test feature is removed by
item 5.

## 1. The build-only gate and the shared selector crate — host + build-only container

- [x] Create `crates/colcheia-test-backends` (a workspace member): the selector
  that reads `COLCHEIA_BACKEND` once, resolves unset/empty to the CPU runtime,
  accepts the runtime names the build compiles (`cpu`, `hip`, `cuda`, where
  `hip` maps to the framework's ROCm/HIP device constructor), and fails loudly
  in the three cases — an unknown value with one message listing the known
  names; a named runtime whose driver library cannot load, naming the runtime
  and the remedy (`ROCM_PATH`/`HIP_PATH` for HIP, the CUDA driver for CUDA); a
  named runtime whose device enumeration answers zero devices, naming the
  runtime and the absence. It probes presence before any tensor is created and
  never falls back or skips. The crate names no model and depends on no model
  crate. It enables the CPU, HIP and CUDA runtimes unconditionally (the
  dynamic-loading facts in the design), and the detector dev-depends on it so
  the test build compiles those runtimes in with no `--features` step. Clears
  the unbuilt markers of "Test targets build and run under plain cargo test",
  "One environment variable selects the backend", "Every integration test runs
  on the selected runtime and reports it" (the reported-name mechanism), and the
  three failure-case requirements. Gate:
  `git grep -n -F 'colcheia-test-backends' main -- Cargo.toml` prints nothing
  today (exit 1; the member is absent on `main`), at the tip at least one line.
  The build-only proof, run by the implementer at the tip: in a build-only
  container with no GPU and no ROCm or CUDA installed,
  `cargo check --tests -p colcheia-voice-activity` with CPU, HIP and CUDA
  compiled in and no `--features` exits 0 — on `main` the test build compiles
  none of these runtimes unconditionally (its manifest enables only `flex` by
  default), so the check cannot have them compiled in without a `--features`
  step.

## 2. The framing test on the selected runtime — host

- [x] Migrate the framing body in
  `crates/colcheia-voice-activity/tests/batched_encoder_framing.rs` to take its
  device from the shared selector and report its name with the runtime, one
  body per test, the test name unchanged. Clears the unbuilt marker of the
  framing proof under "Every integration test runs on the selected runtime and
  reports it". Gate:
  `git grep -n -F 'colcheia_test_backends' main -- crates/colcheia-voice-activity/tests/batched_encoder_framing.rs`
  prints nothing today (exit 1), at the tip at least one line.

## 3. The golden bodies on the selected runtime — host

- [x] Migrate the two golden bodies in
  `crates/colcheia-voice-activity/tests/device_default.rs` and
  `tests/device_f16.rs` to take their device from the shared selector, the
  fixtures' oracle unchanged; keep the two binaries, the default-configured one
  sorting before the F16-configured one, the test names unchanged. The F16 body
  configures the selected runtime's device before its first tensor. Tag the
  per-runtime arrays in `tests/support/mod.rs` by runtime so each F16 test
  compares against its own runtime's default arrays. Clears the unbuilt marker
  of "The golden suite runs on the selected runtime with its oracle unchanged".
  Gate:
  `git grep -n -F 'colcheia_test_backends' main -- crates/colcheia-voice-activity/tests/device_default.rs`
  prints nothing today (exit 1), at the tip at least one line.

## 4. The fused parity on the selected runtime — host

- [x] Migrate the fused parity test in `crates/colcheia-voice-activity/src/recurrent.rs` to take its device from the shared selector instead of the feature-cfg pick, one body per test, the test name unchanged, the candidate taking the fused path on a cube runtime. Clears the unbuilt markers of "Parity is proven on the selected runtime by the same oracle". Gate: `git grep -n -F 'colcheia_test_backends' main -- crates/colcheia-voice-activity/src/recurrent.rs` prints nothing today (exit 1), at the tip at least one line.

## 5. Remove the interim device-tests arrangement — host

- [x] Remove the interim test-only `device-tests` feature from
  `crates/colcheia-voice-activity/Cargo.toml` and the feature-cfg device pick
  from the fused parity test, replaced by the shared selector. No test target
  carries `required-features`. Clears the unbuilt marker of "The interim
  test-feature arrangement is removed". Gate:
  `! git grep -q -F 'device-tests' HEAD -- crates/colcheia-voice-activity/Cargo.toml`
  fails on `main` (the feature is present) and passes at the tip (removed);
  `! git grep -q -F 'build with the accel feature to test a cube runtime' HEAD -- crates/colcheia-voice-activity/src/recurrent.rs`
  fails on `main` (the pick's panic arm is present) and passes at the tip (removed).

## 6. The one-step test instructions and the boundary — host

- [x] Write the crate README's test section: set `COLCHEIA_BACKEND` to the
  runtime and run `cargo test`, the CPU default when unset, the three loud
  failure cases, the fixture variables, and the boundary between the suite's
  correctness device use and the measurement-by-harness change's timing
  discipline. Clears the unbuilt markers of "The repository's test instructions
  show the one step" and "The suite's device use is bounded and separate from
  measurement". Gate:
  `git grep -n -F 'COLCHEIA_BACKEND' main -- crates/colcheia-voice-activity/README.md`
  prints nothing today (exit 1; the README is absent on `main`), at the tip at
  least one line.

## 7. The suite's device run and its record — device

- [x] Run the migrated suite on the device under the crate README's documented
  invocation, with the variable naming the measured runtime, and write the
  record: the selected runtime beside the counts, the co-tenant snapshots, the
  watchdog probe, and the parity/golden agreement. A named runtime that is
  absent fails loudly; the record names the runtime it ran on. Clears the
  unbuilt markers of the device proofs under "Every integration test runs on
  the selected runtime and reports it" and "Parity is proven on the selected
  runtime by the same oracle". Gate (record text): the record names the
  selected runtime beside every count, carries the co-tenant snapshots and the
  watchdog probe, and states the parity/golden agreement on that runtime; no
  figure is claimed without its condition. The record is absent on `main`, so
  the gate fails there.

## 8. Close-out: the gates and the archive — store

- [x] Run `bash scripts/openspec-validate.sh` (the whole store, `openspec: OK`)
  and `uvx --from pre-commit pre-commit run --all-files`; sweep the change's
  deltas for any remaining unbuilt-proof marker and clear it only when its
  proof is built; then archive through the CLI
  (`openspec archive test-backends --yes`), never by hand, and run the
  whole-store gate again after the fold. Re-point any proof line the fold
  moves. Gate: `bash scripts/openspec-validate.sh` prints `openspec: OK`;
  `git grep -n -F '(planned; not built)' HEAD -- openspec/changes/test-backends/specs/`
  scoped to `spec.md` prints nothing at the tip; the archive prints its own
  `Change 'test-backends' archived as …` line. On `main` today the change is
  not archived, so the gate fails.
