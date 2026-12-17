# Design: bench-harness

Facts first, then the decisions. Every external-behaviour claim is marked
VERIFIED (source named, read at a version) or ASSUMED (needs a run to confirm).
Requirement and scenario blocks live in the delta, not here.

## Facts read at the current tree

- There is no `benches/` directory and no benchmark harness dependency in the
  workspace. Timing is hand-written in `crates/colcheia-whisper/src/bin/rtf.rs`
  (the `whisper-rtf` binary): `time_one_forward` brackets one forward with a
  leading sync, `Instant::now()`, the forward, a trailing sync, then reads the
  elapsed; `time_forward` runs ten warm-ups and five timed repetitions;
  `Statistic::from_values` reduces a column to its minimum and median.
  VERIFIED: `src/bin/rtf.rs` at the current `main` (the `sync`, `time_one_forward`,
  `time_forward`, `summarize_columns` functions).
- The serve mode is a host-driven protocol: the runner sends `warmup`,
  `measure`, `breakdown`, `stop` commands as JSON lines and reads one reply per
  command, so it can interleave the reference arm and take a co-tenant snapshot
  between repetitions. VERIFIED: `src/bin/rtf.rs` `serve` at the current `main`;
  the archived measurement-automation-to-host-tooling design.
- The device synchronization is `cubecl::future::block_on(client.sync())` where
  `client` is the CubeCL client of the burn device (`burn::cubecl`). VERIFIED:
  `src/bin/rtf.rs` `sync` at the current `main`, compiled against the pinned
  burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`.
- The measurement tooling (runner, container recipe, memory watchdog, baseline
  service) lives outside the repository. VERIFIED: the archived
  measurement-automation-to-host-tooling change.
- The repository's benchmark floor: at least five repetitions after one
  warm-up, min and median, the ratio against a baseline measured in the same
  session, co-tenant state with every number. VERIFIED: `AGENTS.md`, Benchmarks.
- The timing binary fixes its backend to ROCm: it builds `Device::rocm(0)` and
  `CubeDevice::rocm(0)` and selects no other runtime (VERIFIED,
  `crates/colcheia-whisper/src/bin/rtf.rs`). There is no backend selector today.
- The GPU runtimes resolve their libraries at run time, so they compile without
  their SDKs. HIP: `cubecl-hip-sys 7.14.6085002` `src/dynamic.rs` loads the HIP
  library with `libloading`, gates on `is_available()` and reads `ROCM_PATH` /
  `HIP_PATH`; `cubecl-hip/src/runtime.rs:69` refuses an unavailable runtime with
  "install ROCm or set ROCM_PATH/HIP_PATH" and its `device_count()` enumerates
  devices (VERIFIED, cubecl `1f933c32852973c052e2eac3ae08eb62235aa725` and its
  pinned `cubecl-hip-sys`). CUDA: `cudarc 0.19.6` is pulled with
  `fallback-dynamic-loading`, so the CUDA runtime compiles without the CUDA SDK
  and resolves `libcuda` at run time (VERIFIED, cubecl `Cargo.toml` at the same
  pin). The CPU runtime needs no SDK and is always available.
- The device constructors at the burn pin: `Device::cpu()`, `Device::rocm(index)`
  (the HIP runtime), `Device::cuda(index)`, `Device::wgpu(kind)`,
  `Device::metal()`, `Device::vulkan(kind)`, each behind its runtime feature
  (VERIFIED, `crates/burn-tensor/src/device.rs` at burn
  `b4c723732f2819c5952df1a54b9f587b6a3e477a`).

## The backend is one environment variable

The benchmark's backend is selected by `COLCHEIA_BACKEND`, the same variable the
integration-test change (`test-backends`) reads — one name and one contract used
by both changes. The value is a runtime name, and the variable alone selects at
run time.

- Unset or empty selects the CPU runtime: it needs no SDK and is present on every
  machine, so it is the default.
- The build compiles the CPU, HIP and CUDA runtimes unconditionally. Because both
  GPU runtimes resolve their libraries at run time (the facts above), no SDK is
  needed to compile them and no developer sets a build flag to run on CPU, HIP or
  CUDA. The known runtime names are `cpu`, `hip` and `cuda`; `hip` maps to
  `Device::rocm`. The burn pin also has constructors for wgpu, metal and vulkan —
  a build that compiles those runtimes knows those names too; the known set is
  whatever the build compiles.
- A named runtime that is present runs the benchmark on it, and the run records
  the selected runtime beside every figure.
- Three loud failure cases, none of which skips or falls back to CPU:
  1. A value that is not a known runtime name fails with one message listing the
     known names.
  2. A known runtime whose driver or library cannot be loaded fails naming the
     runtime and what to install or which path variable to set (`ROCM_PATH` /
     `HIP_PATH` for HIP, the CUDA driver for CUDA).
  3. A known runtime whose driver loads but whose device is absent fails naming
     the runtime and the absence.
- Only an unset or empty variable selects CPU. A named runtime is required by
  name; the earlier `COLCHEIA_REQUIRE_ACCELERATOR` flag is replaced by naming the
  runtime.

The harness names no backend and matches on no runtime: it reads the selector,
builds the selected device and syncs through the runtime-agnostic barrier. The
developer flow is `cargo bench` (or `cargo test`) and the variable — no
`--features` step for the runtimes that load their libraries at run time. The
repository's test instructions show that flow.

## The harness: criterion, pinned

Chosen: **criterion 0.8.2** (published 2026-02-04; MSRV 1.86; Apache-2.0 OR
MIT). VERIFIED against the crate's own documentation at that version:
`docs.rs/criterion/0.8.2` (the `Bencher` and `Criterion` structs) and the
criterion book's Analysis Process page; the release date and MSRV from
crates.io.

It meets every criterion this change requires:

- **Custom per-repetition timing loop with host-side hooks.**
  `Bencher::iter_custom(routine: FnMut(u64) -> Duration)` runs a loop the
  caller writes and returns the measured duration itself. The documentation
  names the intended use: "do the iteration and measurement yourself (eg.
  passing the iteration count to a separate process)". That is exactly the
  host-driven protocol: the custom loop times each device forward between
  syncs and, between repetitions, hands control to the runner for the
  co-tenant snapshot and the reference interleave. VERIFIED:
  `docs.rs/criterion/0.8.2/criterion/struct.Bencher.html`, `iter_custom`.
- **Statistics beyond min and median.** The analysis phase reports the median
  and median absolute deviation, classifies outliers with a modified Tukey
  method (mild and severe fences), and builds bootstrap confidence intervals
  around the mean and median estimates. VERIFIED: criterion book, Analysis
  Process (Outlier Classification, Linear Regression); `Criterion::nresamples`,
  `confidence_level`, `significance_level` at 0.8.2.
- **Baseline comparison with a threshold.** `save_baseline` / `retain_baseline`
  name a saved baseline; the comparison phase runs a bootstrap T-test against
  it and reports the change with a confidence interval; `noise_threshold`
  (default 0.01, i.e. 1%) ignores changes smaller than the threshold. VERIFIED:
  `docs.rs/criterion/0.8.2/criterion/struct.Criterion.html` and the book's
  Comparison section.
- **Slow benches with bounded measurement time.** `sample_size` (must be at
  least 10), `warm_up_time` and `measurement_time` bound the session. VERIFIED:
  the `Criterion` struct at 0.8.2. The exact sample/iteration schedule for a
  seconds-per-repetition device forward is ASSUMED and settled by the
  custom-loop task (see Open items).
- **Stable Rust, no nightly.** VERIFIED: the crate documentation states
  "Stable-compatible: Benchmark your code without installing nightly Rust".

Rejected:

- **divan 0.1.21** (published 2025-04-10; MSRV 1.80). VERIFIED against
  `docs.rs/divan/0.1.21` and the crate README: it reports fastest, slowest,
  median and mean per benchmark, with samples and iterations. It has no median
  absolute deviation, no outlier classification, no bootstrap confidence
  intervals, and no saved-baseline regression comparison with a noise
  threshold. Those are the statistics and the number-validation facility this
  change requires, so divan is rejected despite its simpler sample model.
- **The standard `#[bench]` harness.** It lives in the nightly-only `test`
  crate; the repository builds on stable, so it is rejected.
- **Keeping the hand-written loop.** It has no outlier, confidence-interval or
  baseline machinery; this change replaces it.

## The protocol on the harness: what is native, what stays ours

The harness provides natively: the warm-up phase (`warm_up_time`), the sample
count (`sample_size`, at least 10), the measurement-time bound
(`measurement_time`), and the statistics (median, MAD, outlier classification,
bootstrap confidence intervals). The store requirement that fixes ten
warm-ups, five repetitions and a hand-written min/median is therefore restated
on the harness: the warm-up and sample count become the harness's configured
values (the sample count of at least 10 exceeds the five-repetition floor),
and the reported statistic becomes the harness's distribution statistics. The
minimum and median remain in the record, derived from the harness's samples,
so the repository floor still holds; they are not a second, duplicate
reduction.

What stays ours, implemented by the runner and the custom loop rather than by
the harness: the interleaved arms, the per-repetition co-tenant snapshot, the
quiet window before the first repetition, the memory watchdog, and the
instrumented breakdown pass. These requirements are kept unchanged. The
interleave and the snapshot are preserved by the custom loop handing control
to the runner between repetitions; the harness's own loop scaffolding and the
handshake sit outside the timed region.

The breakdown pass stays a separate instrumented pass: it is not placed under
the harness's statistical comparison, because its instrumentation overhead is
the thing the breakdown requirement bounds, not a figure to compare against a
baseline.

## Timing a device

The timed region ends with the device synchronization, so the clock stops only
after the device has finished. The synchronization is
`burn::cubecl::client::Client::sync()`, resolved with
`burn::cubecl::future::block_on`. VERIFIED: `src/bin/rtf.rs` `sync` at the
current `main`, compiled against the pinned burn
`b4c723732f2819c5952df1a54b9f587b6a3e477a`. A read that forces completion
would also work, but the device-wide sync is what the current instrument uses
and is the cheaper of the two; it is kept.

The barrier is runtime-agnostic and dispatches to the selected runtime's own
synchronize, so the harness needs no runtime match: CUDA `cuStreamSynchronize`
(`cubecl-cuda/src/compute/server.rs`, `fn sync`), HIP `hipStreamSynchronize`
(`cubecl-hip/src/compute/server.rs`, `fn sync`), the CPU runtime draining its
thread pool (`cubecl-cpu/src/compute/server.rs`, `fn sync`), wgpu awaiting its
submitted work (`cubecl-wgpu/src/compute/stream.rs`, `fn sync`). VERIFIED at cubecl
`1f933c32852973c052e2eac3ae08eb62235aa725`; burn exposes the same barrier as
`Backend::sync(device)` (`burn-backend` `backend/base.rs`, implemented in
`burn-cubecl/src/backend.rs`). The synchronization a timed region's end needs is
therefore the one the selected runtime requires, reached through the one
barrier.

The benchmark records the selected runtime in its output beside every figure,
so a figure always names the backend that produced it.

The leading sync (draining prior work) and the co-tenant snapshot sit before
the clock starts, outside the timed region. The trailing sync sits inside the
timed region, immediately before the clock stops, so the figure is the device's
elapsed time and not the host's enqueue time. The harness's own overhead — its
loop scaffolding and the host handshake — is kept out of the figure by
bracketing only the forward plus the trailing sync with the clock, and doing
the handshake between repetitions.

## Validating numbers

A measured figure is validated against a saved baseline through the harness's
baseline facility. The runner saves a baseline with `--save-baseline <name>`
and compares a later run against it with `--baseline <name>`; the comparison
reports the estimated change with a confidence interval and a verdict
(regressed / improved / unchanged within noise). The threshold is the
harness's `noise_threshold`, configured to a stated value (the default is 1%);
a change inside the threshold is reported as noise, not a regression. The
significance level is the harness's default unless the record states another.

A validation run prints the harness's comparison and records it. The record
cites the harness's output file as the committed summary: the runner copies the
harness's per-benchmark estimates file into the evidence directory, and the
record's figures are pasted from that file, never typed. The exact output-file
path and schema are ASSUMED and pinned by the statistics task (see Open items).

A baseline is saved on one runtime and compared only against a run on the same
runtime. The baseline records the runtime it was saved on; before a comparison
the run's selected runtime is checked against it, and a mismatch refuses with a
message naming both runtimes — never a cross-runtime ratio. A ratio across
runtimes compares two different backends' work and is not a measurement of the
change.

## The runner's call site

The host runner invokes `cargo bench` in the candidate container instead of
the one-off binary. The exact command is:

```
cargo bench --bench rtf --no-default-features -- --save-baseline <name>
```

for a baseline-saving run, and `--baseline <name>` in place of
`--save-baseline <name>` for a validation run. `--no-default-features` keeps
the autotune-off build the device discipline requires; the checkpoint and
golden inputs reach the bench target through the same environment the current
binary reads. The harness's own flags follow `--`.

The runner passes `COLCHEIA_BACKEND` into the container so the bench selects the
runtime the session intends, and records the selected runtime in the session
summary beside the co-tenant state. Unset selects CPU, the same default the
tests use.

This call-site change belongs to the measurement tooling outside the
repository and is named here as the tooling's to make on landing. The runner
still owns the container lifecycle, the memory watchdog, the co-tenant
snapshots, the quiet window and the candidate/reference interleave; the bench
target's custom loop hands control back to the runner between repetitions so
those stay intact.

## The one-off binaries go

A replacement removes what it replaces. The `whisper-rtf` binary is removed in
this change, once every line it times (encoder, decoder, long-form) is on the
harness; its removal commit names what was removed. The `whisper-conform`
binary is a correctness instrument, not a timing instrument, and stays.

## Comparability

Figures from the harness are not comparable with the hand-written binary's
figures: the timing loop, the sample schedule and the statistics differ. The
re-baseline rule is that a baseline and its candidate are measured in one
session on the harness, on the same GPU, so the ratio stays same-session. The
record marks the method beside every figure from the harness on (the harness
name and version and the `cargo bench` invocation), so a reader can tell a
harness figure from a hand-written one. The record's current lines are
re-baselined on the harness in one device session before the hand-written
figures are retired.

## Spec discipline

Every burn or harness API claim in the delta is marked VERIFIED (file at the
pinned version) or ASSUMED. Requirements describe behaviour with a scenario
each; proof lines carry the `(planned; not built)` marker the implementation
items clear. The instrument references on the decoder and long-form lines are
repointed from the removed binary to the bench target in the same delta.

## Discarded alternatives

- Running the harness autonomously per arm and retiring the interleave: the
  interleave cancels drift between the arms, and the harness's statistics do
  not replace that; the interleave stays ours.
- Feeding externally collected samples into the harness for analysis: the
  harness's public API is built around its own bencher, so the custom loop is
  the supported route.
- Moving the measurement tooling back into the repository: the archived
  measurement-automation change placed it outside, and this change keeps it
  there.
- Per-runtime build features plus a two-step flow (`--features <runtime>` then
  the variable): at the pins both GPU runtimes load their libraries at run time,
  so they compile without their SDKs and no build flag is needed; the variable
  alone selects. A feature step would ask every developer to rebuild to change
  backend and would re-introduce the "not compiled in" case the run-time
  selector removes.
- A silent CPU fallback when a named runtime is unavailable: a named runtime is
  required by name, and a fallback would report a CPU figure under a GPU name.
  The three failure cases are loud.

## Open items (ASSUMED, settled by the implementation)

- The exact sample/iteration schedule for a seconds-per-repetition device
  forward. The harness scales iterations per sample to meet the measurement
  time; for a slow device forward the schedule must be bounded by the
  configured sample size and measurement time so the session stays within its
  cap. ASSUMED; the custom-loop task verifies it on the host and bounds it.
- The exact host-handshake mapping onto the custom loop: how the per-repetition
  snapshot and the reference interleave are coordinated inside the loop, and
  how the warm-up phase is distinguished from the measurement phase for the
  runner. ASSUMED; the custom-loop task settles it.
- The exact output-file path and schema the record cites as the committed
  summary. ASSUMED; the statistics task pins it.
