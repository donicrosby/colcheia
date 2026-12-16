# Proposal: bench-harness

## Why

Timing and number validation are hand-written. The `whisper-rtf` binary
(`crates/colcheia-whisper/src/bin/rtf.rs`) brackets each forward with
`Instant::now()` and a device sync, and reduces the repetitions to a minimum
and a median by hand. There is no `benches/` directory and no benchmark
harness dependency anywhere in the workspace. Timing and number validation
should use a benchmark harness under `cargo bench` rather than one-off
binaries: a maintained harness brings a better timing loop and the statistics
and baseline machinery built in, instead of the hand-written reduction.

This change replaces the hand-written timing with a pinned benchmark harness
run under `cargo bench`, keeps the session discipline that makes the figures
trustworthy, and adds baseline comparison so a measured number can be
validated against a saved baseline with a stated threshold.

## What changes

- A benchmark harness is added as a dev-dependency at an exact pinned version
  and a bench target is added under `crates/colcheia-whisper/benches/`. The
  design selects the harness among the maintained options with reasons
  (criterion is chosen; divan and the nightly only standard bench harness are
  rejected).
- The timing loop moves onto the harness's custom per-repetition measurement
  facility. The device synchronization that ends the timed region, the
  per-repetition co-tenant snapshot and the candidate/reference interleave are
  preserved; the snapshot and the interleave sit outside the timed region.
- The reported statistics move from the hand-written minimum and median to the
  harness's distribution statistics (median, median absolute deviation,
  outlier classification, bootstrap confidence intervals). The minimum and
  median remain part of what the record carries, derived from the harness's
  samples, so the repository's measurement floor still holds.
- A measured figure is validated against a saved baseline through the
  harness's baseline facility with a stated threshold; the record cites the
  harness's output file as the committed summary and pastes its figures from
  it.
- The host runner's call site moves from the one-off binary to `cargo bench`
  with the harness's flags. That call-site change belongs to the measurement
  tooling outside the repository and is named here as the tooling's to make on
  landing; the runner keeps the container, the memory watchdog, the co-tenant
  snapshots, the quiet window and the interleave.
- The `whisper-rtf` binary is removed once every line it times is on the
  harness. The `whisper-conform` binary is a correctness instrument, not a
  timing instrument, and is untouched.
- Figures from the harness are not comparable with the hand-written binary's
  figures. The record re-baselines its current lines on the harness in one
  session and marks the method beside every harness figure from then on.

## Non-goals

- `whisper-conform` (`src/bin/conform.rs`) and the conformance harness are not
  touched; correctness scoring is not this change's.
- No code is built, no container is started and no device measurement is taken
  by this change's authoring; it is documents only. The implementation follows
  as stages cut from `tasks.md`.
- The measurement tooling (the runner, the container recipe, the memory
  watchdog, the baseline service) stays outside the repository, where the
  archived measurement-automation change placed it. Nothing here moves it back.
- The harness names no backend. The device discipline, the autotune-off build
  and the same-session baseline rule are unchanged.
- The session-discipline requirements (interleaved arms, per-repetition
  co-tenant snapshot, quiet window, memory watchdog, same-session ratio,
  fixture and token identity, decline counts) are kept, not retired; the
  harness does not replace them.

## Capabilities touched

- `rtf-measurement`: the timing protocol, the reported statistics, the raw
  evidence and record rule, and the instrument references on the decoder and
  long-form lines. New requirements cover the harness choice, the distribution
  statistics, baseline validation and comparability.

## Ordering

This change is written against the current `main`, where the detector-cost
change is still active. It lands active only after that change is archived:
the detector-cost close-out gate requires `openspec/changes/` to hold `archive`
alone, so this change is wired after that archive. The two changes touch
disjoint capabilities (`voice-activity-detection` and `rtf-measurement`), so
there is no shared-spec conflict; the ordering is the close-out gate alone.
