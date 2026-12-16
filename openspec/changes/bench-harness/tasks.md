# Tasks: bench-harness

Every item ends in a `Gate:` — a host command that fails on `main` today and
passes once the item is built; run it at your tip with `HEAD` in `main`'s
place. No timing figure is a gate; a record item's gate names the text the
record must carry. A device run is never a gate. Each item clears the
`(planned; not built)` markers of the proofs it builds, in its own commit; the
close-out gates on no marker remaining under `openspec/specs` or
`openspec/changes`. Items are sized under an hour except the device session.

The harness is criterion, pinned in the design; the bench target is
`crates/colcheia-whisper/benches/rtf.rs`. The custom loop keeps the device sync
at the end of the timed region and hands control to the runner between
repetitions for the co-tenant snapshot and the reference interleave.

## 1. Harness dependency and the first bench target

- [ ] 1.1 Add the harness as a dev-dependency at the exact pinned version and a
  `[[bench]]` target with `harness = false`; add the bench target for the
  encoder line that loads the checkpoint and golden input the same way the
  current binary does and times one uninstrumented forward under the harness.
  Files: `crates/colcheia-whisper/Cargo.toml`,
  `crates/colcheia-whisper/benches/rtf.rs`. Clears the harness-choice proof
  marker.
  Gate: `grep -q 'criterion' crates/colcheia-whisper/Cargo.toml && test -f crates/colcheia-whisper/benches/rtf.rs && grep -q 'harness = false' crates/colcheia-whisper/Cargo.toml`

## 2. The custom per-repetition loop with sync and hooks

- [ ] 2.1 Replace the hand-written timing loop with the harness's custom
  per-repetition measurement facility: a leading device sync drains prior work
  outside the clock, the forward runs, a trailing device sync completes before
  the clock stops, and between repetitions the loop hands control to the runner
  for the co-tenant snapshot and the reference interleave. Settle the
  sample/iteration schedule for a seconds-per-repetition forward and bound it
  by the configured sample size and measurement time (design Open items).
  Files: `crates/colcheia-whisper/benches/rtf.rs`. Clears the timing-protocol
  sync and warm-up/sample proof markers.
  Gate: `grep -q 'iter_custom' crates/colcheia-whisper/benches/rtf.rs && grep -q 'sync' crates/colcheia-whisper/benches/rtf.rs`

## 3. Statistics and the record's companion lines

- [ ] 3.1 Report the harness's distribution statistics (median, median absolute
  deviation, outlier classification, bootstrap confidence interval) and carry
  the minimum and median from the harness's samples in the record beside them;
  pin the harness output file the record cites as the committed summary.
  Files: `crates/colcheia-whisper/benches/rtf.rs`,
  `crates/colcheia-whisper/results/rtf.md`. Clears the distribution-statistics
  and raw-evidence proof markers.
  Gate: `grep -Eq 'median absolute deviation|confidence interval' crates/colcheia-whisper/results/rtf.md`

## 4. Baseline comparison for validation

- [ ] 4.1 Wire the harness's baseline facility: save a named baseline and
  compare a later run against it with the configured noise threshold, printing
  the estimated change with a confidence interval and a verdict; the record
  pastes its figures from the harness output file. Files:
  `crates/colcheia-whisper/benches/rtf.rs`,
  `crates/colcheia-whisper/results/rtf.md`. Clears the baseline-validation
  proof marker.
  Gate: `grep -Eq 'save_baseline|retain_baseline|noise_threshold' crates/colcheia-whisper/benches/rtf.rs`

## 5. The other lines moved onto the harness one by one

- [ ] 5.1 Move the decoder line onto the harness: the encoder-plus-decoder wall
  clock, the encoder/decoder split, the launch-count mode, the token-id and
  token-identity fields, the fixture argument and the untimed diagnostic, each
  repointed from the binary to the bench target. Files:
  `crates/colcheia-whisper/benches/rtf.rs`. Clears the decoder-line proof
  markers.
  Gate: `grep -Eq 'decoder' crates/colcheia-whisper/benches/rtf.rs`
- [ ] 5.2 Move the long-form line onto the harness: the whole
  detect-window-transcribe pass, the detector stages, the tokenizer counts, the
  readback counts and the separate instrumented breakdown, each repointed from
  the binary to the bench target. Files:
  `crates/colcheia-whisper/benches/rtf.rs`. Clears the long-form proof markers.
  Gate: `grep -Eq 'long_form|long-form' crates/colcheia-whisper/benches/rtf.rs`

## 6. The one-off timing binary is removed

- [ ] 6.1 Remove the `whisper-rtf` binary and its `[[bin]]` entry once every
  line it times is on the harness; the removal commit names what was removed.
  `whisper-conform` stays. Files: `crates/colcheia-whisper/src/bin/rtf.rs`,
  `crates/colcheia-whisper/Cargo.toml`. Clears the one-off-binary-gone proof
  marker.
  Gate: `test ! -f crates/colcheia-whisper/src/bin/rtf.rs && ! grep -q 'whisper-rtf' crates/colcheia-whisper/Cargo.toml`

## 7. The runner's call-site change (the tooling's, on landing)

- [ ] 7.1 Name the measurement tooling's call-site change outside the
  repository: the runner invokes `cargo bench --bench rtf
  --no-default-features -- --save-baseline <name>` (or `--baseline <name>` for
  validation) in the candidate container instead of the one-off binary, and
  keeps the container, the memory watchdog, the co-tenant snapshots, the quiet
  window and the interleave. Record the exact command and the runner's retained
  responsibilities. Files: `crates/colcheia-whisper/results/rtf.md`.
  Gate: `grep -q 'cargo bench --bench rtf' crates/colcheia-whisper/results/rtf.md`

## 8. Device session re-baselining the record's current lines

- [ ] 8.1 The device session (a dedicated device run, bounded by the device
  discipline): re-baseline
  the record's current lines on the harness in one session on one GPU, baseline
  and candidate interleaved, under the device discipline (autotune off, quiet
  window, memory watchdog, co-tenant state with every number). Mark the method
  beside every harness figure. A device run is never a gate; this item's gate
  names the record text. Files: `crates/colcheia-whisper/results/rtf.md`.
  Clears the re-baseline proof marker.
  Gate: `grep -Eq 'criterion' crates/colcheia-whisper/results/rtf.md`

## 9. Close-out

- [ ] 9.1 Run `bash scripts/openspec-validate.sh` and the commit-time checks
  (`uvx --from pre-commit pre-commit run --all-files`); sweep
  `openspec/specs` and `openspec/changes` for any remaining
  `(planned; not built)` marker scoped to `spec.md` and clear it; then archive
  through the CLI (`openspec archive bench-harness --yes`) once every item
  above is ticked and the implementation has landed.
  Gate: `bash scripts/openspec-validate.sh && ! grep -rn -F '(planned; not built)' --include='spec.md' openspec/specs openspec/changes`
