# Tasks

Each item is one independently verifiable concern, ending in a `Gate:` that is a
host command failing on the base today and passing once the item is done (run it
at your tip with `HEAD` in the base's place), or the text a record must carry for
a device item — a device run is never itself a gate. The destination of every
move is the colcheia skill's own `scripts/measure/` directory, outside every
repository; its literal path on the machine is the skill's own and is never
written into this repository. No item adds a script to the repository. The
host half — items 1.1, 1.2, 2.1, 3.1, 4.1 and 4.2, each gated by a host command
and touching no device — lands while the long-form performance change's
remaining measurement stages are suspended: the condition is that the
long-form change's `tasks.md` on `main` carries its device stages unticked, a
suspension the design records with its date and what hung. No item that moves,
removes or edits a repository path runs while those stages are pending and able
to run. The device item (5.1) and the close-out (6.1) keep their order — the
device session after the long-form change's remaining stages have landed, so it
does not race them on the one accelerator, and the archive after the long-form
change's, so its added requirements are in the store first — the order the
design's "The order against the long-form performance change" section states.

## 1. The measurement automation leaves the repository

- [x] 1.1 Move the six measurement scripts to the colcheia skill's
  `scripts/measure/rtf/` directory byte for byte and remove them from
  `crates/colcheia-whisper/scripts/`:
  `run_rtf_measurement.py`, `rtf_baseline.py`, `pretune.py`, `ready_probe.py`,
  `rocm_userspace.py`, `whisper_memory_probe.py`. Copy each file, prove the bytes
  are the same, then remove it from the tree; change nothing of its content. The
  six sit flat in `scripts/measure/rtf/`, the test modules in `scripts/measure/rtf/tests/`
  (item 1.2), apart from the directory's two one-time scripts, which are not touched.
  Record each file in the destination README's provenance table — its name, its
  byte count and its sha256, taken in the repository before the move and in
  `scripts/measure/rtf/` after.
  Gate: for each file, `sha256sum` of the `scripts/measure/rtf/` copy equals
  `git show <base>:crates/colcheia-whisper/scripts/<name> | sha256sum`;
  `git cat-file -e HEAD:crates/colcheia-whisper/scripts/<name>` exits nonzero;
  the file exists in `scripts/measure/rtf/` and its README row carries that sha256
  and byte count.
- [x] 1.2 Move the host test modules that load the leaving scripts to the colcheia
  skill's `scripts/measure/rtf/tests/` directory byte for byte and remove them from
  `crates/colcheia-whisper/scripts/tests/`. The rule: a test module under that
  directory leaves with the scripts it loads — by import or by path — and stays
  otherwise. Derive the list at your base with
  `grep -lE 'run_rtf_measurement|rtf_baseline|pretune|ready_probe|whisper_memory_probe|rocm_userspace' crates/colcheia-whisper/scripts/tests/test_*.py`;
  at main `93c0b8a` it names `test_build_facts.py`, `test_host_restoration.py`,
  `test_long_form_line.py`, `test_memory_probe_watchdog.py`,
  `test_quiet_window_gate.py`, `test_run_raw_file.py`, `test_service_failure.py`
  and part of `test_decode_identity.py` (item 2.1). A
  module added after that base is covered by the rule, not by this list. The moved
  modules sit in `scripts/measure/rtf/tests/`, beside the scripts' directory; the
  split's leaving tests (item 2.1) land there too. Record
  each moved module in the destination README's provenance table as item 1.1 does.
  Gate: for each whole module the command names, the `scripts/measure/rtf/tests/`
  `sha256sum` equals `git show <base>:<path> | sha256sum`;
  `git cat-file -e HEAD:<path>` exits nonzero; the file exists in
  `scripts/measure/rtf/tests/` with its README row; the modules the command does not
  name are still in the tree.

## 2. The staying decode-identity module is split

- [x] 2.1 Split `crates/colcheia-whisper/scripts/tests/test_decode_identity.py`:
  the thirty-five tests that call the runner or load the baseline service, and the
  helpers only they use (the baseline loader, the fakes, the owed-key assertion),
  leave with the automation — copied as they stand, with the runner and baseline
  imports and the anchoring they use, into
  `scripts/measure/rtf/tests/test_decode_identity.py` at the destination, their test
  bodies proven byte-identical to the base's, then removed from the staying module.
  Keep the seven tests named in the design (the shared voice-text rule and the
  committed candidate samples), drop the runner and baseline imports and adjust the
  module teardown to the modules it still loads. The destination module is recorded
  in the README's provenance table like a moved module, its row naming the base
  commit's `test_decode_identity.py` as its source; the adaptation (item 3.1) refits
  its anchoring. The thirty-five, by name at main `93c0b8a`:
  `CoverageRuleTests.test_decode_word_agreement_is_the_shared_function`;
  `DecodeSampleTests.test_candidate_reply_file_produces_timing_sample`,
  `test_candidate_last_token_id_tracks_ids_with_eos_without_eos_and_empty`,
  `test_baseline_last_token_id_tracks_ids_with_eos_without_eos_and_empty`;
  `CandidateSampleReaderTests.test_candidate_diagnostic_feeds_the_first_difference_read`;
  `TokenIdentityTests.test_candidate_eos_tail_is_removed_from_transcription`,
  `test_middle_difference_reports_index_and_both_ids`,
  `test_first_token_difference_is_reported`,
  `test_proper_prefix_is_not_identical_and_has_no_difference_index`,
  `test_equal_transcription_at_cap_keeps_both_stop_reasons`,
  `test_generated_only_baseline_layout_is_returned_verbatim`,
  `test_prompt_led_baseline_layout_is_refused_with_first_eight_ids`,
  `test_start_token_only_baseline_layout_is_refused`,
  `test_effective_baseline_bound_uses_prompt_length`,
  `test_token_identity_keeps_stop_reasons_and_strips_only_candidate_eos`;
  `FixtureAndProtocolTests.test_fixture_paths_cover_default_and_both_voice_fixtures`,
  `test_suppression_hash_mismatch_refuses_and_names_hashes`,
  `test_fixture_name_cannot_escape_voice_fixture_root`,
  `test_timed_operation_does_not_request_logits`,
  `test_baseline_stop_is_derived_from_library_bound`,
  `test_baseline_ready_reads_suppressions_from_snapshot_config`,
  `test_baseline_ready_refuses_converted_suppression_drift`,
  `test_first_difference_diagnostic_uses_candidate_leading_pairs`,
  `test_diagnostic_calls_are_distinct_and_follow_timed_samples`,
  `test_runner_import_creates_nothing_and_reads_no_measurement_environment`,
  `test_runner_memory_watchdog_records_large_gtt_without_aborting`,
  `test_runner_memory_watchdog_aborts_over_host_limit`,
  `test_runner_system_memory_fraction_uses_memtotal_less_memavailable`,
  `test_runner_system_memory_read_fails_closed`,
  `test_invalid_runner_memory_fractions_abort`,
  `test_runner_limit_is_fixed_and_ignores_old_limit_environment`;
  `BaselineServeReplyTests.test_encoder_measure_and_not_measured_reach_the_runners_reads`,
  `test_decode_measure_reaches_the_runners_reads`,
  `test_owed_key_assertion_fails_on_a_dropped_field`,
  `test_the_close_path_reaches_the_injected_kill_command_only`.
  The module keeps its justification: it tests the shared voice-text rule and the
  committed samples a person regenerates and runs on their own system. Gate:
  `uvx --with numpy python -m unittest discover -s crates/colcheia-whisper/scripts/tests`
  passes; the seven named tests are present and the thirty-five are gone;
  `grep -nE 'run_rtf_measurement|rtf_baseline' crates/colcheia-whisper/scripts/tests/test_decode_identity.py`
  prints nothing; the destination module holds the thirty-five, their test bodies
  byte-identical to the base's, and its README row is present.

## 3. The moved automation is adapted at its new home

- [x] 3.1 Adapt the moved automation where it then lives, in the colcheia skill's
  `scripts/measure/rtf/` directory, and nowhere else; the repository changes only
  by this item's tick. The move left the files byte for byte with the repository's
  anchors, which do not resolve at the new home (VERIFIED at main `3d5bdaba`): the
  runner's and the pre-tune drive's root is `Path(__file__).resolve().parents[3]`
  (`run_rtf_measurement.py:22`, `pretune.py:62`), the runner mounts that root as
  `/repo` (`run_rtf_measurement.py:725`) and starts the baseline service from
  `/repo/crates/colcheia-whisper/scripts/rtf_baseline.py`
  (`run_rtf_measurement.py:755`), the ready probe puts
  `/repo/crates/colcheia-whisper/scripts` on `sys.path` (`ready_probe.py:32`) and
  reads the baseline module's file for its hash (`ready_probe.py:98`), and every
  moved test module anchors on `parents[2]` for the crate and
  `SCRIPTS = CRATE / "scripts"` for the scripts, importing `import_helpers` from
  the repository's `scripts/tests/`.
  The adaptation makes the repository root and the tooling directory launcher
  variables — `WHISPER_REPO_HOST` (the repository checkout) and
  `WHISPER_TOOLING_HOST` (the `scripts/measure/rtf/` directory) — read fail-closed
  where the `parents[3]` root stood: a session without them refuses before any
  container starts, naming the variable and the reason, and a value that is unset,
  empty, relative, or names no existing directory is refused the same way. This is
  the runner's own fail-closed style — `runtime_settings()` reads its required
  variables by `os.environ[...]` with no default (`run_rtf_measurement.py:51-54`)
  and `require_long_form_environment()` refuses a session before any container when
  one is unset (`run_rtf_measurement.py:229-237`); the pre-tune drive reads its
  variables the same way at module load (`pretune.py:70-73`). The runner mounts the
  tooling directory read-only at `/tooling` and starts the baseline service from
  `/tooling/rtf_baseline.py`; the ready probe finds its companions beside itself
  (`SCRIPTS` becomes its own directory) and reads the repository's golden and shared
  helpers through the repository mount; the memory probe comes from the tooling
  directory. The runner and the pre-tune drive resolve the repository's shared
  helpers (`voice_text`, `golden_voice`) through `WHISPER_REPO_HOST`. The moved test
  modules in `scripts/measure/rtf/tests/` find the scripts beside themselves (their
  own directory's parent) and the repository — its committed samples, coverage
  vectors and `import_helpers.py`, which stays the one copy in the repository's
  `scripts/tests/` — through `WHISPER_REPO_HOST`; no `parents[N]` anchor and no
  literal `/repo/crates/colcheia-whisper/scripts` path remains in the moved files.
  The one documented command that runs the moved suite from the destination is
  written in the destination README:
  `WHISPER_REPO_HOST=<checkout> WHISPER_TOOLING_HOST=<tooling> uvx --with numpy
  python -m unittest discover -s "$WHISPER_TOOLING_HOST/tests"`. The suite passes
  with the count of tests that left with the automation — the base's 169 less the
  staying suite's count after the move.
  Gate: the documented command, run from the destination, prints `OK` with the
  count of tests that left (the base's 169 less the staying suite's count after the
  move); the runner and the pre-tune drive, each
  invoked without `WHISPER_REPO_HOST` and `WHISPER_TOOLING_HOST`, refuse before any
  container starts, naming the variable; over the moved files in the destination,
  `grep -rn 'parents\[' --include='*.py' .` and
  `grep -rn -F '/repo/crates/colcheia-whisper/scripts' --include='*.py' .` print
  nothing. The base-time failure this item removes: with the six scripts and the
  whole leaving modules copied byte for byte from `<base>` into a scratch directory
  in the layout above, the same command fails on the imports this item removes
  (`ModuleNotFoundError: No module named 'import_helpers'`); run it at the base and
  keep the failure.

## 4. The repository's documents name the automation by role and home

- [x] 4.1 Rewrite the crate README's measurement sections so they name the
  automation by role and its home in the measurement host's own tooling and mount
  the tooling: the pre-tune section, the encoder-line runner invocation, the
  ready-probe paragraph and command, and the smoke-test command's memory-probe
  line. The measurement sections mount the tooling by its launcher variable
  (`WHISPER_TOOLING_HOST`) and the repository by its own (`WHISPER_REPO_HOST`), run
  the memory probe and the ready probe from the tooling mount, and give the moved
  suite's command (item 3.1) with its count; no machine path is written into the
  repository. Keep what a person runs on their own system (the binaries, the build
  commands, the generators). Re-derive the host-suite count from the discovery
  run at the tip: the base states 169 and collects 169, and the split removes
  tests from the suite. Gate:
  `grep -nE 'run_rtf_measurement|rtf_baseline|pretune\.py|ready_probe|whisper_memory_probe|rocm_userspace' crates/colcheia-whisper/README.md`
  prints no repository path of a leaving script (the automation is named by role
  and home); the README's stated host-suite count equals the discovery run's
  collected count; the device commands mount the tooling and the repository by
  their launcher variables and run the memory probe and the ready probe from the
  tooling mount; the moved suite's command is given with its count.
- [x] 4.2 Update the device-test comments in
  `crates/colcheia-whisper/tests/attention_counts_memo.rs` and
  `tests/layernorm_direct.rs` and `scripts/tests/README.md` to name the memory
  probe and the ready probe by role and home and to mount the tooling; comment and
  document text only, no test behaviour changes. Gate:
  `grep -nF 'scripts/whisper_memory_probe.py' crates/colcheia-whisper/tests/attention_counts_memo.rs crates/colcheia-whisper/tests/layernorm_direct.rs`
  and `grep -nF 'scripts/ready_probe.py' crates/colcheia-whisper/scripts/tests/README.md`
  print nothing; `cargo fmt --check --all` passes.

## 5. The moved automation still measures (device)

- [x] 5.1 One device session driven by the moved automation from its new home, as
  adapted by item 3.1, on a committed fixture, under the measurement discipline:
  one device container on the accelerator at a time, the host's memory guard
  recording its peaks, the co-tenant snapshot before every repetition, the quiet
  window, both images by digest and both userspace versions, nothing live touched;
  the device window is cleared before the run starts and the run is announced as it
  starts. It runs after the long-form performance change's remaining stages have
  landed, never while this change is under review. Append a dated section to
  `crates/colcheia-whisper/results/rtf.md` in the shape the runner writes today.
  Gate (the record's text, not a run): the section carries the protocol, both
  arms' versions, the co-tenant snapshots per repetition, the memory peaks and the
  min and median; the run's raw per-repetition evidence sits in its own
  run-id-named file under `results/raw/rtf-host/` and a timing summary JSON beside
  it; `git diff --numstat <base>..HEAD -- crates/colcheia-whisper/results/rtf.md`
  shows zero deletions (the record is appended, never written over).

## 6. Close-out

- [ ] 6.1 Run the store gate and the commit-time checks, then archive after
  `long-form-line-performance` archives. Sweep the unbuilt-proof markers this
  change's delta carries: none is added, and the one carried forward (the
  re-measure record in the long-form speed requirement) belongs to the long-form
  change's own stage. Wait for `long-form-line-performance` to be archived,
  rehearse this change's archive on a scratch export of main with that change
  archived first and read the folded store — the three removed requirements gone,
  no repository path of the automation in any proof line, and every watchdog and
  budget hit a recorded field name, a scenario title carried verbatim or a
  measured record's own statement — then archive this change through the CLI (the release
  `scripts/openspec-validate.sh` pins) and re-run the store gate on the archived
  store. Gate: `bash scripts/openspec-validate.sh`
  prints `openspec: OK`; `uvx --from pre-commit pre-commit run --all-files`
  passes; `git ls-tree -d --name-only HEAD openspec/changes/` no longer lists this
  change (it is archived); the store gate prints `openspec: OK` after the archive;
  `git grep -h -o -E 'crates/colcheia-whisper/scripts/[A-Za-z0-9_./-]+' HEAD -- openspec/specs | sort -u | while read p; do git cat-file -e HEAD:"$p" 2>/dev/null || echo "ABSENT $p"; done`
  prints nothing.
