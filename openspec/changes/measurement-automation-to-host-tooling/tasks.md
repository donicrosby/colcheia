# Tasks

Each item is one independently verifiable concern, ending in a `Gate:` that is a
host command failing on the base today and passing once the item is done (run it
at your tip with `HEAD` in the base's place), or the text a record must carry for
a device item — a device run is never itself a gate. The destination of every
move is the colcheia skill's own `scripts/measure/` directory, outside every
repository; its literal path on the machine is the skill's own and is never
written into this repository. No item adds a script to the repository. No item
that moves, removes or edits a repository path runs before the long-form
performance change's remaining stages have landed on `main` — the order the
design's "The order against the long-form performance change" section states.

## 1. The measurement automation leaves the repository

- [ ] 1.1 Move the six measurement scripts to the colcheia skill's
  `scripts/measure/` directory byte for byte and remove them from
  `crates/colcheia-whisper/scripts/`:
  `run_rtf_measurement.py`, `rtf_baseline.py`, `pretune.py`, `ready_probe.py`,
  `rocm_userspace.py`, `whisper_memory_probe.py`. Copy each file, prove the bytes
  are the same, then remove it from the tree; change nothing of its content.
  Record each file in that directory's README provenance table — its name, its
  byte count and its sha256, taken in the repository before the move and in
  `scripts/measure/` after.
  Gate: for each file, `sha256sum` of the `scripts/measure/` copy equals
  `git show <base>:crates/colcheia-whisper/scripts/<name> | sha256sum`;
  `git cat-file -e HEAD:crates/colcheia-whisper/scripts/<name>` exits nonzero;
  the file exists in `scripts/measure/` and its README row carries that sha256
  and byte count.
- [ ] 1.2 Move the host test modules that load the leaving scripts to the colcheia
  skill's `scripts/measure/` directory byte for byte and remove them from
  `crates/colcheia-whisper/scripts/tests/`. The rule: a test module under that
  directory leaves with the scripts it loads — by import or by path — and stays
  otherwise. Derive the list at your base with
  `grep -lE 'run_rtf_measurement|rtf_baseline|pretune|ready_probe|whisper_memory_probe|rocm_userspace' crates/colcheia-whisper/scripts/tests/test_*.py`;
  at main `93c0b8a` it names `test_build_facts.py`, `test_host_restoration.py`,
  `test_long_form_line.py`, `test_memory_probe_watchdog.py`,
  `test_quiet_window_gate.py`, `test_run_raw_file.py`, `test_service_failure.py`
  and part of `test_decode_identity.py` (item 2.1). A
  module added after that base is covered by the rule, not by this list. Record
  each moved module in the destination README's provenance table as item 1.1 does.
  Gate: for each whole module the command names, the `scripts/measure/`
  `sha256sum` equals `git show <base>:<path> | sha256sum`;
  `git cat-file -e HEAD:<path>` exits nonzero; the file exists in
  `scripts/measure/` with its README row; the modules the command does not name
  are still in the tree.

## 2. The staying decode-identity module is split

- [ ] 2.1 Edit `crates/colcheia-whisper/scripts/tests/test_decode_identity.py`:
  remove the thirty-five tests that call the runner or load the baseline service
  and the helpers only they use (the baseline loader, the fakes, the owed-key
  assertion), keep the seven tests named in the design (the shared voice-text
  rule and the committed candidate samples), drop the runner and baseline imports
  and adjust the module teardown to the modules it still loads. The thirty-five,
  by name at main `93c0b8a`:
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
  prints nothing.

## 3. The repository's documents name the automation by role and home

- [ ] 3.1 Rewrite the crate README's measurement sections so they name the
  automation by role and its home in the measurement host's own tooling and mount
  the tooling: the pre-tune section, the encoder-line runner invocation, the
  ready-probe paragraph and command, and the smoke-test command's memory-probe
  line. Keep what a person runs on their own system (the binaries, the build
  commands, the generators). Re-derive the host-suite count from the discovery
  run at the tip: the base states 169 and collects 169, and the split removes
  tests from the suite. Gate:
  `grep -nE 'run_rtf_measurement|rtf_baseline|pretune\.py|ready_probe|whisper_memory_probe|rocm_userspace' crates/colcheia-whisper/README.md`
  prints no repository path of a leaving script (the automation is named by role
  and home); the README's stated host-suite count equals the discovery run's
  collected count; the device commands mount the tooling and run the memory probe
  from it.
- [ ] 3.2 Update the device-test comments in
  `crates/colcheia-whisper/tests/attention_counts_memo.rs` and
  `tests/layernorm_direct.rs` and `scripts/tests/README.md` to name the memory
  probe and the ready probe by role and home and to mount the tooling; comment and
  document text only, no test behaviour changes. Gate:
  `grep -nF 'scripts/whisper_memory_probe.py' crates/colcheia-whisper/tests/attention_counts_memo.rs crates/colcheia-whisper/tests/layernorm_direct.rs`
  and `grep -nF 'scripts/ready_probe.py' crates/colcheia-whisper/scripts/tests/README.md`
  print nothing; `cargo fmt --check --all` passes.

## 4. The moved automation still measures (device)

- [ ] 4.1 One device session driven by the moved automation from its new home, on
  a committed fixture, under the measurement discipline: one device container on
  the accelerator at a time, the host's memory guard recording its peaks, the
  co-tenant snapshot before every repetition, the quiet window, both images by
  digest and both userspace versions, nothing live touched; the device window is
  cleared before the run starts and the run is announced as it starts. It runs
  after the long-form performance change's remaining stages have landed, never
  while this change is under review. Append a dated section to
  `crates/colcheia-whisper/results/rtf.md` in the shape the runner writes today.
  Gate (the record's text, not a run): the section carries the protocol, both
  arms' versions, the co-tenant snapshots per repetition, the memory peaks and the
  min and median; the run's raw per-repetition evidence sits in its own
  run-id-named file under `results/raw/rtf-host/` and a timing summary JSON beside
  it; `git diff --numstat <base>..HEAD -- crates/colcheia-whisper/results/rtf.md`
  shows zero deletions (the record is appended, never written over).

## 5. Close-out

- [ ] 5.1 Run the store gate and the commit-time checks, then archive after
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
  `git grep -n -F 'crates/colcheia-whisper/scripts/' HEAD -- openspec/specs`
  prints nothing.
