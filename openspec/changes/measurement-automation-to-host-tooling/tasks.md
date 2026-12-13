# Tasks

Each item is one independently verifiable concern, ending in a `Gate:` that is a
host command failing on the base today and passing once the item is done (run it
at your tip with `HEAD` in the base's place), or the text a record must carry for
a device item — a device run is never itself a gate. The destination of every
move is the colcheia skill's own `scripts/measure/` directory, outside every
repository; its literal path on the machine is the skill's own and is never
written into this repository. No item adds a script to the repository.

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
- [ ] 1.2 Move the six host test modules that exist only to test the automation
  to the destination byte for byte and remove them from
  `crates/colcheia-whisper/scripts/tests/`: `test_build_facts.py`,
  `test_long_form_line.py`, `test_run_raw_file.py`, `test_service_failure.py`,
  `test_host_restoration.py`, `test_quiet_window_gate.py`. Gate: for each, the
  destination `sha256sum` equals `git show <base>:<path> | sha256sum`;
  `git cat-file -e HEAD:<path>` exits nonzero; the file exists at the destination.

## 2. The staying decode-identity module is split

- [ ] 2.1 Edit `crates/colcheia-whisper/scripts/tests/test_decode_identity.py`:
  remove the twenty-nine tests that load the runner or the baseline service and
  the helpers only they use (the baseline loader, the fakes, the owed-key
  assertion), keep the seven tests named in the design (the shared voice-text
  rule and the committed candidate samples), drop the runner and baseline imports
  and adjust the module teardown to the modules it still loads. The module keeps
  its justification: it tests the shared voice-text rule and the committed samples
  a person regenerates and runs on their own system. Gate:
  `uvx --with numpy python -m unittest discover -s crates/colcheia-whisper/scripts/tests`
  passes; the seven named tests are present and the twenty-nine are gone;
  `grep -nE 'run_rtf_measurement|rtf_baseline' crates/colcheia-whisper/scripts/tests/test_decode_identity.py`
  prints nothing.

## 3. The repository's documents name the automation by role and home

- [ ] 3.1 Rewrite the crate README's measurement sections so they name the
  automation by role and its home in the measurement host's own tooling and mount
  the tooling: the pre-tune section, the encoder-line runner invocation, the
  ready-probe paragraph and command, and the smoke-test command's memory-probe
  line. Keep what a person runs on their own system (the binaries, the build
  commands, the generators). Re-derive the host-suite count from the discovery
  run at the tip (the base reads 130 while the suite collects 140). Gate:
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
  the accelerator at a time, the memory watchdog, the co-tenant snapshot before
  every repetition, the quiet window, both images by digest and both userspace
  versions, nothing live touched; the device window is cleared before the run
  starts and the run is announced as it starts. Append a dated section to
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
  change's delta carries (none are added; the carried-forward markers belong to
  the long-form change's own stages). Wait for `long-form-line-performance` to be
  archived, rehearse this change's archive on a scratch export of main with that
  change archived first and read the folded store, then archive this change
  through the CLI (the release `scripts/openspec-validate.sh` pins) and re-run the
  store gate on the archived store. Gate: `bash scripts/openspec-validate.sh`
  prints `openspec: OK`; `uvx --from pre-commit pre-commit run --all-files`
  passes; `git ls-tree -d --name-only HEAD openspec/changes/` no longer lists this
  change (it is archived); the store gate prints `openspec: OK` after the archive.
