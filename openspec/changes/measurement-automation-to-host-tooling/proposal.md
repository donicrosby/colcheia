# Proposal

## Why

The repository's rule for scripts is now in force (`AGENTS.md`, "Scripts";
`openspec/config.yaml`, "What never enters a committed file"): a script belongs
in the repository only when a person would run it on their own system to build,
test or regenerate part of it. The automation that measures this engine on the
bench machine is written to drive one machine — it pins a container image by
digest, starts containers through the host's docker socket with device nodes
passed in, reads the host's available memory against a floor written into it,
and names the device's neighbours and a models volume that exists only there.
By the rule it is not repository code, and it leaves. This change is the move it
orders for the measurement automation, with every proof line in the spec store
that names the automation corrected to name it by what it is and where it lives,
and the memory-watchdog requirements removed: a watchdog is the measurement
host's own operational guard, so its rule lives with its tooling and the store
keeps the peaks the records carry.

## What Changes

- The six measurement scripts under `crates/colcheia-whisper/scripts/` move to
  the colcheia skill's own `scripts/measure/rtf/` directory, outside every
  repository, byte for byte:
  the interleaved measurement runner (`run_rtf_measurement.py`), the CTranslate2
  baseline service script (`rtf_baseline.py`), the bounded pre-tune driver
  (`pretune.py`), the CPU-only ready probe (`ready_probe.py`), the
  userspace-version reader (`rocm_userspace.py`) and the external memory probe
  (`whisper_memory_probe.py`). The move changes nothing of their content.
- The host test modules that load that automation move with it. The rule: a test
  module under `crates/colcheia-whisper/scripts/tests/` leaves with the scripts it
  loads — by import or by path — and stays otherwise. At this change's base the
  rule names `test_build_facts.py`, `test_host_restoration.py`,
  `test_long_form_line.py`, `test_memory_probe_watchdog.py`,
  `test_quiet_window_gate.py`, `test_run_raw_file.py`,
  `test_service_failure.py` and, in `test_decode_identity.py`, the tests that call
  the runner or load the baseline service; the tests of the shared voice-text rule
  and of the committed candidate samples stay (named in the design). A module
  added later is covered by the rule, not by that list.
- The moved automation is then adapted at its new home, in the skill's
  `scripts/measure/rtf/` directory and nowhere else: the repository root and the
  tooling directory become fail-closed launcher variables, the baseline service
  and the ready probe start from the tooling mount, and the moved test modules run
  from the destination. The adaptation edits the anchors and the mounts, not what
  is measured; the repository changes only by the tasks' ticks.
- What stays is every script a person would run on their own system: the golden,
  fixture and constant generators, the derivation and key-printing helpers, their
  tests, the shared test loader, the committed samples and coverage vectors, and
  the two commit-time scripts.
- The spec store's proof lines that name a leaving file are corrected, by
  MODIFIED blocks, to name the automation by role and its home in the
  measurement host's own tooling.
- The memory-watchdog requirements leave the store by REMOVED blocks, each with
  its reason and migration: a watchdog is the measurement host's own operational
  guard — it trips only when the memory in use on that host exceeds nine tenths of
  the system's, and everything else it reads it records — so the rule lives where
  the tooling lives. The records keep the peaks they recorded; a scenario that
  records a peak stays, reworded to record only, and a scenario that aborts at a
  budget leaves with its requirement.
- The crate README, the two device-test comments and the host-tests README are
  updated to name the automation by role and home and to mount the tooling; the
  measured records under `results/` are not edited — they say what ran.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `rtf-measurement`: proof lines naming the runner, the baseline service script,
  the pre-tune driver, the ready probe and the service-failure host test now name
  the automation by role and home; the pre-tune requirement's body names the
  driver by role. The two memory-watchdog requirements are removed, and the
  per-call peak record, the co-tenant snapshot's GTT delta, the decoder line's
  peaks and the long-form line's cgroup condition are reworded to record only;
  the pre-tune's memory aborts leave its body, which keeps the wall cap and what
  the session records.
  Includes blocks written from the long-form performance change's delta (see
  Impact for the order).
- `performance-gate`: proof lines naming the runner and the baseline service
  script now name the automation by role and home.
- `conformance-harness`: the device-run requirement's body names the external
  memory probe by role and home, its guarded-runs scenario keeps the peaks it
  recorded, and the probe's budget-abort requirement is removed.
- `long-form-transcription`: the speed requirement's proof line naming the
  runner's factor computation now names the automation by role and home (written
  from the long-form performance change's delta).

## Impact

- Files moved (unchanged bytes): the six scripts and the seven host test modules
  above, and the split's leaving tests as a destination module. Each moved file's
  sha256 in the repository before the move and in the destination after is recorded
  in the destination README's provenance table, beside its name and byte count; the
  adaptation adds each changed file's as-adapted sha256 and date beside the
  as-moved one. Files edited: `crates/colcheia-whisper/README.md`,
  `crates/colcheia-whisper/tests/attention_counts_memo.rs` and
  `tests/layernorm_direct.rs` (comment-only), `scripts/tests/README.md`, and
  `scripts/tests/test_decode_identity.py` (the split). No engine code, no
  numeric path, no fixture and no measured record changes.
- No script is added to the repository; the move removes machine-written
  automation and edits only documents and one test module.
- Order: the long-form performance change (`long-form-line-performance`) modifies
  some of the same requirements and adds others whose proofs name the automation;
  it is not archived at this change's base. This change's MODIFIED blocks for
  those requirements are written from the text that change's delta gives them,
  and this change archives after it. The design names which blocks come from
  that delta and how the fold is rehearsed.
- The long-form change's own documents are its record and are not edited here;
  its remaining stages land before this change's build, its device stages
  driving the automation from its repository paths as they stand on `main`;
  this change's build starts once they have landed, the move being
  byte-identical.

## Non-goals

- No change to what the automation measures or how: the move is byte-identical
  and the protocol (warm-ups, repetitions, interleave, quiet window, decision
  rules) stands. The measurement host's memory guard is unchanged by the move;
  its rule lives with its tooling, not in this repository's requirements.
- No engine code change, no numeric change, no new fixture, no edit to a measured
  record under `results/`.
- No new measurement beyond the one proof session that shows the moved
  automation still measures; that session is a task of this change.
- No edit to the long-form performance change's documents, and no archive of this
  change before that change archives.
- No script written for one machine is committed; the automation lives in the
  colcheia skill's own `scripts/measure/` directory.
