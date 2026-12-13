# Design

## Context

See proposal.md — Why. The rule for scripts is in the repository's rule file and
in `openspec/config.yaml`; this design settles where the measurement automation
lives, what a measurement session mounts once it leaves, which proof lines change
and from what source, and the order against the long-form performance change.
Every inventory fact below was read in this repository at its main head
(`6a09f77`) when this change was authored, and is marked VERIFIED; the claim that
the moved automation still measures is ASSUMED until the proof session runs.

## Goals / Non-Goals

**Goals:**
- Move the machine-written measurement automation out of the repository without
  changing a byte of it, and keep it runnable on the measurement host.
- Correct every spec proof line that names a leaving file so it names the
  automation by what it is and where it lives, changing nothing else.
- Keep the repository's documents true: a person running the crate on their own
  system still finds the generators, the binaries and the host tests they run.

**Non-Goals:**
- No behaviour change to the automation, the engine, the protocol or the records.
- No edit to the long-form performance change's documents.
- No new capability; the four capabilities touched keep their requirements.

## Facts (VERIFIED, read at main `6a09f77`)

- The six scripts and the machine-specific line that marks each:
  `run_rtf_measurement.py` pins its container image by digest (line 25);
  `pretune.py` documents the host group that owns `/dev/kfd` (line 30);
  `whisper_memory_probe.py` names the live model server's resident GTT (line 22);
  `rtf_baseline.py` is started by the runner inside the baseline container;
  `ready_probe.py` runs inside the baseline image against a models volume mounted
  by the README's container command; `rocm_userspace.py` reads the candidate
  image's userspace version for the runner's records.
- Store lines naming each (by `git grep -n -F '<name>' main -- openspec/specs`):
  runner 21 (rtf-measurement 17, performance-gate 4), baseline 12 (rtf-measurement
  9, performance-gate 3), pre-tune 1 (the requirement body), ready probe 1,
  memory probe 1 (conformance-harness body), userspace reader 0.
  `test_service_failure.py` is named by one rtf-measurement proof line.
- The host suite collects 140 tests and passes; the README's stated count is 130,
  stale since the quiet-window build added ten. The README task re-derives it.
- `import_helpers.py` is imported by the staying test modules
  (`test_frontend_rule_derivation.py`, `test_golden_voice.py`) as well as the
  leaving ones, so it stays. The committed samples (`candidate_*.json`,
  `baseline_ready_*.json`) and `coverage_vectors.json` stay: they are committed
  fixtures and evidence, and the automation reads them from the mounted
  repository.
- The destination directory already holds two one-time measurement scripts and a
  README; it is the measurement host's own tooling, outside every repository.
- OpenSpec CLI 2.3.0 (the release `scripts/openspec-validate.sh` pins): a MODIFIED
  block whose header is not yet in the store exits 0 and prints only an
  `ℹ [INFO] … Archive would refuse this delta … not found` line, which the gate
  script's warning pattern does not trip. VERIFIED by a probe on a scratch export.

## Decisions

### Where the automation lives, and what a session mounts

The automation lives in the measurement host's own measurement-tooling
directory, outside every repository. Its literal path is machine-local and never
enters this repository; it is carried by the instructions that drive the move on
the machine. The destination already holds the two one-time scripts.

Today the runner mounts the repository into its containers and starts the
baseline service script and the ready probe from repository paths. After the
move a session mounts two things:

1. the repository, read-only, for the committed inputs the automation reads — the
   golden fixtures, the committed samples and coverage vectors, the tokenizer,
   the configuration records, and the candidate binary built from the crate; and
2. the measurement host's tooling directory, at a launcher-defined mount path,
   from which the automation runs.

The runner starts the baseline service script and the ready probe from the
tooling mount, not from repository paths; the external memory probe is mounted
from the tooling directory into each device container; the pre-tune driver and
the userspace-version reader run from the tooling mount. The mount path is a
launcher variable, so no machine path is written into the repository. The crate
README's device commands and the two device-test comments gain the tooling mount
and run the memory probe from it. This keeps the automation runnable on the
measurement host while the repository holds only what a person runs on their own
system.

### What proves the moved automation still measures

One device session driven by the moved automation, whose record has the shape the
runner writes today: raw per-repetition evidence in its own run-id-named file
under `results/raw/rtf-host/` (git-ignored), a timing summary JSON, and a dated
markdown section appended to `results/rtf.md` carrying the protocol, both arms'
versions, the co-tenant snapshots per repetition, the memory peaks and the min
and median. It is written as a task and run by nobody while this change is
authored; the device window is cleared before it starts and the run is announced.
ASSUMED until that session runs — the move is byte-identical, so the session is
expected to reproduce the runner's record shape, and the task is the proof.

### Which proof lines change, and the scope rule

A requirement is carried in this change's delta when a proof line names a leaving
file. Discovery is `git grep -n -F '<name>' main -- openspec/specs` for each file
in the inventory (the six scripts and the leaving host test modules). Each such
proof line is rewritten to name the automation by role and its home in the
measurement host's own tooling, keeping the function and test names that are the
proof; nothing else in the requirement changes — the header, the SHALL body
(except the two bodies that name a file directly), every scenario title and every
WHEN/THEN bullet are carried verbatim. The delta was generated by targeted
replacement on the source blocks and checked: 65 scenarios, zero WHEN/THEN or
title changes, only the intended proof lines and two body phrases differ.

One requirement beyond the filename grep is carried: "Every reply field the runner
reads is pinned by a contract test". Its reader proof names the host tests under
the crate's `scripts/tests/` directory and its ready-shape proof names the ready
probe's owed-key-set check; the move makes those repository locations false, so
they are corrected in the same delta. Requirements whose proofs name the
automation only by role, with no repository location, are left untouched because
they remain true wherever the automation lives: "The decoder line is assessed
against twice the baseline" (the runner's `decision_rule` field), "The harness's
host tests restore what they replace" (the restoration and import host tests),
"The record's build facts are read from the run, not typed" (the grep gate), and
"The probe aborts a run that breaches its budgets" (the probe).

The two requirement bodies that name a file directly are reworded to name the
automation by role and home: the pre-tune requirement ("The bounded pre-tune
driver", its home stated in the first scenario's proof to keep the body within
the 500-character limit) and the conformance device-run requirement ("the
external memory probe in the measurement host's own tooling").

### The order against the long-form performance change

`long-form-line-performance` is active at this change's base and is not archived.
It MODIFIES two requirements this change also touches and ADDS three whose proofs
name the automation. This change's MODIFIED blocks for those five are written
from the text that change's delta gives the requirement, not from the store:

- from its MODIFIED blocks: "The measurement waits for a quiet window" (the
  agent-sandbox tenant, three scenarios) and "A changed service script is probed
  against the real library before the first device run";
- from its ADDED blocks: "Long-form RTF is the composition's wall clock over the
  recording's audio seconds" and "The long-form line runs autotune off and is timed
  autotune on only after a bounded pre-tune" (rtf-measurement), and "The long-form
  path's speed is judged by its same-session ratio to the standard"
  (long-form-transcription).

The other twenty-five blocks are written from the store. This change archives
after `long-form-line-performance`: its added requirements must be in the store
for this change's MODIFIED blocks of them to apply. At this base those blocks
carry the expected `ℹ [INFO] … not found` line (the headers arrive with that
change's archive); the gate still prints `openspec: OK`. The close-out rehearses
the archive on a scratch export of main with `long-form-line-performance` archived
first, reads the folded store, and only then archives for real.

### The split of test_decode_identity.py

The module loads the shared voice-text helper, the runner and the baseline
service. Seven tests stay — they test the shared voice-text rule and the committed
candidate samples without loading the runner or baseline:
`test_currency_apostrophe_and_number_fold`,
`test_three_real_decode_vectors_match_recorded_coverage`,
`test_word_agreement_returns_description_not_score`,
`test_candidate_ready_feeds_the_service_ready_check`,
`test_candidate_encoder_sample_feeds_the_encoder_line_reads`,
`test_candidate_breakdown_reply_feeds_the_breakdown_read`,
`test_candidate_and_baseline_text_agreement_share_normalization`.
The other twenty-nine load the runner or the baseline service and leave with the
automation: all of `DecodeSampleTests`, `TokenIdentityTests` except the one above,
`FixtureAndProtocolTests`, `BaselineServeReplyTests`, the
`CandidateSampleReaderTests` diagnostic test, and
`CoverageRuleTests.test_decode_word_agreement_is_the_shared_function`. The staying
module drops the runner and baseline imports, the baseline loader and the fakes
only the leaving tests use, and adjusts its teardown to the modules it still
loads. The task ends with the module's justification: it tests the shared
voice-text rule and the committed samples a person regenerates and runs on their
own system.

### test_quiet_window_gate.py leaves

The explicit leaving list names five host test modules;
`test_quiet_window_gate.py` is a sixth that meets the same criterion — it exists
only to test the runner's quiet-window gate (it loads the runner and every test
drives the runner's snapshot functions). It leaves with the automation, and the
quiet-window requirement's proofs name its tests in the measurement host's own
tooling. This addition to the explicit list is recorded as a deviation.

## Risks / Trade-offs

- [A proof line still names a repository path of the automation after the move] →
  the delta is generated by targeted replacement and swept: no
  `crates/colcheia-whisper/scripts/` path remains in any proof line; the close-out
  re-sweeps the folded store.
- [The moved automation fails to measure because a path it reads was a repository
  path] → the session mounts the repository read-only for committed inputs and
  the tooling for the automation; the proof session reproduces the runner's record
  shape before the change is closed.
- [Archiving before the long-form change strands the MODIFIED blocks of its added
  requirements] → the close-out waits for that change to archive and rehearses the
  fold on a scratch export first.
- [The staying test module still imports the runner after the split] → the task's
  gate runs the module by discovery and asserts no runner or baseline import
  remains.

## Open Questions

None that change the specs, the approach or the task breakdown. The destination's
literal path is machine-local and carried outside this repository by design.
