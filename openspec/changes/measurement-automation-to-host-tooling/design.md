# Design

## Context

See proposal.md — Why. The rule for scripts is in the repository's rule file and
in `openspec/config.yaml`; this design settles where the measurement automation
lives, what a measurement session mounts once it leaves, which proof lines change
and from what source, which requirements leave the store, and the order against
the long-form performance change. Every inventory fact below was read in this
repository at its main head (`93c0b8a`) and is marked VERIFIED; the claim that
the moved automation still measures is ASSUMED until the proof session runs.

## Goals / Non-Goals

**Goals:**
- Move the machine-written measurement automation out of the repository byte for
  byte, then adapt it at its new home so it stays runnable on the measurement host.
- Correct every spec proof line that names a leaving file so it names the
  automation by what it is and where it lives.
- Leave the measurement host's own operational guard with its tooling: the store
  keeps the peaks the records carry, not the watchdog's budgets or aborts.
- Keep the repository's documents true: a person running the crate on their own
  system still finds the generators, the binaries and the host tests they run.

**Non-Goals:**
- No change to what the automation measures or how (the protocol), the engine, or
  the records; the adaptation edits only the anchors and the mounts.
- No edit to the long-form performance change's documents.
- No new capability; the four capabilities touched keep their requirements except
  the three that state the host's memory guard.

## Facts (VERIFIED, read at main `93c0b8a`)

- The six scripts and the machine-specific line that marks each:
  `run_rtf_measurement.py` pins its container image by digest (line 26);
  `pretune.py` documents the host group that owns `/dev/kfd` (line 30);
  `whisper_memory_probe.py` defaults its GTT and VRAM counters to one host's card
  path (lines 34–35);
  `rtf_baseline.py` is started by the runner inside the baseline container;
  `ready_probe.py` runs inside the baseline image against a models volume mounted
  by the README's container command; `rocm_userspace.py` reads the candidate
  image's userspace version for the runner's records.
- Store lines naming each (by `git grep -n -F '<name>' main -- openspec/specs`):
  runner 21 (rtf-measurement 17, performance-gate 4), baseline 12 (rtf-measurement
  9, performance-gate 3), pre-tune 1 (the requirement body), ready probe 1,
  memory probe 1 (conformance-harness body), userspace reader 0.
  `test_service_failure.py` is named by one rtf-measurement proof line.
- The host suite collects 169 tests and passes, and the README states 169. The
  README task re-derives the count after the split, which removes tests from the
  suite.
- The memory guard in the runner, the pre-tune driver and the probe is one rule:
  a run stops only when the host's memory in use exceeds nine tenths of the
  system's (or the fraction cannot be read), and every other reading is recorded
  — the RSS and GTT-delta peaks and `system_mem_used_fraction`. No RSS or
  GTT-delta budget aborts a run.
- `import_helpers.py` is imported by the staying test modules
  (`test_frontend_rule_derivation.py`, `test_golden_voice.py`) as well as the
  leaving ones, so it stays. The committed samples (`candidate_*.json`,
  `baseline_ready_*.json`) and `coverage_vectors.json` stay: they are committed
  fixtures and evidence, and the automation reads them from the mounted
  repository.
- The destination, the colcheia skill's `scripts/measure/` directory, already holds
  two one-time measurement scripts and a README whose provenance table carries
  each one's name, byte count and sha256; it is outside every repository.
- OpenSpec CLI 2.3.0 (the release `scripts/openspec-validate.sh` pins): a MODIFIED
  block whose header is not yet in the store exits 0 and prints only an
  `ℹ [INFO] … Archive would refuse this delta … not found` line, which the gate
  script's warning pattern does not trip. VERIFIED by a probe on a scratch export.
- The anchors the adaptation replaces (VERIFIED at main `3d5bdaba`): the runner's
  and the pre-tune drive's root is `Path(__file__).resolve().parents[3]`
  (`run_rtf_measurement.py:22`, `pretune.py:62`); the runner mounts that root as
  `/repo` (`run_rtf_measurement.py:725`) and starts the baseline service from
  `/repo/crates/colcheia-whisper/scripts/rtf_baseline.py`
  (`run_rtf_measurement.py:755`); the ready probe puts
  `/repo/crates/colcheia-whisper/scripts` on `sys.path` (`ready_probe.py:32`) and
  reads the baseline module's file for its hash (`ready_probe.py:98`); every moved
  test module anchors on `parents[2]` for the crate and imports `import_helpers`
  from the repository's `scripts/tests/`. `rtf_baseline.py`, `rocm_userspace.py`
  and `whisper_memory_probe.py` name no host anchor. A byte-for-byte move therefore
  lands automation that cannot start a session; the base-time proof is the moved
  suite failing on its imports (`ModuleNotFoundError: No module named
  'import_helpers'`).

## Decisions

### Where the automation lives, and what a session mounts

The automation lives in the colcheia skill's own `scripts/measure/` directory,
outside every repository. A person would not run these scripts on their own
system to build, test or regenerate part of the repository: they drive one
measurement host, so they live beside that host's own knowledge. The skill's
scripts directory is one copy, reached through a link wherever the skill is
loaded, so a script run from it is the same bytes everywhere and a record cites
its sha256 as it always has. The directory already holds two one-time measurement
scripts (`autotune_characterization.py`, `run_conform_decoder_greedy_pair.py`)
beside a README whose provenance table carries each script's name, byte count and
sha256 as it left the repository. The directory's literal path on the machine is
the skill's own and never enters this repository.

What proves a moved file is the same file: its sha256 in the repository before the
move equals its sha256 in `scripts/measure/rtf/` after, and the pair is recorded in
that README's provenance table beside the file's name and byte count. The move
adds one row per file; the rows already there are not touched. The adaptation
(item 3.1) then edits some of those files; each changed file's row carries its
as-adapted sha256 and the date beside the as-moved one, and the as-moved values
stay as recorded. A later record cites the as-adapted hash of a changed file —
that is what runs — and the as-moved hash as the move's proof.

Today the runner mounts the repository into its containers and starts the
baseline service script from a repository path; the ready probe and the memory
probe are started and mounted from repository paths by the documented commands.
The move is byte for byte, so these anchors do not resolve at the new home; the
adaptation (item 3.1) is the task that makes the end state below true. After the
move and the adaptation a session mounts two things:

1. the repository, read-only, for the committed inputs the automation reads — the
   golden fixtures, the committed samples and coverage vectors, the tokenizer,
   the configuration records, and the candidate binary built from the crate; and
2. the skill's `scripts/measure/rtf/` directory, at a launcher-defined mount path,
   from which the automation runs.

The repository root and the tooling directory are the launcher variables
`WHISPER_REPO_HOST` and `WHISPER_TOOLING_HOST`, read fail-closed: a session without
them refuses before any container starts. The runner mounts the tooling directory
read-only and starts the baseline service script from the tooling mount, not from
a repository path; the ready probe finds its companions beside itself and is
started from the tooling mount, and the external memory probe comes from the
tooling directory; the pre-tune driver and the userspace-version reader run from
the tooling directory. No machine path is written into the repository. The crate
README's device commands and the two device-test comments gain the tooling mount
and run the memory probe and the ready probe from it. This keeps the automation
runnable on the measurement host while the repository holds only what a person
runs on their own system.

### What proves the moved automation still measures

One device session driven by the moved automation, whose record has the shape the
runner writes today: raw per-repetition evidence in its own run-id-named file
under `results/raw/rtf-host/` (git-ignored), a timing summary JSON, and a dated
markdown section appended to `results/rtf.md` carrying the protocol, both arms'
versions, the co-tenant snapshots per repetition, the memory peaks and the min
and median. It is a task of this change; the device window is cleared before it
starts and the run is announced.
The move is byte-identical, but the running copies are then adapted at the new
home (item 3.1): after the adaptation they differ from the repository's last
bytes by exactly the adaptation — the anchors and the mounts, not what is
measured. The as-moved hashes are the move's proof; the device session is the
adaptation's. ASSUMED until that session runs — it is expected to reproduce the
runner's record shape, and the task is the proof.

### The memory watchdog is the host's guard, not the store's requirement

A memory watchdog trips only when the memory in use on the measurement host
exceeds nine tenths of the system's, and everything else it reads it records.
That is the host's own operational guard, so it is not a requirement of the
engine's repository: the rule lives where the tooling lives. Three requirements
leave the store, each with its reason and migration:

- `rtf-measurement`: "Every candidate call runs under a memory watchdog" and
  "Watchdog budgets are set per batch";
- `conformance-harness`: "The probe aborts a run that breaches its budgets".

The records keep the peaks they recorded (`watchdog_peak`,
`system_mem_used_fraction`). What survives is the record, not the abort:

- the per-call peak record rides "Raw evidence is kept apart from the measured
  record" as a scenario of its own, reworded to record only;
- "Every repetition records a co-tenant snapshot" keeps its snapshot scenario,
  the per-rep GTT delta now a record rather than a watchdog reading;
- "The decoder line runs autotune off and records its memory peaks" keeps its
  peaks, the external probe named by role and home, the budget figures gone;
- the conformance harness's guarded-runs scenario keeps the peaks it recorded;
- the long-form line's autotune-off condition keeps the cgroup and records its
  peaks instead of demanding the runner's watchdogs;
- the bounded pre-tune keeps its wall cap and what it records: its RSS and
  GTT-delta aborts and its host floor are the host's guard, so they leave the
  requirement, and the long-form warm-up scenario's citation of them leaves too.

A scenario that aborts at a budget leaves with its requirement. Scenario titles
are carried verbatim — a MODIFIED block matches them exactly — so a title that
names a budget reads as the record's own description of the runs it states.

What stays: the pre-tune's wall cap belongs to the requirement that the
autotune-on line is timed only after a bounded pre-tune, and the pre-tune record
states where each session stopped. The measured records under `results/` are not
edited, so a recorded abort or budget figure stays where it was measured.

### Which proof lines change, and the scope rule

A requirement is carried in this change's delta when a proof line names a leaving
file, or when its text demands the memory watchdog the host owns. Discovery is
`git grep -n -F '<name>' main -- openspec/specs` for each file in the inventory
(the six scripts and the leaving host test modules), and
`git grep -n -i -E 'watchdog|budget' main -- openspec/specs` for the guard. Each
proof line that names a leaving file is rewritten to name the automation by role
and its home in the measurement host's own tooling, keeping the function and test
names that are the proof. Every scenario title is carried verbatim, and every
WHEN/THEN bullet is carried verbatim except the watchdog rewordings named above;
a SHALL body changes only where it names a file directly or demands the watchdog.

One requirement beyond the filename grep is carried: "Every reply field the runner
reads is pinned by a contract test". Its reader proof names the host tests under
the crate's `scripts/tests/` directory and its ready-shape proof names the ready
probe's owed-key-set check; the move makes those repository locations false, so
they are corrected in the same delta. Requirements whose proofs name the
automation only by role, with no repository location, are left untouched because
they remain true wherever the automation lives: "The decoder line is assessed
against twice the baseline" (the runner's `decision_rule` field), "The harness's
host tests restore what they replace" (the restoration and import host tests) and
"The record's build facts are read from the run, not typed" (the grep gate).

The requirement bodies that name a file directly are reworded to name the
automation by role and home: the pre-tune requirement ("The bounded pre-tune
driver", its home stated in the first scenario's proof to keep the body within
the 500-character limit), the conformance device-run requirement ("the external
memory probe in the measurement host's own tooling") and the decoder line's
memory-peak requirement (the same probe, the same home).

### The order against the long-form performance change

`long-form-line-performance` is active at this change's base and is not archived.
It MODIFIES two requirements this change also touches and ADDS six, three of
whose proofs name the automation. This change's MODIFIED blocks for those five
are written from the text that change's delta gives the requirement, not from the
store:

- from its MODIFIED blocks: "The measurement waits for a quiet window" (the
  agent-sandbox tenant, three scenarios) and "A changed service script is probed
  against the real library before the first device run";
- from its ADDED blocks: "Long-form RTF is the composition's wall clock over the
  recording's audio seconds" and "The long-form line runs autotune off and is timed
  autotune on only after a bounded pre-tune" (rtf-measurement), and "The long-form
  path's speed is judged by its same-session ratio to the standard"
  (long-form-transcription).

The watchdog rewording applies to the long-form autotune block too: its cgroup
condition records the peaks instead of demanding the runner's watchdogs. The
pre-tune outcomes proof is the one that change has since pointed at the recorded
breakdown, and this change carries it as it now stands.

Its other three added requirements are not carried: "The long-form breakdown is a
separate instrumented pass at the composition's boundaries" proves itself by the
engine's source, a host boundary test and a committed sample that stays, and "A
change to the long-form path is measured beside the build it changes with the
standard in one session" and "A long-form speed record states what remains to
parity and lists what lies beyond the stock levers" prove themselves by records
no file of the inventory is named in.

The other twenty-six blocks are written from the store. This change archives
after `long-form-line-performance`: its added requirements must be in the store
for this change's MODIFIED blocks of them to apply. At this base those blocks
carry the expected `ℹ [INFO] … not found` line (the headers arrive with that
change's archive); the gate still prints `openspec: OK`. The close-out rehearses
the archive on a scratch export of main with `long-form-line-performance` archived
first, reads the folded store, and only then archives for real.

The host half — items 1.1, 1.2, 2.1, 3.1, 4.1 and 4.2 — lands while the
long-form change's remaining measurement stages are suspended. Every gate of
those six items is a host command (VERIFIED — the six items' gates in this
change's `tasks.md` at main `7a3a823a`): the move's byte proofs, the split's
discovery run, the adaptation's documented suite and fail-closed refusals, and
the documents' greps and format check touch no device. The condition is that
the long-form change's `tasks.md` on `main` carries its device stages unticked
(VERIFIED — the long-form change's `tasks.md` at main `7a3a823a`: the tokenizer
stage's device half, the re-measure and the close-out are unticked), a
suspension this design records with its date and what hung.

The suspension, 2026-12-13. The long-form change's tokenizer measurement hung
on the device twice: the human clip's base session in its first warm-up call,
and the synthesized passage's fixed session in its third timed repetition.
Each hang ended in the driver's own reset of the device. Both the base build
and the fixed build hang, so the tokenizer change is not the cause; the hang's
cause is under a device-level investigation. Until it is settled the long-form
change's remaining device stages do not run, and the host half lands in that
window.

No item that moves, removes or edits a repository path runs while those stages
are pending and able to run. The reason stands for that case: the remaining
measurement stages drive the runner and the baseline service from those
repository paths as they stand on `main`, so a move landed while that chain is
able to run would remove the paths they invoke and race its device stages.
Suspension removes the race — the stages are not running — so the host half may
land; if the stages become able to run while still pending, the path-moving
items wait again. Once the move has landed, the stages resume driving the
automation from its new home, as the long-form change's design records and the
crate README then documents.

The device item (5.1) and the close-out (6.1) keep their order. The device
session runs after the long-form change's remaining stages have landed: it is a
device run, and the long-form chain's remaining device stages share the one
accelerator — one device container at a time — so the session waits for them to
land rather than racing them. The close-out archives after the long-form change
archives: this change's MODIFIED blocks of that change's added requirements need
those headers in the store first, a fold order the suspension does not change.

### The split of test_decode_identity.py

The module loads the shared voice-text helper, the runner and the baseline
service, and holds 42 tests at main `93c0b8a`. A test leaves when its body calls
the runner or loads the baseline service; a test that only reads a committed
sample or calls the shared voice-text rule stays. Seven tests stay — they test
the shared voice-text rule and the committed candidate samples without loading
the runner or baseline:
`test_currency_apostrophe_and_number_fold`,
`test_three_real_decode_vectors_match_recorded_coverage`,
`test_word_agreement_returns_description_not_score`,
`test_candidate_ready_feeds_the_service_ready_check`,
`test_candidate_encoder_sample_feeds_the_encoder_line_reads`,
`test_candidate_breakdown_reply_feeds_the_breakdown_read`,
`test_candidate_and_baseline_text_agreement_share_normalization`.
The other thirty-five call the runner or load the baseline service and leave with
the automation: all of `DecodeSampleTests`, `TokenIdentityTests` except the one
above, `FixtureAndProtocolTests` (including its six memory-guard tests),
`BaselineServeReplyTests`, the `CandidateSampleReaderTests` diagnostic test, and
`CoverageRuleTests.test_decode_word_agreement_is_the_shared_function`. The task
names all thirty-five. The staying module drops the runner and baseline imports,
the baseline loader and the fakes only the leaving tests use, and adjusts its
teardown to the modules it still loads. The task ends with the module's
justification: it tests the shared voice-text rule and the committed samples a
person regenerates and runs on their own system.

### The host-test inventory is a rule, its list evidence at the base

A test module under `crates/colcheia-whisper/scripts/tests/` leaves with the
scripts it loads — by import or by path — and stays otherwise. The list is
derived, not remembered:

```
grep -lE 'run_rtf_measurement|rtf_baseline|pretune|ready_probe|whisper_memory_probe|rocm_userspace' \
  crates/colcheia-whisper/scripts/tests/test_*.py
```

At main `93c0b8a` it names seven whole modules — `test_build_facts.py`,
`test_host_restoration.py`, `test_long_form_line.py`,
`test_memory_probe_watchdog.py`, `test_quiet_window_gate.py`,
`test_run_raw_file.py`, `test_service_failure.py` — and part of an eighth,
`test_decode_identity.py`, whose split is above. `test_frontend_rule_derivation.py`
and `test_golden_voice.py` name none of the six and stay, as does
`import_helpers.py`, which both staying modules import. A module added later is
covered by the rule, not by this list: one that loads the memory probe leaves
with it, as `test_memory_probe_watchdog.py` does.

Every staying script under `crates/colcheia-whisper/scripts/` was read for imports
of the leaving six — the golden, fixture and constant generators, the derivation
and key-printing helpers and the shared voice-text rule — and none loads one.

## Risks / Trade-offs

- [A proof line still names a repository path of the automation after the move] →
  the delta is swept: no `crates/colcheia-whisper/scripts/` path remains in any
  proof line; the close-out re-sweeps the folded store.
- [A surviving requirement still demands the watchdog the store no longer
  requires] → the store is swept for watchdog and budget wording; every hit is
  carried by a delta block of this change or is a measured record's own statement,
  and the close-out repeats the sweep on the folded store.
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

None that change the specs, the approach or the task breakdown. The destination is
the colcheia skill's own `scripts/measure/` directory; its literal path on the
machine is carried by that skill and never written into this repository.
