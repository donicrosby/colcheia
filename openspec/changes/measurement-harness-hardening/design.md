# Design: `measurement-harness-hardening`

All line numbers are `main` at this change's base, `2c704bb` (2026-12-09).
Every external-behaviour claim is marked VERIFIED (source named, read at a
tag, commit or dated record) or ASSUMED (with what would settle it).

## The decision list

The change's scope is five decisions. Each is one task in `tasks.md`; nothing
else is proposed.

1. **A service that dies before it reports ready is reported with its cause.**
   The runner's service start waits up to 600 seconds for the service's first
   line (`run_rtf_measurement.py:487–488`); when the process exits first the
   wait ends at once, but the error reads "did not report ready within ten
   minutes" (`:490`) with neither the exit code nor the stderr.
   `Service.call` conflates the same outcomes: a service that exits during an
   operation is reported as having "timed out during" it (`:544–549`).
   Decision: the error names what happened — the process exited with which
   code after how long, or no line came within the deadline — and carries the
   service's last stderr lines. Reason: the first device session's failure
   message described a wait that never happened and hid the traceback that
   named the defect; the cause was recoverable only from a separate evidence
   file. The proof is a host test driving the runner's service class against
   real stub processes (one that exits with a traceback on stderr, one that
   stays silent, one that reports ready, one that exits mid-operation): no
   container, no device.
2. **A changed service is exercised against the real library before any
   device run.** Both device-stage defects were contract defects found on the
   accelerator; a CPU-only probe reproduced the first outside the
   repository, and nothing on `main` requires or carries such a probe.
   Decision: a committed CPU-only probe (the pinned baseline image by digest,
   the models volume read-only, no device flags, a memory limit) that loads
   the converted model and reaches the baseline script's own ready record; a
   session whose service script changed runs the probe to a ready record
   before its first device run, the output archived; and a contract test for
   every runner-read reply field that has none, with the full inventory
   below. Reason: a fake that invents a name certifies the defect — the host
   tests' fake model defined `model_path` and the fake candidate emitted
   `last_token_id`, so two reviews and the whole host suite passed around
   defects the first device run could not miss.
3. **The host tests restore what they replace.** The baseline's tests import
   the script against fake `ctranslate2`, `faster_whisper`, `torch` and
   `numpy` modules (`tests/test_decode_identity.py:294`); the loader
   `tests/import_helpers.py` inserts a path entry and a module into the
   process for its lifetime (`:9–10`, `:15`); the test modules insert two
   path entries at import (`test_decode_identity.py:13–14`,
   `test_golden_voice.py:12–13`). One test asserts the raw directory does not
   exist (`test_decode_identity.py:398`), so it fails in any tree where a
   measurement left `results/raw/rtf-host/` behind. Decision: every module
   and path entry the tests add is removed by the test or module that added
   it, and the import test proves the import creates nothing by comparing the
   tree before and after, with the raw directory both absent and present.
   Reason: a test whose truth depends on the tree's state is not a test of the
   code; and module residue leaks across tests in one process.
4. **The record's build facts are read, not typed.** The candidate's HIP
   version is the literal `"hip": "7.13.26183"` in two result records
   (`run_rtf_measurement.py:714`, `:832`) while the baseline's versions come
   from its ready record; the candidate's loader path (the `LD_LIBRARY_PATH`
   export the scripts set — the value lives in the code, cited here by its
   line) is a literal in four scripts
   (`run_rtf_measurement.py:456`, `run_conform_decoder_greedy_pair.py:120`,
   `pretune.py:165`, `autotune_characterization.py:130`). Decision: the
   candidate's userspace version — the HIP runtime the candidate process
   loads — is read inside the container it ran in and recorded (mechanism
   and layout citation below), and the loader path is one named constant
   with its reason. Named out, with the reason: the co-tenant
   container list (`:34`) and the default sysfs path (`:28`) do not fall under
   this item — they are host-environment configuration, not build facts of
   the run. The sysfs default is already overridable through
   `WHISPER_GPU_SYSFS` (`:50`) and every recorded value is read from the
   configured path at run time; the quiet predicate already enumerates every
   GPU-device holder dynamically (`gpu_device_holders`, `:329–340`, gated at
   `:390`), so the tenant list only seeds which names the snapshot's
   `docker_stats` field records. Deriving it dynamically would change the
   snapshot's record surface — the measurement protocol this change never
   touches.
5. **A run's raw file is its own.** Every record is appended to one file,
   `raw.jsonl` (`run_rtf_measurement.py:429–433`), so a second run in the same
   tree adds to the first run's file while the summaries are overwritten per
   run (`:724–725`, `:851`). Decision: each run writes its own raw file, named
   by its run id, and nothing is appended across runs. The evidence discipline
   is unchanged: ignored by the crate's `.gitignore`, never committed, figures
   in the record. Reason: a copy taken after a second run holds both runs'
   lines and the per-line records carry no run id; the file name is the run's
   scope.

Out of the change, never proposed: any change to what is measured or how (the
warm-ups, the repetitions, the interleave, the watchdogs, the quiet window,
the decision rule); any change to the baseline's decode settings, to the
engine, or to a committed record (`results/rtf.md`, `results/conformance.md`);
a device run; a new dependency; timing the baseline's decoder on its own, or
its batch 16 — both stay named as not measured.

## Facts re-run (2026-12-09, base `2c704bb`)

Every command below was re-run on the day this change was authored; each
printed what the establishing record said. Nothing was not reproduced.

- VERIFIED — the ten greps, each printing exactly the stated lines:
  `git grep -n 'did not report ready within ten minutes' main -- crates/colcheia-whisper/scripts/run_rtf_measurement.py` → `:490`;
  `git grep -n -F 'time.monotonic() + 600' main -- …run_rtf_measurement.py` → `:487`;
  `git grep -n -F 'timed out during' main -- …run_rtf_measurement.py` → `:549`;
  `git grep -n -E '"hip": "7\.13\.26183"' main -- …run_rtf_measurement.py` → `:714`, `:832`;
  `git grep -n core-7.13 main -- crates/colcheia-whisper/scripts` → `autotune_characterization.py:130`, `pretune.py:165`, `run_conform_decoder_greedy_pair.py:120`, `run_rtf_measurement.py:456`;
  `git grep -n -F 'open("a"' main -- …run_rtf_measurement.py` → `:430`;
  `git grep -n -F 'patch.dict(sys.modules' main -- …tests/test_decode_identity.py` → `:294`;
  `git grep -n -F 'sys.modules[name] = module' main -- …tests/import_helpers.py` → `:15`;
  `git grep -n -F 'assertFalse(runner.RAW.exists())' main -- …tests/test_decode_identity.py` → `:398`;
  `git grep -n -i probe main -- openspec/specs/rtf-measurement/spec.md` → `:351`, `:381`, `:386`, `:388`
  (those four lines are the external memory probe of the decoder-line peaks
  requirement — a different probe from this change's ready probe; the new
  requirement is named so the two never read as one).
- VERIFIED — the misleading message, from the first decode-line session's
  archived logs (2026-12-09): the baseline service's traceback reads
  `AttributeError: 'WhisperModel' object has no attribute 'model_path'` at
  `rtf_baseline.py:83` (`model_suppression_ids`, then
  `Path(model.model_path) / "config.json"`); the runner's failure record
  carries run id `run-1796806395-23426` and the error
  "colcheia-rtf-baseline-23426 did not report ready within ten minutes"; the
  runner log's first line is "measurement stopped: …".
  `date -u -d @1796806395` prints `Wed Dec 9 08:53:15 UTC 2026`; the runner
  log's modification time is `2026-12-09 08:53:28.739981066 +0000` — the
  runner stopped thirteen seconds in. The wait did not happen; the message
  said it did; the traceback was not in the runner's output.
- VERIFIED — the probe, from the preflight's archived logs (2026-12-09): the
  before-log prints `"error": "AttributeError"`,
  `last_frame_in_baseline: ["model_suppression_ids:83"]`,
  `has_model_path: false`; the after-log (the repair session) prints the full
  ready record — `ctranslate2 4.8.2`, `faster_whisper 1.2.1`,
  `torch 2.14.0+rocm10.1.0`, `hip 7.16.26385`, `cuda_available: false`,
  `effective_generated_bound: 224`, prompt `[50258, 50259, 50360, 50364]`,
  both suppression hashes equal to the reference's. The probe loaded the
  converted model on the CPU (`device="cpu"`, `compute_type="float32"`) in
  the pinned baseline image and called the baseline script's own
  `ready_record`. Its attribute sweep also flagged `encode` as missing —
  a false positive: `encode` is a method, and the sweep's regex sees only
  `self.X =` assignments. The load-and-call is the oracle; the committed
  probe drops the regex sweep for this reason.
- VERIFIED — the second defect, from the repair session's archived
  deviations record (2026-12-09): the release binary emitted `token_ids`,
  `generated`, `stop` and `transcript` and not `last_token_id`, which the
  runner indexed; the host tests' fake candidate emitted the field. Repaired
  in that lane by deriving the value from the ids and pinning the Rust
  writer's JSON to the committed sample.
- VERIFIED — the host suite at base:
  `python3 -m unittest discover -s crates/colcheia-whisper/scripts/tests -v`
  → `Ran 47 tests … OK` (Python 3.12.16, 2026-12-09). The suite passes with
  the raw directory absent; the tree-dependent assertion is `:398`.
- VERIFIED — the store at base: `npx -y @fission-ai/openspec@2.2.0 validate
  --all --strict` → 10 passed, 0 failed;
  `git grep -c '^### Requirement:' main -- openspec/specs/rtf-measurement/spec.md openspec/specs/conformance-harness/spec.md openspec/specs/greedy-decoding/spec.md`
  → 33 rtf-measurement, 28 conformance-harness, 9 greedy-decoding;
  `git ls-tree --name-only main openspec/changes/` → `archive`,
  `beam-search`; `beam-search/specs/` holds only `specs/beam-search`, and a
  grep of that change for `raw.jsonl`, the service error phrases, the HIP
  literal and `core-7.13` prints nothing — no active change edits the surface
  this change restates.
- VERIFIED — the candidate image's layout, at digest
  `sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`
  (the runner's `IMAGE_CANDIDATE`, `:21–24`): it carries the HIP 7.13 runtime
  under its `core-7.13/lib` directory as unversioned `libamdhip64.so` and
  `libhiprtc.so` beside the `.so.7` files; that directory is not in
  `ldconfig` and the image leaves `LD_LIBRARY_PATH` empty, so the export is
  required. The image carries two HIP 7.13 builds, read in the image at its
  digest on 2026-12-09 (central processing only, no device, no network, no
  volume): the toolkit on the loader path reports `7.13.99004-3309c6114a`,
  and the Python SDK's build for the image's torch reports
  `7.13.26183-83e9908b71`; the recorded figure is the former (VERIFIED in
  the image at the digest, 2026-12-09).
- VERIFIED — the baseline image at digest
  `sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e`
  (the session image record, 2026-12-09; the runner's `IMAGE_BASELINE`,
  `:25`, names it by tag): CTranslate2 4.8.2, faster-whisper 1.2.1,
  torch 2.14.0+rocm10.1.0, HIP 7.16.26385. The image's own CTranslate2 build
  has no CPU matrix kernel — a real `generate` call on the CPU fails with
  "No SGEMM backend on CPU" (the decode-identity record,
  `openspec/changes/archive/2026-12-09-decode-identity/design.md`, the
  returned-layout observation). Loading the model and reaching the ready
  record call no `generate`: the preflight probe's logs prove load-and-ready
  on the CPU with the image's own build.
- NOT READ — the converted model's byte size: the models volume's mountpoint
  is not visible from the authoring sandbox, so the probe's memory footprint
  is not derived from a header sum here. ASSUMED below, with what settles it.

## The deltas, per capability

All deltas land in `rtf-measurement`: five ADDED requirements (the service
failure cause; the changed-service probe; the reply-field contract pins; the
host-test restoration; the read build facts) and one MODIFIED ("Raw evidence
is kept apart from the measured record"). Every other requirement of the
capability stays byte-identical.

- **Where the tests requirement sits, and why.** The conformance-harness
  spec's "Host and device tests are isolated per process" requirement is
  about the Rust checkpoint tests: the header, key-proof and host `flex`
  loader tests run together on the host and the device smoke test alone,
  because a sibling `flex` test locks the process-wide default float dtype
  (`openspec/specs/conformance-harness/spec.md:174–187`). Its mechanism is
  dtype locking in one Rust test process; its subject is the checkpoint
  loader's tests. This change's subject is the measurement harness's Python
  host tests — module and path residue in `sys.modules`/`sys.path`, and a
  truth that depends on the worktree's results state. The rtf-measurement
  spec already cites these host tests as its proofs throughout ("a host test
  pins the field set", "its host test"), so the restoration requirement is
  ADDED there, beside the behaviour it protects. Extending the conformance
  requirement would conflate two suites and two mechanisms under one name
  that still reads true for neither alone.
- **Why item 5 is MODIFIED.** The requirement "Raw evidence is kept apart
  from the measured record" (`openspec/specs/rtf-measurement/spec.md:230`)
  names `raw.jsonl` in its body. Its name still holds — raw evidence stays
  apart from the measured record; only the file's scope changes — so the
  restatement rides MODIFIED under the same header, with the existing
  scenario ("The raw directory is ignored and the record is committed")
  carried forward verbatim and one scenario added for the per-run file. The
  body's other facts (the summaries, the harness's own run-id directories
  under `results/raw/rtf/`, the committed markdown record and its contents)
  are carried forward unchanged.
- **No other capability is touched.** The probe and the contract pins are
  measurement-harness behaviour; the conformance harness's golden discipline
  is unchanged; `beam-search`, the only other active change, edits only its
  own capability (grep above).

## Item 1 — the service failure report

Mechanism (the runner's `Service` class):

- `_readline` today returns `None` for three distinct outcomes: stdout EOF
  (`:516–517`), process exit (`:521–522`) and deadline expiry (`:523`). The
  fix classifies them: the wait returns the line, or a cause — the process
  exited (with `poll()`'s code and the elapsed monotonic time since the wait
  began), stdout closed, or the deadline passed with the process alive. The
  ready error and the call error compose from that cause: an exit is never
  described as a wait, and a deadline is never described as an exit.
- The stderr drain thread (`:498–501`) may still hold the last lines in the
  pipe when `poll()` reports the exit. Before composing the error the runner
  joins the drain thread with a bounded timeout (2 s, the same bound `close`
  uses at `:590`), then reads the tail. The tail becomes a bounded deque
  (last 30 lines, the count `stderr_tail` keeps at `:507`) that the drain
  thread appends to and the error reads without consuming — today
  `stderr_tail` drains the queue, so a second read loses the lines.
- The deadlines keep today's values (600 s ready, 1800 s per call, 600 s for
  autotune) and become injectable so a host test can drive a short deadline;
  the production defaults are unchanged. Nothing about what is measured
  changes: the deadlines are the harness's failure bounds, not the timing
  protocol.
- The service class takes its process command and its container-pid read as
  injectable steps defaulting to today's container path
  (`container_command`, `docker inspect` at `:494`). A host test constructs
  the class with `python3 -c` stub commands and a stub pid read; the
  production path is byte-for-byte the same invocation.
- The composed error rides the existing `runner_error` raw record and the
  "measurement stopped:" stderr line (`:874–878`), now carrying the cause.

Host tests (new file `scripts/tests/test_service_failure.py`, discovered by
the suite): a stub that exits with a traceback on stderr before any stdout
line (the error names the exit code, the elapsed seconds and the traceback's
last lines, and does not claim a ten-minute wait); a stub that stays alive
and silent past an injected short deadline (the error names the deadline and
the living process); a stub that reports ready (metadata parses, the start
succeeds); a stub that exits after ready during a call (the error names the
exit and the operation, not a timeout). Real processes, no container, no
device.

## Item 2 — the probe and the contract pins

### The probe's interface

A committed script, `crates/colcheia-whisper/scripts/ready_probe.py`, run
inside the pinned baseline image. Its documented invocation (added to the
crate README beside the runner's):

```sh
docker run --rm --network none \
  --memory 8g --memory-swap 8g \
  -v <the models volume, MEMBERSHIP at run_rtf_measurement.py:29>:/models:ro \
  -v <repo root>:/repo:ro \
  <baseline image at digest sha256:ed64d44ccf51…> \
  /app/.venv/bin/python3 /repo/crates/colcheia-whisper/scripts/ready_probe.py
```

No `--device` flag, no GPU group: nothing of the accelerator is touched. The
image is named by digest, not the tag the runner's `IMAGE_BASELINE` default
carries; the session's image record resolves the tag to the digest it ran
(the 2026-12-09 record names `sha256:ed64d44ccf51…`). The memory limit is
8 GiB with no swap: the probe's first implementation run (2026-12-09, the
invocation above, CPU only) printed `peak_rss_bytes` 4132724736 — 3.85 GiB,
48% of the limit, so the limit stands, not tight — and `wall_seconds` 1.64
for the probe's own work after the imports (the container's whole wall was
11 s). The recorded figure rides the probe's output on every run, so the
next session's record carries its own conditions beside it.

What the probe does, in order, printing one JSON line per fact:

1. Imports the baseline script from the read-only repo mount and prints the
   library versions it carries (the preflight probe's `import` step).
2. Enumerates the converted model's snapshots under the models volume
   (`MODEL_ROOT`, `rtf_baseline.py:26–28`) and prints the count and names.
3. Loads the model on the CPU (`device="cpu"`, `compute_type="float32"`,
   `local_files_only=True`) — the load the preflight probe proved works with
   the image's own build — and prints the load fact.
4. Reaches the baseline script's own ready record on both lines: the decode
   line through `load_reference`, `greedy_prompt` and `ready_record`
   (`rtf_baseline.py:39–43, 72–75, 96–122`), the encoder line by driving
   `serve_encoder` (`:206–210`) with a stop-only stdin and capturing its
   emitted ready line — the same emit path the runner consumes, no
   reimplementation. It prints both ready records.
5. Checks the owed key set: every field the runner reads from each ready
   record (the inventory below) must be present; a missing key fails the
   probe. The check is driven from what the runner owes, not from what the
   record happens to carry.
6. Prints the service script's sha256 (the trigger's anchor) and its own
   peak RSS and wall time. On any raised error it prints the error type, the
   message and the last frame in the baseline script (the preflight probe's
   failure shape) and exits nonzero. Exit 0 only when both ready records are
   produced and every owed field is present.

The probe calls no `generate`: the image's own CTranslate2 build has no CPU
matrix kernel (VERIFIED above), and the ready path needs none. The regex
attribute sweep the preflight probe carried is dropped — it flagged the
`encode` method as missing (VERIFIED above); the load-and-call is the oracle.

### The rule that binds it to a device run

The probe is due when the baseline service script changed: a device session
whose `rtf_baseline.py` sha256 differs from the script the last archived
probe verified (or with no archived probe) runs the probe to a ready record
before its first device run, and archives the probe's output with the
session's evidence; the session's record names the probe's result. The
candidate binary's contract is pinned separately, by the committed samples
and writer tests below — a CPU-only probe cannot run the Rust binary, and its
real-device behaviour stays what device sessions measure.

Enforcement is procedural — the session procedure and the archived record —
not a runner gate. Discarded alternative: a runner-enforced refusal until a
fresh probe record is presented. It would need a new environment contract
naming an evidence archive the runner cannot see (the archive lives outside
the repository, by the evidence discipline), would refuse every documented
invocation until updated, and would duplicate a discipline the session
already keeps (image digests, host state and preflight facts are archived
with every device session). The contract tests carry the continuous,
host-runnable enforcement; the probe carries the real-library check at the
session's edge.

### The field inventory

Every field the runner reads from each reply, the line that emits it, and
whether a contract test pins the pair today (lines at base `2c704bb`;
"runner" = `scripts/run_rtf_measurement.py`, "baseline" =
`scripts/rtf_baseline.py`, "rtf.rs" = `src/bin/rtf.rs`). "Reader-only" means
a host test feeds a hand-written dict, not the writer's output;
"writer+reader" means a committed sample both sides assert.

Baseline ready, decode line (`ready_record`):

| Field | Runner read | Writer emit | Pinned today |
| --- | --- | --- | --- |
| `event` | runner:492 | baseline:107 | reader-only (fake-driven) |
| `decode` | runner:751 | baseline:111 | none |
| `suppress_tokens_len` | runner:167–168 | baseline:113 | reader-only (hand-written dict) |
| `suppress_tokens_sha256` | runner:167–168 | baseline:114 | reader-only |
| `begin_suppress_tokens_len` | runner:167–168 | baseline:115 | reader-only |
| `begin_suppress_tokens_sha256` | runner:167–168 | baseline:116 | reader-only |
| `effective_generated_bound` | runner:754, 180 | baseline:112 | reader-only (fake-driven) |
| `ctranslate2` | runner:813 | baseline:107 | none |
| `faster_whisper` | runner:813 | baseline:108 | none |
| `torch` | runner:813 | baseline:108 | none |
| `hip` | runner:813 | baseline:109 | none |
| `prompt` | runner:813–814 | baseline:113 | none |

Emitted but not read by the runner (logged in `service_ready` only):
`beam_size`, `max_length`, `model_snapshot`, `input_shape`, `input_dtype`,
`cuda_available`, `suppression_note`, `converted_suppress_ids_len`,
`converted_suppress_ids_sha256`, `suppression_limit`.

Baseline ready, encoder line (`serve_encoder`):

| Field | Runner read | Writer emit | Pinned today |
| --- | --- | --- | --- |
| `event` | runner:492 | baseline:207 | none |
| `input_shape` | runner:650 | baseline:210 | none |
| `input_dtype` | runner:650 | baseline:210 | none |
| `ctranslate2` | runner:679 | baseline:207 | none |
| `torch` | runner:680 | baseline:208 | none |
| `hip` | runner:681 | baseline:209 | none |

Baseline operation replies:

| Reply / field | Runner read | Writer emit | Pinned today |
| --- | --- | --- | --- |
| decode measure `token_ids` | runner:785 | baseline:191 | real emit code driven into the runner read (fake library) |
| decode measure `generated` | runner:786 | baseline:191 | same |
| decode measure `elapsed_seconds` | runner:792, 794 | baseline:190 | emitted; the read is not asserted |
| decode measure `transcript` | runner:210 (`.get`) | baseline:193 | real emit code driven |
| encoder measure `elapsed_seconds` | runner:664 | baseline:230 | none |
| `not_measured` `event` | runner:553 | baseline:175, 218 | none |
| diagnostic `leading` | runner:223 | baseline:135 | real emit code driven into `first_difference_diagnostic` |

The decode measure also emits `stop` (baseline:194) and `last_token_id`
(baseline:192); the runner reads neither — it derives the stop from the
library bound (`summarize_baseline_bound`, runner:178–185) and the last id
from the ids it records (runner:207). The diagnostic also emits `token_ids`
and `eos_token_id` (baseline:134, 136); the runner's diagnostic path reads
only `leading`. Warmup and stopped replies carry no field the runner reads.

Candidate replies (the Rust writer):

| Reply / field | Runner read | Writer emit | Pinned today |
| --- | --- | --- | --- |
| ready `event` | runner:492 | rtf.rs:137 (serve), 1132 (decode-serve) | none |
| encoder measure `elapsed_seconds` | runner:661 | rtf.rs:200 | none |
| encoder measure `decline_count` | runner:659 (`.get`) | rtf.rs:200 | none |
| encoder measure `layernorm_decline_count` | runner:660 (`.get`) | rtf.rs:200 | none |
| breakdown `data` | runner:675, 702 | rtf.rs:206–207 | `Breakdown::json` unit-tested (rtf.rs:1213); the reply wrapper and the runner read are not pinned |
| decode `token_ids` | runner:190 | rtf.rs:1094, 1099 | writer+reader (`candidate_decode_sample.json`, rtf.rs:1296–1300) |
| decode `generated` | runner:193 | rtf.rs:1094, 1098 | writer+reader |
| decode `stop` | runner:195 | rtf.rs:1094, 1102 | writer+reader |
| decode `transcript` | runner:197 (`.get`) | rtf.rs:1094, 1103 | writer+reader |
| decode `encoder_seconds` | runner:770 | rtf.rs:1094–1095 | the sample carries it; the read is not asserted |
| decode `decoder_seconds` | runner:770 | rtf.rs:1094, 1096 | same |
| decode `total_seconds` | runner:770, 779–781 | rtf.rs:1094, 1097 | same |
| decode `decline_count` | runner:765 | rtf.rs:1094, 1104 | writer+reader |
| decode `layernorm_decline_count` | runner:766 | rtf.rs:1094, 1105 | writer+reader |
| diagnostic `leading` | runner:223 | rtf.rs:1052–1055 | writer shape unit-tested (rtf.rs:1304); reader fed a hand-written dict; no committed pair |
| diagnostic-fallback `event` (`error`) | runner:553 | rtf.rs:1058 | none |

The decode sample also emits `per_step_seconds` and `tokens_per_second`
(rtf.rs:1094, 1100–1101); the runner reads neither. The `launchcount` reply
is logged whole (runner:806); no field is indexed, so no pair is owed. The
ready reply's `device`, the warmed replies and the stopped replies carry no
field the runner reads. `watchdog_peak` is attached by the runner itself
(runner:556), not a reply field.

### The contract tests

The pairs with no contract test today, and the pin each gets:

- **Candidate encoder measure, breakdown reply, ready line, diagnostic** —
  committed samples under `scripts/tests/`
  (`candidate_encoder_sample.json`, `candidate_breakdown_reply.json`,
  `candidate_ready.json`, `candidate_diagnostic.json`), each asserted
  byte-identical by a writer unit test in `rtf.rs` and fed to the runner's
  read by a host test. The encoder measure, the breakdown wrapper and the
  ready line are inline `format!` strings today; each gains a named
  serializer (the `DecodeSample::json` pattern) whose output is
  byte-identical to today's — a behaviour-preserving extraction, verified by
  the byte-identity test. The diagnostic's serializer exists
  (`DecodeDiagnostic::json`); its test gains the byte-identity assertion and
  the serialization-failure fallback case. The decode sample's reader test
  gains assertions for `encoder_seconds`, `decoder_seconds` and
  `total_seconds` — the fields the committed sample already carries.
- **Baseline ready, both lines** — the probe captures the real library's
  ready records; they are committed as samples
  (`baseline_ready_decode.json`, `baseline_ready_encoder.json`, labelled
  CPU-captured: `cuda_available` reads false on the CPU and true on the
  device, and the runner reads neither it nor any device-dependent field).
  Host tests feed them to the runner's contract checks (the input-shape and
  dtype check, the decode-line check, the suppression parity against
  `golden/PROVENANCE.json`, the bound). The writer-side pin is the probe's
  owed-key-set check at session time: a byte-identity writer test is not
  possible for a record whose versions and `cuda_available` ride the image
  and the device, and the asymmetry is recorded here rather than hidden.
- **Baseline encoder measure, decode measure's `elapsed_seconds`,
  `not_measured`** — host tests drive the real `serve_encoder` /
  `serve_decode` code with the fake library objects the suite already uses,
  capture the emitted replies, and feed them to the runner's reads; the
  emitted sample's runner-read key set is asserted from the owed list, so a
  field the runner reads and the writer drops fails on the host. The fake
  library objects stay within the names the installed library's source
  carries (the defect class that certified `model_path`); the real-library
  check is the probe's.

## Item 3 — the host tests restore what they replace

- The module-level loads (`test_decode_identity.py:13–18`,
  `test_golden_voice.py:12–16`) record the `sys.path` and `sys.modules`
  state they found; a `tearDownModule` in each file removes every entry the
  module added (the two path entries, the loaded module names), leaving the
  process as it found it. The shared `runner` and `voice_text` modules stay
  loaded for the suite's lifetime — restoring them per test would reload the
  runner for every test and rewrite every access pattern; module-granularity
  restoration is the minimal true fix.
- `load_baseline` (`test_decode_identity.py:251–296`) already restores the
  fake modules through `patch.dict`; the path entry `load_module` inserts
  (`import_helpers.py:9–10`) is restored through `addCleanup`. The loader
  itself keeps its signature — other lanes' tests use it — and the
  restoration lives at the call sites that owe it.
- The import test (`:393–398`) is rewritten: it captures the raw directory's
  state (existence and listing), freshly loads the runner module under a
  temporary name with cleanup, and asserts the state is unchanged — run in
  both branches, the directory absent (nothing created) and present with a
  sentinel file (nothing written, the sentinel untouched, the sentinel
  removed by the test that created it). The environment assertions
  (`CHECKPOINT`, `CACHE`, `TARGET`, `GPU_GROUP` are `None` after import)
  stay: the import reads no measurement environment.
- A restoration host test proves the cleanup: a sentinel module and path
  entry loaded through the same helpers are gone after the test, and the
  module-level state after the suite equals the state before it.

## Item 4 — the build facts, read

- **The userspace version.** After the candidate service reports ready, and
  before any operation, the runner reads the version inside that container —
  `docker exec <the candidate container> <the loader-path constant's
  prefix>/bin/hipconfig --version`, run while the container is alive, through
  the same `run()` helper the container-pid read
  uses, so a host test stubs the helper the same way. The figure recorded in
  both result records is the first dash-separated field of the line it
  prints; the whole line goes to the raw stream in a record of its own, kind
  `candidate_userspace`, as soon as it is read. The run's setup record stays
  what it is: written before any service starts, first in the file, so a
  failed run still carries its setup. A failed read refuses the session: a
  typed fallback is the defect being removed.
  Which program the read is: the image at digest `sha256:f1c38750…` carries
  two HIP 7.13 builds, read in the image at its digest on 2026-12-09
  (central processing only, no device, no network, no volume). The toolkit
  the loader path points into is the one the engine loads: a process in the
  candidate container's environment that loads `libamdhip64` by name maps
  `libamdhip64.so.7.13.99004-3309c6114a` from that toolkit, that runtime
  reports `71399004`, and the same load fails with the loader path unset
  (VERIFIED). The image's Python SDK (`rocm_sdk_core`) ships the other
  build under its `site-packages`, for its torch: importing torch
  `2.10.0+rocm7.13.0a20260513` maps that copy and reports `7.13.26183`
  (VERIFIED), and the `hipconfig` the container's PATH resolves — the
  package's console script at `/usr/local/bin/hipconfig` — prints that
  build's line, `7.13.26183-83e9908b71` (VERIFIED). So the read is the
  toolkit's own program, addressed by path and derived from the
  loader-path constant — `docker exec <the candidate container> <the
  loader-path constant's prefix>/bin/hipconfig --version` — never a bare
  name the container's PATH resolves. It prints `7.13.99004-3309c6114a`
  (VERIFIED), the figure recorded is its first dash-separated field,
  `7.13.99004`, and it does not depend on `LD_LIBRARY_PATH`. The toolkit's
  own `.info/version` file exists and prints `7.13.0`, the package's
  version, so that read is discarded. ASSUMED — that the engine binary
  carries no directory reference of its own that outranks the loader path
  (the documented invocation and the runner's command set the loader
  path, and the load fails without it); what settles it is the dynamic
  section of a built `whisper-rtf` (`readelf -d`: NEEDED, RPATH, RUNPATH),
  which the first card that builds one records.
- **The loader path.** One shared module,
  `crates/colcheia-whisper/scripts/rocm_userspace.py` (stdlib only), carries
  the loader-path constant and the version-read command, with the reason in a
  comment: the image at the pinned digest keeps its HIP 7.13 runtime there,
  outside `ldconfig`, with `LD_LIBRARY_PATH` empty (the citation above). The
  four exporting scripts import it; the literal lives in exactly one file.
  A host test asserts each script's container command carries the constant's
  value (importing the constant, never restating it).
- **Named out** — the co-tenant list and the sysfs default, with the reason
  in the decision list: host-environment configuration, already dynamic or
  overridable where it gates, and changing it would touch the snapshot's
  record surface.

## Item 5 — the run's own raw file

- At run start, when the run id is created (`:630`, `:740`), the runner sets
  its raw file to `RAW / f"{run_id}.jsonl"` and creates it exclusively — a
  reused run id refuses rather than appends. `append_jsonl` writes to the
  current run's file; the `runner_error` handler (`:875–876`) writes there
  too. Within one run the per-line append is unchanged; across runs nothing
  is appended, because the path is the run's own.
- The summaries keep today's behaviour (overwritten per run, `:724–725`,
  `:851`): an overwrite never mixes two runs' figures, which is the defect
  the shared append had. Run-named summaries were considered and discarded
  as beyond the decision's scope.
- The crate's `.gitignore` is unchanged (`results/raw/` already ignored);
  the README's raw-file sentence (`README.md:243`) is restated to the
  per-run file. The per-line records keep their shape — the file name is the
  run's scope, and the `measurement_setup` line already anchors it.

## Discarded alternatives

- **Item 1: keep one message, append the stderr.** The wait claim stays
  false; the cause is still not named. The defect is the conflation, not the
  missing tail alone.
- **Item 1: classify by exit code only.** Misses the silent-alive case (no
  line, no exit) — the deadline outcome must read as a deadline.
- **Item 1: shorten the ready timeout.** Changes the harness's failure
  bound, not the report; a service that dies in thirteen seconds is still
  reported as a wait.
- **Item 2: a runner-enforced probe gate.** A new environment contract
  naming an archive the runner cannot see; refuses every documented
  invocation until updated; duplicates the session's existing preflight
  discipline. The requirement binds the session; the contract tests carry
  the continuous enforcement.
- **Item 2: the probe as an uncommitted scratch script.** The defect class
  returns with the next lane — nothing on `main` would require or carry it,
  which is exactly the gap this item closes.
- **Item 2: a probe that decodes on the CPU.** The image's own CTranslate2
  build has no CPU matrix kernel (VERIFIED above); a `generate` call fails
  with "No SGEMM backend on CPU". The ready path needs no decode, and the
  returned-layout fact is already pinned by the decode-identity record.
- **Item 2: keep the preflight probe's regex attribute sweep.** It flagged
  the `encode` method as missing (VERIFIED above) — a heuristic over
  `self.X =` assignments cannot see methods; the load-and-call is the
  oracle, and a false positive in a gate is a gate that cries wolf.
- **Item 3: reload the runner for every test.** Stronger isolation, but it
  rewrites every test's access pattern for a defect module-granularity
  restoration already closes.
- **Item 3: delete the tree-dependent import test.** Loses the only pin on
  import-time side effects; the before/after comparison keeps the pin and
  drops the tree dependence.
- **Item 4: read the version from the binary's own report.** An engine
  change; out of scope. The container's filesystem is the userspace the
  binary ran in, and reading it needs no engine change.
- **Item 4: read the version from the host's ROCm.** The wrong userspace —
  the host's libraries are not the container's; the record would name a
  stack the run did not use.
- **Item 4: keep the literal with a comment.** The defect: a typed fact
  drifts from the image the day the image changes, and two records already
  carry it as truth.
- **Item 5: run-named summaries too.** Beyond the decision's scope; an
  overwrite never mixes runs, so the summaries do not have the defect.
- **Item 5: one raw file with a run id stamped per line.** Still appends
  across runs — a reader of the file still sees mixed runs, and the defect
  is the shared file, not the missing stamp.
- **Item 5: truncate the shared file at run start.** Destroys the previous
  run's evidence; the discipline keeps every run's raw.

## Open questions

- **OQ-1 (settled 2026-12-09):** the read is `docker exec <the candidate
  container> <the loader-path constant's prefix>/bin/hipconfig --version` —
  the toolkit's own program, addressed by path — run while the container is
  alive, the recorded version its first dash-separated field, `7.13.99004`;
  the version file under the core prefix was read and discarded (it prints
  the package version `7.13.0`, not the userspace patch). See item 4.
  Settled by: the implementer.
- **OQ-2 (settled 2026-12-09):** the probe's CPU cost and peak RSS, measured
  by its first implementation run the same day (the invocation above, the
  pinned baseline image by digest, models volume read-only, no network, no
  device): `peak_rss_bytes` 4132724736 — 3.85 GiB, 48% of the 8 GiB limit,
  so the limit is not tight and stands — and `wall_seconds` 1.64 for the
  probe's own work after the imports; the container's whole wall was 11 s.
  Settled by: the implementer.

## Known limitations

- The probe pins the Python service's ready path against the real library;
  the candidate binary's real-device behaviour stays what device sessions
  measure. Its contract is pinned at the serialization, which is where both
  device-stage defects lived.
- The session-ordering requirement (probe before the first device run) is
  procedural until a session runs it; its scenario says so. The contract
  tests are the host-runnable, continuous part.
- The baseline ready samples are CPU-captured; `cuda_available` differs on
  the device. The runner reads no device-dependent field from them, and the
  probe's owed-key-set check runs against the real device-session library at
  the session's edge.
