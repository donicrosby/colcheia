# Proposal: `measurement-harness-hardening`

## Why
The measurement harness carried the decode-identity lane through four device
sessions. Two runner–service contract defects were found on the accelerator
after a build and candidate run were spent: the baseline's ready path raised
`AttributeError: 'WhisperModel' object has no attribute 'model_path'`, the
container exited thirteen seconds in (run id `run-1796806395-23426`,
2026-12-09), and the runner reported a ten-minute wait that never happened,
hiding the traceback; and the runner indexed `last_token_id`, which the
candidate's binary never emitted — the host fake had, so the suite passed. A
CPU-only probe reproduced the first, outside the repository; nothing on `main` carries
one. Four smaller facts: host tests leave module and path residue, and one
test's truth depends on the tree's state; the candidate's HIP version is
typed in two records; the loader path is a literal in four scripts; every run
appends to one raw file. Nothing measured changes; no device run is needed.

## What Changes

One capability is touched: `rtf-measurement`.

- ADDED — a service that exits or stays silent before reporting ready, or
  exits during an operation, is reported with its cause: the exit code and
  elapsed time, or the deadline — never one message for both — carrying the
  service's last stderr lines. Host tests drive the runner's service class
  against real stub processes; no container, no device.
- ADDED — a device session whose baseline service script changed runs a
  committed CPU-only probe to the service's own ready record before its first
  device run, the output archived; the probe loads the converted model in the
  pinned baseline image by digest, models volume read-only, no device flags,
  a memory limit.
- ADDED — every reply field the runner reads is pinned by a contract test:
  the writer's serialization asserted against a committed sample the reader's
  test also consumes, or the harness's own emit code driven into its own read
  code. The design carries the full field inventory.
- ADDED — the harness's host tests restore every module and path entry they
  add, and the import test proves the import creates nothing whatever the
  tree holds.
- ADDED — the candidate's userspace version is read inside the container it
  ran in and recorded, never typed; the ROCm loader path is one named
  constant shared by every script that exports it.
- MODIFIED — "Raw evidence is kept apart from the measured record": each run
  writes its own raw file named by its run id; nothing is appended across
  runs. The requirement's name still holds; its body names `raw.jsonl`, which
  the per-run file replaces. Its existing scenario is carried forward.

Every other requirement of `rtf-measurement` stays byte-identical. The
conformance-harness spec is not touched: its test-isolation requirement is
about the Rust checkpoint tests' shared-process dtype hazard, not the
measurement harness's Python tests (the design carries the reasoning).

## Impact

- `crates/colcheia-whisper/scripts/run_rtf_measurement.py`: the service
  failure paths, the userspace-version read, the run-scoped raw file, named
  sample readers where reads are inline.
- `crates/colcheia-whisper/src/bin/rtf.rs`: named serializers for the encoder
  sample, the breakdown reply and the ready line (byte-identical output),
  with writer tests against committed samples. The measurement binary only;
  the engine is untouched.
- `crates/colcheia-whisper/scripts/tests/`: the restoration fixes, the
  rewritten import test, new service-failure and contract tests, and the
  committed reply samples.
- One new probe script and one shared ROCm-layout constant module under
  `crates/colcheia-whisper/scripts/`; the other three scripts that export the
  loader path import the constant.
- `crates/colcheia-whisper/README.md`: the raw-file sentence.
- The committed records (`results/rtf.md`, `results/conformance.md`) are
  unchanged; the measurement protocol is unchanged.

## Non-goals

- Any change to what is measured or how: the warm-ups, the repetitions, the
  interleave, the watchdogs, the quiet window, the decision rule.
- Any change to the baseline's decode settings, to the engine, or to a
  committed record.
- A device run; a new dependency.
- Timing the baseline's decoder on its own, or its batch 16 — both stay named
  as not measured.
- The co-tenant container list (`run_rtf_measurement.py:34`) and the default
  sysfs path (`:28`) stay as they are: they are host-environment
  configuration, not build facts of the run, and the quiet predicate already
  enumerates every GPU-device holder dynamically. The design's decision list
  carries the full reason.
