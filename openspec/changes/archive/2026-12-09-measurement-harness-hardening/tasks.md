# Tasks: `measurement-harness-hardening`

One host-only build package for the five items, and the archive as the last
item. Every item ends in a `Gate:` — a host command that fails on `main`
today and passes once the item is built. The gates name `main` as the ref
they search because they were written to fail there; run each at the tip with
`HEAD` in that place. No device run, no timing figure as a gate. The
package's verification: the host suite
(`python3 -m unittest discover -s crates/colcheia-whisper/scripts/tests -v`)
passes, and the Rust writer tests run CPU-only in the pinned build image
(the serialization tests need no device).

## 1. Host-only build package (no device)

- [x] 1.1 A service that exits before ready, or during an operation, is
  reported with its cause — the exit code and the elapsed time, or the
  deadline with the process alive — carrying the service's last stderr
  lines; the stderr drain is joined (bounded) before the error is composed
  and the tail is read without consuming it. The deadlines keep today's
  defaults and become injectable; the service class takes its process
  command and container-pid read as injectable steps defaulting to today's
  container path. Host tests in `scripts/tests/test_service_failure.py` drive
  the class against real stub processes: exit-with-traceback, silent-alive
  past a short deadline, ready, and exit mid-operation.
  Gate: `git grep -n 'did not report ready within ten minutes' main -- crates/colcheia-whisper/scripts/run_rtf_measurement.py`
  (prints `:490` today; the gate passes when it exits 1) and
  `git cat-file -e main:crates/colcheia-whisper/scripts/tests/test_service_failure.py`
  (fails today).

- [x] 1.2 The committed CPU-only probe (`scripts/ready_probe.py`) loads the
  converted model in the pinned baseline image by digest — models volume
  read-only, no device flags, an 8 GiB no-swap memory limit — reaches the
  baseline script's own ready record on both lines, checks the owed key set
  (every field the runner reads), prints the service script's sha256 and its
  own peak RSS and wall time, and exits nonzero on any missing field or
  raised error; its invocation is documented in the crate README. A device
  session whose service script differs from the last archived probe's runs
  it before its first device run, output archived. The contract pins:
  committed samples for the candidate's encoder measure, breakdown reply,
  ready line and diagnostic, each byte-identical under a writer unit test in
  `src/bin/rtf.rs` (named serializers extracted where the emit is inline,
  output byte-identical) and fed to the runner's read by a host test; the
  decode sample's reader test asserts `encoder_seconds`, `decoder_seconds`
  and `total_seconds`; the probe-captured baseline ready samples (both lines,
  labelled CPU-captured) feed the runner's contract checks; host tests drive
  the real baseline serve code into the runner's reads for the encoder
  measure, the decode measure's `elapsed_seconds` and `not_measured`, with
  the owed key set asserted.
  Gate: `git cat-file -e main:crates/colcheia-whisper/scripts/ready_probe.py`
  (fails today) and
  `git grep -n 'candidate_encoder_sample.json' main -- crates/colcheia-whisper/src/bin/rtf.rs`
  (exit 1 today).

- [x] 1.3 The host tests restore what they replace: each test module removes
  every `sys.modules` and `sys.path` entry it added (module-level loads at
  module teardown, test-local loads through cleanup), and the import test
  proves the import creates nothing by comparing the raw directory's state
  before and after a fresh load, in both states — absent, and present with a
  sentinel the test removes. A restoration host test pins the cleanup.
  Gate: `git grep -n 'tearDownModule' main -- crates/colcheia-whisper/scripts/tests`
  (exit 1 today) and
  `git grep -n -F 'assertFalse(runner.RAW.exists())' main -- crates/colcheia-whisper/scripts/tests/test_decode_identity.py`
  (prints `:398` today; the gate passes when it exits 1).

- [x] 1.4 The candidate's userspace version is read inside the container it
  ran in (`docker exec <the container> <the loader-path constant's
  prefix>/bin/hipconfig --version` while the container is alive, through the
  runner's `run()` helper; the read settled by a CPU-only read on
  2026-12-09, the design's OQ-1) and recorded in both
  result records, the container's whole reported line riding the raw stream
  in a record of its own; a failed read refuses the session. The loader path
  is one named constant in
  `scripts/rocm_userspace.py` with the image-layout reason, imported by all
  four exporting scripts; a host test asserts each script's command carries
  the constant.
  Gate: `git grep -n -E '"hip": "7\.13\.26183"' main -- crates/colcheia-whisper/scripts/run_rtf_measurement.py`
  (prints `:714`, `:832` today; the gate passes when it exits 1) and
  `git cat-file -e main:crates/colcheia-whisper/scripts/rocm_userspace.py`
  (fails today).

- [x] 1.5 Each run writes its own raw file named by its run id, created
  exclusively at run start (a reused run id refuses); `append_jsonl` and the
  `runner_error` handler write to the current run's file, nothing appends
  across runs. The summaries keep today's overwrite behaviour; the
  `.gitignore` is unchanged; the README's raw-file sentence is restated. A
  host test drives two run starts in one tree and asserts each file holds
  only its own run's records.
  Gate: `git grep -n 'raw.jsonl' main -- crates/colcheia-whisper/scripts/run_rtf_measurement.py`
  (prints `:430` today; the gate passes when it exits 1) and
  `git grep -n 'raw.jsonl' main -- crates/colcheia-whisper/README.md`
  (prints `:243` today; the gate passes when it exits 1).

## 2. The archive

- [x] 2.1 Archive the change through the CLI and run the store gate and the
  commit-time checks: `bash scripts/openspec-validate.sh` prints
  `openspec: OK`, `uvx --from pre-commit pre-commit run --all-files` passes,
  then `npx -y @fission-ai/openspec@2.2.0 archive measurement-harness-hardening --yes`
  and `npx -y @fission-ai/openspec@2.2.0 validate --specs --strict`.
  Gate: `bash scripts/openspec-validate.sh` (the store gate) and
  `git ls-tree main openspec/changes/archive/ | grep measurement-harness-hardening`
  (the archive does not exist on `main` today).
