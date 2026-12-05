# conformance-harness Specification

## Purpose
Proves the encoder and its frontend match the PyTorch reference. A committed
golden fixture generated from the pinned reference stack on CPU supplies the
inputs, the fp32 (encoder) or fp64 (frontend) reference and the lower-precision
baseline; the `whisper-conform` binary runs the encoder-side sub-tests on the
HIP device, applies a baseline-relative numeric rule, checks determinism,
finiteness and batch invariance, and writes a summary and a candidate tensor per
run. Device runs are alone on the GPU and bounded by a memory probe.

## ADDED Requirements

### Requirement: The conformance binary runs the encoder-side sub-tests
`whisper-conform` SHALL run the sub-tests `golden`, `frontend` and `property`
on the HIP device from the checkpoint named by `WHISPER_CHECKPOINT`. Each
sub-test SHALL print a JSON summary to stdout, write its candidate tensor under
`results/raw/<subcommand>/<run-id>/` (overridable with `CONFORM_RESULTS_DIR`,
never committed) and exit 0 on pass, 1 on fail and 2 on error; unknown usage
SHALL exit 2 with a usage line.

#### Scenario: The three sub-tests pass and leave their summaries
- **WHEN** `golden`, `frontend` and `property` each run alone in the
  documented container invocation
- **THEN** each prints a JSON summary with `pass: true` and writes
  `candidate.npy` (or `batch.npy`) and `summary.json` under its run directory
- Proved by: `crates/colcheia-whisper/results/conformance.md` (the three
  sections and the per-run probe records); nothing pins the exit codes

#### Scenario: Unknown usage is refused
- **WHEN** the binary is called with an unknown subcommand or an unexpected
  argument
- **THEN** it prints a usage line and exits 2
- Proved by: the argument parsing in `main`
  (`crates/colcheia-whisper/src/bin/conform.rs`); no test pins it

### Requirement: The golden fixture is generated once from the pinned reference stack
`scripts/make_golden.py` SHALL generate the committed fixture on CPU from the
pinned reference stack: a seeded synthetic `(1, 128, 3000)` F16 mel; the
encoder's fp32 reference and F16 baseline, both computed on that exact array
reloaded from disk; a seeded `(1, 480000)` waveform with the feature
extractor's fp32 baseline and its fp64 reference.

#### Scenario: The fixture carries the three encoder arrays and the three frontend arrays
- **WHEN** the committed fixture is inspected
- **THEN** it holds `mel_input_f16.npy` `(1, 128, 3000)` f16,
  `encoder_out_fp32.npy` and `encoder_out_f16.npy` `(1, 1500, 1280)`,
  `waveform_f32.npy` `(1, 480000)` f32, and `frontend_logmel_fp32.npy` and
  `frontend_logmel_fp64.npy` `(1, 128, 3000)`, each with a recorded sha256
- Proved by: `crates/colcheia-whisper/golden/PROVENANCE.json` and the array
  table in `crates/colcheia-whisper/results/conformance.md`

#### Scenario: Regeneration reproduces every array byte for byte
- **WHEN** the script re-runs in a CPU-only throwaway container against a copy
  of the committed provenance file
- **THEN** it finished in 799 s under a 3600 s timeout (one fp32 encoder
  forward alone measures 164.3 s on that host) and all eleven committed arrays
  reproduce byte-identically, the encoder and frontend six among them
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "The
  regenerated fixture"

### Requirement: Provenance is recorded and a drifted regeneration stops
`golden/PROVENANCE.json` SHALL record the torch, transformers and numpy
versions, the image digest, the model revision, the seeds, the per-tensor
device and a sha256 for every array; a regeneration MUST reproduce every
recorded hash or stop, naming the field that changed instead of writing over
the committed arrays.

#### Scenario: The provenance names the reference stack
- **WHEN** the committed provenance file is read
- **THEN** it names torch 2.10.0+rocm7.13.0a20260513, transformers 4.57.3,
  numpy 2.2.6, the image digest, model revision
  `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`, seeds 20261202 for mel and
  waveform, device `cpu` for every array, and a sha256 per array
- Proved by: `crates/colcheia-whisper/golden/PROVENANCE.json`

#### Scenario: A drifted regeneration stops
- **WHEN** a regenerated array's hash or a recorded version differs from the
  committed provenance
- **THEN** the script exits with the field that changed
- Proved by: the comparison loop in `crates/colcheia-whisper/scripts/make_golden.py`;
  the decoder arrays were regenerated into a scratch directory and verified
  this way, the committed encoder arrays were not re-run against a drift

### Requirement: The golden logits rule is baseline-relative at the median
The `golden` sub-test SHALL run the F16 encoder on the committed mel, read the
output back and compute per-row relative Frobenius error against the fp32
reference, `‖c − r‖ / (‖r‖ + 1e-8)`, summarized as P50 with P95, P99 and P100.
It SHALL pass only when the candidate's P50 is at most twice the torch F16
baseline's P50 on the same reference and the output has no NaN or Inf; a
candidate below the baseline passes but need not.

#### Scenario: The F16 encoder passes the rule
- **WHEN** `golden` runs on the autotune-off build with the F32 unfold + GEMM
  stem
- **THEN** the candidate's P50 is 0.0041064 against the baseline's 0.0039139,
  ratio 1.0492, NaN 0, Inf 0, PASS
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Stem as F32
  unfold + GEMM"

#### Scenario: A wrong kernel fails the rule
- **WHEN** the pre-fix build ran with the stem accumulating in F16
- **THEN** the ratio was 2.4232 and the sub-test failed; the missing head swap
  alone gave 323.9
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Golden logits"

#### Scenario: The per-row error uses the stated formula
- **WHEN** the candidate and reference arrays are given
- **THEN** each row's error is the Frobenius norm of the difference over the
  Frobenius norm of the reference row plus 1e-8, and P50, P95, P99 and P100
  follow numpy's default linear interpolation
- Proved by: `per_row_rfe`, `percentiles` and `percentile` in
  `crates/colcheia-whisper/src/bin/conform.rs`; no unit test pins the
  interpolation

### Requirement: Per-layer capture localizes the first mismatch
`golden --layers DIR` SHALL write the stem output and every block output as
F32 candidate arrays `candidate_00` to `candidate_32` under `DIR` and print a
33-row table of the candidate's per-row error, the torch F16 baseline's and
their ratio, read from `DIR/fp32/hidden_NN.npy` and `DIR/f16/hidden_NN.npy`.
The output-only golden remains the pass or fail result.

#### Scenario: The layer table names the first layer above the line
- **WHEN** the pre-fix build ran with `--layers`
- **THEN** the first ratio at or above 2× was index 0, the stem output: 4.50045330e-3
  against 2.59540669e-4, ratio 17.3401, while the higher layers declined
  towards 2.4–2.5×
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Golden logits"

### Requirement: The frontend tolerance rule compares whole frontends
The `frontend` sub-test SHALL compare the frontend's f32 log-mel on the
committed 30-second waveform against the fp64 reference by per-band relative
Frobenius error over 128 bands, with the committed fp32 extractor output as
the baseline. It SHALL pass only when the candidate's P50 is at most twice the
baseline's P50 and the output has no NaN or Inf; both sides are the whole
frontend, and the STFT-only spike numbers are context, never the pass line.

#### Scenario: The frontend passes at the 2× line
- **WHEN** `frontend` runs on the device
- **THEN** the ratio is 1.811 and the sub-test passes, so no fallback
  transform is needed
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Frontend"

#### Scenario: The fp64 reference is the same extractor in float64
- **WHEN** the fixture is generated
- **THEN** the fp64 reference is the extractor's own pipeline with its torch
  method patched to float64, because transformers 4.57.3 hardcodes
  `torch.float32` in `_torch_extract_fbank_features` and exposes no dtype
  argument
- Proved by: `extract_logmel_fp64` and `_torch_extract_fbank_features_f64`
  in `crates/colcheia-whisper/scripts/make_golden.py` (read at transformers
  4.57.3, `feature_extraction_whisper.py`)

### Requirement: Property checks cover determinism, finiteness and batch invariance
The `property` sub-test SHALL run on a seeded 200-frame mel (100 positions):
determinism, two forwards on one window compared byte for byte; finiteness,
every element of the batch-1 and batch-16 outputs scanned for NaN or Inf; batch
invariance, each of sixteen seeded windows at batch 1 against the same window
inside batch 16, the maximum per-row error reported. It SHALL pass on
determinism and finiteness and report the batch-invariance error without
gating on it.

#### Scenario: All three properties hold
- **WHEN** `property` runs on the autotune-off build
- **THEN** determinism is byte-equal, NaN 0 and Inf 0 on both outputs, and all
  sixteen per-window errors are exactly 0.0
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Property tests"

#### Scenario: A non-deterministic forward fails the sub-test
- **WHEN** two forwards on the same window differ in any byte
- **THEN** `determinism_bytes_equal` is false and the sub-test fails
- Proved by: the `deterministic && …` pass expression in `property`
  (`crates/colcheia-whisper/src/bin/conform.rs`); no test exercises a failing
  forward

### Requirement: Device runs execute under the memory probe
Each device run SHALL execute under `scripts/whisper_memory_probe.py` inside a
throwaway container with a memory limit and no swap. The probe SHALL sample the
process tree's RSS, the GTT delta against its start and the host
`MemAvailable` every 0.25 s and record every sample and a summary as JSONL
under `/tmp`, never committed.

#### Scenario: The guarded runs stayed inside their budgets
- **WHEN** the golden, frontend and property runs executed with the 12 GiB
  limit and the 3 GiB / 6 GiB budgets
- **THEN** they peaked at 1.70–1.79 GB RSS and 1.56–1.80 GB GTT delta and
  completed; the frontend at 0.46 GB / 0.29 GB
- Proved by: the run table in `crates/colcheia-whisper/results/conformance.md`,
  "Memory and run evidence"

### Requirement: The probe aborts a run that breaches its budgets
The probe SHALL abort the run with SIGTERM and exit code 124 when the RSS
exceeds its budget (default 3 GiB), the GTT delta exceeds 6 GiB or
`MemAvailable` falls below 40 GiB. The GTT counter is box-wide, so a
co-tenant's own swing can abort a run that is nowhere near its budget.

#### Scenario: A budget breach aborts the run
- **WHEN** a single batch-16 forward ran under the 6 GiB GTT-delta budget, and
  again with the limit raised to 18 GB
- **THEN** the probe aborted at a GTT delta of 6.875 GB and again at 18.758 GB
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Peaks" (two probe runs, each recording its abort point and its budget; the raw probe records are not published)

### Requirement: Host and device tests are isolated per process
The checkpoint-dependent tests SHALL be split so that no two share a process:
the header, key-proof and host `flex` loader tests run together on the host,
and the device smoke test runs alone in its own integration binary in the
container, because a sibling `flex` test locks the process-wide default float
dtype and a later F16 load configuration in the same process fails.

#### Scenario: The device smoke test runs alone
- **WHEN** the documented host command runs every non-device checkpoint test
- **THEN** it skips `zero_mel_forward_produces_finite_encoder_output`, which
  runs alone in the container
- Proved by: `crates/colcheia-whisper/tests/device_smoke.rs` (its module
  comment) and the two commands in `crates/colcheia-whisper/README.md`; no
  test demonstrates the shared-process failure
