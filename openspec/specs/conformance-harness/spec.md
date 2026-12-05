# conformance-harness Specification

## Purpose

Proves the encoder and its frontend match the PyTorch reference. A committed
golden fixture generated from the pinned reference stack on CPU supplies the
inputs, the fp32 (encoder) or fp64 (frontend) reference and the lower-precision
baseline; the `whisper-conform` binary runs the encoder-side sub-tests on the
HIP device, applies a baseline-relative numeric rule, checks determinism,
finiteness and batch invariance, and writes a summary and a candidate tensor per
run. Device runs are alone on the GPU and bounded by a memory probe.

## Requirements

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
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Peaks" (records
  `results/raw/footprint16-probe.jsonl` and `…-retry.jsonl`, not committed)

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

### Requirement: The golden fixture carries the decoder inputs, the reference and the baseline

`scripts/make_golden.py` MUST commit `decoder_input_ids.npy` (the forced
prefix plus the first ten reference-generated tokens, (1, 14), int64),
`decoder_logits_fp32.npy` (the reference, (1, 14, 51866)) and
`decoder_logits_f16.npy` (the tolerance baseline), produced on CPU from the
pinned reference image, alongside the reference's post-prefix greedy tokens at
fp32 and at F16.

#### Scenario: Regeneration reproduces the committed arrays
- **WHEN** the generator re-runs on CPU from the pinned image against a copy of the committed provenance
- **THEN** all eleven committed arrays reproduce byte-identically (799 s under a 3600 s timeout; one fp32 encoder forward alone measured 164.3 s on the box)
- Proved by: `scripts/make_golden.py` (record: `crates/colcheia-whisper/results/conformance.md`, "The regenerated fixture")

### Requirement: The golden provenance records the decoder's facts and cross-checks

`golden/PROVENANCE.json` MUST record the library versions, the image digest,
the model revision, every array's sha256, the forced prefix, both suppression
lists, both greedy lengths and the two cross-checks `generate_matches_manual_prefix`
and `f16_matches_fp32`.

#### Scenario: Reference lengths and dtypes agree
- **WHEN** the fixture is generated at fp32 and at F16
- **THEN** both references reach the 448-position cap with 444 generated tokens and no end-of-sequence token, and agree token for token (`greedy_fp32_len` = `greedy_f16_len` = 448, `f16_matches_fp32: true`, identical sha256 of `decoder_greedy_fp32.npy` and `decoder_greedy_f16.npy`)
- Proved by: `golden/PROVENANCE.json` (record: `results/conformance.md`, "The regenerated fixture")

### Requirement: Teacher-forced decoder logits stay within twice the F16 baseline's error

The `decoder-golden` sub-test MUST run the encoder on `mel_input_f16.npy`, feed
`decoder_input_ids.npy` and the encoder output through one teacher-forced
decoder forward with no cache, project the logits with the tied table, and
report the per-position per-row relative Frobenius error at P50, P95, P99 and
P100 against the fp32 reference and against the torch F16 baseline; it MUST pass
only when the candidate's P50 is at most twice the baseline's P50 with no NaN
and no Inf.

#### Scenario: Teacher-forced logits golden
- **WHEN** `whisper-conform decoder-golden` runs on the committed fixture
- **THEN** the candidate reads P50 6.2103e-4, P95 1.4026e-3, P99 1.8356e-3, P100 1.9438e-3 against the baseline's 4.7131e-4, 1.2598e-3, 1.8827e-3, 2.0384e-3 (P50 ratio 1.3177) and passes with NaN 0, Inf 0
- Proved by: `whisper-conform decoder-golden` (record: `results/conformance.md`, "Teacher-forced logits golden")

### Requirement: Per-layer tracing localizes the first mismatching observer

With `--layers <dir>` the `decoder-golden` sub-test MUST write the embedding
output and each block output as `candidate_00.npy` to `candidate_04.npy`
through the decoder's layer observer and print a per-observer table of the
candidate and torch F16 median per-row relative error against the fixture
generator's reference captures, so a failed golden names the first observer
whose ratio crosses the rule.

#### Scenario: Per-layer table
- **WHEN** `whisper-conform decoder-golden --layers <dir>` runs against the generator's `fp32/` and `f16/` captures
- **THEN** the table reads ratio 1.0000 at the embedding and 1.1094, 1.1066, 1.1129 and 1.0761 at blocks 0 to 3, so no observer dominates
- Proved by: `whisper-conform decoder-golden --layers` (record: `results/conformance.md`, decoder per-layer table)

### Requirement: The reference greedy output comes from a suppression-and-argmax loop asserted against the reference's generate

The fixture generator's reference greedy decode MUST apply the config-derived
`suppress_tokens` at every step and `begin_suppress_tokens` at the first, pick
the argmax, and stop on the end-of-sequence token or the 448-position cap; its
prefix and first 28 generated tokens MUST equal the reference's own
`generate(language="en", task="transcribe", return_timestamps=False,
do_sample=False, max_new_tokens=32)`.

#### Scenario: Manual loop matches generate
- **WHEN** `scripts/make_golden.py` runs the cross-check
- **THEN** `generate_matches_manual_prefix` is `true` and the committed reference is the manual loop's output
- Proved by: `scripts/make_golden.py` (`decoder_golden`), `golden/PROVENANCE.json`

### Requirement: Greedy token identity against the reference

The `decoder-greedy` sub-test MUST run the production `greedy_decode` loop on
the golden mel with the forced prefix and `max_length` 448, compare the
generated tokens position by position with `decoder_greedy_fp32.npy` (prefix
excluded), require equal length and exact equality including any
end-of-sequence token at the same stop position, and report the first differing
position, the stop reason, the decode wall time and the per-step mean.

#### Scenario: Token identity on the golden mel
- **WHEN** `whisper-conform decoder-greedy` runs
- **THEN** all 444 generated tokens equal the reference (`generated_len` 444, `reference_len` 444, `first_difference` 444, `stop` `max_length`)
- Proved by: `whisper-conform decoder-greedy` (record: `results/conformance.md`, "End-to-end greedy transcription through the production loop")

#### Scenario: End-to-end token identity follows the logits golden
- **WHEN** the greedy token-identity sub-test is run before the teacher-forced logits golden has passed
- **THEN** its result is not taken as the conformance record, because token identity is strictly harder than the per-row rule it rests on
- Proved by: nothing pins the ordering; the record runs the sub-tests in that order (`results/conformance.md`)

### Requirement: Cache-length invariance under the poison protocol

`decoder-cache-identity` MUST poison every unfilled self-attention slot with
1.0 before each incremental step of the 14-token fixture and require every
observed layer and the final hidden state to be bitwise identical to the clean
incremental decode; a zero poison MUST NOT be used because a zero key rounds
quiet in F16 and does not discriminate.

#### Scenario: Poisoned versus clean incremental
- **WHEN** the poisoned and clean incremental decodes run over the fixture
- **THEN** `cache_length_invariant_bitwise` is `true` and every observed layer is bitwise equal
- Proved by: `whisper-conform decoder-cache-identity` (record: `results/conformance.md`, "Decoder cache-oracle restatement")

### Requirement: The first incremental step is bitwise identical to a one-position teacher-forced query

The cache's first step and a teacher-forced forward over only the first input
token MUST both attend over exactly one key and produce bitwise-identical
post-LayerNorm hidden states.

#### Scenario: One-position query
- **WHEN** the first step's hidden state is compared with the one-position teacher-forced query
- **THEN** `one_position_query_bitwise_equal` is `true` with difference 0
- Proved by: `whisper-conform decoder-cache-identity`

### Requirement: Batched and incremental forwards agree within one F16 ulp at magnitude 1 at every observed layer

The teacher-forced forward and the one-position incremental steps MUST NOT be
required to be bitwise equal; at every observed layer (the embedding output and
the four block outputs) the per-element absolute difference MUST be at most
2^-10, one F16 ulp at magnitude 1, with no NaN and no Inf. The final-LayerNorm
difference MUST be recorded and never gated, the first diverging layer and
position MUST be reported, and the bound MUST NOT be keyed to each element's
own magnitude.

#### Scenario: Measured regression bound
- **WHEN** `whisper-conform decoder-cache-identity` compares the batched and incremental forwards
- **THEN** `layer_within_one_ulp` is `[true, true, true, true, true]` with `max_ulp_ratio` 1; the per-layer maxima are 0, 0.000244140625 (2^-12), 0.0009765625 (2^-10), 0.0009765625 (2^-10) and 0.000732421875 (3·2^-12); the first divergence is block 0 / position 0; the final-LayerNorm maximum is 0.0625 (2^-4); NaN 0, Inf 0
- Proved by: `whisper-conform decoder-cache-identity` (record: `results/conformance.md`, "Decoder cache-oracle restatement", recomputed from the raw `teacher_layer_NN.npy` against `incremental_layer_NN.npy`)

#### Scenario: Per-element local-ulp form does not hold
- **WHEN** the block-1 output's differences are measured in local ulps
- **THEN** the median element differs by about 2 local ulps and near-zero elements by up to 1024 local ulps, so the absolute bound is the assertion
- Proved by: the same record (a diagnostic recorded with the run, not a gate)

### Requirement: Incremental logits stay within twice the F16 baseline's error at every percentile

`decoder-golden-incremental` MUST collect the logits of each one-position
incremental forward under teacher forcing over the committed input IDs, compute
the per-position per-row relative error against `decoder_logits_fp32.npy` with
`decoder_logits_f16.npy` as the baseline, and require the candidate's ratio to
the baseline to be at most 2 at each of P50, P95, P99 and P100 with no NaN and
no Inf.

#### Scenario: Incremental logits against the reference
- **WHEN** `whisper-conform decoder-golden-incremental` runs
- **THEN** the candidate reads 5.9700e-4, 1.0240e-3, 1.0569e-3, 1.0651e-3 with ratios 1.2666, 0.8128, 0.5614, 0.5225 and passes
- Proved by: `whisper-conform decoder-golden-incremental` (record: `results/conformance.md`, "Incremental logits against the reference")

### Requirement: No decoder timing number is taken before the four cache assertions pass

A decoder timing number MUST be taken only after cache-length invariance, the
bitwise first step, the one-ulp regression bound and the incremental logits
against the reference all pass without widening any numerical tolerance.

#### Scenario: Timing withheld while an assertion fails
- **WHEN** the original bitwise batched-versus-incremental oracle failed before the restatement
- **THEN** the conformance record took no decoder timing number and listed it under not measured
- Proved by: `results/conformance.md`, decoder conformance "Not measured" (the record's own account); `results/rtf.md` "Decoder line" was taken after the restated oracle passed

### Requirement: Decoder output is invariant to batching within the dtype's quantization error

The `decoder-batch-invariance` sub-test MUST run the teacher-forced fixture at
batch 1 and the same sequence duplicated to batch 2, report each batch-2
sequence's maximum per-row relative error against the batch-1 output, and pass
only when both outputs are free of NaN and Inf; bitwise identity across batch
shapes MUST NOT be required.

#### Scenario: Batch 1 against batch 2
- **WHEN** `whisper-conform decoder-batch-invariance` runs
- **THEN** `per_sequence_rfe` is `[0, 0]`, `max_per_row_rfe` 0, NaN 0, Inf 0, bitwise equal on this input and stronger than the rule requires
- Proved by: `whisper-conform decoder-batch-invariance` (record: `results/conformance.md`, "Batch invariance")
