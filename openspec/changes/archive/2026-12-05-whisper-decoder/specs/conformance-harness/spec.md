# conformance-harness Specification

## Purpose

Proves the decoder against the torch reference on a committed, regenerable
fixture. The decoder side has the teacher-forced logits golden with per-layer
tracing, the four restated cache assertions (cache-length invariance under
poison, the incremental logits against the reference, the
batched-versus-incremental regression bound, and the bitwise first step),
greedy token identity through the production loop, and batch invariance. Each
sub-test prints a JSON summary, writes its candidate tensors under
`results/raw/` and exits nonzero on failure; no decoder timing number is taken
until all four cache assertions pass without a widened tolerance.

## ADDED Requirements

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
