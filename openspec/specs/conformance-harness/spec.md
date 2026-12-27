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

`whisper-conform` SHALL run `golden`, `frontend` and `property` on the HIP
device from the checkpoint directory, reading every expected shape from the
configuration record and refusing on config provenance mismatch.

#### Scenario: The three sub-tests pass and leave their summaries
- **WHEN** `golden`, `frontend` and `property` each run alone in the documented container invocation on the committed checkpoint
- **THEN** each prints a JSON summary with `pass: true` and writes `candidate.npy` (or `batch.npy`) and `summary.json` under its run directory
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`

#### Scenario: Unknown usage is refused
- **WHEN** the binary is called with an unknown subcommand or an unexpected argument
- **THEN** it prints a usage line and exits 2
- Proved by: the argument parsing in `main` (`crates/colcheia-whisper-harness/src/bin/conform.rs`)

### Requirement: The golden fixture is generated once from the pinned reference stack

`crates/colcheia-whisper-harness/scripts/make_golden.py` SHALL generate the committed fixture on CPU from the
pinned reference stack using the checkpoint's own configuration for its shapes.

#### Scenario: The fixture carries the three encoder arrays and the three frontend arrays
- **WHEN** the committed fixture is inspected
- **THEN** it holds `mel_input_f16.npy` `(1, 128, 3000)` f16, `encoder_out_fp32.npy` and `encoder_out_f16.npy` `(1, 1500, 1280)`, `waveform_f32.npy` `(1, 480000)` f32, and `frontend_logmel_fp32.npy` and `frontend_logmel_fp64.npy` `(1, 128, 3000)`, each with a recorded sha256
- Proved by: `crates/colcheia-whisper-harness/golden/PROVENANCE.json`

#### Scenario: Regeneration reproduces every array byte for byte
- **WHEN** the script re-runs in a CPU-only throwaway container against a copy of the committed provenance file
- **THEN** it finished in 799 s under a 3600 s timeout and all eleven committed arrays reproduce byte-identically
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "The regenerated fixture"

### Requirement: Provenance is recorded and a drifted regeneration stops

`crates/colcheia-whisper-harness/golden/PROVENANCE.json` SHALL record the reference stack, model revision,
`config_sha256`, seeds and per-array sha256s; regeneration MUST reproduce
every hash or stop.

#### Scenario: The provenance names the reference stack
- **WHEN** the committed provenance file is read
- **THEN** it names torch 2.10.0+rocm7.13.0a20260513, transformers 4.57.3, numpy 2.2.6, the image digest, model revision `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`, seeds 20261202, device `cpu` for every array, and a sha256 per array
- Proved by: `crates/colcheia-whisper-harness/golden/PROVENANCE.json`

#### Scenario: A drifted regeneration stops
- **WHEN** a regenerated array's hash or a recorded version differs from the committed provenance
- **THEN** the script exits with the field that changed
- Proved by: the comparison loop in `crates/colcheia-whisper-harness/scripts/make_golden.py`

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
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Stem as F32
  unfold + GEMM"

#### Scenario: A wrong kernel fails the rule
- **WHEN** the pre-fix build ran with the stem accumulating in F16
- **THEN** the ratio was 2.4232 and the sub-test failed; the missing head swap
  alone gave 323.9
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Golden logits"

#### Scenario: The per-row error uses the stated formula
- **WHEN** the candidate and reference arrays are given
- **THEN** each row's error is the Frobenius norm of the difference over the
  Frobenius norm of the reference row plus 1e-8, and P50, P95, P99 and P100
  follow numpy's default linear interpolation
- Proved by: `per_row_rfe`, `percentiles` and `percentile` in
  `crates/colcheia-whisper-harness/src/bin/conform.rs`; no unit test pins the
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
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Golden logits"

### Requirement: Property checks cover determinism, finiteness and batch invariance

The `property` sub-test SHALL run on a seeded short mel whose frame count is
derived from config dimensions, and report determinism (byte-equal), NaN/Inf
and batch invariance.

#### Scenario: All three properties hold
- **WHEN** `property` runs on the autotune-off build
- **THEN** determinism is byte-equal, NaN 0 and Inf 0 on both outputs, and all sixteen per-window errors are exactly 0.0
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Property tests"

#### Scenario: A non-deterministic forward fails the sub-test
- **WHEN** two forwards on the same window differ in any byte
- **THEN** `determinism_bytes_equal` is false and the sub-test fails
- Proved by: the `deterministic && …` pass expression in `property` (`crates/colcheia-whisper-harness/src/bin/conform.rs`)

### Requirement: Device runs execute under the memory probe
Each device run SHALL execute under the external memory probe in the measurement host's own tooling inside a
throwaway container with a memory limit and no swap. The probe SHALL sample the
process tree's RSS, the GTT delta against its start and the host
`MemAvailable` every 0.25 s and record every sample and a summary as JSONL
under `/tmp`, never committed.

#### Scenario: The guarded runs stayed inside their budgets
- **WHEN** the golden, frontend and property runs executed with the 12 GiB
  limit
- **THEN** they peaked at 1.70–1.79 GB RSS and 1.56–1.80 GB GTT delta and
  completed; the frontend at 0.46 GB / 0.29 GB
- Proved by: the run table in `crates/colcheia-whisper-harness/results/conformance.md`,
  "Memory and run evidence"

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

`crates/colcheia-whisper-harness/scripts/make_golden.py` MUST commit `decoder_input_ids.npy` (the forced
prefix plus the first ten reference-generated tokens, dimensions read from the
configuration record — `(1, prefix_len + 10)`, int64),
`decoder_logits_fp32.npy` (the reference, `(1, prefix_len + 10,
config.vocab_size)`) and `decoder_logits_f16.npy` (the tolerance baseline),
produced on CPU from the pinned reference image, alongside the reference's
post-prefix greedy tokens at fp32 and at F16.

#### Scenario: Regeneration reproduces the committed arrays
- **WHEN** the generator re-runs on CPU from the pinned image against a copy of the committed provenance
- **THEN** all eleven committed arrays reproduce byte-identically (799 s under a 3600 s timeout; one fp32 encoder forward alone measured 164.3 s on the box)
- Proved by: `crates/colcheia-whisper-harness/scripts/make_golden.py` (record: `crates/colcheia-whisper-harness/results/conformance.md`, "The regenerated fixture")

### Requirement: The golden provenance records the decoder's facts and cross-checks

`crates/colcheia-whisper-harness/golden/PROVENANCE.json` MUST record the library versions, the image digest,
the model revision, every array's sha256, the forced prefix, both suppression
lists, both greedy lengths and the two cross-checks `generate_matches_manual_prefix`
and `f16_matches_fp32`.

#### Scenario: Reference lengths and dtypes agree
- **WHEN** the fixture is generated at fp32 and at F16
- **THEN** both references reach the 448-position cap with 444 generated tokens and no end-of-sequence token, and agree token for token (`greedy_fp32_len` = `greedy_f16_len` = 448, `f16_matches_fp32: true`, identical sha256 of `decoder_greedy_fp32.npy` and `decoder_greedy_f16.npy`)
- Proved by: `crates/colcheia-whisper-harness/golden/PROVENANCE.json` (record: `crates/colcheia-whisper-harness/results/conformance.md`, "The regenerated fixture")

### Requirement: Teacher-forced decoder logits stay within twice the F16 baseline's error

The `decoder-golden` sub-test MUST feed `decoder_input_ids.npy` and the
encoder output through one teacher-forced decoder forward, project the logits
with the tied table, and pass when the candidate's P50 per-row error is at
most twice the baseline's.

#### Scenario: Teacher-forced logits golden
- **WHEN** `whisper-conform decoder-golden` runs on the committed fixture
- **THEN** the candidate reads P50 6.2103e-4, baseline 4.7131e-4, ratio 1.3177, NaN 0, Inf 0, PASS
- Proved by: `whisper-conform decoder-golden` (record: `crates/colcheia-whisper-harness/results/conformance.md`, "Teacher-forced logits golden")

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
- Proved by: `whisper-conform decoder-golden --layers` (record: `crates/colcheia-whisper-harness/results/conformance.md`, decoder per-layer table)

### Requirement: The reference greedy output comes from a suppression-and-argmax loop asserted against the reference's generate

The fixture generator's reference greedy decode MUST apply the config-derived
`suppress_tokens` at every step and `begin_suppress_tokens` at the first, pick
the argmax, and stop on the end-of-sequence token or `config.max_length` (the
generation config's length cap); its prefix and first 28 generated tokens MUST
equal the reference's own `generate(language="en", task="transcribe",
return_timestamps=False, do_sample=False, max_new_tokens=32)`.

#### Scenario: Manual loop matches generate
- **WHEN** `crates/colcheia-whisper-harness/scripts/make_golden.py` runs the cross-check
- **THEN** `generate_matches_manual_prefix` is `true` and the committed reference is the manual loop's output
- Proved by: `crates/colcheia-whisper-harness/scripts/make_golden.py` (`decoder_golden`), `crates/colcheia-whisper-harness/golden/PROVENANCE.json`

### Requirement: Greedy token identity against the reference

The `decoder-greedy` sub-test MUST run `greedy_decode` on the golden mel with
the resolved prefix, compare tokens position by position with the committed
reference, and require equal length and exact equality.

#### Scenario: Token identity on the golden mel
- **WHEN** `whisper-conform decoder-greedy` runs
- **THEN** all 444 generated tokens equal the reference (`generated_len` 444, `reference_len` 444, `first_difference` 444, `stop` `max_length`)
- Proved by: `whisper-conform decoder-greedy` (record: `crates/colcheia-whisper-harness/results/conformance.md`)

#### Scenario: End-to-end token identity follows the logits golden
- **WHEN** the greedy token-identity sub-test is run before the teacher-forced logits golden has passed
- **THEN** its result is not taken as the conformance record
- Proved by: nothing pins the ordering; the record runs the sub-tests in that order (`crates/colcheia-whisper-harness/results/conformance.md`)

### Requirement: Cache-length invariance under the poison protocol

`decoder-cache-identity` MUST poison every unfilled self-attention slot with
1.0 before each incremental step of the 14-token fixture and require every
observed layer and the final hidden state to be bitwise identical to the clean
incremental decode; a zero poison MUST NOT be used because a zero key rounds
quiet in F16 and does not discriminate.

#### Scenario: Poisoned versus clean incremental
- **WHEN** the poisoned and clean incremental decodes run over the fixture
- **THEN** `cache_length_invariant_bitwise` is `true` and every observed layer is bitwise equal
- Proved by: `whisper-conform decoder-cache-identity` (record: `crates/colcheia-whisper-harness/results/conformance.md`, "Decoder cache-oracle restatement")

### Requirement: The first incremental step is bitwise identical to a one-position teacher-forced query

The cache's first step and a teacher-forced forward over only the first input
token MUST both attend over exactly one key and produce bitwise-identical
post-LayerNorm hidden states.

#### Scenario: One-position query
- **WHEN** the first step's hidden state is compared with the one-position teacher-forced query
- **THEN** `one_position_query_bitwise_equal` is `true` with difference 0
- Proved by: `whisper-conform decoder-cache-identity`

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
- Proved by: `whisper-conform decoder-golden-incremental` (record: `crates/colcheia-whisper-harness/results/conformance.md`, "Incremental logits against the reference")

### Requirement: No decoder timing number is taken before the four cache assertions pass

A decoder timing number MUST be taken only after cache-length invariance, the
bitwise first step, the batched-against-incremental regression bound and the incremental logits
against the reference all pass without widening any numerical tolerance.

#### Scenario: Timing withheld while an assertion fails
- **WHEN** the original bitwise batched-versus-incremental oracle failed before the restatement
- **THEN** the conformance record took no decoder timing number and listed it under not measured
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, decoder conformance "Not measured" (the record's own account); `crates/colcheia-whisper-harness/results/rtf.md` "Decoder line" was taken after the restated oracle passed

### Requirement: Decoder output is invariant to batching within the dtype's quantization error

The `decoder-batch-invariance` sub-test MUST run the teacher-forced fixture at
batch 1 and the same sequence duplicated to batch 2, report each batch-2
sequence's maximum per-row relative error against the batch-1 output, and pass
only when both outputs are free of NaN and Inf; bitwise identity across batch
shapes MUST NOT be required.

#### Scenario: Batch 1 against batch 2
- **WHEN** `whisper-conform decoder-batch-invariance` runs
- **THEN** `per_sequence_rfe` is `[0, 0]`, `max_per_row_rfe` 0, NaN 0, Inf 0, bitwise equal on this input and stronger than the rule requires
- Proved by: `whisper-conform decoder-batch-invariance` (record: `crates/colcheia-whisper-harness/results/conformance.md`, "Batch invariance")

### Requirement: Provenance records the configuration sha256

`crates/colcheia-whisper-harness/golden/PROVENANCE.json` SHALL record `config_sha256`, the sha256 of the
checkpoint's `config.json`. The harness SHALL refuse a run when the
checkpoint's `config.json` sha256 differs from the provenance record.

#### Scenario: Config drift is refused
- **WHEN** `config.json`'s sha256 does not match `crates/colcheia-whisper-harness/golden/PROVENANCE.json`'s `config_sha256`
- **THEN** the binary exits with a message naming both hashes before any forward runs
- Proved by: the guard code in `whisper-conform`; a host-side test with a synthetically altered config

### Requirement: Batched and incremental forwards agree within four F16 ulps at magnitude 1 at every observed layer

The teacher-forced forward and the one-position incremental steps MUST NOT be
required to be bitwise equal; at every observed layer (the embedding output and
the four block outputs) the per-element absolute difference MUST be at most
2^-8, four F16 ulps at magnitude 1, with no NaN and no Inf. The final-LayerNorm
difference MUST be recorded and never gated, the first diverging layer and
position MUST be reported, and the bound MUST NOT be keyed to each element's
own magnitude.

#### Scenario: The restated bound holds at every observed layer
- **WHEN** `whisper-conform decoder-cache-identity` compares the batched and incremental forwards on the final build
- **THEN** every observed layer's per-element absolute difference is at most 2^-8, `layer_within_bound` is true at every observed layer and `max_ulp_ratio` — the largest per-element absolute difference over 2^-10, one F16 ulp at magnitude 1 — is at most 4, with no NaN and no Inf; the final-LayerNorm difference is recorded and never gated and the first diverging layer and position are reported
- Proved by: `whisper-conform decoder-cache-identity` (record: `crates/colcheia-whisper-harness/results/conformance.md`, "Fused LayerNorm numerics", which carries the passing run's per-layer figures recomputed from its recorded teacher-forced and incremental arrays; the raw arrays are not published)

#### Scenario: Per-element local-ulp form does not hold
- **WHEN** the block-1 output's differences are measured in local ulps
- **THEN** the median element differs by about 2 local ulps and near-zero elements by more than a thousand local ulps (1024 in the record's diagnostic, 2048 in both compared runs: the composed run and the fused run), so the absolute bound is the assertion
- Proved by: the same record (a diagnostic recorded with the run, not a gate)

### Requirement: Voice fixtures carry a human recording and a synthesized passage in the golden discipline

The golden directory SHALL carry three voice fixture sets: a public-domain
human recording, a Kokoro-synthesized passage whose input text is its
transcript, and a window cut from that recording whose beam and greedy
references differ. Each SHALL carry its audio, frontend mel, its fp32 greedy
reference, its f16 agreement and beam references, its fp32 timestamped greedy
reference with paired segments, its per-window timestamped references with
restored times, and its transcript with sha256.

#### Scenario: The two sets and their committed files
- **WHEN** the voice fixtures are inspected
- **THEN** `crates/colcheia-whisper-harness/golden/voice/librispeech-scarlet-letter/` holds the human clip
  `1221-135767-0000` (24.85 s, 16 kHz mono) as its original FLAC,
  `crates/colcheia-whisper-harness/golden/voice/kokoro-pride-and-prejudice/` holds the synthesized passage as
  the returned WAV, and `crates/colcheia-whisper-harness/golden/voice/librispeech-scarlet-letter-window/` holds
  the window set; each holds `mel_input_f16.npy` `(1, 128, 3000)` f16,
  `decoder_greedy_fp32.npy`, `decoder_greedy_f16.npy`,
  `decoder_beam_w5_fp32.npy`, `decoder_beam_w5_score_fp32.npy`,
  `decoder_beam_w2_fp32.npy`, `decoder_beam_w2_score_fp32.npy`,
  `decoder_timestamped_fp32.npy` (the reference's post-prefix timestamped
  greedy ids at fp32, including the end token when emitted),
  `decoder_timestamped_segments.json` (the reference's paired segments:
  start, end, text and tokens), `decoder_timestamped_windows.json` (per
  window, in order: the cut's chunk sample bounds in the fixture audio, the
  reference's post-prefix timestamped greedy ids including the end token when
  emitted, the stop reason, and the paired segments with window-relative
  start, end, text and tokens) and `decoder_timestamped_windows_restored.json`
  (per window, the reference's paired segments with start and end carried
  through the installed library's silence map over the window's chunks — the
  expected recording-time segments), and `transcript.txt`; the window set
  holds besides `waveform_f32.npy`, `frontend_logmel_fp32.npy` and
  `frontend_logmel_fp64.npy` for the short-frontend comparison
- Proved by: `crates/colcheia-whisper-harness/golden/voice/` and `crates/colcheia-whisper-harness/golden/PROVENANCE.json`; the inventory test
  `test_inventory_lists_the_committed_files_with_the_fixed_sizes` and the
  committed-record test
  `test_every_set_carries_the_timestamped_references_and_its_records` in
  `crates/colcheia-whisper-harness/scripts/tests/test_golden_voice.py`

#### Scenario: The derived arrays are asserted, not committed
- **WHEN** a voice fixture is regenerated
- **THEN** the fp32 and f16 encoder outputs are derived from the committed
  audio and their sha256 asserted, and are not committed (no voice sub-test
  reads them); the window set's waveform and fp32/fp64 frontend log-mel are
  committed because the frontend-short sub-test reads them, and the other
  sets' waveform and frontend log-mel stay derived and asserted, not
  committed; the committed frontend mel the decode arms read is
  `mel_input_f16.npy`
- Proved by: the voice path in `crates/colcheia-whisper-harness/scripts/make_golden.py`; the byte derivation in the
  design

#### Scenario: The window set discriminates beam search from greedy
- **WHEN** the window set `crates/colcheia-whisper-harness/golden/voice/librispeech-scarlet-letter-window/` is
  inspected and its committed arrays are compared
- **THEN** it holds `1221-135767-0000-6s-12s.flac` (six seconds, 16 kHz mono
  FLAC), `transcript.txt`, `mel_input_f16.npy`, `decoder_greedy_fp32.npy`,
  `decoder_greedy_f16.npy`, `decoder_beam_w5_fp32.npy`,
  `decoder_beam_w5_score_fp32.npy`, `decoder_beam_w2_fp32.npy`,
  `decoder_beam_w2_score_fp32.npy`, `decoder_timestamped_fp32.npy`,
  `decoder_timestamped_segments.json`, `decoder_timestamped_windows.json` (per
  window, in order: the cut's chunk sample bounds in the fixture audio, the
  reference's post-prefix timestamped greedy ids including the end token when
  emitted, the stop reason, and the paired segments with window-relative
  start, end, text and tokens), `decoder_timestamped_windows_restored.json`
  (per window, the reference's paired segments with start and end carried
  through the installed library's silence map over the window's chunks — the
  expected recording-time segments), `waveform_f32.npy`,
  `frontend_logmel_fp32.npy` and `frontend_logmel_fp64.npy`, and its beam
  reference differs from its greedy reference in token ids at both width 5 and
  width 2
- Proved by: `crates/colcheia-whisper-harness/golden/voice/librispeech-scarlet-letter-window/` and
  `crates/colcheia-whisper-harness/golden/PROVENANCE.json`; the numpy comparison of the committed arrays

### Requirement: Voice fixture provenance records the source, licence and every hash

Each voice fixture's provenance SHALL record the source URL, the licence URL and
the licence sentence read with its date, the attribution the licence requires, the
sha256 of every committed array and of the transcript, and `cpu` for every device.
The source-specific fields are enumerated in the scenarios.

#### Scenario: The human fixture's provenance
- **WHEN** the human fixture's provenance is read
- **THEN** it records the corpus URL (openslr.org/12), the corpus licence CC BY 4.0
  and its attribution, the LibriVox public-domain sentence with its date and the
  US-only limit, the published archive's md5 `32fa31d27d2e1cad72775fee3f4849a9`,
  the clip id `1221-135767-0000`, its duration 24.85 s and sample rate 16000 Hz, the
  FLAC's sha256 and the transcript's sha256
- Proved by: `crates/colcheia-whisper-harness/golden/PROVENANCE.json` (voice section)

#### Scenario: The synthesized fixture's provenance
- **WHEN** the synthesized fixture's provenance is read
- **THEN** it records the model `kokoro-fastapi/kokoro` and its Apache-2.0 licence,
  the synthesis service's image digest resolved at generation, the stock voice
  `af_heart`, the speed 1.0, the request JSON's sha256, the returned audio's sha256,
  the resample method and version, and the transcript's sha256 (the input text)
- Proved by: `crates/colcheia-whisper-harness/golden/PROVENANCE.json` (voice section)

#### Scenario: The window fixture's provenance
- **WHEN** the window fixture's provenance is read
- **THEN** it records the parent clip's facts (the corpus URL openslr.org/12, CC
  BY 4.0 and its attribution, the LibriVox public-domain and US-limit sentences,
  the archive md5 `32fa31d27d2e1cad72775fee3f4849a9`, the clip id
  `1221-135767-0000`, 16000 Hz and 6 s), a `window` block naming `parent`
  `librispeech-scarlet-letter`, `start_seconds` 6, `end_seconds` 12 and the
  statement that the audio was cut from the parent and nothing else was changed,
  the audio's sha256 and the transcript's sha256; a set without a `window` block
  carries no such field
- Proved by: `crates/colcheia-whisper-harness/golden/PROVENANCE.json` (voice section); the provenance checks in
  `crates/colcheia-whisper-harness/scripts/tests/test_golden_voice.py`

### Requirement: A voice fixture's regeneration asserts every hash and stops on drift

The generator SHALL regenerate every derived array of a voice fixture byte for
byte and assert its recorded sha256, stopping on any drift. The human clip's
bytes SHALL be reproducible from the published archive; the synthesized audio
SHALL be treated as an input whose recorded sha256 is asserted, because two
synthesis calls do not return the same bytes. A window's audio SHALL decode to
exactly its parent's samples of the stated seconds and its sha256 SHALL be
asserted as an input's is.

#### Scenario: A drifted regeneration stops
- **WHEN** a regenerated voice array's hash or a recorded version differs from the
  committed provenance
- **THEN** the generator exits naming the field that changed, as the synthetic
  fixture's regeneration does
- Proved by: the comparison loop in the voice path of `crates/colcheia-whisper-harness/scripts/make_golden.py`; a
  host test pins the stop on an altered hash

#### Scenario: The synthesized audio is an input, not a fresh draw
- **WHEN** the synthesized fixture is regenerated
- **THEN** the generator asserts the committed audio's sha256 and derives every
  array from it, never re-synthesizing (two calls return different bytes: 138734
  and 138710 for one request)
- Proved by: the voice path in `crates/colcheia-whisper-harness/scripts/make_golden.py`; the probe's two-call
  observation

#### Scenario: The window audio is a sample-exact cut of its parent
- **WHEN** the window fixture is regenerated from its committed audio and its
  parent's committed FLAC
- **THEN** the generator asserts the window audio's recorded sha256 and byte
  count as an input's and derives every array from those bytes without
  re-cutting; decoding both FLAC files as signed 16-bit samples and as float32
  gives exactly the parent's 96000 samples from `start_seconds` 6 up to
  `end_seconds` 12
- Proved by: the input hash and length assertions in `crates/colcheia-whisper-harness/scripts/golden_voice.py`;
  the window cut checks in `crates/colcheia-whisper-harness/scripts/tests/test_golden_voice.py`

### Requirement: A voice fixture is accepted only when its fp32 reference decode ends at the end token and covers the transcript

A voice fixture SHALL be accepted only when its fp32 reference greedy decode ends
with the end token before the length cap and covers the transcript: zero uncovered
transcript words under the coverage rule's order-preserving alignment, and the
transcript's last three words end the decode. The f16 decode's agreement with the
fp32 decode SHALL be recorded; a fixture whose f16 decode disagrees SHALL be
replaced, or kept with the disagreement stated and excluded from the f16 identity
comparison.

#### Scenario: The acceptance rule
- **WHEN** a voice fixture is generated
- **THEN** its fp32 reference decode ends with token 50257 before the 448-position
  cap, the coverage alignment leaves zero uncovered transcript words, the
  transcript's last three normalized words are the decode's last three, and
  `f16_matches_fp32`, both greedy lengths and the coverage figures are recorded; a
  fixture failing any of these is rejected and replaced by the design's procedure
- Proved by: the acceptance check in the voice path of `crates/colcheia-whisper-harness/scripts/make_golden.py`;
  its host test; `crates/colcheia-whisper-harness/golden/PROVENANCE.json`

#### Scenario: The coverage rule one host script computes
- **WHEN** the coverage figure is computed from the decode's text and the transcript
- **THEN** both sides pass one shared normalization (lower case; punctuation
  removed, apostrophes included; a currency symbol before a digit run becomes the
  unit word after it; a maximal run of number words or a digit token becomes one
  numeral placeholder), and an order-preserving alignment (match +1, substitution
  0, gap -1, traceback pinned in the design) counts each transcript word matched,
  substituted or uncovered; a substitution consumes a decode word at that position,
  an uncovered word has none; the figure is the covered, uncovered, substitution
  and exact-match counts
- Proved by: the shared normalization and alignment in `crates/colcheia-whisper-harness/scripts/voice_text.py` and
  their host tests, including `$300` against THREE HUNDRED DOLLARS and the she/he
  substitution

#### Scenario: A clean early stop is rejected
- **WHEN** the fp32 decode ends with the end token but skips speech
- **THEN** the skipped transcript words are uncovered and the fixture fails
  acceptance however cleanly the decode ended (the probe's 35 s clip: 55 decode
  words for 77 transcript words, a clean end-token stop, 22 words uncovered)
- Proved by: the host test on the recorded probe texts; the design's figures

#### Scenario: The closing check catches a trailing tail
- **WHEN** the decode covers every transcript word but carries extra words after
  the transcript's last word
- **THEN** the last-three-words check fails and the fixture is rejected
- Proved by: the closing-check host test

#### Scenario: A disagreeing f16 decode is not a silent oracle
- **WHEN** a fixture's f16 decode differs from its fp32 decode
- **THEN** the fixture is replaced, or the disagreement is stated in the record and
  the provenance and the fixture is excluded from the f16 token-identity comparison
- Proved by: the acceptance check and the record's voice-fixture section

### Requirement: The decoder-greedy sub-test runs against each voice fixture set

The `decoder-greedy` sub-test SHALL run against each voice fixture set through the
golden-directory variable, comparing the engine's post-prefix tokens with the
fixture's fp32 reference and requiring equal length and exact equality. The
synthetic set at the golden root SHALL remain byte-identical and keep every
existing sub-test.

#### Scenario: Engine token identity on real speech
- **WHEN** `whisper-conform decoder-greedy` runs with `COLCHEIA_GOLDEN_DIR` pointing
  at a voice fixture set
- **THEN** it runs the engine encoder on that set's `mel_input_f16.npy`, compares
  the post-prefix tokens with `decoder_greedy_fp32.npy`, and reports
  `generated_len`, `reference_len`, `first_difference` and `stop`
- Proved by: `decoder_greedy` in `crates/colcheia-whisper-harness/src/bin/conform.rs` (reads `mel_input_f16.npy`
  and `decoder_greedy_fp32.npy` from `golden_dir()`); the record's voice-fixture
  conformance section

#### Scenario: The synthetic set is untouched
- **WHEN** the voice fixtures are added
- **THEN** every array and the provenance of the synthetic set at the golden root
  are byte-identical, and the encoder-side sub-tests still run on it alone
- Proved by: `git diff` over `crates/colcheia-whisper-harness/golden/` showing only additions under `crates/colcheia-whisper-harness/golden/voice/`
  and the provenance voice section; the regeneration's synthetic hash assertion

### Requirement: The frontend tolerance rule compares whole frontends at the derived line

The `frontend` sub-test SHALL compare the frontend's f32 log-mel on the
committed 30-second waveform against the fp64 reference by per-band relative
Frobenius error over 128 bands, with the committed fp32 extractor output as
the baseline. It SHALL pass only when the candidate's P50 is at most 2.5× the
baseline's P50 and at most 1e-5, and the output has no NaN or Inf; both sides
are the whole frontend, and the STFT-only spike numbers are context, never the
pass line.

#### Scenario: The frontend passes at the derived line
- **WHEN** `frontend` runs on the device
- **THEN** the candidate's P50 is 7.160292e-08 against the baseline's
  3.953915e-08 (ratio 1.811) and the sub-test passes under the derived line,
  so no fallback transform is needed
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Frontend"

#### Scenario: The fp64 reference is the same extractor in float64
- **WHEN** the fixture is generated
- **THEN** the fp64 reference is the extractor's own pipeline with its torch
  method patched to float64, because transformers 4.57.3 hardcodes
  `torch.float32` in `_torch_extract_fbank_features` and exposes no dtype
  argument
- Proved by: `extract_logmel_fp64` and `_torch_extract_fbank_features_f64`
  in `crates/colcheia-whisper-harness/scripts/make_golden.py` (read at transformers
  4.57.3, `feature_extraction_whisper.py`)

#### Scenario: The line is derived from the measured spread
- **WHEN** the two committed clips are measured — the
  thirty-second waveform and the six-second window fixture — by the
  derivation script over each run's committed arrays
- **THEN** the ratios are 1.811 on the thirty-second waveform, 2.0606 on the
  window fixture's whole log-mel and 2.298 on its content frames (2.325 with
  the floor error removed and the full denominator), the quietest class of
  value reads 2.36, the window fixture's float16 mel P50 is 3.433400e-05
  against the largest float32 content P50 1.109577e-06, and the rule reads at
  most 2.5× the baseline's P50 and at most 1e-5
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "Frontend rule
  re-derived", printed by
  `crates/colcheia-whisper/scripts/frontend_rule_derivation.py`

#### Scenario: The six-second passage reads 12 dB lower at the peak
- **WHEN** the two committed clips' peaks are read on the normalized log-mel
  scale, the scale being `(log10(mel power) + 4) / 4` over the squared
  magnitudes, so one unit is 40 dB
- **THEN** the six-second passage's peak reads 1.168948 against the
  thirty-second waveform's 1.472989, which is
  40 × (1.472989 − 1.168948) = 12.2 dB lower — the observation the line's cap
  rests on
- Proved by: `crates/colcheia-whisper-harness/results/conformance.md`, "The rule's peak difference in dB"

### Requirement: The timestamped decode sub-test runs against each voice fixture set

The decoder-timestamped sub-test SHALL run against each voice fixture set
through the golden-directory variable, comparing the engine's post-prefix
tokens with the fixture's fp32 timestamped reference token for token and
its paired segments' starts, ends and texts with the reference's, requiring
equal length and exact equality.

#### Scenario: Token and segment identity on real speech
- **WHEN** `whisper-conform decoder-timestamped` runs with the golden-directory
  variable pointing at a voice fixture set
- **THEN** it runs the timestamped greedy loop on that set's `mel_input_f16.npy`,
  compares the post-prefix tokens with `decoder_timestamped_fp32.npy` and the
  paired segments with `decoder_timestamped_segments.json`, and reports the
  generated and reference lengths, the first differing position, the stop
  reason and the segment comparison
- Proved by: the decoder-timestamped sub-test in `crates/colcheia-whisper-harness/src/bin/conform.rs` and the
  device conformance record's timestamped section (record: crates/colcheia-whisper-harness/results/conformance.md, "Timestamped decode conformance, second run")

#### Scenario: The synthetic set keeps every existing sub-test
- **WHEN** the timestamped sub-test is added
- **THEN** the synthetic set at the golden root is byte-identical and keeps
  every existing sub-test; the timestamped sub-test runs against the voice
  fixture sets, which carry its references
- Proved by: the `git diff` gate over `crates/colcheia-whisper-harness/golden` showing
  additions under `crates/colcheia-whisper-harness/golden/voice/` and the provenance voice section only

### Requirement: The frontend comparison covers a short fixture's padding region

The frontend-short sub-test SHALL compare the engine's whole log-mel on the
window fixture's short waveform, padding region included, against the fp64
reference with the fp32 extractor as baseline under the frontend rule, and
SHALL report the padding region's maximum absolute difference.

#### Scenario: The whole log-mel including the padding region is compared
- **WHEN** `whisper-conform frontend-short` runs with the golden-directory
  variable pointing at the window set
- **THEN** it reads the set's `waveform_f32.npy` (1, 96000),
  `frontend_logmel_fp64.npy` and `frontend_logmel_fp32.npy`, runs the padded
  frontend on the short waveform, compares all 3000 frames by the frontend
  rule (the candidate's P50 at most 2.5× the baseline's and at most 1e-5, no
  NaN or Inf), and reports the padding region's maximum absolute difference
  beside the whole-mel percentiles
- Proved by: the frontend-short sub-test in `crates/colcheia-whisper-harness/src/bin/conform.rs` and the
  device conformance record's short-frontend section (record: crates/colcheia-whisper-harness/results/conformance.md, "Timestamped decode conformance, second run")
