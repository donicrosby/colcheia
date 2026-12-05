## ADDED Requirements

### Requirement: Provenance records the configuration sha256

`golden/PROVENANCE.json` SHALL record `config_sha256`, the sha256 of the
checkpoint's `config.json`. The harness SHALL refuse a run when the
checkpoint's `config.json` sha256 differs from the provenance record.

#### Scenario: Config drift is refused
- **WHEN** `config.json`'s sha256 does not match `golden/PROVENANCE.json`'s `config_sha256`
- **THEN** the binary exits with a message naming both hashes before any forward runs
- Proved by: the guard code in `whisper-conform`; a host-side test with a synthetically altered config

## MODIFIED Requirements

### Requirement: The golden fixture is generated once from the pinned reference stack

`scripts/make_golden.py` SHALL generate the committed fixture on CPU from the
pinned reference stack using the checkpoint's own configuration for its shapes.

#### Scenario: The fixture carries the three encoder arrays and the three frontend arrays
- **WHEN** the committed fixture is inspected
- **THEN** it holds `mel_input_f16.npy` `(1, 128, 3000)` f16, `encoder_out_fp32.npy` and `encoder_out_f16.npy` `(1, 1500, 1280)`, `waveform_f32.npy` `(1, 480000)` f32, and `frontend_logmel_fp32.npy` and `frontend_logmel_fp64.npy` `(1, 128, 3000)`, each with a recorded sha256
- Proved by: `crates/colcheia-whisper/golden/PROVENANCE.json`

#### Scenario: Regeneration reproduces every array byte for byte
- **WHEN** the script re-runs in a CPU-only throwaway container against a copy of the committed provenance file
- **THEN** it finished in 799 s under a 3600 s timeout and all eleven committed arrays reproduce byte-identically
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "The regenerated fixture"

### Requirement: Provenance is recorded and a drifted regeneration stops

`golden/PROVENANCE.json` SHALL record the reference stack, model revision,
`config_sha256`, seeds and per-array sha256s; regeneration MUST reproduce
every hash or stop.

#### Scenario: The provenance names the reference stack
- **WHEN** the committed provenance file is read
- **THEN** it names torch 2.10.0+rocm7.13.0a20260513, transformers 4.57.3, numpy 2.2.6, the image digest, model revision `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`, seeds 20261202, device `cpu` for every array, and a sha256 per array
- Proved by: `crates/colcheia-whisper/golden/PROVENANCE.json`

#### Scenario: A drifted regeneration stops
- **WHEN** a regenerated array's hash or a recorded version differs from the committed provenance
- **THEN** the script exits with the field that changed
- Proved by: the comparison loop in `crates/colcheia-whisper/scripts/make_golden.py`

### Requirement: The conformance binary runs the encoder-side sub-tests

`whisper-conform` SHALL run `golden`, `frontend` and `property` on the HIP
device from the checkpoint directory, reading every expected shape from the
configuration record and refusing on config provenance mismatch.

#### Scenario: The three sub-tests pass and leave their summaries
- **WHEN** `golden`, `frontend` and `property` each run alone in the documented container invocation on the committed checkpoint
- **THEN** each prints a JSON summary with `pass: true` and writes `candidate.npy` (or `batch.npy`) and `summary.json` under its run directory
- Proved by: `crates/colcheia-whisper/results/conformance.md`

#### Scenario: Unknown usage is refused
- **WHEN** the binary is called with an unknown subcommand or an unexpected argument
- **THEN** it prints a usage line and exits 2
- Proved by: the argument parsing in `main` (`crates/colcheia-whisper/src/bin/conform.rs`)

### Requirement: Property checks cover determinism, finiteness and batch invariance

The `property` sub-test SHALL run on a seeded short mel whose frame count is
derived from config dimensions, and report determinism (byte-equal), NaN/Inf
and batch invariance.

#### Scenario: All three properties hold
- **WHEN** `property` runs on the autotune-off build
- **THEN** determinism is byte-equal, NaN 0 and Inf 0 on both outputs, and all sixteen per-window errors are exactly 0.0
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Property tests"

#### Scenario: A non-deterministic forward fails the sub-test
- **WHEN** two forwards on the same window differ in any byte
- **THEN** `determinism_bytes_equal` is false and the sub-test fails
- Proved by: the `deterministic && …` pass expression in `property` (`crates/colcheia-whisper/src/bin/conform.rs`)

### Requirement: Teacher-forced decoder logits stay within twice the F16 baseline's error

The `decoder-golden` sub-test MUST feed `decoder_input_ids.npy` and the
encoder output through one teacher-forced decoder forward, project the logits
with the tied table, and pass when the candidate's P50 per-row error is at
most twice the baseline's.

#### Scenario: Teacher-forced logits golden
- **WHEN** `whisper-conform decoder-golden` runs on the committed fixture
- **THEN** the candidate reads P50 6.2103e-4, baseline 4.7131e-4, ratio 1.3177, NaN 0, Inf 0, PASS
- Proved by: `whisper-conform decoder-golden` (record: `results/conformance.md`, "Teacher-forced logits golden")

### Requirement: Greedy token identity against the reference

The `decoder-greedy` sub-test MUST run `greedy_decode` on the golden mel with
the resolved prefix, compare tokens position by position with the committed
reference, and require equal length and exact equality.

#### Scenario: Token identity on the golden mel
- **WHEN** `whisper-conform decoder-greedy` runs
- **THEN** all 444 generated tokens equal the reference (`generated_len` 444, `reference_len` 444, `first_difference` 444, `stop` `max_length`)
- Proved by: `whisper-conform decoder-greedy` (record: `results/conformance.md`)

#### Scenario: End-to-end token identity follows the logits golden
- **WHEN** the greedy token-identity sub-test is run before the teacher-forced logits golden has passed
- **THEN** its result is not taken as the conformance record
- Proved by: nothing pins the ordering; the record runs the sub-tests in that order (`results/conformance.md`)

### Requirement: The golden fixture carries the decoder inputs, the reference and the baseline

`scripts/make_golden.py` MUST commit `decoder_input_ids.npy` (the forced
prefix plus the first ten reference-generated tokens, dimensions read from the
configuration record — `(1, prefix_len + 10)`, int64),
`decoder_logits_fp32.npy` (the reference, `(1, prefix_len + 10,
config.vocab_size)`) and `decoder_logits_f16.npy` (the tolerance baseline),
produced on CPU from the pinned reference image, alongside the reference's
post-prefix greedy tokens at fp32 and at F16.

#### Scenario: Regeneration reproduces the committed arrays
- **WHEN** the generator re-runs on CPU from the pinned image against a copy of the committed provenance
- **THEN** all eleven committed arrays reproduce byte-identically (799 s under a 3600 s timeout; one fp32 encoder forward alone measured 164.3 s on the box)
- Proved by: `scripts/make_golden.py` (record: `crates/colcheia-whisper/results/conformance.md`, "The regenerated fixture")

### Requirement: The reference greedy output comes from a suppression-and-argmax loop asserted against the reference's generate

The fixture generator's reference greedy decode MUST apply the config-derived
`suppress_tokens` at every step and `begin_suppress_tokens` at the first, pick
the argmax, and stop on the end-of-sequence token or `config.max_length` (the
generation config's length cap); its prefix and first 28 generated tokens MUST
equal the reference's own `generate(language="en", task="transcribe",
return_timestamps=False, do_sample=False, max_new_tokens=32)`.

#### Scenario: Manual loop matches generate
- **WHEN** `scripts/make_golden.py` runs the cross-check
- **THEN** `generate_matches_manual_prefix` is `true` and the committed reference is the manual loop's output
- Proved by: `scripts/make_golden.py` (`decoder_golden`), `golden/PROVENANCE.json`
