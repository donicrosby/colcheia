## MODIFIED Requirements

### Requirement: The baseline is CTranslate2 encode at float16 on one unbatched mel

The baseline SHALL be `WhisperModel.encode` from CTranslate2 4.8.2 at
`compute_type="float16"` in its own throwaway container, fed one unbatched mel
of shape `(config.num_mel_bins, config.max_source_positions × hop_length /
sampling_rate)` as float32 (encode adds the batch dimension itself), timed by
wall clock between `torch.cuda.synchronize()` brackets with the same ten-call
warm-up and five repetitions.

#### Scenario: The baseline service names its versions and contract
- **WHEN** the baseline service reports ready
- **THEN** its line carries the CTranslate2, faster-whisper, torch and HIP versions, the input shape `[128, 3000]`, dtype `float32` and the model snapshot, and the runner refuses to proceed on any mismatch
- Proved by: `serve_encoder` in `crates/colcheia-whisper/scripts/rtf_baseline.py` and the contract check in `main_encoder` (`crates/colcheia-whisper/scripts/run_rtf_measurement.py`)

#### Scenario: The recorded baseline versions
- **WHEN** the recorded sessions ran
- **THEN** the baseline was CTranslate2 4.8.2, faster-whisper 1.2.1, torch 2.14.0+rocm10.1.0, HIP 7.16.26385, on the faster-whisper-large-v3-turbo snapshot with the models volume mounted read-only
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Protocol"

### Requirement: Decoder-line RTF is the encoder plus decoder wall clock over the 30-second window

The decoder line MUST report `RTF = (encoder_time + decoder_time) / 30.0`,
where the encoder time is the full encoder forward and the decoder time the
production greedy loop's wall clock, each bracketed by a device sync inside
one rep, on the committed golden mel at batch 1 with the production prefix and
`max_length` from `config.max_length` (generation config).

#### Scenario: End-to-end RTF
- **WHEN** the interleaved decoder-line session runs its five timed reps per arm
- **THEN** the candidate's end-to-end median is 5.993635 s (min 5.822075), RTF 0.199788, over the fixture's 444 generated tokens
- Proved by: `scripts/run_rtf_measurement.py --line decode` driving `whisper-rtf decode-serve` (record: `crates/colcheia-whisper/results/rtf.md`, "Decoder line (greedy, autotune off)")

### Requirement: The decoder line interleaves the candidate with the CTranslate2 greedy baseline in one session

The baseline arm MUST be CTranslate2 4.8.2 `Whisper.generate` with greedy
search, using `config.max_length` for the length cap and the candidate's
forced prefix for prompts. Arms MUST alternate candidate and baseline so drift
hits both.

#### Scenario: Baseline and ratio
- **WHEN** the baseline's five reps are interleaved with the candidate's
- **THEN** the baseline median is 1.136068 s (min 1.101261), RTF 0.037869, and the candidate/baseline ratio is 5.276× by medians (5.287× by minima)
- Proved by: `scripts/rtf_baseline.py serve --decode greedy` and the runner (record: `results/rtf.md`, decoder-line table)

### Requirement: The breakdown is a separate instrumented pass

The harness SHALL measure the breakdown in its own pass with `client.sync()`
at every observer boundary, ten instrumented warm-ups and five repetitions,
reporting the instrumented total beside the stem plus positional embedding,
the block loop, the final LayerNorm, each of `config.encoder_layers` blocks
with the slowest by median, the block-loop sync overhead and one observed
block's attention and MLP split. The instrumented total SHALL be marked
`instrumented: true`.

#### Scenario: The breakdown reports stages, blocks and one block's split
- **WHEN** `breakdown` runs at batch 1 with the unfold + GEMM stem
- **THEN** the instrumented total is 0.348891 s median against the
  uninstrumented 0.326819 s (6.8 % sync overhead); stem plus positional
  0.011649 s (3.34 %), block loop 0.336018 s (96.31 %), final norm 0.000380 s
  (0.11 %); block 0 attention 81.4 % and MLP 18.6 % of the sampled block
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Breakdown", and the
  unit test `breakdown_records_the_instrumented_full_forward_separately`

#### Scenario: An unexpected boundary count is an error
- **WHEN** an instrumented repetition yields other than three stage spans,
  two branch spans and 32 non-zero block spans with block 0 first
- **THEN** the harness returns an error instead of a breakdown
- Proved by: the checks in `time_breakdown`
  (`crates/colcheia-whisper/src/bin/rtf.rs`)
