# conformance-harness Delta

## MODIFIED Requirements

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
- **THEN** `golden/voice/librispeech-scarlet-letter/` holds the human clip
  `1221-135767-0000` (24.85 s, 16 kHz mono) as its original FLAC,
  `golden/voice/kokoro-pride-and-prejudice/` holds the synthesized passage as
  the returned WAV, and `golden/voice/librispeech-scarlet-letter-window/` holds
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
- Proved by: `golden/voice/` and `golden/PROVENANCE.json`; the inventory test
  `test_inventory_lists_the_committed_files_with_the_fixed_sizes` and the
  committed-record test
  `test_every_set_carries_the_timestamped_references_and_its_records` in
  `test_golden_voice.py`

#### Scenario: The derived arrays are asserted, not committed
- **WHEN** a voice fixture is regenerated
- **THEN** the fp32 and f16 encoder outputs are derived from the committed
  audio and their sha256 asserted, and are not committed (no voice sub-test
  reads them); the window set's waveform and fp32/fp64 frontend log-mel are
  committed because the frontend-short sub-test reads them, and the other
  sets' waveform and frontend log-mel stay derived and asserted, not
  committed; the committed frontend mel the decode arms read is
  `mel_input_f16.npy`
- Proved by: the voice path in `scripts/make_golden.py`; the byte derivation
  in the design (extension planned; not built)

#### Scenario: The window set discriminates beam search from greedy
- **WHEN** the window set `golden/voice/librispeech-scarlet-letter-window/` is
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
- Proved by: `golden/voice/librispeech-scarlet-letter-window/` and
  `golden/PROVENANCE.json`; the numpy comparison of the committed arrays
  (extension planned; not built)

## REMOVED Requirements

### Requirement: The frontend tolerance rule compares whole frontends

Reason: restated as "The frontend tolerance rule compares whole frontends at
the derived line" with one scenario retitled; a MODIFIED block cannot drop a
scenario name.

## ADDED Requirements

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

#### Scenario: The line is derived from the measured spread
- **WHEN** the two committed clips are measured on 2026-12-11 — the
  thirty-second waveform and the six-second window fixture — by the
  derivation script over each run's committed arrays
- **THEN** the ratios are 1.811 on the thirty-second waveform, 2.0606 on the
  window fixture's whole log-mel and 2.298 on its content frames (2.325 with
  the floor error removed and the full denominator), the quietest class of
  value reads 2.36, the window fixture's float16 mel P50 is 3.433400e-05
  against the largest float32 content P50 1.109577e-06, and the rule reads at
  most 2.5× the baseline's P50 and at most 1e-5
- Proved by: `crates/colcheia-whisper/results/conformance.md`, "Frontend rule
  re-derived (2026-12-11)", printed by
  `crates/colcheia-whisper/scripts/frontend_rule_derivation.py`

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
- Proved by: the decoder-timestamped sub-test in `src/bin/conform.rs` and the
  device conformance record's timestamped section (record: crates/colcheia-whisper/results/conformance.md, "Timestamped decode conformance, second run (2026-12-11)")

#### Scenario: The synthetic set keeps every existing sub-test
- **WHEN** the timestamped sub-test is added
- **THEN** the synthetic set at the golden root is byte-identical and keeps
  every existing sub-test; the timestamped sub-test runs against the voice
  fixture sets, which carry its references
- Proved by: the `git diff` gate over `crates/colcheia-whisper/golden` showing
  additions under `golden/voice/` and the provenance voice section only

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
- Proved by: the frontend-short sub-test in `src/bin/conform.rs` and the
  device conformance record's short-frontend section (record: crates/colcheia-whisper/results/conformance.md, "Timestamped decode conformance, second run (2026-12-11)")
