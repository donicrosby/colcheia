# conformance-harness Delta

## ADDED Requirements

### Requirement: Voice fixtures carry a human recording and a synthesized passage in the golden discipline

The golden directory SHALL carry two voice fixture sets: a public-domain human
recording that carries its transcript, and a passage synthesized by Kokoro through
the local model proxy whose input text is its transcript. Each SHALL carry the
audio, the frontend mel, the reference greedy decode at fp32 that ends with the
end token by itself, the fp32/f16 agreement, and the transcript with its sha256.

#### Scenario: The two sets and their committed files
- **WHEN** the voice fixtures are inspected
- **THEN** `golden/voice/librispeech-scarlet-letter/` holds the human clip
  `1221-135767-0000` (24.85 s, 16 kHz mono) as its original FLAC, and
  `golden/voice/kokoro-pride-and-prejudice/` holds the synthesized passage as the
  returned WAV; each holds `mel_input_f16.npy` `(1, 128, 3000)` f16,
  `decoder_greedy_fp32.npy`, `decoder_greedy_f16.npy` and `transcript.txt`
- Proved by: `golden/voice/` and `golden/PROVENANCE.json`; the fixture stage's
  regeneration record

#### Scenario: The derived arrays are asserted, not committed
- **WHEN** a voice fixture is regenerated
- **THEN** the waveform, the fp32 and fp64 frontend log-mel and the fp32 and f16
  encoder outputs are derived from the committed audio and their sha256 asserted,
  and are not committed (no voice sub-test reads them); the committed frontend mel
  is `mel_input_f16.npy`, the array both arms and `decoder-greedy` read
- Proved by: the voice path in `scripts/make_golden.py`; the byte derivation in the
  design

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
- Proved by: `golden/PROVENANCE.json` (voice section); the licence sentences read
  2026-12-08

#### Scenario: The synthesized fixture's provenance
- **WHEN** the synthesized fixture's provenance is read
- **THEN** it records the model `kokoro-fastapi/kokoro` and its Apache-2.0 licence,
  the synthesis service's image digest resolved at generation, the stock voice
  `af_heart`, the speed 1.0, the request JSON's sha256, the returned audio's sha256,
  the resample method and version, and the transcript's sha256 (the input text)
- Proved by: `golden/PROVENANCE.json` (voice section); the synthesis route proven
  2026-12-08

### Requirement: A voice fixture's regeneration asserts every hash and stops on drift

The generator SHALL regenerate every derived array of a voice fixture byte for
byte and assert its recorded sha256, stopping on any drift. The human clip's bytes
SHALL be reproducible from the published archive; the synthesized audio SHALL be
treated as an input whose recorded sha256 is asserted, because two synthesis calls
do not return the same bytes.

#### Scenario: A drifted regeneration stops
- **WHEN** a regenerated voice array's hash or a recorded version differs from the
  committed provenance
- **THEN** the generator exits naming the field that changed, as the synthetic
  fixture's regeneration does
- Proved by: the comparison loop in the voice path of `scripts/make_golden.py`; a
  host test pins the stop on an altered hash

#### Scenario: The synthesized audio is an input, not a fresh draw
- **WHEN** the synthesized fixture is regenerated
- **THEN** the generator asserts the committed audio's sha256 and derives every
  array from it, never re-synthesizing (two calls return different bytes: 138734
  and 138710 for one request, read 2026-12-08)
- Proved by: the voice path in `scripts/make_golden.py`; the probe's two-call
  observation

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
- Proved by: the acceptance check in the voice path of `scripts/make_golden.py`;
  its host test; `golden/PROVENANCE.json`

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
- Proved by: the shared normalization and alignment in `scripts/voice_text.py` and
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
- **WHEN** `whisper-conform decoder-greedy` runs with `CONFORM_GOLDEN_DIR` pointing
  at a voice fixture set
- **THEN** it runs the engine encoder on that set's `mel_input_f16.npy`, compares
  the post-prefix tokens with `decoder_greedy_fp32.npy`, and reports
  `generated_len`, `reference_len`, `first_difference` and `stop`
- Proved by: `decoder_greedy` in `src/bin/conform.rs` (reads `mel_input_f16.npy`
  and `decoder_greedy_fp32.npy` from `golden_dir()`); the record's voice-fixture
  conformance section

#### Scenario: The synthetic set is untouched
- **WHEN** the voice fixtures are added
- **THEN** every array and the provenance of the synthetic set at the golden root
  are byte-identical, and the encoder-side sub-tests still run on it alone
- Proved by: `git diff` over `golden/` showing only additions under `golden/voice/`
  and the provenance voice section; the regeneration's synthetic hash assertion
