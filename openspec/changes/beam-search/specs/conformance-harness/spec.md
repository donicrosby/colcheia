## MODIFIED Requirements

### Requirement: Voice fixtures carry a human recording and a synthesized passage in the golden discipline

The golden directory SHALL carry three voice fixture sets: a public-domain
human recording that carries its transcript, a passage synthesized by Kokoro
through the local model proxy whose input text is its transcript, and a window
cut from that recording on which the reference's beam decode differs from its
greedy decode. Each SHALL carry the audio, the frontend mel, the reference
greedy decode at fp32 ending with the end token, the fp32/f16 agreement, and
the transcript with its sha256.

#### Scenario: The two sets and their committed files
- **WHEN** the voice fixtures are inspected
- **THEN** `golden/voice/librispeech-scarlet-letter/` holds the human clip
  `1221-135767-0000` (24.85 s, 16 kHz mono) as its original FLAC,
  `golden/voice/kokoro-pride-and-prejudice/` holds the synthesized passage as
  the returned WAV, and `golden/voice/librispeech-scarlet-letter-window/` holds
  the window set; each holds `mel_input_f16.npy` `(1, 128, 3000)` f16,
  `decoder_greedy_fp32.npy`, `decoder_greedy_f16.npy`,
  `decoder_beam_w5_fp32.npy`, `decoder_beam_w5_score_fp32.npy`,
  `decoder_beam_w2_fp32.npy`, `decoder_beam_w2_score_fp32.npy` and
  `transcript.txt`
- Proved by: `golden/voice/` and `golden/PROVENANCE.json`; the inventory check
  in `test_golden_voice.py`

#### Scenario: The derived arrays are asserted, not committed
- **WHEN** a voice fixture is regenerated
- **THEN** the waveform, the fp32 and fp64 frontend log-mel and the fp32 and f16
  encoder outputs are derived from the committed audio and their sha256 asserted,
  and are not committed (no voice sub-test reads them); the committed frontend mel
  is `mel_input_f16.npy`, the array both arms and `decoder-greedy` read
- Proved by: the voice path in `scripts/make_golden.py`; the byte derivation in the
  design

#### Scenario: The window set discriminates beam search from greedy
- **WHEN** the window set `golden/voice/librispeech-scarlet-letter-window/` is
  inspected and its committed arrays are compared
- **THEN** it holds `1221-135767-0000-6s-12s.flac` (six seconds, 16 kHz mono
  FLAC), `transcript.txt`, `mel_input_f16.npy`, `decoder_greedy_fp32.npy`,
  `decoder_greedy_f16.npy`, `decoder_beam_w5_fp32.npy`,
  `decoder_beam_w5_score_fp32.npy`, `decoder_beam_w2_fp32.npy` and
  `decoder_beam_w2_score_fp32.npy` (nine files with the audio), and its beam
  reference differs from its greedy reference in token ids at both width 5 and
  width 2
- Proved by: `golden/voice/librispeech-scarlet-letter-window/` and
  `golden/PROVENANCE.json`; the numpy comparison of the committed arrays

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
- Proved by: `golden/PROVENANCE.json` (voice section); the provenance checks in
  `test_golden_voice.py`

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
- Proved by: the comparison loop in the voice path of `scripts/make_golden.py`; a
  host test pins the stop on an altered hash

#### Scenario: The synthesized audio is an input, not a fresh draw
- **WHEN** the synthesized fixture is regenerated
- **THEN** the generator asserts the committed audio's sha256 and derives every
  array from it, never re-synthesizing (two calls return different bytes: 138734
  and 138710 for one request, read 2026-12-08)
- Proved by: the voice path in `scripts/make_golden.py`; the probe's two-call
  observation

#### Scenario: The window audio is a sample-exact cut of its parent
- **WHEN** the window fixture is regenerated from its committed audio and its
  parent's committed FLAC
- **THEN** the generator asserts the window audio's recorded sha256 and byte
  count as an input's and derives every array from those bytes without
  re-cutting; decoding both FLAC files as signed 16-bit samples and as float32
  gives exactly the parent's 96000 samples from `start_seconds` 6 up to
  `end_seconds` 12
- Proved by: the input hash and length assertions in `scripts/golden_voice.py`;
  the window cut checks in `test_golden_voice.py`
