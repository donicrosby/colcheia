## Purpose

The Qwen3-TTS 12 Hz engine: a configuration record built from each
checkpoint's own files, a safetensors loader following the whisper
checkpoint loader's shape, the byte-level text tokenizer, the talker decoder
with its dual-track text and codec input, the multi-token prediction module,
the causal code-to-waveform vocoder, voice conditioning for preset timbres,
clones and described voices, the generation loop with its recorded sampling
controls, streaming packet framing, long-form limits, and backend-agnostic
operation as a registered executor architecture.

## ADDED Requirements

### Requirement: Synthesis configuration record

A configuration record built from the checkpoint's `config.json` and
`generation_config.json` SHALL drive every synthesis module, the loader and
the harnesses, so the engine loads any released Qwen3-TTS 12 Hz checkpoint
whose dimensions those files name, refusing unsupported settings with a
typed error.

#### Scenario: The record carries what the files name

- **WHEN** the CustomVoice 0.6B fixture configuration is read
- **THEN** the record holds 28 talker layers at width 1024, 16 query heads
  and 8 key/value heads of 128, codec vocabulary 3072, 16 code groups, text
  vocabulary 151936 at width 2048, the nine preset speaker ids, the sampling
  defaults, and the vocoder dimensions — proved by the crate's host
  configuration test

#### Scenario: An unsupported setting is refused

- **WHEN** a configuration file names a setting the record does not support
- **THEN** loading fails with a typed error naming the field — proved by the
  crate's host configuration test

### Requirement: Synthesis checkpoint loading

The loader SHALL cross-check each safetensors file's header against the
configuration record before any tensor moves, apply tensors through a key
remapper with applied, missing and unused counts asserted against the
record's derivation, and refuse a checkpoint whose tensor prefixes do not
match the record's family. Synthesis checkpoints SHALL resolve from the
shared model home through the executor's checkpoint resolution, and the
loader SHALL be registered in the executor's loader registry.

#### Scenario: The header is the oracle

- **WHEN** a CustomVoice checkpoint loads
- **THEN** the applied count equals the record's derivation, nothing is
  missing, and every unused name belongs to a prefix the record names —
  proved by the crate's host loader test over a committed header snapshot

#### Scenario: A family mismatch is refused

- **WHEN** a checkpoint lacking the speaker-encoder prefixes loads against a
  Base record, or carrying them against a CustomVoice record
- **THEN** the load fails with a typed error — proved by the crate's host
  loader test

### Requirement: Byte-level text tokenizer

The engine SHALL tokenize input text with the byte-level BPE the checkpoint
ships in `vocab.json` and `merges.txt`, plus the special ids the record
carries, producing token ids identical to the reference processor's. No
phonemizer or other text front end SHALL exist: text enters as these tokens.

#### Scenario: Ids match the reference

- **WHEN** the fixture texts tokenize
- **THEN** the ids equal the committed reference fixtures generated from the
  pinned reference processor — proved by the crate's host tokenizer test

### Requirement: Talker decoder

The talker SHALL compute codebook-0 logits over the codec vocabulary per
frame from the dual-track input: each position's text-track embedding (text
vocabulary at width 2048 projected into the talker width) added to the codec
track (the previous frame's aggregated codebook embeddings). It SHALL run
the recorded number of layers of grouped-query attention with the
interleaved multi-section rotary embedding the record names, RMSNorm and
SwiGLU blocks, incrementally through an executor cache slot.

#### Scenario: Incremental equals full context

- **WHEN** the same prefix runs once whole and once frame by frame through a
  cache slot
- **THEN** the per-frame logits agree within the fixture tolerance — proved
  by the crate's host decoder test

#### Scenario: Logits agree with the reference

- **WHEN** identical prefixes are teacher-forced through the engine and the
  pinned reference
- **THEN** the logits agree within the parity threshold — proved by the
  parity record the synthesis-parity capability specifies

### Requirement: Multi-token prediction module

For every talker frame the code predictor SHALL emit codebooks 1 through 15:
a small decoder of the recorded depth and width that takes the talker hidden
state through an input projection and each previous codebook's token through
that step's own embedding table, reading that step's own output head over
the per-codebook vocabulary.

#### Scenario: Every frame is complete

- **WHEN** one frame generates
- **THEN** all 16 codebook ids are present, and under teacher forcing each
  codebook's logits agree with the reference within the parity threshold —
  proved by the parity record and the crate's host predictor test

### Requirement: Code-to-waveform vocoder

The vocoder SHALL decode 16-codebook frames into 24 kHz mono waveform
through the causal decoder the tokenizer checkpoint ships — the sliding
window transformer and the upsampling convolution stack, 1920 samples per
frame — incrementally at packet granularity with left-context state, and its
incremental output SHALL equal a whole-sequence decode of the same codes
within tolerance.

#### Scenario: Codes decode to the reference waveform

- **WHEN** committed reference codes decode
- **THEN** the waveform agrees with the reference output within the fixture
  tolerance — proved by the crate's host vocoder test

#### Scenario: Incremental decode equals whole decode

- **WHEN** the same codes decode once whole and once packet by packet
- **THEN** the concatenated packets equal the whole output within tolerance —
  proved by the crate's host vocoder test

### Requirement: Voice conditioning

The prompt SHALL compose per family from the record: CustomVoice embeds the
preset speaker id the record names and takes instruction text only where the
record grants instruction control; Base conditions on the reference audio
through the speaker encoder's x-vector, the in-context reference frames with
their transcript, or both as the request's mode selects; VoiceDesign takes
the description as instruction text. Unsupported combinations SHALL fail
with a typed error.

#### Scenario: The preset prompt carries the recorded speaker id

- **WHEN** a CustomVoice prompt composes for a recorded preset
- **THEN** the codec prefill carries that speaker id's embedding — proved by
  the crate's host prompt-composition test against the reference fixture

#### Scenario: The x-vector matches the reference

- **WHEN** the speaker encoder runs on fixture reference audio
- **THEN** the 1024-dimension x-vector agrees with the reference encoder's
  within tolerance — proved by the crate's host speaker-encoder test

### Requirement: Generation and sampling controls

The generation loop SHALL sample with the recorded controls — temperature,
top-k, top-p, repetition penalty, the codec end-of-speech id as the stop, the
recorded suppression of the codec vocabulary's top id range, and the minimum
frame count — SHALL be deterministic given a fixed seed, and SHALL cap
generated frames at the record's maximum.

#### Scenario: A seed reproduces

- **WHEN** the same input, seed and controls run twice
- **THEN** both runs produce identical code sequences — proved by the crate's
  host generation test on the default runtime

#### Scenario: The stop token ends the loop

- **WHEN** the end-of-speech id is sampled
- **THEN** generation stops at that frame and the codes decode to a complete
  waveform — proved by the crate's host generation test

### Requirement: Streaming packet framing

In streaming mode the engine SHALL emit audio in packets of four frames —
about 320 ms each at 12.5 frames per second — as soon as each packet's frames
decode, starting from the first characters of input, and SHALL stop a stream
at a packet boundary when its cancellation is signaled.

#### Scenario: Packets arrive in order

- **WHEN** a streaming generation runs
- **THEN** packets of four frames' audio arrive sequentially and concatenate
  to the non-streaming output of the same seed within the fixture tolerance
  — proved by the crate's host streaming test

#### Scenario: Cancellation stops within one packet

- **WHEN** cancellation is signaled mid-stream
- **THEN** the loop stops at the next packet boundary — proved by the crate's
  host streaming test

### Requirement: Long-form limits

Synthesis SHALL ride the model's own long-context handling in a single
generation, bounded by the record's position limit and maximum frame count,
with no sentence-level chunking; an input whose prompt and maximum frames
cannot fit the position limit SHALL fail with a typed error before any decode
runs.

#### Scenario: An over-budget input is refused

- **WHEN** the input's tokens plus the record's maximum frames exceed the
  talker's position limit
- **THEN** the request fails with a typed error naming the bound — proved by
  the crate's host limit test

#### Scenario: A long single generation completes

- **WHEN** a request inside the limits generates on the device
- **THEN** one generation completes and its audio is finite and whole —
  proved by the device run's record under the synthesis-measurement
  capability

### Requirement: Backend-agnostic synthesis

The synthesis crate SHALL name no accelerator backend and exclude none: the
shared test-backend environment variable selects the runtime for tests and
benchmarks, the production path takes the executor's device, and a runtime
not measured is recorded as not measured.

#### Scenario: The suite runs on the default runtime

- **WHEN** the test suite runs with the variable unset
- **THEN** every test runs on the default runtime and each test name carries
  the selected runtime — proved by `cargo test -p colcheia-qwen3-tts`
