## Purpose

The `/v1/audio/speech` serving surface on the existing audio server:
an OpenAI-compatible request and response contract with every departure
stated, voice selection across preset timbres, clones and described voices,
streaming at the model's own packet framing, the existing authentication,
request logging and single-inference admission reused with a
synthesis-specific deadline, request-scoped clone intake under the existing
body caps, and the served-model table split by modality so each route
validates its own subset.

## ADDED Requirements

### Requirement: Synthesis endpoint contract

The server SHALL expose `POST /v1/audio/speech` accepting a JSON body with
`model`, `input`, `voice`, `instructions`, `response_format`, `speed` and
`stream`, plus the extensions `language`, `reference_audio`,
`reference_text` and `reference_mode`, and answering with audio bytes. A
malformed body, a wrong-typed field or an unknown field SHALL be refused 400
in the existing error envelope.

#### Scenario: A valid request answers audio

- **WHEN** a well-formed synthesis request for a served model arrives
- **THEN** the response is 200 with an audio body — proved by the serving
  crate's host route test over the stub synthesizer

#### Scenario: An unknown field is refused

- **WHEN** the body carries a field the contract does not name
- **THEN** the response is 400 in the existing error envelope naming the
  field — proved by the serving crate's host route test

### Requirement: Served-model modality

The served-model table SHALL carry a modality per entry; the synthesis route
SHALL validate `model` against the synthesis subset only, the transcription
route against the transcription subset only, and the models listing SHALL
report both. Synthesis ids SHALL read as family and size
(`qwen3-tts-customvoice-0.6`, `qwen3-tts-customvoice-1.7`,
`qwen3-tts-base-0.6`, `qwen3-tts-base-1.7`, `qwen3-tts-voicedesign-1.7`).

#### Scenario: A cross-modality id is refused

- **WHEN** a transcription id is sent to the synthesis route, or a synthesis
  id to the transcription route
- **THEN** the response is 400 in the existing envelope — proved by the
  serving crate's host allowlist test

#### Scenario: The listing reports both modalities

- **WHEN** the models listing is requested
- **THEN** every served id appears with its modality's ownership — proved by
  the serving crate's host listing test

### Requirement: Voice selection per served model

`voice` SHALL be validated per family: CustomVoice requires a listed
preset; VoiceDesign takes a description; Base requires `reference_audio`
and `reference_text` — or, with `stored-voices` on and a stored voice
named, the reference pair may be omitted. Any mismatch SHALL be refused
400 naming what the served model accepts.

#### Scenario: An unknown preset is refused

- **WHEN** `voice` names no preset in the served CustomVoice model's record
- **THEN** the response is 400 naming the recorded preset set — proved by
  the serving crate's host voice-validation test

#### Scenario: A clone without reference audio is refused

- **WHEN** a Base request carries no `reference_audio`
- **THEN** the response is 400 — proved by the serving crate's host
  voice-validation test

### Requirement: Instruction forwarding

`instructions` SHALL be forwarded only where the served model's record
grants instruction control and refused 400 otherwise.

#### Scenario: Instructions on a model without control are refused

- **WHEN** `instructions` is sent to a served model whose record grants no
  instruction control
- **THEN** the response is 400 naming the model's capability — proved by the
  serving crate's host route test

### Requirement: Speed handling

`speed` SHALL be a number with default 1.0 and recorded range [0.5, 2.0].
Out of range SHALL be refused 400 naming `speed`. Within range, `speed`
maps to a rate instruction appended to `instruct` in documented steps.
Where the served model takes no rate instruction, a `speed` other than
1.0 SHALL be refused 400 naming `speed`, never silently ignored.

#### Scenario: Speed maps to a rate instruction on a model that honors it

- **WHEN** `speed` 1.5 is sent to a CustomVoice 1.7B model whose record
  grants instruction control
- **THEN** the instruct text gains the step's rate instruction and the
  response completes normally — proved by the serving crate's host route
  test

#### Scenario: A speed other than one is refused where the model takes no rate instruction

- **WHEN** `speed` carries any value other than 1.0 on a served Base
  (clone) model, or on a CustomVoice 0.6B model
- **THEN** the response is 400 naming `speed` — proved by the serving
  crate's host route test

### Requirement: Language selection

A well-formed `language` id that the served model's configuration record
does not list SHALL be refused at the boundary with 400 naming the record's
supported language ids — never carried into composition, where an
engine-side failure for the id would surface only after the boundary.

#### Scenario: An unsupported language is refused at the boundary

- **WHEN** a request for a served CustomVoice model carries
  `"language": "ar"` — a well-formed id outside the ten languages and
  dialect ids the configuration record lists
- **THEN** the response is 400 naming the record's supported language ids,
  before any composition is scheduled — proved by the serving crate's host
  route test

### Requirement: An empty input is refused at the boundary

An `input` that is empty or whitespace-only SHALL be refused at the
boundary with 400 naming the field — the same class of client fault as an
unsupported language id, refused where the contract says it lives rather
than carried into composition.

#### Scenario: An empty or whitespace-only input is refused at the boundary

- **WHEN** a request posts an empty `input` and a whitespace-only `input`
- **THEN** both are refused with 400 naming the field, before any
  composition is scheduled — proved by the serving crate's host route test

### Requirement: Synthesis response formats

`response_format` SHALL accept `wav` (24 kHz mono 16-bit, default),
`pcm` (raw s16le), and `mp3` (MPEG-2 layer III, 24 kHz mono, 64 kbps
CBR) — the last behind the server's `mp3` feature. An unknown format
SHALL be refused 400 naming the supported set, never silently
substituted. Other compressed formats (`ogg`, `opus`) SHALL be optional
with permissively licensed encoders only.

#### Scenario: A wav response parses

- **WHEN** a non-streaming request asks for `wav`
- **THEN** the body parses as a 24 kHz mono s16 wav of the generated length —
  proved by the serving crate's host encode test

#### Scenario: An unknown format is refused

- **WHEN** `response_format` names a format the server does not support
  (e.g. `opus` without the optional feature)
- **THEN** the response is 400 naming the supported formats — proved by the
  serving crate's host route test

#### Scenario: An MP3 body carries a valid frame header

- **WHEN** synthesis completes with `response_format: mp3` and
  `content-type: audio/mpeg`
- **THEN** the first two bytes of the body are `0xFF 0xE` (MPEG audio
  frame sync word) and the response decodes through a standard MP3
  decoder to a waveform matching the one WAV encodes — proved by the
  serving crate's host format test driven by `response_format=mp3`

### Requirement: Streaming synthesis packets

With `stream` true the response SHALL be a chunked transfer of raw audio
packets at the model's own framing — one packet per four frames, 15360 bytes
of s16le 24 kHz mono audio per packet — beginning before the generation
completes; `wav` combined with `stream` SHALL be refused 400 because the
container's length is not known while the stream runs.

#### Scenario: The first packet precedes completion

- **WHEN** a streaming synthesis runs against the stub engine
- **THEN** the client reads the first packet while later frames are still
  generating — proved by the serving crate's host stream test

#### Scenario: Wav streaming is refused

- **WHEN** `stream` is true and `response_format` is `wav`
- **THEN** the response is 400 — proved by the serving crate's host route
  test

### Requirement: Synthesis admission and deadline

Synthesis SHALL run behind the existing single-inference admission and
bounded queue, with the limits configuration carrying a synthesis-specific
inference deadline and a synthesis batch cap; a synthesis that passes its
deadline SHALL be answered 503 in the existing envelope and abandoned at its
next packet boundary. The transcription inference deadline SHALL NOT be
reused as the synthesis deadline: the two are separate limits, each
configurable on its own.

#### Scenario: A slow synthesis times out

- **WHEN** a synthesis exceeds the configured deadline against a stub engine
- **THEN** the client receives 503 and the stub observes cancellation at a
  packet boundary — proved by the serving crate's host admission test

#### Scenario: The limits come from configuration

- **WHEN** the server starts with the synthesis deadline and batch cap set
  in its environment
- **THEN** the running limits equal the configuration — proved by the
  serving crate's host config test

### Requirement: Concurrent stream batching

The worker SHALL compose admitted synthesis streams into one batched decode
up to the batch cap, yielding at packet boundaries so a queued transcription
interleaves and a newly admitted stream joins the next composition; streams
beyond the cap SHALL wait in the existing bounded queue.

#### Scenario: Two streams share one composition

- **WHEN** two synthesis streams are admitted together against the stub
  engine
- **THEN** the engine observes one batched composition of two and both
  clients receive interleaved packets — proved by the serving crate's host
  batching test

### Requirement: Clone intake is request-scoped

Reference audio SHALL arrive base64-encoded under the body-byte cap and
intake deadline, decoded and resampled to 24 kHz; the conditioning is
dropped when the request ends. With `stored-voices` off, the server SHALL
NOT persist any clone, reference audio or embedding. With it on, clones
condition inline as before and the prompt may also be stored through the
voice routes.

#### Scenario: An oversized reference is refused

- **WHEN** the body with its base64 reference exceeds the byte cap
- **THEN** the existing body-limit refusal answers — proved by the serving
  crate's host intake test

#### Scenario: Nothing persists after the response

- **WHEN** a clone request completes
- **THEN** no clone state remains in the process and no file was written
  outside the configured voices directory (when `stored-voices` is on,
  a voice stored through the management route remains) — proved by the
  serving crate's host clone-lifecycle test

### Requirement: Stored voice storage

The server MAY be built with `stored-voices` (off by default). Stored
voices SHALL serialize the reference's voice-clone prompt — `ref_code`,
`ref_spk_embedding`, `x_vector_only_mode`, `icl_mode`, `ref_text` —
versioned by model id and tokenizer variant. A stored voice for one model
SHALL be refused with a typed error when another model is served.

#### Scenario: A voice stored for one model is refused by another

- **WHEN** a stored voice created for CustomVoice 0.6B is presented to a
  server serving CustomVoice 1.7B
- **THEN** the request is refused with a typed error — proved by the
  serving crate's host voice-lifecycle test

### Requirement: Stored voice retrieval

With `stored-voices` enabled, a Base-family request whose `voice` names a
stored voice SHALL skip the reference encode and use the pre-stored
voice-clone prompt. The timing record SHALL measure the saving against
the same reference served inline.

#### Scenario: A stored voice skips the reference encode

- **WHEN** a Base request names a stored voice via `voice` without
  `reference_audio`
- **THEN** synthesis completes and the timing record shows the
  reference-encode time saved — proved by a serving-crate test that
  compares first-audio latencies (stored vs inline, same reference)

### Requirement: Voice management routes

With `stored-voices` enabled, the endpoint SHALL serve `POST /v1/voices`
(reference audio and text, optional `name`; 201), `GET /v1/voices`
(names), and `DELETE /v1/voices/{name}` (204). When the feature is off,
all three routes SHALL answer 404.

#### Scenario: A stored name persists across restarts

- **WHEN** a voice is stored, the server restarts, and `GET /v1/voices`
  runs
- **THEN** the stored name appears — proved by a serving-crate test that
  writes, restarts and reads

### Requirement: Voice name and cap validation

A name SHALL match `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`; a name that
fails the pattern, is empty, or contains a path separator SHALL be
refused 400. Caps (`COLCHEIA_VOICES_MAX` and `COLCHEIA_VOICES_MAX_BYTES`)
SHALL be checked before storage; exceeding a cap SHALL return 507 naming
the variable.

#### Scenario: A malformed name is refused

- **WHEN** a voice route receives a name containing `..`, a leading dot,
  a path separator (a slash or a percent-encoded `%2F` in a `DELETE`
  path segment), or a name over the 64-character bound
- **THEN** each is refused 400 naming the field, and none touches the
  voices directory — proved by the serving crate's host route test

### Requirement: Stored voice data obligations

A stored voice is biometric data. The server SHALL NOT write any stored
voice content (reference audio bytes, reference text, embedding bytes, codec tokens) to
the request log. Deletion through `DELETE /v1/voices/{name}` SHALL remove
the stored file; a subsequent `GET /v1/voices` SHALL NOT list the name.
After deletion, a synthesis request naming the voice SHALL answer 404.
The voices directory SHALL be documented as the operator's responsibility
to protect and back up.

#### Scenario: Deletion removes the stored voice

- **WHEN** a stored voice is deleted through `DELETE /v1/voices/{name}`
- **THEN** the file is absent from the voices directory and the name is
  absent from the `GET` listing — proved by the serving crate's host
  voice-lifecycle test

#### Scenario: A synthesis naming a deleted voice is refused

- **WHEN** a voice is deleted through `DELETE /v1/voices/{name}` and a
  synthesis request names it
- **THEN** the response is 404 — proved by the serving crate's host
  voice-lifecycle test

### Requirement: Synthesis disconnect handling

When a streaming client's connection closes, that stream's generation SHALL
stop at its next packet boundary and its slot be released while the
remaining streams of the composition continue; this departure from the
transcription rule that an in-flight composition runs to completion is
recorded here because a synthesis runs for minutes.

#### Scenario: A dropped client cancels its stream

- **WHEN** the client disconnects mid-stream against the stub engine
- **THEN** the stub observes that stream's cancellation within one packet and
  the other streams complete — proved by the serving crate's host disconnect
  test

### Requirement: Synthesis auth and logging reuse

The synthesis route SHALL sit behind the existing bearer-token
authentication and request logger with no new mechanism: an absent or wrong
token SHALL answer exactly as the transcription route answers, and a
synthesis request SHALL appear in the request log with its model and
outcome.

#### Scenario: The token rules are the existing ones

- **WHEN** a synthesis request carries no token or a wrong token
- **THEN** the 401 bodies are identical to the transcription route's —
  proved by the serving crate's host auth test extended to the synthesis
  route
