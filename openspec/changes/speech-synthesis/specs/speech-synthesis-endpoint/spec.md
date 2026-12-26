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

`voice` SHALL be validated against the served model: a CustomVoice request
requires a preset name the loaded configuration record lists and refuses
anything else; a VoiceDesign request requires the description in `voice`; a
Base request omits `voice` and requires `reference_audio`, with
`reference_text` required unless `reference_mode` is `x_vector_only`. A
mismatch SHALL be refused 400 naming what the served model accepts.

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

`response_format` SHALL accept `wav` for a non-streaming response — a 24 kHz
mono 16-bit container — and `pcm` for raw s16le bytes; the OpenAI default
`mp3` and every other format SHALL be refused 400 naming the supported set,
never silently substituted.

#### Scenario: A wav response parses

- **WHEN** a non-streaming request asks for `wav`
- **THEN** the body parses as a 24 kHz mono s16 wav of the generated length —
  proved by the serving crate's host encode test

#### Scenario: An unsupported format is refused

- **WHEN** `response_format` is `mp3` or absent
- **THEN** the response is 400 naming `wav` and `pcm` — proved by the serving
  crate's host route test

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

Inline reference audio SHALL arrive base64-encoded in the JSON body under
the existing body-byte cap and intake deadline, decoded and resampled to
24 kHz by the existing intake path; the computed conditioning SHALL be
dropped when the request ends, and the server SHALL NOT persist any clone,
reference audio or derived embedding — a stored voice would be biometric
data, and persistent storage is outside this change.

#### Scenario: An oversized reference is refused

- **WHEN** the body with its base64 reference exceeds the byte cap
- **THEN** the existing body-limit refusal answers — proved by the serving
  crate's host intake test

#### Scenario: Nothing persists after the response

- **WHEN** a clone request completes
- **THEN** no clone state remains in the process and no file was written —
  proved by the serving crate's host clone-lifecycle test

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
