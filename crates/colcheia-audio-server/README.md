# colcheia-audio-server

The OpenAI-compatible audio transcription server: it serves the engine's
long-form transcription over HTTP, with the reference's request and response
shapes so existing clients call it unmodified.

The crate is a library (`lib.rs`: routes, intake, validation, encoders) plus
one binary (`main.rs`) that settles the startup configuration and the device,
then listens.

## Build

```sh
cargo build --release -p colcheia-audio-server
```

The engine is the default feature. Without it (`--no-default-features`) the
binary still starts and binds, but serves an empty router — no transcription
route, no engine; that build is for host tests.

At startup the binary settles the model input through the executor's
resolution — a remote reference fetched into the shared model home, a local
directory read as it stands — settles a compute device, loads the served
engine through the registry, and binds the listener last. The served line has
been measured on the ROCm runtime only; the CUDA runtime and the CPU runtime
are not measured for this server.

## Run

The binary is `colcheia-audio-server`. It reads its configuration from long
flags and their mirrored environment variables — there is no config file —
prints `colcheia-audio-server listening on <addr> on <device>`, and serves
until killed. Startup fails fast: a missing required input, a malformed
`--bind`/`COLCHEIA_BIND`, a refused model input, or an absent device is a
startup error, not a runtime one. The full configuration, including the
required inputs, is demanded in every build mode, also without `engine`.

## Configuration

Every input arrives by long flag or by its mirrored environment variable; a
flag wins over a variable, a variable over the default. One input — the
bearer token — is environment-only, never a flag: a flag's value is visible
in the process list. The flags parse with clap's derive API, pinned at
4.6.10 in the crate's manifest.

| Input | Flag | Variable | Default | Meaning |
|---|---|---|---|---|
| The model input | `--model` | `MODEL` | **required** | A remote reference (`org/name`) resolved through the shared model home, or an existing local directory read as it stands. A missing input is a startup error naming the model input. |
| The engine type | `--engine` | `ENGINE` | required with a local directory | The engine that reads the model: a local directory carries no statement of it; with a remote reference the architecture resolves from the model's own configuration, unless an engine is named explicitly. An unknown name is a startup error naming the registered set. |
| The revision pin | `--revision` | `REVISION` | unset — latest | A full commit sha or a tag name, taken exactly as given; a pin takes a remote reference only. Anything else is a startup error naming the revision input. |
| The voice-activity detector's weights | `--detector-weights` | `VOICE_ACTIVITY_BASELINE_WEIGHTS` | **required** | File holding the detector's weights, resolved beside a local model directory or fetched with a remote reference. |
| The bind address | `--bind` | `COLCHEIA_BIND` | `127.0.0.1:8000` | Address and port the listener binds. A value that is not an `address:port` pair is a startup error. |
| The bearer token required by every request | *(environment-only)* | `COLCHEIA_API_TOKEN` | unset | Optional bearer token (see the exposure rule below). |
| The bounded queue's capacity | *(environment-only)* | `COLCHEIA_QUEUE_CAPACITY` | 8 waiting requests | How many requests may wait for the single inference worker before an arrival is answered 429. |
| The queue-wait deadline | *(environment-only)* | `COLCHEIA_QUEUE_WAIT_SECS` | 30 | Seconds a request may wait in the queue before it is refused. |
| The inference deadline | *(environment-only)* | `COLCHEIA_INFERENCE_DEADLINE_SECS` | 600 | Seconds one inference may run before its request is answered 503; the in-flight composition still runs to completion. |
| The response-write deadline | *(environment-only)* | `COLCHEIA_WRITE_DEADLINE_SECS` | 30 | Seconds one response write may stall before it is abandoned. |
| The upload deadline | *(environment-only)* | `COLCHEIA_UPLOAD_DEADLINE_SECS` | 60 | Seconds reading, decoding and resampling one upload may take before its slot returns and it is refused. |

The model home is not an input of this crate: the executor resolves it when
it settles a remote source — from `HF_HUB_CACHE`, then
`HUGGINGFACE_HUB_CACHE`, then the hub home's `hub` directory (`HF_HOME`, else
`XDG_CACHE_HOME/huggingface`, else the platform's cache home) — fetching only
the files the engine declares absent.

Every refused input stops startup before any device opens and before any
request, naming the failing input only. The five serving limits take a
positive whole number of seconds (a positive count for the queue's capacity);
anything else — a value that is not a whole number, zero, or a negative — is
a refused input naming the variable and the value. A whole number the limit's
consumer cannot represent — a queue capacity past the sync semaphore's permit
ceiling, a deadline past the instant arithmetic — is refused the same way. A
set-but-empty or non-UTF-8 value refuses the same way: only an unset variable
settles the default. `COLCHEIA_BIND` and `COLCHEIA_API_TOKEN` keep their
documented empty-as-unset convention. The served engine is whatever the
registry resolved: the binary names no architecture outside the facade's
registration, and the load is the proof of presence.

Unknown environment variables are not refused; configuration is exactly the
inputs above.

### The exposure rule

The token is settled at startup and compared on every request. When
`COLCHEIA_API_TOKEN` is set, a request is answered 401 unless it carries the
token as an `Authorization: Bearer` credential and the presented token's
SHA-256 digest matches the configured token's digest in constant time; when
it is unset, requests are served unauthenticated and the
server must not leave loopback — a bind address that leaves loopback with
`COLCHEIA_API_TOKEN` unset or empty is refused at startup:

```
refusing to bind <addr> without COLCHEIA_API_TOKEN: a non-loopback bind requires a bearer token
```

The default bind is loopback, where no token is needed; exposing the server
is an explicit configuration choice that requires one.

## Limits and deadlines

Refusals carry `Retry-After` only where a retry can succeed: a full intake
slot answers `429` with `Retry-After: 1`, and nothing else sets the header.

| Limit | Value | Over it |
|---|---|---|
| Request body | 25 MiB | `413` |
| Content type | `multipart/form-data` only | `400` naming the file field for anything else |
| Intake concurrency | 2 requests, each holding its slot through decode | `429 rate_limit_exceeded`, `Retry-After: 1` |
| Non-file fields | at most 32, each at most 8 KiB | `400` naming the field |
| Decoded audio, per request | 30 minutes | `400` naming the file field |
| Intake deadline | 60 s, checked between files | `408` |
| Engine admission | ≤ 30 minutes decoded audio | `400` |
| Undecodable container or codec | — | `415 unsupported_audio_format` |

The caps on the body, the fields and the decoded duration bound what one
request can hold, and the two intake slots bound the decode work and memory
in flight; there is no other memory budget.

Inference itself is serialized: one transcription runs at a time, with no
per-request inference deadline. The endpoint's change also specifies a
bounded admission queue, capped at 8, and a fault latch that turns a
persistent device fault into fail-fast `503`s; neither is wired into this
build. Until the queue lands, nothing bounds the post-intake wait beyond the
one-inference-at-a-time lock, and there is no latch to trip.

## Routes

- `GET /v1/models` — `200` with the served-model list, one entry.
- `POST /v1/audio/transcriptions` — the transcription endpoint.

Any other path answers the fallback's `404` envelope; there is no health
route in this build.

## Calling the endpoint

```sh
curl -s http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=whisper-1 \
  -F file=@clip.wav
```

`file` is multipart form data, one part, with a filename and a content type.
A body without a `file` part, or with two, is a `400`.

### Request fields

| Field | Rule |
|---|---|
| `model` | Required. `whisper-1`, or `whisper-large-v3-turbo` accepted beside it; anything else answers `404 model_not_found`. |
| `response_format` | `json` (default), `text`, `verbose_json`, `srt`, or `vtt`; anything else is a `400`. |
| `language` | Only `en`; anything else is a `400`. |
| `temperature` | Only `0` (or omitted) — the served line is greedy; anything else is a `400`. |
| `timestamp_granularities[]` | Only `segment` (word timestamps are not produced); present without `response_format=verbose_json` is a `400`. |
| `stream` | Boolean, default `false`. With `true` the server answers `text/event-stream` and streams the transcript as it is composed (see Responses). |
| `prompt` | Only empty (or omitted); any non-empty value is a `400`. |
| unknown fields | Ignored — additive fields the reference accepts pass through. |

A scalar field sent more than once is a `400` naming the field.

### Responses

`json` (the default), the whisper-1 shape:

```json
{"text": "The transcript of the whole recording."}
```

`verbose_json`:

```json
{
  "task": "transcribe",
  "language": "english",
  "duration": 24.85,
  "text": "The transcript of the whole recording.",
  "segments": [
    {"id": 0, "start": 0.0, "end": 5.32, "text": "The transcript", "temperature": 0.0}
  ]
}
```

`text` is the transcript alone. `srt` and `vtt` are subtitle cues whose times
are floored to whole milliseconds so a cue never starts after it ends.

A `stream=true` answer is `text/event-stream`: one `transcript.text.delta`
event per segment as its window completes, then a `transcript.text.done` event
with the full `text`, `languages: [{"code":"en"}]` and
`usage: {"type":"duration","seconds":…}`. The events are framed by axum's SSE
responder; the channel-backed event stream adapts through tokio-stream, pinned
at 0.1.19 in the crate's manifest.

### Errors

Every error body is the reference's envelope:

```json
{"error": {"message": "…", "type": "…", "param": "…", "code": "…"}}
```

| Status | Meaning |
|---|---|
| `400` | Invalid request — a named field, or engine admission. |
| `404` | Unknown model id, or an unknown path. |
| `408` | Intake deadline. |
| `413` | Body over 25 MiB. |
| `415` | An undecodable container or codec. |
| `429` | Every intake slot is in use, with `Retry-After: 1`. |
| `500` | Engine failure. |

## Deviations from the reference

- **The `verbose_json` subset.** Segments carry `id`, `start`, `end`,
  `text`, `temperature` only. `seek`, `tokens`, `avg_logprob`,
  `compression_ratio`, `no_speech_prob` are omitted: the engine's segments
  carry times and text, and the greedy line produces no logprobs or speech
  probabilities. There are no word timestamps.
- **The codec gaps.** Decoding goes through the shared audio decode crate:
  WAV and raw PCM, MP3, FLAC, AAC in MP4/M4A, Vorbis in Ogg, and Matroska.
  Opus and WebM are not decodable and answer `415`.
- **The rejected fields.** `include[]`, `chunking_strategy`,
  `known_speaker_names[]`, `known_speaker_references[]`, `diarization`,
  `keywords`, `languages`, and a non-empty `prompt` are refused with `400` —
  none of logprobs, server VAD, diarization, or prompting is served.
- **English only.** The served line transcribes English; any other
  `language` value is a `400`.
- **The models list.** One model is served, listed as `whisper-1`;
  `whisper-large-v3-turbo` is accepted for the same model beside the listed
  id. Clients that enumerate models see the listed id.

## Security posture

- The default bind is loopback; exposing the server is an explicit
  configuration choice that requires the token (see the exposure rule).
- The token is settled at startup and compared on every request (see the
  exposure rule), so bind accordingly.
- The caps, intake slots, and deadlines bound what one request can hold,
  the decode work in flight, and the wait per request.
- Log discipline: one structured line per request, metadata only — the
  request counter, status, duration, queue wait, uploaded bytes, decoded
  seconds, model id, response format, stream flag, composition wall and on
  failure the error class — written to the logging subscriber's default
  stream, stdout, in its standard text format: the timestamp, the level,
  the target and the fields as `key=value` pairs. No audio bytes, transcript text, prompt text or bearer
  token enter a log line.

## Dependencies

| Crate | What it is for | Pin |
|---|---|---|
| `sha2` | SHA-256 digests of the presented and configured bearer tokens, so the constant-time compare runs on fixed-length inputs | `=0.10.9` |
| `subtle` | The constant-time comparison of the bearer tokens' fixed-length SHA-256 digests, in request authentication | `=2.6.1` |
| `tracing` | The logging facade: each request's metadata is recorded as one event on the crate's own target, and the crate formats no line itself | `=0.1.45` |
| `tracing-subscriber` | The logging subscriber installed once at startup, encoding each event in its standard format: the timestamp, the level, the target and the fields as `key=value` pairs | `=0.3.24` |

## Measurement

The engine's speed against the CTranslate2 baseline is the harness record
`crates/colcheia-whisper-harness/results/rtf.md`; numeric conformance is
`crates/colcheia-whisper-harness/results/conformance.md`. Server-side
per-request overhead is not measured; the records carry the engine's figures
with their conditions.

## Test

```sh
cargo test -p colcheia-audio-server
```
