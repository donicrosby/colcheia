# colcheia-audio-server

The OpenAI-compatible audio transcription server: it serves the engine's
long-form transcription over HTTP, with the reference's request and response
shapes so existing clients call it unmodified.

The crate is a library (`lib.rs`: routes, intake, validation, encoders) plus
one binary (`main.rs`) that settles the startup configuration and the device,
then listens.

## Build

```sh
cargo build --release -p colcheia-audio-server --features real-engine
```

The `real-engine` feature compiles the inference engine in. Without it the
binary still starts and binds, but serves an empty router — no transcription
route, no engine.

At startup the binary settles a compute device and configures it for the
checkpoint, then loads the transcriber from the model home. The served line
has been measured on the ROCm runtime only; the CUDA runtime and the CPU
runtime are not measured for this server.

The checkpoint resolves from the engine's shared model home (see
Configuration); a cold home fetches, a warm home loads.

## Run

The binary is `colcheia-audio-server`. It reads its entire configuration
from the environment at startup — there is no config file — prints
`colcheia-audio-server listening on <addr>`, and serves until killed.
Startup fails fast: a malformed `COLCHEIA_BIND` or an absent device is a
startup error, not a runtime one.

## Configuration

| Variable            | Default                    | Meaning |
|---------------------|----------------------------|---------|
| `COLCHEIA_BIND`     | `127.0.0.1:8398`           | Address and port the listener binds. |
| `COLCHEIA_MODEL_HOME` | `~/.cache/colcheia/models` | Root of the shared model home the checkpoint resolves from. |
| `COLCHEIA_API_TOKEN`  | unset                      | Optional bearer token (see the token rule below). |

Unknown environment variables are not refused; configuration is exactly the
three variables above.

### The token rule

- `COLCHEIA_API_TOKEN` **unset**: no request carries authentication; every
  route answers without it.
- `COLCHEIA_API_TOKEN` **set**: every `/v1/*` route requires the header
  `Authorization: Bearer <token>`; anything else answers
  `401 invalid_api_key`. `GET /health` stays unauthenticated in both modes.

## Limits and deadlines

Refusals carry `Retry-After` where a retry can succeed.

| Limit | Value | Over it |
|---|---|---|
| Request body | 25 MiB | `413` |
| Content type | `multipart/form-data` only | `415` for anything else |
| Intake concurrency | 2 requests | `429 rate_limit_exceeded`, `Retry-After: 1` |
| Decode concurrency | 2 decodes | `429 rate_limit_exceeded`, `Retry-After: 1` |
| Decode memory | 2 × 180 MiB in flight | `429 quota_exceeded`, `Retry-After: 10` |
| Decoded audio, per file | 15 MiB | `400` naming the file field |
| Decoded audio, per request | 30 minutes | `400` naming the file field |
| Intake deadline | 60 s, checked between files | `408` |
| Engine admission | ≤ 30 minutes decoded audio | `400` |
| Undecodable container or codec | — | `415 unsupported_media`, `Retry-After: 3` |

Inference itself is serialized: one transcription runs at a time, with no
per-request inference deadline. The endpoint's change also specifies a
bounded admission queue, capped at 8, and a fault latch that turns a
persistent device fault into fail-fast `503`s; neither is wired into this
build. Until the queue lands, nothing bounds the post-intake wait beyond the
one-inference-at-a-time lock, and there is no latch to trip.

## Routes

- `GET /health` — liveness: `200 {"status":"ok"}`, unauthenticated, no
  engine.
- `GET /v1/models` — `200` with the served-model list, one entry.
- `POST /v1/audio/transcriptions` — the transcription endpoint.

## Calling the endpoint

```sh
curl -s http://127.0.0.1:8398/v1/audio/transcriptions \
  -H "Authorization: Bearer $COLCHEIA_API_TOKEN" \
  -F model=whisper-1 \
  -F file=@clip.wav
```

`file` is multipart form data, one part, with a filename and a content type.
A body without a `file` part, or with two, is a `400`.

### Request fields

| Field | Rule |
|---|---|
| `model` | Required. `whisper-large-v3-turbo`, or its compatibility alias `whisper-1`; anything else answers `404 model_not_found`. |
| `response_format` | `json` (default), `text`, `verbose_json`, `srt`, or `vtt`; anything else is a `400`. |
| `language` | Only `en`; anything else is a `400`. |
| `temperature` | Only `0` (or omitted) — the served line is greedy; anything else is a `400`. |
| `timestamp_granularities[]` | Only `segment` (word timestamps are not produced); present without `response_format=verbose_json` is a `400`. |
| `stream` | Boolean, default `false`. The field is validated; server-sent-event streaming is not yet served, so `true` returns the completed response as if `false`. |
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

### Errors

Every error body is the reference's envelope:

```json
{"error": {"message": "…", "type": "…", "param": "…", "code": "…"}}
```

| Status | Meaning |
|---|---|
| `400` | Invalid request — a named field, or engine admission. |
| `401` | Bad or missing bearer token. |
| `404` | Unknown model id. |
| `408` | Intake deadline. |
| `413` | Body over 25 MiB. |
| `415` | Wrong content type, or an undecodable container or codec. |
| `429` | A cap is full, with `Retry-After`. |
| `500` | Engine failure. |

## Deviations from the reference

- **The `verbose_json` subset.** Segments carry `id`, `start`, `end`,
  `text`, `temperature` only. `seek`, `tokens`, `avg_logprob`,
  `compression_ratio`, `no_speech_prob` are omitted: the engine's segments
  carry times and text, and the greedy line produces no logprobs or speech
  probabilities. There are no word timestamps.
- **The codec gaps.** Decoding goes through the shared audio frontend:
  WAV and raw PCM, MP3, FLAC, AAC in MP4/M4A, Vorbis in Ogg, and Matroska.
  Opus and WebM are not decodable and answer `415`.
- **The rejected fields.** `include[]`, `chunking_strategy`,
  `known_speaker_names[]`, `known_speaker_references[]`, `diarization`,
  `keywords`, `languages`, and a non-empty `prompt` are refused with `400` —
  none of logprobs, server VAD, diarization, or prompting is served.
- **English only.** The served line transcribes English; any other
  `language` value is a `400`.
- **The models list.** One model is served; `whisper-1` is a compatibility
  alias for it, not a second model. Clients that enumerate models see the
  served id.

## Security posture

- The default bind is loopback; exposing the server is an explicit
  configuration choice.
- Authentication is the token rule above; the token is compared per request.
- The caps, queue, and deadlines bound memory, decode work, and wait time
  per request and in aggregate.
- Log discipline: request and response bodies are never logged. Four
  categories never enter a log line — audio bytes, transcript text, prompt
  text, and the bearer token. A request is logged by its id, model, response
  format, and stream flag; a completion by its duration and segment count.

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
