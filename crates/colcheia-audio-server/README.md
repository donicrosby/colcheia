# colcheia-audio-server

An HTTP server that transcribes speech using the Whisper engine.

## What it does and why

The crate serves long-form speech transcription over HTTP in the OpenAI
audio-transcription request and response shapes, so existing clients call it
unmodified. The server runs its model on burn with CubeCL kernels beneath.

One request at a time is admitted through a bounded queue with deadlines; a
fault latch answers every later request 503 until the process restarts, so a
persistent device fault does not block the intake path. The default
configuration listens on loopback with no authentication; a non-loopback bind
requires a bearer token.

The library (`lib.rs`) holds the routes, the intake pipeline, the admission
controller and the validation; the binary (`main.rs`) settles the
configuration and the device, then listens.

## What lives here

- **`config.rs`** — the startup configuration: every input by long flag or
  mirrored environment variable, the bind address, the token and the
  admission and intake limits.
- **`lib.rs`** — the routes, the transcription handler, the response encoder.
- **`admit.rs`** — the admission controller: a bounded queue of at most 8
  waiting requests, one worker that owns the engine call, deadlines on the
  queue wait (30 s), the inference (600 s) and each response write (30 s),
  and the fault latch.
- **`intake.rs`** — the multipart intake pipeline: the 25 MiB body cap, the
  concurrent-intake semaphore, the audio decode and resample through the
  shared frontend, the 60 s upload deadline.
- **`auth.rs`** — bearer-token authentication: the configured token's
  SHA-256 digest compared in constant time against the presented token's.
- **`validate.rs`** — the request validation: the model id, the response
  format, the language, the temperature and the other fields.
- **`error.rs`** — the error envelope: every refusal in the reference's
  JSON shape with `Retry-After` where a retry can succeed.
- **`encode.rs`** — the response format encoders: JSON, verbose JSON, text,
  SRT and VTT.
- **`stream.rs`** — the server-sent-event streaming: one
  `transcript.text.delta` per segment, then a `transcript.text.done` event.
- **`log.rs`** — the structured request log: one line per request, metadata
  only.
- **`models.rs`** — the served-model list: `GET /v1/models` answers one
  entry.
- **`startup.rs`** — the startup procedure: settle the checkpoint source, the
  device and the engine, then hand off to the listener.
- **`device.rs`** — the first-present device selector.

The server keeps HTTP, intake, admission and response encoding; model math
lives in `colcheia-whisper`, audio decoding in `colcheia-audio-decode`,
the serving executor in `colcheia-executor`, and the beam search and
windowing in their own crates.

## Using it

The engine feature is on by default; `--no-default-features` builds a
listener-only binary that binds and serves an empty router, for host tests
that need no model.

At startup the binary needs a model input (`--model`, or the `MODEL`
variable), the voice-activity detector's weights (`--detector-weights`, or
`VOICE_ACTIVITY_BASELINE_WEIGHTS`), and a device to run on. The bind address
defaults to `127.0.0.1:8000`; the token is unset.

### Configuration

Every input arrives by long flag or by its mirrored environment variable,
the flag winning over the variable over the default. The token and the
admission and intake limits are environment-only — a flag's value is visible
in the process list.

| Input | Flag | Variable | Default | Governs |
|---|---|---|---|---|
| Model input | `--model` | `MODEL` | *required* | A remote reference (`org/name`) resolved through the shared model home, or a local directory read as it stands. |
| Engine type | `--engine` | `ENGINE` | resolved from the checkpoint | The engine that reads the model; required with a local directory, optional with a remote reference. |
| Revision pin | `--revision` | `REVISION` | latest | A full commit sha or tag name, taken exactly as given; only with a remote reference. |
| Detector weights | `--detector-weights` | `VOICE_ACTIVITY_BASELINE_WEIGHTS` | *required* | File holding the voice-activity detector's weights. |
| Bind address | `--bind` | `COLCHEIA_BIND` | `127.0.0.1:8000` | Address and port the listener binds. A non-loopback bind requires the token. |
| Logit margins record | `--logit-margins` | `CONFORM_LOGIT_MARGINS` | unset | Path the decode writes per-window logit margins to; the conformance harness sets it. |
| Bearer token | *(env only)* | `COLCHEIA_API_TOKEN` | unset | The token every request must carry when set; a non-loopback bind without one is refused at startup. |
| Queue capacity | *(env only)* | `COLCHEIA_QUEUE_CAPACITY` | 8 | How many requests may wait for the single inference worker before an arrival is answered 429. |
| Queue-wait deadline | *(env only)* | `COLCHEIA_QUEUE_WAIT_SECS` | 30 | Seconds a request may wait in the queue before it is refused. |
| Inference deadline | *(env only)* | `COLCHEIA_INFERENCE_DEADLINE_SECS` | 600 | Seconds one inference may run before its request is answered 503; the in-flight composition still runs to completion. |
| Write deadline | *(env only)* | `COLCHEIA_WRITE_DEADLINE_SECS` | 30 | Seconds one response write may stall before it is abandoned. |
| Upload deadline | *(env only)* | `COLCHEIA_UPLOAD_DEADLINE_SECS` | 60 | Seconds reading, decoding and resampling one upload may take before the intake slot returns and the request is refused. |

The model home is not an input of this crate: the executor resolves it from
the hub's cache variables when it settles a remote source. Unknown
environment variables are not refused; configuration is exactly the inputs
above.

The token is settled at startup. When `COLCHEIA_API_TOKEN` is set, every
request must carry it as an `Authorization: Bearer <token>` header, and the
presented token's SHA-256 digest is compared in constant time against the
configured token's digest. A non-loopback bind without a token is refused
at startup.

### Routes

- `GET /v1/models` — the served-model list, one entry.
- `POST /v1/audio/transcriptions` — the transcription endpoint.

Any other path answers a 404 error envelope.

### Calling the endpoint

```sh
curl -s http://localhost:8000/v1/audio/transcriptions \
  -F model=whisper-1 \
  -F file=@clip.wav
```

`file` is multipart form data, one part, with a filename and a content type.

#### Request fields

| Field | Rule |
|---|---|
| `model` | Required. `whisper-1`, or `whisper-large-v3-turbo` accepted beside it; anything else is a 404. |
| `response_format` | `json` (default), `text`, `verbose_json`, `srt`, or `vtt`; anything else is a 400. |
| `language` | Only `en`; anything else is a 400. |
| `temperature` | Only `0` (or omitted); anything else is a 400. |
| `timestamp_granularities[]` | Only `segment`; present without `response_format=verbose_json` is a 400. |
| `stream` | Boolean, default `false`. With `true` the server answers `text/event-stream`. |
| `prompt` | Only empty (or omitted); any non-empty value is a 400. |
| Unknown fields | Ignored — additive fields the reference accepts pass through. |

A scalar field sent more than once is a 400.

#### Responses

`json` (the default):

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

`text` is the transcript alone. `srt` and `vtt` are subtitle cues whose
times are floored to whole milliseconds.

A `stream=true` answer is `text/event-stream`: one `transcript.text.delta`
event per segment as its window completes, then a `transcript.text.done`
event with the full `text`, `languages: [{"code":"en"}]` and
`usage: {"type":"duration","seconds":…}`.

#### Errors

Every error body except 405 is the reference's envelope; a 405 has no body:

```json
{"error": {"message": "…", "type": "…", "param": "…", "code": "…"}}
```

| Status | Meaning |
|---|---|
| `400` | Invalid request — a named field, or engine admission. |
| `401` | Missing or wrong bearer token. |
| `404` | Unknown model id, or an unknown path. |
| `405` | Wrong HTTP method on a known path. |
| `408` | Intake deadline: the upload did not finish within the configured seconds. |
| `413` | Body over the 25 MiB cap. |
| `415` | An undecodable container or codec. |
| `429` | Every intake slot is in use or the queue is full, with `Retry-After`. |
| `500` | Engine failure. |
| `503` | Inference deadline or fault latch, with `Retry-After`. |

### Request log

Each request emits one structured log line at the `info` level, written to
the subscriber's default stream (stdout) in `tracing-subscriber`'s standard
text format: the timestamp, the level, the target and the fields as
`key=value` pairs. The line carries request metadata — the request counter,
status, duration, queue wait, uploaded bytes, decoded seconds, model id,
response format, stream flag, composition wall and on failure the error
class — and never audio bytes, transcript text, prompt text or the token.

## What it does not do

The server does not serve word timestamps, logprobs, speech probabilities,
diarization, prompting, server-side voice-activity detection, or languages
other than English. Opus and WebM are not decodable. The `verbose_json`
response carries a subset of the reference's fields. Performance figures
are in the harness results records (`crates/colcheia-whisper-harness/results/`);
server-side per-request overhead is not measured.

## Security

- The default bind is loopback with no token; exposing the server beyond
  loopback requires `COLCHEIA_API_TOKEN` and is refused at startup without
  one.
- The token is SHA-256 digested once at startup and compared in constant
  time on every request. The presented token is never logged.
- The body is capped at 25 MiB. At most two intakes decode concurrently;
  decoded audio is capped at 30 minutes per request. The intake deadline is
  60 s. The admission queue holds at most 8 requests; the queue-wait
  deadline is 30 s, the inference deadline is 600 s, and each response
  write is abandoned after 30 s.
