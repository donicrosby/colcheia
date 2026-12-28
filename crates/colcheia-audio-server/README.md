# colcheia-audio-server

An HTTP server that transcribes speech using the Whisper engine, in the
OpenAI audio-transcription request and response shapes.

## Configuration

Every input arrives by long flag or by its mirrored environment variable,
the flag winning over the variable over the default. The token and the
admission and intake limits are environment-only — a flag's value is visible
in the process list.

| Input | Flag | Variable | Default | Governs |
|---|---|---|---|---|
| Model input | `--model` | `MODEL` | *required* | A remote reference (`org/name`) resolved through the shared model home, or a local directory read as it stands. |
| Engine type | `--engine` | `ENGINE` | resolved from the checkpoint | The engine that reads the model; required with a local directory, optional with a remote reference. |
| Revision | `--revision` | `REVISION` | latest | A full commit sha or tag name, taken exactly as given; only with a remote reference. |
| Detector weights | `--detector-weights` | `VOICE_ACTIVITY_BASELINE_WEIGHTS` | the measured file from its upstream repository | A local file path, or a remote reference: `org/name:file` from the hub, `git+<url>#<commit>:<path>` from a git repository, or `release:<owner>/<repository>#<tag>:<asset>` from a release asset. |
| Detector revision | `--detector-revision` | `VOICE_ACTIVITY_BASELINE_REVISION` | the commit of the default weights file | The revision the hub and git references read at: pins a hub reference, or supplies a git reference's revision when its fragment leaves it empty. Unset leaves an operator-supplied hub reference at latest. Ignored by a release reference and a local path. |
| Bind address | `--bind` | `COLCHEIA_BIND` | `127.0.0.1:8000` | Address and port the listener binds. A non-loopback bind requires the token. |
| Logit margins record | `--logit-margins` | `COLCHEIA_LOGIT_MARGINS` | unset | Path the decode writes per-window logit margins to; the conformance harness sets it. |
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

`VOICE_ACTIVITY_BASELINE_WEIGHTS` takes a local file path or a remote
reference; the reference is fetched at startup before the detector is
constructed, and a failed fetch exits the process without falling back to
another file. A git reference URL may carry a userinfo part as git writes it
(`git+https://user:token@host/owner/repository#<commit>:<path>`); no separate
credential variable or file is read, and the startup line names the source
kind, host, repository and revision, never the URL.

## Routes

- `GET /v1/models` — the served-model list, one entry.
- `POST /v1/audio/transcriptions` — the transcription endpoint.

Any other path answers a 404 error envelope.

## Calling the endpoint

```sh
curl -s http://localhost:8000/v1/audio/transcriptions \
  -F model=whisper-1 \
  -F file=@clip.wav
```

`file` is multipart form data, one part, with a filename and a content type.

### Request fields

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

### Responses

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

### Errors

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

Each request emits one structured log line at the `info` level with request
metadata — the request counter, status, duration, queue wait, uploaded bytes,
decoded seconds, model id, response format, stream flag, composition wall and
on failure the error class — and never audio bytes, transcript text, prompt
text or the token.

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

## What it does not do

The server does not serve word timestamps, logprobs, speech probabilities,
diarization, prompting, server-side voice-activity detection, or languages
other than English. Opus and WebM are not decodable. The `verbose_json`
response carries a subset of the reference's fields. Performance figures
are in the harness results records (`crates/colcheia-whisper-harness/results/`);
server-side per-request overhead is not measured.
