# Design — transcription endpoint

## 1. Context

The engine's long-form line (`long-form-transcription` capability) composes
detection, windowing and windowed timestamped greedy decode into one call,
`transcribe_long_form`, returning segments in recording time. It is proven on
the committed fixtures and measured under the `rtf-measurement` capability;
the long-form line's recorded RTF is 0.037663 (median, candidate arm) on the
24.85 s LibriSpeech clip — the re-measure in
`crates/colcheia-whisper-harness/results/rtf.md`, the candidate and baseline arms
over one kernel driver, interleaved with the faster-whisper baseline,
autotune off.
The committed voice fixtures are all single-window (24.85 s, 21.54 s, 6.0 s);
the record carries no multi-window fixture, so cost beyond one window is
extrapolated, not measured. Nothing in the workspace serves it over HTTP. The roadmap's OpenAI audio API row asks for
`/v1/audio/transcriptions` with a streaming response so a client written for
that API works unchanged.

The served checkpoint is the whisper large-v3-turbo snapshot the records name;
the engine's forced prefix is `[start, <|en|>, transcribe, no_timestamps]`
(`crates/colcheia-whisper/src/config.rs`, `PRODUCTION_LANGUAGE`), so the served
line decodes English only. The composition already carries an additive timing
observer seam (`transcribe_long_form_observed`,
`transcribe_long_form_windows_observed`); this change adds a second, separate
reporting seam for segments and does not touch the timing one.

## 2. The API contract, cited

Source pages:

- [R1] `https://platform.openai.com/docs/api-reference/audio/createTranscription`
- [R2] `https://platform.openai.com/docs/guides/speech-to-text`
- [R3] `https://platform.openai.com/docs/guides/error-codes`
- [R4] `https://en.wikipedia.org/wiki/SubRip`
- [R5] `https://developer.mozilla.org/en-US/docs/Web/API/WebVTT_API`
- [R6] Symphonia README at the v0.6.1 tag, `https://raw.githubusercontent.com/pdeljanov/Symphonia/v0.6.1/README.md`
- [R7] crates.io registry API, `https://crates.io/api/v1/crates/<name>`
- [R8] `https://platform.openai.com/docs/api-reference/models/list`
- [R9] `https://platform.openai.com/docs/api-reference/models/object`

### Request

`POST /v1/audio/transcriptions`, `multipart/form-data` — VERIFIED [R1]. A scalar field sent more than once is refused 400 (invalid_request, param = the field name).

| Field | Reference behavior | This endpoint |
|---|---|---|
| `file` | required audio file; flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav, webm — VERIFIED [R1] | required; the same container list accepted; decode support per §3; over-cap → 413, undecodable codec → 415 |
| `model` | required string; `whisper-1` among the listed ids — VERIFIED [R1] | required; the served-model constant's listed ids and aliases (§4.9): `whisper-1` and `whisper-large-v3-turbo`; any other → 404 `model_not_found`; sent more than once → 400 |
| `language` | optional ISO-639-1 hint, whisper-1 only — VERIFIED [R1] | honored only as `en` (the forced prefix's language) or omitted; any other value → 400; sent more than once → 400 |
| `languages` | optional array of ISO-639-1 hints for gpt-transcribe — VERIFIED [R1] | not honored: the served line accepts only one forced language; any value → 400 naming `languages` |
| `prompt` | optional conditioning text, whisper-1 only — VERIFIED [R1] | not honored: the engine has no conditioning path; non-empty → 400 |
| `keywords` | optional array of words or phrases for gpt-transcribe — VERIFIED [R1] | not honored: the served line has no keyword conditioning path; any value → 400 naming `keywords` |
| `response_format` | `json` (default), `text`, `srt`, `verbose_json`, `vtt`; `diarized_json` for the diarize model — VERIFIED [R1] | the five non-diarized formats honored; `diarized_json` or any other value → 400; sent more than once → 400 |
| `temperature` | number 0..1, default 0 — VERIFIED [R1] | honored only as 0 or omitted (the served line is greedy); any other value → 400; sent more than once → 400 |
| `stream` | boolean, default false; whisper-1 does not support streaming — VERIFIED [R1] | honored; true streams SSE (§5). Streaming on the whisper line is this endpoint's extension beyond the reference's whisper-1, which the roadmap requires; sent more than once → 400 |
| `timestamp_granularities[]` | `segment` (default) or `word`; requires `verbose_json` — VERIFIED [R1] | `segment` honored; `word` → 400 (no word timestamps); present without `verbose_json` → 400 naming `timestamp_granularities[]`, as the reference requires |
| `include[]` | `logprobs` adds token logprobs — VERIFIED [R1] | not honored: no logprobs on the served line; any value → 400 |
| `chunking_strategy` | `"auto"` or a `server_vad` object — VERIFIED [R1] | not honored: the served line always uses the long-form spec's published segmentation defaults; any value → 400 |
| `known_speaker_names[]`, `known_speaker_references[]` | diarization references — VERIFIED [R2] | not honored: no diarization; any value → 400 |

Unknown fields are ignored — this endpoint's own tolerance decision, not a
behavior the reference documents: the page states neither tolerance nor
rejection of additive fields. The rejections above are the named exceptions.
A file over 25 MB is refused by the reference — VERIFIED [R2]; this endpoint
caps the body at 25 MiB (26,214,400 bytes) and answers 413 over it (§4).

### Response

- `json`: the transcription object's `text` is required; `languages`,
  `logprobs`, `usage` are optional — VERIFIED [R1]. This endpoint emits
  `{"text": …}` only, the whisper-1 shape.
- `text`: the plain transcript.
- `verbose_json`: `task`, `language`, `duration`, `text`, `segments` with
  `id`, `seek`, `start`, `end`, `text`, `tokens`, `temperature`,
  `avg_logprob`, `compression_ratio`, `no_speech_prob` — VERIFIED [R1]. This
  endpoint emits `task: "transcribe"`, `language: "english"` (the reference's
  own example value [R1]), `duration` (decoded seconds), `text`, and segments
  with `id`, `start`, `end`, `text`, `temperature: 0.0`. It omits `seek`,
  `tokens`, `avg_logprob`, `compression_ratio`, `no_speech_prob`: the composed
  segments carry times and text only, and the greedy line produces no
  logprobs or speech probabilities. This is a named deviation: a client that
  reads those fields must use the reference; captioning and transcript clients
  read `text`, `start`, `end`.
- `srt`: SubRip — sequential blocks numbered from 1, a
  `HH:MM:SS,mmm --> HH:MM:SS,mmm` line (two-digit units, three-digit
  milliseconds, comma separator), the text, a blank line — VERIFIED [R4].
- `vtt`: a `WEBVTT` header line, then cues with
  `HH:MM:SS.mmm --> HH:MM:SS.mmm` timestamps (period separator) — VERIFIED
  [R5]; the normative source is the W3C WebVTT specification, which this
  environment could not fetch (the W3C URL was refused by the fetch guard and
  the mirror timed out); [R5]'s file-format example is the read source.
- Segment times in all three timed formats come from the engine's segments
  (§5), floored to whole milliseconds so a cue never starts after it ends.

### Streaming

Server-sent events, `Content-Type: text/event-stream`. The reference's stream
is `data: {"type":"transcript.text.delta","delta":"…"}` events ending in
`data: {"type":"transcript.text.done","text":"…","languages":[…],"usage":…}`
— VERIFIED [R1]. This endpoint uses those event shapes: one delta per segment
as its window completes (§5), then a done event carrying the full `text`,
`languages: [{"code":"en"}]` and `usage: {"type":"duration","seconds":…}` —
the Duration usage object's shape is VERIFIED [R1]; token usage is not emitted
because the served line bills nothing.

### Errors

The reference answers 400 `invalid_request_error` (with `error.param`), 401
for bad authentication, 404 with `error.code` `model_not_found`, 429
`rate_limit_error` with `Retry-After`, 503 `service_unavailable_error` with
`Retry-After`, 500 for server faults — VERIFIED [R3]. This endpoint uses those
statuses and codes, plus 413 for an over-cap body and 415 for an undecodable
codec (standard HTTP statuses for the two upload failures the reference's
25 MB limit and format list imply). The body is `{"error":{"message":…,"type":…,"param":…,"code":…}}`: R3 describes the `error` object and names its `type`, `param` and `code` properties. It does not state the complete Error-object schema. The emitted `message`, `type`, `param` and `code` field set is ASSUMED from those documented properties; no cited reference page names these as the complete fields.

The shared error type is `colcheia_audio_server::error::ApiError`, the only
error a handler returns; a module-local error converts into it at the
module's boundary. One constructor per envelope `type`, each setting its
status and the `type`, `code` and `param` fields it carries:

| constructor | status | `type` | `code` | `param` |
|-------------|--------|--------|--------|---------|
| `ApiError::invalid_request(param, message)` | 400 | `invalid_request_error` VERIFIED [R3] | — | the field's name |
| `ApiError::body_too_large(limit_bytes)` | 413 | `invalid_request_error` ASSUMED | `payload_too_large` ASSUMED | `file` |
| `ApiError::unsupported_format(message)` | 415 | `invalid_request_error` ASSUMED | `unsupported_audio_format` ASSUMED | `file` |
| `ApiError::unauthorized(message)` | 401 | `invalid_request_error` ASSUMED | — | — |
| `ApiError::model_not_found(model_id)` | 404 | `invalid_request_error` ASSUMED | `model_not_found` VERIFIED [R3] | `model` |
| `ApiError::invalid_url(path)` | 404 | `invalid_request_error` ASSUMED | — | — |
| `ApiError::rate_limited(retry_after)` | 429 | `rate_limit_error` VERIFIED [R3] | `rate_limit_exceeded` ASSUMED | — |
| `ApiError::unavailable(retry_after)` | 503 | `service_unavailable_error` VERIFIED [R3] | — | — |
| `ApiError::internal()` | 500 | `server_error` ASSUMED | — | —; message is the fixed string `The server had an error while processing your request`. Internal details are not returned to clients. |
| `ApiError::intake_timeout(seconds)` | 408 | `invalid_request_error` ASSUMED | — | `file` |

VERIFIED [R3] is what the reference's error-codes page attaches to its own
rows: the 400 `type`, the 429 `type`, the 503 `type`, the 404 `code`. Every
other `type` and `code` in the table is this endpoint's own and is ASSUMED
until the validation item reads the schema — the three upload and 404
`type`s, the 500 `type`, the two upload codes, the rate-limit code, and
the 401 row, whose `type` the page does not give. The page pairs its 429
with the code `slow_down`; this endpoint names its own. The page pairs its
503 with `server_is_overloaded`; this endpoint's 503 answers admission
deadlines and the fault latch, not model overload, so it sends no code.
`IntoResponse` writes the envelope above; `rate_limited` and `unavailable`
also set `Retry-After`; an absent `code` or `param` is JSON `null`.

The items own the returns as follows. Intake (§4) returns `body_too_large`,
`invalid_request` for the non-file field caps and for decoded duration over
the cap, `rate_limited` for a third concurrent intake,
`unsupported_format`, and `intake_timeout` for an intake past its deadline.
Validation (§5) returns `invalid_request` and
`model_not_found`. Auth (§9) returns `unauthorized`. Admission (§10) returns
`rate_limited` for a full queue and a queue-wait deadline, `unavailable` for
an inference deadline and after the latch, and `internal` for an engine-call
error, which latches. Encode (§6) returns none: it builds the five response
bodies. The router (§7) returns `invalid_url` for an unknown path and
`invalid_request` for a missing file part. Every module returns `ApiError`
and nothing else.

### Models listing

`GET /v1/models` answers the reference's list object — VERIFIED [R8]:
HTTP 200, `application/json`, body `{"object": "list", "data": [...]}`,
each entry a model object. The model object at the read date carries `id`
(string), `object` (the constant `"model"`), `created` (integer Unix
seconds), `owned_by` (string) and `shutdown_date` (a date string, or `null`
when no shutdown is announced) — VERIFIED [R8, R9]. The route sits behind
the same auth gate as every route (§4.2).

The interim list is hard-coded: one entry, `id` `whisper-1`, `object`
`"model"`, `created` `1797206400` (a hard-coded entry carries a fixed
timestamp, stated here once), `owned_by`
`"colcheia"` (the project), `shutdown_date` `null` (this engine's serving
announces none). The reference's transcription surface still lists
`whisper-1` among its model options and announces its shutdown there — VERIFIED [R1];
the alias keeps clients
written for that id transcribing against this engine. The list renders
from one served-model constant (§4.9), and the transcription endpoint
accepts `whisper-1` as the alias of the served model beside the engine's
own model id `whisper-large-v3-turbo` — the served line's name, the
checkpoint the conformance record names (`openai/whisper-large-v3-turbo`
at its pinned revision). Any other id is the reference's not-found
(Errors above, [R3]).

The hard-coded entry is the interim: the future list is derived from the
models the engine can load, and the validation follows the same source
(§8). The reference's retrieve (`GET /v1/models/{model}`) and delete
(`DELETE /v1/models/{model}`) routes — VERIFIED [R9] — are not built.

## 3. What serves it

A new crate, `crates/colcheia-audio-server`, binary `colcheia-audio-server`.
It holds the transport, the request parsing, the validation, the response
encoding, the served-model listing and the admission/security behaviors. It
does not hold transcription:
detection, windowing, decode, segment pairing and the silence map stay in
`colcheia-whisper`, which the server calls. This is the Code layout rule of
`AGENTS.md`: the server is an application crate over the engine, and any future
serving surface reuses the engine, not this crate's internals.

Dependencies, versions read from the crates.io registry API [R7]:

- `axum` 0.8.9 — the HTTP stack: multipart extraction, SSE responses, body
  limits, routing over tokio/hyper. Chosen over a hand-rolled hyper service
  because the multipart and SSE pieces are the error-prone parts and axum's
  are the widely exercised ones; over a blocking mini-server because the
  bounded queue and per-request deadlines need async admission while one
  blocking inference runs.
- `tokio` — the workspace's locked 1.x (the lock carries 1.54.1; registry
  newest 1.54.2 [R7]); features `rt-multi-thread`, `macros`, `time`,
  `signal`, `net`.
- `tokio-stream` 0.1.19 — the standard channel-to-stream adapter of the
  tokio ecosystem; the server uses it to adapt the sink's
  `tokio::sync::mpsc` channel into the response body's SSE event stream
  (`UnboundedReceiverStream` under axum's `Sse` responder). MIT license,
  read at the 0.1.19 tag.
- `symphonia` 0.6.1 — pure-Rust decode/demux, no system codec dependency.
  Format and codec support per its README [R6]: WAV, FLAC, MP3/MP2/MP1,
  AAC-LC and ALAC in ISO/MP4, OGG/Vorbis, MKV/WebM demux; the `opus` decoder
  is listed as not started and HE-AAC as unsupported. The server enables the
  `wav`, `flac`, `mp3`, `aac`, `isomp4`, `ogg`, `mkv`, `vorbis`, `pcm`
  features. All nine reference containers are demuxable; an Opus or HE-AAC
  payload fails decode and is answered 415 — a named deviation from the
  reference's format list, which accepts those payloads. The table is
  VERIFIED at the v0.6.1 tag [R6]: the tagged README carries the same format
  and codec tables, and the crates.io 0.6.1 feature set carries every enabled
  feature [R7]. The intake item's fixtures remain the behavioral proof (a
  committed file per accepted container that decodes, and an Opus file that
  answers 415).
  Fixtures are committed files; no test generates one. The generator is
  ffmpeg: each fixture beyond the engine crate's committed goldens is
  produced once from its WAV twin, and the command is recorded beside the
  fixtures in `tests/fixtures/README.md` with no version in it — the oracle
  makes a fixture valid, not the generator's build. Lossless containers
  decode to the WAV twin's PCM exactly; lossy ones decode to the twin's
  duration within one frame, and their samples stay within the codec's
  expected distortion, stated per fixture; the Opus fixture answers 415
  because the format table excludes it.
- `rubato` 5.1.1 — sinc resampling of decoded audio to the frontend's 16 kHz
  mono input; chosen over linear interpolation because resampling quality
  feeds straight into word error rate.
- `serde`, `serde_json` — the workspace's existing pins, for config and the
  response bodies.
- `tracing` 0.1.45 — the logging facade: the crate records each request's
  metadata fields as one event on its own target and never formats a line
  itself. MIT license, read at the 0.1.45 tag.
- `tracing-subscriber` 0.3.24 — the subscriber installed once at startup,
  encoding the line in its standard format: the timestamp, the level, the
  target and the event's fields as `key=value` pairs. MIT license, read at
  the 0.3.24 tag.
- `colcheia-whisper` (path) — the engine. The server crate adds no runtime
  feature of its own and names no backend: the runtimes compiled in are the
  engine dependency's, and the server's code matches on no runtime
  (`AGENTS.md`, Backends). A runtime the served line has not been measured on
  is recorded as not measured in the crate doc, never excluded.

Device construction: the server builds its device once at startup through a
small factory in its own startup module — application wiring, not a reusable
algorithm; a second serving surface would move it to a shared utility. The
factory probes the compiled-in runtimes in a fixed declared order through the
framework's availability probe and takes the first present device at index 0;
when none is present it returns a typed absence error and the server exits
non-zero. It never falls back to CPU silently: CPU inference is not the served
line. The probe's exact call is ASSUMED until read at the pin: the cubecl
runtime trait exposes `is_available()` and device enumeration returns zero
devices when the runtime or device is absent (`crates/cubecl-runtime/src/runtime.rs`
at cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`); the scaffold item reads
that file at the pin before naming the call, and the unset/failing case is the
typed absence error, never a panic. Dtype configuration goes through the
engine's `device_configured_for_checkpoint`. The checkpoint directory comes
from `WHISPER_CHECKPOINT`, the same environment the engine's binaries read.
The voice-activity detector weights file comes from
`VOICE_ACTIVITY_BASELINE_WEIGHTS`, the same environment the long-form
conformance runner reads.

## 4. The network surface

This is the engine's first network surface. Each topic carries its decision
and its reason.

1. **Bind address.** Default `127.0.0.1:8000`, overridable by `COLCHEIA_BIND`.
   Reason: the engine serves one device on one host; loopback is the whole
   intended audience by default, and a broader bind must be a deliberate act.
   A non-loopback bind without a configured token refuses startup: exposure
   and authentication are decided in the same place, never one without the
   other.
2. **Authentication.** An optional static bearer token, `COLCHEIA_API_TOKEN`.
   When set, every request must carry `Authorization: Bearer <token>` or be
   answered 401; the presented token is digested with SHA-256 and its digest
   compared to the configured token's precomputed digest in constant time
   (`sha2` at its pin for the digests, `subtle` at its pin for the compare).
   When unset, the server serves
   unauthenticated on loopback only. Reason: a single-operator local service
   needs no credential ceremony, but the moment the surface leaves loopback a
   credential is mandatory; a static token is the smallest mechanism that
   matches the reference's bearer shape. No token is ever logged.
3. **Size caps and multipart limits.** Body cap 25 MiB (26,214,400 bytes),
   answered 413 over it — the reference's own 25 MB limit [R2] with binary
   headroom. Exactly one `file` part; at most 32 non-file fields, each at most
   8 KiB; a second `file` part or an over-limit field is 400. Reason: the caps
   bound memory before any parsing work, and the field limits make a
   many-small-fields flood cheap to refuse.
4. **Audio lifetime.** Memory only: the uploaded bytes are dropped once decode
   completes, and the resampled samples live for the request's life and are
   dropped when it completes, errors, or the client disconnects. No temporary
   file is ever written. Decode is incremental: symphonia is a packet iterator,
   so intake counts decoded duration as packets arrive, feeds each chunk to the
   resampler as it arrives, retains only the 16 kHz mono samples, and refuses
   400 as soon as the decoded duration passes 1800 s — the remaining audio is
   never decoded, and no whole native-rate buffer is ever materialized (a
   25 MiB lossy payload can hold hours of audio; the wire cap alone never sees
   the decoded size). Intake concurrency is bounded at 2, a semaphore over
   body-read and decode: a request that finds both slots busy is answered 429
   with `Retry-After` before its body is read, and an intake must finish
   reading, decoding and resampling within 60 s for the whole intake —
   first body byte through decoded, resampled audio — or its slot is
   returned and it is answered 408 — otherwise a client that dribbles its
   body holds a slot for as long as it likes. Reason: no disk lifetime to
   manage, no residue to clean, and a bound that holds at every stage — each
   request retains at most 1800 s × 16000 Hz × 4 bytes = 115.2 MB of samples,
   and the bounded population (2 intakes, 8 queued, 1 in inference) holds at
   most about 1.3 GB of audio resident in the worst case. The 25 MiB cap
   applies to the wire body; no request-content-decoding layer exists, and if
   one is ever added the caps must re-apply post-decode. Audio bytes and
   transcript text are never logged.
5. **Timeouts.** Upload: 60 s for the whole intake — first body byte through decoded, resampled audio; at the deadline the slot is returned and the request is answered 408. Queue wait: 30 s
   (§6). Inference: 600 s per request. Response write: 30 s per write — the
   deadline bounds a single stalled write to the client, never the stream's
   total life: a healthy stream writing deltas over minutes is not abandoned
   by it, the stream's total life is bounded by the inference deadline, and a
   write deadline hit mid-stream ends the stream (the status is already sent,
   so no error body follows). Reason: each
   phase gets a bound a client can rely on; the numbers sit far above the
   recorded line's cost — at the re-measured RTF median 0.037663 (24.85 s single-window clip), 1800 s of audio projects
   to about 68 s of composition if the per-second cost holds across windows,
   an extrapolation from single-window fixtures rather than a long-form
   measurement — so a healthy request never trips them. The inference
   deadline bounds the client's wait, not the device work: the composition is
   one synchronous call, so on deadline the request is answered 503 with
   `Retry-After` while the in-flight composition runs to completion and the
   next request queues behind it. This is stated rather than hidden: there is
   no cancellation seam in the engine, and adding one is not this change.
   Each limit is set through the environment, unset settling the value above:
   `COLCHEIA_QUEUE_CAPACITY` (default 8), `COLCHEIA_QUEUE_WAIT_SECS` (30),
   `COLCHEIA_INFERENCE_DEADLINE_SECS` (600), `COLCHEIA_WRITE_DEADLINE_SECS`
   (30) and `COLCHEIA_UPLOAD_DEADLINE_SECS` (60); a value that is not a
   positive whole number refuses startup naming the variable and the value.
   Each variable's upper range is bounded by what its consumer can represent:
   the queue capacity converts to `usize` and must stay within tokio's
   `Semaphore::MAX_PERMITS` — the bounded queue's channel panics above it at
   startup — and each deadline must form a `Duration` that adds to a live
   instant (a std instant for the admission's deadlines, a tokio instant for
   the intake's), or that addition panics at request time; a value past those
   bounds refuses startup with the same typed error.
6. **Concurrency.** One inference on the device at a time: a single worker
   owns the engine call. A bounded queue of 8 waiting requests sits in front
   of it; a request that finds the queue full is answered 429 immediately,
   and one that waits more than 30 s is answered 429 with `Retry-After` —
   the reference's rate-limit shape [R3]. The queue bounds post-intake waits
   only; intake concurrency is bounded separately (§4). Its permit covers
   body-read, decode and resampling only and is returned before validation,
   queueing or inference. Until the queue requirement is built, nothing bounds
   the post-intake population beyond the one-inference-at-a-time lock. Reason: the device is
   the scarce resource and serialization is the measurement protocol's own
   discipline; a bounded queue with a wait deadline turns overload into a
   status instead of a held connection.
7. **Logging.** One structured line per request to stderr through `tracing`
   (the facade) and `tracing-subscriber` (the installed subscriber), encoded
   in the subscriber's standard format: the timestamp, the level, the target
   and the event's fields as `key=value` pairs — the fields are the request
   counter, status, duration, queue wait, uploaded bytes, decoded seconds,
   served model id, response format, stream flag, and on failure the error
   class. Never audio, never transcript text, never prompt text, never the
   token. Reason: the line is enough to operate and measure the service
   (the measurement client pairs its timings with the composition wall by
   request order) while content stays out of every log sink.
8. **Device absent, busy, faulted.** Absent at startup: the factory's typed
   absence error exits the process non-zero with one log line — fail fast,
   never a hang and never a silent CPU fallback. Busy: the queue of §6, a
   status not a hold. Faulted: an error returned by the engine call answers
   that request 500 and latches the server unhealthy; every later request is
   answered 503 with `Retry-After` and a log line. The server attempts no
   recovery and restarts nothing — device recovery is the operator's act, and
   a process that keeps serving after a fault hides it. Validation and decode
   failures happen before inference and never latch: they are 4xx, not device
   evidence.
9. **Input validation.** `model`, `language` and `response_format` are
   validated against allow-lists and never used as paths; the uploaded
   filename is metadata only, never opened. The served-model constant
   `models::SERVED_MODELS` is the one source for both the models list and
   the model validation: each entry carries the listed `id`, the `aliases`
   accepted beside it, and the model object's metadata (`created`,
   `owned_by`, `shutdown_date`). The interim constant holds one entry —
   listed id `whisper-1`, alias `whisper-large-v3-turbo` (the engine's own
   model id, the served line's name), `created` 1797206400, `owned_by`
   `colcheia`, `shutdown_date` null. `GET /v1/models` renders one model
   object per entry; the validation accepts an id exactly when it is an
   entry's listed id or one of its aliases, so the list and the validation
   cannot drift. The hard-coded constant is the interim: when the list
   becomes derived from the models the engine can load, the validation
   follows the same source (§8). The README states plainly that the served
   model is this engine's whisper large-v3-turbo line, not the reference
   service. An unknown model is 404 `model_not_found`, the reference's own
   code [R3].

## 5. The transcription path it serves

The endpoint serves the long-form line only: `transcribe_long_form`'s
composition — detection, windowing, windowed timestamped greedy decode,
silence-map restoration — with the long-form spec's published defaults. Short
audio rides the same path as one window; there is no second served line.

- `language` maps to nothing at runtime: the forced prefix is already
  `[start, <|en|>, transcribe]` for the timestamped decode. The field is
  validated (`en` or omitted) so a client asking for another language learns
  the line cannot serve it instead of receiving English silently.
- `prompt` maps to nothing: no conditioning path exists, and the long-form
  spec forbids conditioning one window on another's text. Non-empty prompt is
  400 (§2).
- Timestamps in `verbose_json`, `srt` and `vtt` come from the composed
  segments' `start`/`end` — the timestamped decode's token times restored to
  recording time by the silence map, exactly as the long-form spec defines
  them. The server adds no timing logic beyond flooring to milliseconds for
  the subtitle formats.
- **Streaming cadence: per segment, at window completion.** The composition
  gains one additive entry point, `transcribe_long_form_reporting`, taking a
  segment sink called once per window, in window order, with that window's
  recording-relative segments, after its silence-map restoration and before
  the next window begins. The server's SSE handler installs a sink that writes
  one `transcript.text.delta` per segment; the composed recording is returned
  unchanged and feeds the done event. With a no-op sink the output is
  byte-identical to `transcribe_long_form`; the sink adds no device work and
  no synchronization, and the timing observer seam is untouched.
- **Latency each cadence implies.** Per-segment at window completion: first
  delta ≈ upload + decode/resample + detection + windowing + the first
  window's frontend, encoder, decode and restoration; later deltas follow at
  roughly one window's cost. At the re-measured RTF median 0.037663 (24.85 s single-window clip) a 30 s window projects to
  about 1.1 s of device work, so deltas would flow about once a second after
  the first — ASSUMED as an endpoint figure until the measurement item
  records the real first-byte latency, and an extrapolation: the committed
  fixtures are single-window, so per-window cost on long audio is not
  measured. Per-token streaming would need a hook inside the decode loop and
  buys little for file transcription; it is a non-goal.

## 6. Measurement through the endpoint

The served line is measured under the `rtf-measurement` capability's protocol,
which this change cites and does not edit: ten warm-ups then five repetitions,
min and median, synchronization at the boundaries, arms interleaved in one
session, the quiet-window predicate, co-tenant snapshots before and after each
repetition, the memory watchdog as the container entrypoint with its sampling
interval beside every peak, autotune on by build at the measured tree (the
autotune-off arm is not measured). The device
discipline is the archived long-form performance design's section 5, inherited
by reference: one container per arm from the digest-pinned image, no live
service touched, the fault rule in force.

One session, two arms interleaved on the same GPU: the baseline arm is the
existing faster-whisper long-form line; the endpoint arm runs
`colcheia-audio-server` inside its measurement container, bound to loopback
inside the container, with the measurement client running in the same
container and issuing multipart requests over that loopback — the container
keeps its no-network flag, since loopback needs no external network. The
client lives in the measurement host's own tooling beside the existing runner;
nothing of it is committed to this repository.

Fixtures: the committed voice fixtures the records name — the 24.85 s
LibriSpeech clip and the 21.54 s synthesized passage, both single-window.
Both stream modes are measured on both fixtures.
Per request the client records request-to-first-byte and request-to-last-byte;
the server's log line carries the composition wall (the interval around the
engine call, host time — the call's last readback synchronizes the device, so
no extra barrier is needed). The record section in
`crates/colcheia-whisper-harness/results/rtf.md` carries, per fixture and mode: the
engine composition line, the endpoint's first-byte and last-byte min/median,
the overhead (last byte minus composition wall), the endpoint RTF (last byte
over audio seconds), the ratio against the same-session baseline, the
streaming first-delta latency — on these single-window fixtures the first
delta is the only delta, so that figure is the whole composition's latency,
and the record states that multi-window first-delta latency is not measured
— the co-tenant and watchdog evidence, and what remains to parity. The
item's cap is the measurement container's documented
5400 s wall cap; it is its own stage, and its gate is the record's text.

## 7. Ordering, risks and discarded alternatives

Ordering: the reporting seam first (the streaming source, host-proven without
a checkpoint), then the crate scaffold and device factory, then the
served-model constant and the models endpoint, then intake, validation,
encoding, the non-streaming wiring, streaming, and the security behaviors,
then the device measurement, the README, and the close-out. Each
item is one concern, sized under an hour except the device session; the task
list carries the files, acceptance and a gate that fails on today's `main`.

Risks:

- *Strict typed SDKs.* The `verbose_json` subset omits fields the reference's
  schema lists; a client that requires them fails to parse. Named in §2; the
  compatibility target is wire-level clients reading text and timestamps.
- *Codec gaps.* Opus and HE-AAC payloads are refused (415) where the reference
  accepts them; named in §3, proven by the intake fixtures.
- *Inference deadline semantics.* The 600 s deadline bounds the client wait,
  not the device work (§4.5); a pathological request keeps the device busy to
  completion. The duration cap (1800 s) bounds how pathological it can be.
- *Fault latch conservatism.* Any engine-call error latches the server
  unhealthy, because the engine's error types do not cleanly separate device
  faults from other failures; a non-device error therefore takes the service
  down until restart. Accepted: a conservative latch is operable, a missed
  fault is not.
- *Harness drift.* The measurement protocol is cited as it stands when the
  measurement item runs; if the harness changes before then, the item follows
  the protocol spec, not a remembered runner.

Discarded alternatives:

- Streaming after full completion (no engine seam): simpler, but the first
  delta arrives only at the end — a streaming response in name only.
- Per-token deltas: needs a decode-loop hook and a channel send per step;
  marginal benefit for file transcription, deferred.
- The server driving windowing itself to get per-window results: duplicates
  engine composition in the server crate, against the Code layout rule.
- Extending the timing observer enum with segment payloads: the timing
  contract is pinned by the measurement spec's boundary tests; a separate
  reporting seam keeps both contracts clean.
- A blocking mini-server instead of axum: the bounded queue and deadlines
  want async admission around one blocking inference.
- Editing `rtf-measurement` for the endpoint record: the protocol spec is
  shared with other work; the endpoint's measurement requirement lives in
  `audio-serving` and cites the protocol.
- A configurable served-model alias (`COLCHEIA_MODEL_ID`): an override the
  models list would have to follow breaks the one-constant interim; the
  hard-coded constant keeps the list and the validation from drifting until
  the derived list exists.
- A models list derived from the loadable models now: the engine loads one
  checkpoint and has no loadable-model catalogue; the derivation is a later
  change (§8).

## 8. Open questions

- Whether word timestamps, logprobs or multilingual serving are pursued later
  is a roadmap decision this change does not make; it rejects the fields that
  ask for them and builds none of them.
- Whether a future serving surface needs the device factory as a shared
  utility is decided when that surface exists; today it is the server's own
  startup wiring.
- The derived models list: the interim list is hard-coded. Which models the
  engine can load, how a loaded model's metadata (`created`, `owned_by`) is
  established, and whether served ids become configurable again are a later
  change; the owner decides its scope and its timing.
