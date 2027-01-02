# audio-serving Specification

## Purpose

Serve the engine's long-form transcription line over the OpenAI-compatible
audio API: the endpoints `/v1/audio/transcriptions`, with the reference's
request fields honored or explicitly rejected, the five non-diarized response
formats and server-sent-event streaming of segment deltas, and `/v1/models`,
listing the served models from the one constant the transcription validation
also reads, over a network surface whose exposure, admission, lifetime and
failure behaviors are decided rather than incidental. The server holds the
transport and the encoding; the engine holds the transcription.

## Requirements

### Requirement: The endpoint serves the transcription contract

The server SHALL expose `POST /v1/audio/transcriptions` accepting
`multipart/form-data` with a required `file` part and a required `model`
field, and SHALL answer a minimal valid request with the `json` body
`{"text": …}` carrying the composed transcript.

#### Scenario: A minimal request is transcribed
- **WHEN** a multipart request carries the committed 24.85 s LibriSpeech clip (FLAC) and the served model id
- **THEN** the response is 200 with `Content-Type: application/json` and the body's `text` agrees with the fixture's committed transcript at word level under the fixture's acceptance rule
- Proved by: host test `end_to_end_librispeech_fixture_json` in `tests/endpoint.rs`

#### Scenario: An unknown path or a missing file part is refused
- **WHEN** the request targets another path, or carries no `file` part
- **THEN** the response is 404 for the unknown path and 400 `invalid_request_error` for the missing part, in the error envelope
- Proved by: host tests `missing_file_is_400` and `unknown_path_is_404` in `tests/endpoint.rs`

### Requirement: Request fields are validated against allow-lists

The server SHALL validate `model`, `language`, `response_format`, `temperature`, `stream` and `timestamp_granularities` against the allow-lists of the design's contract table, SHALL reject documented fields the served line cannot honor with 400 naming the field, and SHALL never use a validated value as a path.

#### Scenario: The honored fields take their defaults and allowed values
- **WHEN** a request omits `response_format`, `temperature`, `stream` and `language`, or sets them to `json`, `0`, `false` and `en`
- **THEN** validation selects the json response format and leaves streaming disabled
- Proved by: host test `allowed_fields_and_types_are_accepted` in `tests/validate.rs`

#### Scenario: Fields the line cannot honor are rejected, not ignored
- **WHEN** a request carries a non-empty `prompt`, any `include[]`, any `chunking_strategy`, `known_speaker_names[]` or `known_speaker_references[]`, `timestamp_granularities[]=word`, a `language` other than `en`, a `temperature` other than 0, or `timestamp_granularities` without `verbose_json`
- **THEN** the response is 400 `invalid_request_error` with `error.param` naming the field
- Proved by: host test `unsupported_field_is_400` (one row per rejected field) in `tests/validate.rs`

#### Scenario: A repeated scalar field is refused
- **WHEN** a request sends a scalar field more than once
- **THEN** validation returns 400 `invalid_request_error` with `error.param` equal to the field name
- Proved by: host test `repeated_scalar_field_is_400_with_field_param` in `tests/validate.rs`

#### Scenario: An unknown model is the reference's not-found
- **WHEN** the `model` field is not an id the served-model constant names
- **THEN** the response is 404 with `error.code` `model_not_found`; the accepted ids are the constant's listed ids and aliases — `whisper-1` and the engine's own model id `whisper-large-v3-turbo` — hard-coded, with no configuration override
- Proved by: host test `unknown_model_is_404` in `tests/validate.rs`

### Requirement: The server lists its served models

The server SHALL expose `GET /v1/models` answering the reference's list
object, and both the list and the transcription endpoint's model validation
SHALL read one served-model constant: the list renders its entries, and
validation accepts exactly the entries' listed ids and aliases. The interim
list SHALL hold one hard-coded entry, `whisper-1`, and any model id the
constant does not name SHALL be refused with the reference's not-found.

#### Scenario: The list answers the reference's shape
- **WHEN** a client requests `GET /v1/models`
- **THEN** the response is 200 `application/json` and the body is an object `"list"` whose `data` is an array of model objects, each carrying `id`, `object` `"model"`, `created` (integer Unix seconds), `owned_by` and `shutdown_date` (a date string or `null`)
- Proved by: host test `models_list_shape_and_entry` in `tests/models.rs`

#### Scenario: The interim list holds the one whisper-1 entry
- **WHEN** the models list is read
- **THEN** `data` holds exactly one entry: `id` `whisper-1`, `object` `"model"`, `created` `1797206400`, `owned_by` `"colcheia"`, `shutdown_date` `null`
- Proved by: host test `models_list_shape_and_entry` in `tests/models.rs`

#### Scenario: The alias and the engine's own id are accepted
- **WHEN** a transcription request carries `model=whisper-1` or `model=whisper-large-v3-turbo`
- **THEN** the model field passes validation and the request proceeds to the served line
- Proved by: host test `served_ids_accept_alias_and_engine_id` in `tests/models.rs`

#### Scenario: An unknown id is the reference's not-found
- **WHEN** the `model` field is any id the served-model constant does not name
- **THEN** the response is 404 with `error.code` `model_not_found` in the reference's error envelope (design §2 Errors)
- Proved by: host test `unknown_model_is_404` in `tests/validate.rs`

#### Scenario: One constant behind the list and the validation
- **WHEN** the list's ids and the validation's accepted ids are compared
- **THEN** every listed id is accepted, and every accepted id is a listed id or an alias of an entry of the same constant
- Proved by: host test `listed_ids_are_accepted_ids` in `tests/models.rs`

### Requirement: Uploads are bounded and decoded to the engine's input

The server SHALL cap the request body at 25 MiB, SHALL accept exactly one
`file` part within the multipart field limits, SHALL decode and resample the
audio to 16 kHz mono, SHALL refuse decoded audio over 1800 s, and SHALL hold
the audio in memory only for the request's life. The duration cap SHALL be
enforced incrementally during decode, concurrent upload-and-decode
intakes SHALL be bounded, and an intake SHALL be bounded in time: one that
runs past 60 s is refused and returns its slot.

#### Scenario: An over-cap body is refused before decode
- **WHEN** the request body exceeds 26,214,400 bytes
- **THEN** the response is 413 and no decode work runs
- Proved by: host test `oversize_upload_is_413` in `tests/intake.rs`

#### Scenario: The accepted containers decode and the unsupported codecs are refused
- **WHEN** the upload is a committed fixture in wav, flac, mp3, mp4/m4a (AAC-LC), mpeg/mpga, ogg (Vorbis) or webm (Vorbis), or an Opus or HE-AAC payload
- **THEN** the accepted fixture decodes to 16 kHz mono samples matching the source within the resampler's stated passband tolerance, and the unsupported payload answers 415
- Proved by: host tests `decode_resamples_to_16k_mono`, `unsupported_codec_is_415` and the per-container decode tests in `tests/intake.rs`

#### Scenario: Overlong audio and multipart floods are refused
- **WHEN** the decoded audio exceeds 1800 s, or the request carries a second `file` part, more than 32 non-file fields, or a non-file field over 8 KiB
- **THEN** the response is 400 naming the violated limit
- Proved by: host tests `overlong_audio_is_400` and the multipart limit cases in `tests/intake.rs`

#### Scenario: The duration guard fires during decode
- **WHEN** an upload's decoded duration passes 1800 s while packets are still arriving
- **THEN** the request is refused 400 naming the duration limit as soon as the cap is passed, the remaining audio is never decoded, and only incrementally resampled 16 kHz mono samples were retained — no whole native-rate buffer is materialized
- Proved by: host test `duration_guard_fires_during_decode` (a lossy fixture whose decoded duration passes the cap; the refusal fires with fewer packets consumed than the payload holds) and, for the retention conjunct, `decode_resamples_to_16k_mono` (the peak source-rate frames held, bounded at one chunk plus a packet against the clip's length) in `tests/intake.rs`

#### Scenario: An intake that runs past its deadline is answered 408 and its slot returns
- **WHEN** an intake — reading, decoding and resampling — runs past 60 s
- **THEN** the request is answered 408 `invalid_request_error` with `param` `file` and no code, and its slot is returned for the next request
- Proved by: host test `slow_intake_is_408` (an intake deadline of zero: the first await outlives it, the slot goes back) in `tests/intake.rs`

#### Scenario: Intake concurrency is bounded
- **WHEN** two requests hold the intake slots (body read or decode in progress) and a third request arrives
- **THEN** the third is answered 429 `rate_limit_error` with `Retry-After` before its body is read, and a slot freed by a completed, refused or disconnected intake admits the next request
- Proved by: host test `intake_concurrency_is_bounded` in `tests/intake.rs`

#### Scenario: Audio leaves no residue
- **WHEN** a request completes, errors, or its client disconnects
- **THEN** the uploaded bytes and decoded samples are dropped, no temporary file was written, and no log line carries audio bytes or transcript text
- Proved by: by construction — the event's fields are `RequestLog`'s and no other field is recorded — and the intake tests' no-file assertion

### Requirement: Responses are encoded in the requested format

The server SHALL encode the composed segments as `json`, `text`,
`verbose_json`, `srt` or `vtt` per the design's contract, with subtitle times
floored to whole milliseconds, and SHALL omit the verbose_json fields the
engine does not produce rather than fabricate them.

#### Scenario: The three json-and-text shapes
- **WHEN** `response_format` is `json`, `text` or `verbose_json`
- **THEN** the bodies are respectively `{"text": …}`, the plain transcript, and the object with `task: "transcribe"`, `language: "english"`, `duration`, `text` and segments carrying `id`, `start`, `end`, `text`, `temperature: 0.0` — with `seek`, `tokens`, `avg_logprob`, `compression_ratio` and `no_speech_prob` absent
- Proved by: host test `json_text_verbose_shapes` in `tests/encode.rs`

#### Scenario: The subtitle formats follow their conventions
- **WHEN** `response_format` is `srt` or `vtt`
- **THEN** the srt body numbers blocks from 1 with `HH:MM:SS,mmm --> HH:MM:SS,mmm` lines and blank-line ends, and the vtt body opens with `WEBVTT` and uses `HH:MM:SS.mmm --> HH:MM:SS.mmm` cue lines, both from the segments' recording-relative times floored to milliseconds
- Proved by: host tests `srt_matches_subrip_convention` and `vtt_matches_webvtt_convention` in `tests/encode.rs`

### Requirement: Streaming delivers segment deltas as windows complete

The server SHALL answer `stream=true` with `text/event-stream`, emitting one
`transcript.text.delta` event per segment as its window completes, and SHALL
end a successful stream with a `transcript.text.done` event whose text equals
the non-streaming transcript. An engine error after response commitment SHALL
end the stream without a done event or a replacement HTTP status.

#### Scenario: Deltas arrive per window, in order
- **WHEN** a streaming request is served through a multi-window composition
- **THEN** each delta's payload is one segment's text, the delta order equals the composed segment order, and the first delta arrives after the first window completes rather than after the whole recording
- Proved by: host test `stream_deltas_arrive_per_window` in `tests/stream.rs`

#### Scenario: The done event carries the full transcript and duration usage
- **WHEN** the composition completes successfully
- **THEN** the final event is `transcript.text.done` with the full `text`, `languages: [{"code":"en"}]` and `usage: {"type":"duration","seconds":…}`, and a client disconnect before completion drops the request's audio and stops the sink
- Proved by: host tests `stream_done_carries_full_text` and `client_disconnect_stops_the_sink` in `tests/stream.rs`

#### Scenario: A started stream fails
- **WHEN** an engine call returns an error after HTTP 200 has been committed
- **THEN** the stream ends without `transcript.text.done` and no second HTTP status or error envelope is sent
- Proved by: nothing pins it yet; the fault-response task's host tests will.

### Requirement: The server binds loopback by default and authenticates broader binds

The server SHALL bind `127.0.0.1:8000` by default, SHALL refuse startup on a
non-loopback bind without a configured token, and SHALL require the matching
bearer token on every request when one is configured.

#### Scenario: The default bind is loopback
- **WHEN** no bind configuration is set
- **THEN** the server listens on `127.0.0.1:8000`
- Proved by: host test `config_defaults_are_loopback` in `colcheia`

#### Scenario: Exposure without authentication refuses startup
- **WHEN** the bind address is non-loopback and no token is configured
- **THEN** startup fails with a log line naming the refusal, and the process serves nothing
- Proved by: host test `non_loopback_without_token_refuses_startup` in `colcheia`

#### Scenario: A configured token is required and compared in constant time
- **WHEN** a token is configured and a request carries no token, a wrong token, or the matching token
- **THEN** the first two are answered 401 and the third is served; the presented token is digested with SHA-256 and the digest compared to the configured token's digest in constant time, and the token appears in no log line or error body
- Proved by: host tests `token_required_when_configured`, `wrong_token_is_401`, and `wrong_length_token_is_401` in `tests/auth.rs`

### Requirement: The serving limits are read from the environment

Every limit the admission and the intake enforce SHALL be settable through
the environment — `COLCHEIA_QUEUE_CAPACITY`, `COLCHEIA_QUEUE_WAIT_SECS`,
`COLCHEIA_INFERENCE_DEADLINE_SECS`, `COLCHEIA_WRITE_DEADLINE_SECS` and
`COLCHEIA_UPLOAD_DEADLINE_SECS` — with an unset variable settling the
design's default. A value that is not a positive whole number, or a whole
number the limit's consumer cannot represent, SHALL refuse startup before
any device opens, naming the variable and the value.

#### Scenario: Every limit reads from the environment with the design's defaults
- **WHEN** a limit variable is set to a positive whole number of seconds
- **THEN** the admission or the intake enforces that limit in place of the default
- **WHEN** no limit variable is set
- **THEN** the defaults hold: 8 waiting requests, a 30 s queue wait, a 600 s inference deadline, a 30 s write deadline and a 60 s upload deadline
- **WHEN** a limit variable carries a value that is not a positive whole number
- **THEN** startup refuses before any device opens, naming the variable and the value
- **WHEN** a limit variable carries a positive whole number the limit's consumer cannot represent (a queue capacity above the sync semaphore's permit ceiling, or a deadline in seconds the instant arithmetic cannot hold)
- **THEN** startup refuses before any device opens, naming the variable and the value
- **WHEN** a limit variable is set to an empty or non-UTF-8 value
- **THEN** startup refuses before any device opens, naming the variable and the value; only an unset variable settles the default
- Proved by: host tests `the_queue_capacity_variable_sets_the_queue_capacity`, `the_queue_wait_variable_sets_the_queue_wait_deadline`, `the_inference_deadline_variable_sets_the_inference_deadline`, `the_write_deadline_variable_sets_the_write_deadline`, `the_upload_deadline_variable_sets_the_upload_deadline`, `unset_limit_variables_settle_the_production_defaults`, `a_non_number_limit_refuses_startup`, `a_zero_limit_refuses_startup`, `a_negative_limit_refuses_startup`, `every_limit_variable_refuses_a_value_that_is_not_a_positive_whole_number`, `a_capacity_past_the_permit_ceiling_refuses_startup`, `a_deadline_past_the_instant_range_refuses_startup`, `an_empty_limit_value_refuses_startup` and `a_non_utf8_limit_value_refuses_startup` in `tests/limits.rs`

### Requirement: Admission is bounded by the device

The server SHALL run one inference at a time behind a bounded queue of 8,
SHALL answer overload and over-wait with 429 and `Retry-After`, and SHALL
bound upload, inference and response write with the design's deadlines.

#### Scenario: A full queue or an over-wait is a status, not a hold
- **WHEN** a request arrives with 8 requests already queued, or waits more than 30 s for the worker
- **THEN** it is answered 429 `rate_limit_error` with `Retry-After`, immediately in the first case and at the deadline in the second
- Proved by: host tests `queue_overflow_is_429` and `queue_wait_timeout_is_429` in `tests/admit.rs`

#### Scenario: Every phase has a deadline
- **WHEN** the upload exceeds 60 s, the inference exceeds 600 s, or any single response write stalls 30 s
- **THEN** the request is answered with the design's status (503 with `Retry-After` for the inference deadline) and no request is held past its deadline; an inference deadline leaves the in-flight composition running until it completes or a deployment restart ends it, with the next request queued behind it while the engine is healthy; the 30 s write deadline applies per write, never to the stream's total life — a healthy stream writing deltas over minutes is not abandoned by it, the stream's total life is bounded by the inference deadline, and a write deadline hit mid-stream ends the stream (the status is already sent)
- Proved by: host tests `inference_deadline_is_503` and `write_deadline_is_per_write` in `tests/admit.rs` and `slow_intake_is_408` in `tests/intake.rs`

### Requirement: Logs carry request metadata, never content

The server SHALL log one structured line per request with the design's
metadata fields, written to the logging subscriber's default stream,
stdout, in its standard text format — the timestamp, the level, the target
and the fields as `key=value` pairs — and SHALL never log audio bytes,
transcript text, prompt text or the token.

#### Scenario: A request's log line is metadata only
- **WHEN** a request completes whose transcript and fields contain sentinel strings
- **THEN** the log line carries the timestamp, request counter, status, duration, queue wait, uploaded bytes, decoded seconds, model id, response format, stream flag and composition wall, and contains no sentinel, audio byte or token
- Proved by: by construction — the event's fields are `RequestLog`'s and no other field is recorded

### Requirement: Device absence and faults answer with status

The server SHALL exit non-zero when no device is present at startup. An
engine-call error SHALL latch the engine unhealthy without panicking; after
the latch, the server SHALL refuse new transcription, let every in-flight
request finish or reach its existing deadline, and exit with a failure code
so the Compose restart policy starts a fresh container. The server SHALL
attempt no in-process engine recovery.

#### Scenario: Absence at startup is fail-fast
- **WHEN** the device factory finds no present device among the compiled-in runtimes
- **THEN** the process exits non-zero with one log line naming the absence, never hanging and never falling back to CPU
- Proved by: unit test `device_absence_is_a_typed_error` at `crates/colcheia-executor/src/device.rs:98`

#### Scenario: A fault latches; validation errors do not
- **WHEN** the engine call returns an error, or a request fails validation or decode before inference
- **THEN** an engine error latches the server; its request receives 500 if its HTTP response has not started, otherwise its stream ends without a done event; the cause is logged without request content or credentials
- **AND** subsequent inference requests receive 503 with `Retry-After`, while pre-inference validation and decode failures retain their 4xx responses without latching
- **AND** the process refuses new work, lets in-flight requests finish or reach their deadlines, and exits with a failure code so the restart policy starts a fresh engine; the latch persists until process exit
- Proved by: host tests `fault_latches_503`, `validation_and_decode_failures_do_not_latch`, and `a_fault_refuses_queued_work_at_pickup` in `tests/admit.rs`, and `a_latched_fault_exits_with_failure_after_the_drain` in `tests/shutdown.rs`.

### Requirement: Endpoint overhead is measured under the measurement protocol

The served line SHALL be measured once on the device under the
`rtf-measurement` capability's protocol, and the record SHALL carry the
endpoint's request-to-first-byte and request-to-last-byte figures beside the
engine's composition line, with the same-session baseline ratio and what
remains to parity.

#### Scenario: The record carries the endpoint's own overhead
- **WHEN** the measurement session runs the committed 24.85 s LibriSpeech clip and the 21.54 s synthesized passage (both single-window) in both stream modes, interleaved with the faster-whisper baseline arm
- **THEN** the dated section of `crates/colcheia-whisper-harness/results/rtf.md` carries per fixture and mode the composition line, the first-byte and last-byte min/median after ten warm-ups and five repetitions, the overhead as last byte minus composition wall, the endpoint RTF as last byte over audio seconds, the same-session baseline ratio, the streaming first delta (on single-window fixtures the first delta is the whole composition, and multi-window first-delta latency is not measured), the co-tenant snapshots and the watchdog peaks with their interval, and what remains to parity
- Proved by: the endpoint section of `crates/colcheia-whisper-harness/results/rtf.md`.

#### Scenario: The session keeps the device discipline
- **WHEN** the endpoint arm runs
- **THEN** the server binds loopback inside its own container with the client in the same container, the container keeps its no-network flag, the image is digest-pinned, autotune is on by build at the measured tree (the autotune-off arm is not measured), the quiet-window predicate and the co-tenant snapshots hold per repetition, the memory watchdog is the entrypoint, and the session's wall stays under the documented 5400 s cap
- Proved by: the endpoint section's session conditions in `crates/colcheia-whisper-harness/results/rtf.md`.

### Requirement: The detector weights resolve from a local path or a remote reference

The server SHALL resolve the voice-activity detector's weights from the single
`VOICE_ACTIVITY_BASELINE_WEIGHTS` variable (or `--detector-weights`): a local
path or a hub, git, or release reference. Remote revisions SHALL be part of
the reference. A remote reference SHALL be resolved at startup before the
detector is constructed; an unrecoverable failure SHALL exit the process and
SHALL never fall back to another file.

#### Scenario: Remote references carry their revisions inline
- **WHEN** the weights variable names a remote file
- **THEN** a hub reference uses `org/name:file` with an optional `@<revision>`
  suffix, a git reference uses `git+<url>#<revision>:<path>`, and a release
  reference uses `release:<owner>/<repository>#<tag>:<asset>`

#### Scenario: A local path loads the detector from disk
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is an existing file path
- **THEN** the server reads the file from disk and constructs the detector from its bytes

#### Scenario: A hub reference fetches the file from the HuggingFace Hub
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is `org/name:file@<revision>` and
  `<revision>` is a full commit sha
- **THEN** the server fetches `file` from the hub repository `org/name` at
  the revision in the reference and constructs the detector from its bytes

#### Scenario: A git reference fetches one file at one revision
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is
  `git+https://host/repo#<commit>:<path>` with a full commit sha
- **THEN** the server shallow-fetches the repository at that commit and reads
  the blob at `<path>`, constructing the detector from its bytes

#### Scenario: A release reference fetches a release asset
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is
  `release:<owner>/<repository>#<tag>:<asset>`
- **THEN** the server fetches the release asset named `<asset>` from the
  repository `<owner>/<repository>` at tag `<tag>` and constructs the detector
  from its bytes

#### Scenario: An empty weights value refuses startup
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is set to an empty value
- **THEN** startup refuses with the typed error naming the variable

#### Scenario: The default when the weights variable is unset is the measured file pinned to its upstream home
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is unset
- **THEN** the server resolves the default: the ONNX asset bundled in
  faster-whisper 1.2.1 at `faster_whisper/assets/silero_vad_v6.onnx`, fetched
  from the repository at the commit in the default reference

#### Scenario: A fetch failure with no cached copy refuses startup
- **WHEN** a remote fetch has a transient failure with no cached copy, or a
  non-transient refusal (not found, unauthorized, forbidden)
- **THEN** the process exits non-zero with one log line naming the source,
  the revision and the failure, and no detector is constructed

### Requirement: Detector weights references carry their revisions

Remote detector weights references SHALL carry their revision in the reference
itself. A hub reference SHALL use `org/name:file` with an optional
`@<revision>` suffix; an omitted revision SHALL resolve the hub's latest.
A git reference SHALL use `git+<url>#<revision>:<path>` and a release
reference SHALL use `release:<owner>/<repository>#<tag>:<asset>`.

#### Scenario: An inline hub revision selects the requested commit
- **WHEN** a hub reference includes an inline full commit sha
- **THEN** the fetch uses that commit sha, not the default branch

#### Scenario: A hub reference without a revision selects the latest
- **WHEN** a hub reference omits the `@<revision>` suffix
- **THEN** the fetch selects the hub's latest revision

#### Scenario: A git reference without a revision is refused
- **WHEN** a git reference omits its fragment revision
- **THEN** startup refuses with a typed error before fetching the weights

### Requirement: The detector weights carry no digest check — the reference is the anchor

The server SHALL NOT read a digest variable for the detector weights and SHALL
NOT compute a hash over the fetched bytes. A git reference at a commit is a
content address — the commit names its tree and the tree names the blob — so
the pinned commit is the file. A tag, a branch or a hub `latest` is a mutable
reference the operator chose; the bytes it serves are loaded as served.

#### Scenario: A commit-pinned git reference is the file's content address
- **WHEN** the git form's revision is a commit sha
- **THEN** the blob loaded is the one that commit's tree names at the path, and
  no digest is computed or compared

#### Scenario: A tag is the operator's accepted moving reference
- **WHEN** an operator names a tag in the git or release form, or `latest` or a
  branch on the hub
- **THEN** the bytes served at that reference are loaded as served, with no
  digest compared

### Requirement: The detector weights resolution is logged at startup

The server SHALL log one line at startup naming the detector weights
resolution: the source kind (local, hub, git, or release), the host (for git
and release), the repository, and the revision. A local path SHALL be logged
as "local" without the path — a path may carry a user name. The log line SHALL
never carry a URL with a userinfo part. The request log SHALL be unchanged.

#### Scenario: A local path is logged as local
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a local path
- **THEN** the startup log carries "local" for the detector weights source and
  names no path

#### Scenario: A remote reference is logged with its repository and revision
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a remote reference
- **THEN** the startup log carries the source kind, the host (for git and
  release), the repository, and the revision — never a URL with a userinfo part

#### Scenario: The request log carries no detector weights field
- **WHEN** any request is served
- **THEN** the request log line carries the metadata fields of the
  request-logging requirement and no detector weights field

### Requirement: Credentials in a git reference URL are accepted as git accepts them

The server SHALL accept a git reference URL with a userinfo part
(`https://user:token@host/owner/repo#commit:path`) and fetch with it as git
would; no separate credential variable or file is required. The startup line
SHALL carry the source kind, the repository and the revision only — never the
URL — so the credentials never reach the log. The release path calls the API
unauthenticated: a private release asset is a typed not-found. The hub path's
authentication is `hf-hub`'s (`HF_TOKEN`).

#### Scenario: A git URL with credentials fetches and nothing is logged of them
- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is `git+https://token@host/owner/repo#commit:path`
- **THEN** the blob is fetched with those credentials, and the startup line
  names the kind, the repository and the revision without the URL

#### Scenario: A private release asset is a typed not-found
- **WHEN** the release form names an asset the unauthenticated API cannot see
- **THEN** startup fails with the typed not-found error naming the release

### Requirement: The detector weights cache is read before the network, and served when the source is unreachable

A pinned source SHALL be cache-first. A moving source SHALL try the network
and fall back to the cache on a transient failure (as defined here). A refusal
SHALL NOT fall back. A local path SHALL NOT be cached; the hub form SHALL use
hf-hub's cache without a second copy.

A transient failure is a request that fails by timeout or connect error (DNS, connect, TLS, timeout), or a server response of 500, 502, 503 or 504 (`hf-hub-1.0.0/src/error.rs:337-358`, `is_transient`).

#### Scenario: A pinned git source starts with no network after one fetch

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a git reference at a commit
  sha, the file was successfully fetched and cached on a previous start, and
  that cached file still exists
- **THEN** the server loads the detector from the cache without making any
  network request

#### Scenario: A pinned release-at-a-tag source starts from cache

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a release reference at a
  tag, the release asset was successfully fetched and cached on a previous
  start, and that cached file still exists
- **THEN** the server loads the detector from the cache without any network
  request

#### Scenario: A branch source serves the cached copy when the host is unreachable

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a git reference at a branch,
  the host is unreachable due to a transient failure, and the cache holds a
  copy from an earlier fetch
- **THEN** the server loads the detector from the cached copy, and the
  startup log line names the source, the reference, and that the copy is
  cached

#### Scenario: A branch source serves the cached copy after a 503 response

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a git reference at a branch,
  the host responds with 503, and the cache holds a copy from an earlier start
- **THEN** the server loads the detector from the cached copy, and the
  startup log line names the source, the reference, and that the copy is
  cached

#### Scenario: A branch source with no cached copy refuses when the host is unreachable

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a git reference at a branch,
  the host is unreachable, and no cached copy exists
- **THEN** the server refuses startup with a typed error naming the source,
  the revision, and the connection failure

#### Scenario: A hub pinned-revision source uses the hub crate's cache

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a hub reference with an
  inline full commit sha, and hf-hub's own cache holds the file for that
  revision
- **THEN** the server loads the detector through hf-hub without any network
  request, and no second copy is written to this project's cache

#### Scenario: A hub latest source falls back to the hub crate's cache on connection failure

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a hub reference without an
  inline revision, the host is unreachable, and hf-hub's own cache holds a
  copy from an earlier fetch
- **THEN** the server loads the detector from hf-hub's cached copy, and the
  startup line names the hub source and reference; it reports the copy as
  fetched because the hf-hub delegation returns bytes without identifying
  whether they came from its cache or the network

#### Scenario: A hub pinned-tag source starts from the hub cache

- **WHEN** a hub reference includes a full tag name (`refs/tags/<name>`)
  and the hub cache holds its file from a successful prior fetch
- **THEN** the server loads the file without a network request and without
  writing a second copy

#### Scenario: A hub branch serves the cached copy on a transient failure

- **WHEN** a hub reference includes a branch revision, a network request fails
  transiently, and the hub cache holds its file from a prior successful fetch
- **THEN** the server uses that file and reports the source and branch from
  the parsed reference

#### Scenario: A hub moving reference without a cached copy fails on a transient failure

- **WHEN** a hub reference includes a branch or omits its revision, its network
  request fails transiently, and the hub cache holds no matching file
- **THEN** startup fails with a typed error naming the source and revision

#### Scenario: A hub refusal does not fall back

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a hub reference
  naming a file or revision the hub reports as not found, unauthorized, or
  forbidden
- **THEN** the server refuses startup with the typed error, even when a
  stale cached copy exists for a different file or revision

#### Scenario: A local path is never cached

- **WHEN** `VOICE_ACTIVITY_BASELINE_WEIGHTS` is a local path
- **THEN** the server reads the file directly from disk; no cache directory
  is written and no cache lookup is made

### Requirement: Fault state is reported by both probes

A latched engine SHALL make both `GET /health` and `GET /ready` answer 503
until the process restarts. Probe behavior otherwise follows the `probes`
capability.

#### Scenario: A fault is visible independently of admission
- **WHEN** an engine call fails after startup
- **THEN** both probe endpoints answer 503 `unhealthy` while the server stays running
- **AND** probes do not enter the inference queue or disclose error details
- Proved by: host tests `latched_health_is_unhealthy` and `latched_ready_is_unhealthy` in `tests/probes.rs`.

#### Scenario: A fresh engine becomes ready
- **WHEN** a restarted server has loaded its new engine and is accepting work
- **THEN** `GET /ready` answers 200 `ready` and new inference may be admitted
- **AND** before that point inference is refused rather than served by an unready engine
- Proved by: host tests `ready_is_ready_when_loaded` and `health_is_healthy_when_ready` in `tests/probes.rs`.

#### Scenario: Queued work cannot reuse a faulted engine
- **WHEN** another request was queued before an engine-call error latched the server
- **THEN** the queued request is refused at pickup without another engine call, using 503 with `Retry-After` if no response is committed or existing stream termination otherwise
- Proved by: host test `a_fault_refuses_queued_work_at_pickup` in `tests/admit.rs`.

### Requirement: Fault shutdown bounds client waits

A termination signal after a fault SHALL withdraw readiness and refuse new
inference while in-flight requests finish or reach their existing deadlines.
Shutdown SHALL NOT wait indefinitely for an uncancellable engine call.

#### Scenario: An in-flight request reaches its deadline
- **WHEN** the service receives termination with a request still in inference
- **THEN** a request that completes in time receives its normal response; otherwise its existing inference deadline ends the client wait with the applicable non-streaming error or stream termination
- **AND** device work that cannot be cancelled is abandoned rather than delaying the process indefinitely
- Proved by: host test `a_signal_ends_a_blocked_engine_call_at_its_deadline_and_exits_bounded` in `tests/shutdown.rs`.
