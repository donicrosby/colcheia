# audio-serving Delta

## Purpose

Serve the engine's long-form transcription line over the OpenAI-compatible
audio API: the endpoints `/v1/audio/transcriptions`, with the reference's
request fields honored or explicitly rejected, the five non-diarized response
formats and server-sent-event streaming of segment deltas, and `/v1/models`,
listing the served models from the one constant the transcription validation
also reads, over a network surface whose exposure, admission, lifetime and
failure behaviors are decided rather than incidental. The server holds the
transport and the encoding; the engine holds the transcription.

## ADDED Requirements

### Requirement: The endpoint serves the transcription contract

The server SHALL expose `POST /v1/audio/transcriptions` accepting
`multipart/form-data` with a required `file` part and a required `model`
field, and SHALL answer a minimal valid request with the `json` body
`{"text": …}` carrying the composed transcript.

#### Scenario: A minimal request is transcribed
- **WHEN** a multipart request carries the committed 24.85 s LibriSpeech clip (FLAC) and the served model id
- **THEN** the response is 200 with `Content-Type: application/json` and the body's `text` agrees with the fixture's committed transcript at word level under the fixture's acceptance rule
- Proved by: host test `end_to_end_librispeech_fixture_json` in `crates/colcheia-audio-server/tests/endpoint.rs`

#### Scenario: An unknown path or a missing file part is refused
- **WHEN** the request targets another path, or carries no `file` part
- **THEN** the response is 404 for the unknown path and 400 `invalid_request_error` for the missing part, in the error envelope
- Proved by: host tests `missing_file_is_400` and `unknown_path_is_404` in `crates/colcheia-audio-server/tests/endpoint.rs`

### Requirement: Request fields are validated against allow-lists

The server SHALL validate `model`, `language`, `response_format`, `temperature`, `stream` and `timestamp_granularities` against the allow-lists of the design's contract table, SHALL reject documented fields the served line cannot honor with 400 naming the field, and SHALL never use a validated value as a path.

#### Scenario: The honored fields take their defaults and allowed values
- **WHEN** a request omits `response_format`, `temperature`, `stream` and `language`, or sets them to `json`, `0`, `false` and `en`
- **THEN** validation selects the json response format and leaves streaming disabled
- Proved by: host test `allowed_fields_and_types_are_accepted` in `crates/colcheia-audio-server/tests/validate.rs`

#### Scenario: Fields the line cannot honor are rejected, not ignored
- **WHEN** a request carries a non-empty `prompt`, any `include[]`, any `chunking_strategy`, `known_speaker_names[]` or `known_speaker_references[]`, `timestamp_granularities[]=word`, a `language` other than `en`, a `temperature` other than 0, or `timestamp_granularities` without `verbose_json`
- **THEN** the response is 400 `invalid_request_error` with `error.param` naming the field
- Proved by: host test `unsupported_field_is_400` (one row per rejected field) in `crates/colcheia-audio-server/tests/validate.rs`

#### Scenario: A repeated scalar field is refused
- **WHEN** a request sends a scalar field more than once
- **THEN** validation returns 400 `invalid_request_error` with `error.param` equal to the field name
- Proved by: host test `repeated_scalar_field_is_400_with_field_param` in `crates/colcheia-audio-server/tests/validate.rs`

#### Scenario: An unknown model is the reference's not-found
- **WHEN** the `model` field is not an id the served-model constant names
- **THEN** the response is 404 with `error.code` `model_not_found`; the accepted ids are the constant's listed ids and aliases — `whisper-1` and the engine's own model id `whisper-large-v3-turbo` — hard-coded, with no configuration override
- Proved by: host test `unknown_model_is_404` in `crates/colcheia-audio-server/tests/validate.rs`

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
- Proved by: host test `models_list_shape_and_entry` in `crates/colcheia-audio-server/tests/models.rs`

#### Scenario: The interim list holds the one whisper-1 entry
- **WHEN** the models list is read
- **THEN** `data` holds exactly one entry: `id` `whisper-1`, `object` `"model"`, `created` `1797206400`, `owned_by` `"colcheia"`, `shutdown_date` `null`
- Proved by: host test `models_list_shape_and_entry` in `crates/colcheia-audio-server/tests/models.rs`

#### Scenario: The alias and the engine's own id are accepted
- **WHEN** a transcription request carries `model=whisper-1` or `model=whisper-large-v3-turbo`
- **THEN** the model field passes validation and the request proceeds to the served line
- Proved by: host test `served_ids_accept_alias_and_engine_id` in `crates/colcheia-audio-server/tests/models.rs`

#### Scenario: An unknown id is the reference's not-found
- **WHEN** the `model` field is any id the served-model constant does not name
- **THEN** the response is 404 with `error.code` `model_not_found` in the reference's error envelope (design §2 Errors)
- Proved by: host test `unknown_model_is_404` in `crates/colcheia-audio-server/tests/validate.rs`

#### Scenario: One constant behind the list and the validation
- **WHEN** the list's ids and the validation's accepted ids are compared
- **THEN** every listed id is accepted, and every accepted id is a listed id or an alias of an entry of the same constant
- Proved by: host test `listed_ids_are_accepted_ids` in `crates/colcheia-audio-server/tests/models.rs`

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
- Proved by: host test `oversize_upload_is_413` in `crates/colcheia-audio-server/tests/intake.rs`

#### Scenario: The accepted containers decode and the unsupported codecs are refused
- **WHEN** the upload is a committed fixture in wav, flac, mp3, mp4/m4a (AAC-LC), mpeg/mpga, ogg (Vorbis) or webm (Vorbis), or an Opus or HE-AAC payload
- **THEN** the accepted fixture decodes to 16 kHz mono samples matching the source within the resampler's stated passband tolerance, and the unsupported payload answers 415
- Proved by: host tests `decode_resamples_to_16k_mono`, `unsupported_codec_is_415` and the per-container decode tests in `crates/colcheia-audio-server/tests/intake.rs`

#### Scenario: Overlong audio and multipart floods are refused
- **WHEN** the decoded audio exceeds 1800 s, or the request carries a second `file` part, more than 32 non-file fields, or a non-file field over 8 KiB
- **THEN** the response is 400 naming the violated limit
- Proved by: host tests `overlong_audio_is_400` and the multipart limit cases in `crates/colcheia-audio-server/tests/intake.rs`

#### Scenario: The duration guard fires during decode
- **WHEN** an upload's decoded duration passes 1800 s while packets are still arriving
- **THEN** the request is refused 400 naming the duration limit as soon as the cap is passed, the remaining audio is never decoded, and only incrementally resampled 16 kHz mono samples were retained — no whole native-rate buffer is materialized
- Proved by: host test `duration_guard_fires_during_decode` (a lossy fixture whose decoded duration passes the cap; the refusal fires with fewer packets consumed than the payload holds) and, for the retention conjunct, `decode_resamples_to_16k_mono` (the peak source-rate frames held, bounded at one chunk plus a packet against the clip's length) in `crates/colcheia-audio-server/tests/intake.rs`

#### Scenario: An intake that runs past its deadline is answered 408 and its slot returns
- **WHEN** an intake — reading, decoding and resampling — runs past 60 s
- **THEN** the request is answered 408 `invalid_request_error` with `param` `file` and no code, and its slot is returned for the next request
- Proved by: host test `slow_intake_is_408` (an intake deadline of zero: the first await outlives it, the slot goes back) in `crates/colcheia-audio-server/tests/intake.rs`

#### Scenario: Intake concurrency is bounded
- **WHEN** two requests hold the intake slots (body read or decode in progress) and a third request arrives
- **THEN** the third is answered 429 `rate_limit_error` with `Retry-After` before its body is read, and a slot freed by a completed, refused or disconnected intake admits the next request
- Proved by: host test `intake_concurrency_is_bounded` in `crates/colcheia-audio-server/tests/intake.rs`

#### Scenario: Audio leaves no residue
- **WHEN** a request completes, errors, or its client disconnects
- **THEN** the uploaded bytes and decoded samples are dropped, no temporary file was written, and no log line carries audio bytes or transcript text
- Proved by: host test `log_lines_carry_no_content` in `crates/colcheia-audio-server/tests/log.rs` and the intake tests' no-file assertion (planned; not built)

### Requirement: Responses are encoded in the requested format

The server SHALL encode the composed segments as `json`, `text`,
`verbose_json`, `srt` or `vtt` per the design's contract, with subtitle times
floored to whole milliseconds, and SHALL omit the verbose_json fields the
engine does not produce rather than fabricate them.

#### Scenario: The three json-and-text shapes
- **WHEN** `response_format` is `json`, `text` or `verbose_json`
- **THEN** the bodies are respectively `{"text": …}`, the plain transcript, and the object with `task: "transcribe"`, `language: "english"`, `duration`, `text` and segments carrying `id`, `start`, `end`, `text`, `temperature: 0.0` — with `seek`, `tokens`, `avg_logprob`, `compression_ratio` and `no_speech_prob` absent
- Proved by: host test `json_text_verbose_shapes` in `crates/colcheia-audio-server/tests/encode.rs`

#### Scenario: The subtitle formats follow their conventions
- **WHEN** `response_format` is `srt` or `vtt`
- **THEN** the srt body numbers blocks from 1 with `HH:MM:SS,mmm --> HH:MM:SS,mmm` lines and blank-line ends, and the vtt body opens with `WEBVTT` and uses `HH:MM:SS.mmm --> HH:MM:SS.mmm` cue lines, both from the segments' recording-relative times floored to milliseconds
- Proved by: host tests `srt_matches_subrip_convention` and `vtt_matches_webvtt_convention` in `crates/colcheia-audio-server/tests/encode.rs`

### Requirement: Streaming delivers segment deltas as windows complete

The server SHALL answer `stream=true` with `text/event-stream`, emitting one
`transcript.text.delta` event per segment as its window completes, and SHALL
end with a `transcript.text.done` event whose text equals the non-streaming
transcript.

#### Scenario: Deltas arrive per window, in order
- **WHEN** a streaming request is served through a multi-window composition
- **THEN** each delta's payload is one segment's text, the delta order equals the composed segment order, and the first delta arrives after the first window completes rather than after the whole recording
- Proved by: host test `stream_deltas_arrive_per_window` in `crates/colcheia-audio-server/tests/stream.rs`

#### Scenario: The done event carries the full transcript and duration usage
- **WHEN** the composition completes
- **THEN** the final event is `transcript.text.done` with the full `text`, `languages: [{"code":"en"}]` and `usage: {"type":"duration","seconds":…}`, and a client disconnect before completion drops the request's audio and stops the sink
- Proved by: host tests `stream_done_carries_full_text` and `client_disconnect_stops_the_sink` in `crates/colcheia-audio-server/tests/stream.rs`

### Requirement: The server binds loopback by default and authenticates broader binds

The server SHALL bind `127.0.0.1:8000` by default, SHALL refuse startup on a
non-loopback bind without a configured token, and SHALL require the matching
bearer token on every request when one is configured.

#### Scenario: The default bind is loopback
- **WHEN** no bind configuration is set
- **THEN** the server listens on `127.0.0.1:8000`
- Proved by: host test `config_defaults_are_loopback` in `crates/colcheia-audio-server`

#### Scenario: Exposure without authentication refuses startup
- **WHEN** the bind address is non-loopback and no token is configured
- **THEN** startup fails with a log line naming the refusal, and the process serves nothing
- Proved by: host test `non_loopback_without_token_refuses_startup` in `crates/colcheia-audio-server`

#### Scenario: A configured token is required and compared in constant time
- **WHEN** a token is configured and a request carries no token, a wrong token, or the matching token
- **THEN** the first two are answered 401 and the third is served; the presented token is digested with SHA-256 and the digest compared to the configured token's digest in constant time, and the token appears in no log line or error body
- Proved by: host tests `token_required_when_configured`, `wrong_token_is_401`, and `wrong_length_token_is_401` in `crates/colcheia-audio-server/tests/auth.rs`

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
- Proved by: host tests `the_queue_capacity_variable_sets_the_queue_capacity`, `the_queue_wait_variable_sets_the_queue_wait_deadline`, `the_inference_deadline_variable_sets_the_inference_deadline`, `the_write_deadline_variable_sets_the_write_deadline`, `the_upload_deadline_variable_sets_the_upload_deadline`, `unset_limit_variables_settle_the_production_defaults`, `a_non_number_limit_refuses_startup`, `a_zero_limit_refuses_startup`, `a_negative_limit_refuses_startup`, `every_limit_variable_refuses_a_value_that_is_not_a_positive_whole_number`, `a_capacity_past_the_permit_ceiling_refuses_startup`, `a_deadline_past_the_instant_range_refuses_startup`, `an_empty_limit_value_refuses_startup` and `a_non_utf8_limit_value_refuses_startup` in `crates/colcheia-audio-server/tests/limits.rs`

### Requirement: Admission is bounded by the device

The server SHALL run one inference at a time behind a bounded queue of 8,
SHALL answer overload and over-wait with 429 and `Retry-After`, and SHALL
bound upload, inference and response write with the design's deadlines.

#### Scenario: A full queue or an over-wait is a status, not a hold
- **WHEN** a request arrives with 8 requests already queued, or waits more than 30 s for the worker
- **THEN** it is answered 429 `rate_limit_error` with `Retry-After`, immediately in the first case and at the deadline in the second
- Proved by: host tests `queue_overflow_is_429` and `queue_wait_timeout_is_429` in `crates/colcheia-audio-server/tests/admit.rs`

#### Scenario: Every phase has a deadline
- **WHEN** the upload exceeds 60 s, the inference exceeds 600 s, or any single response write stalls 30 s
- **THEN** the request is answered with the design's status (503 with `Retry-After` for the inference deadline) and no request is held past its deadline; an inference deadline leaves the in-flight composition running to completion, with the next request queued behind it; the 30 s write deadline applies per write, never to the stream's total life — a healthy stream writing deltas over minutes is not abandoned by it, the stream's total life is bounded by the inference deadline, and a write deadline hit mid-stream ends the stream (the status is already sent)
- Proved by: host tests `inference_deadline_is_503` and `write_deadline_is_per_write` in `crates/colcheia-audio-server/tests/admit.rs` and `slow_intake_is_408` in `crates/colcheia-audio-server/tests/intake.rs`

### Requirement: Logs carry request metadata, never content

The server SHALL log one structured line per request with the design's
metadata fields, written to the logging subscriber's default stream,
stdout, in its standard text format — the timestamp, the level, the target
and the fields as `key=value` pairs — and SHALL never log audio bytes,
transcript text, prompt text or the token.

#### Scenario: A request's log line is metadata only
- **WHEN** a request completes whose transcript and fields contain sentinel strings
- **THEN** the log line carries the timestamp, request counter, status, duration, queue wait, uploaded bytes, decoded seconds, model id, response format, stream flag and composition wall, and contains no sentinel, audio byte or token
- Proved by: host test `log_lines_carry_no_content` in `crates/colcheia-audio-server/tests/log.rs`

### Requirement: Device absence and faults answer with status

The server SHALL exit non-zero when no device is present at startup, SHALL
latch unhealthy after an engine-call error, and SHALL attempt no recovery and
restart nothing.

#### Scenario: Absence at startup is fail-fast
- **WHEN** the device factory finds no present device among the compiled-in runtimes
- **THEN** the process exits non-zero with one log line naming the absence, never hanging and never falling back to CPU
- Proved by: host test `device_absence_is_a_typed_error` in `crates/colcheia-audio-server`

#### Scenario: A fault latches; validation errors do not
- **WHEN** the engine call returns an error, or a request fails validation or decode before inference
- **THEN** the engine error answers that request 500 and latches the server so every later request answers 503 with `Retry-After` and a log line, while the pre-inference failures answer their 4xx without latching; no recovery is attempted and nothing is restarted
- Proved by: host test `fault_latches_503` in `crates/colcheia-audio-server/tests/admit.rs`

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
