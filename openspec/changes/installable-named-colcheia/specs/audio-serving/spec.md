## MODIFIED Requirements

### Requirement: The endpoint serves the transcription contract

The server SHALL expose `POST /v1/audio/transcriptions` accepting
`multipart/form-data` with a required `file` part and a required `model`
field, and SHALL answer a minimal valid request with the `json` body
`{\"text\": …}` carrying the composed transcript.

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
- **WHEN** a request names a model id that is neither the served id nor `whisper-1`
- **THEN** the response is 404 `invalid_request_error` with `error.param` `model`
- Proved by: host test `unknown_model_is_404` in `tests/validate.rs`

### Requirement: The server lists its served models

The server SHALL expose `GET /v1/models` and answer with the OpenAI models-list shape whose `data` array holds one entry whose `id` is the served model id and whose `created` is the Unix epoch of build time.

#### Scenario: The list answers the reference's shape
- **WHEN** the models endpoint is queried with `Accept: application/json`
- **THEN** the response body is `{\"object\": \"list\", \"data\": [{\"id\": \"…\", \"object\": \"model\", \"created\": …, \"owned_by\": \"colcheia\"}]}`
- Proved by: host test `models_list_shape_matches_openai` in `tests/models.rs`

#### Scenario: The interim list holds the one whisper-1 entry
- **WHEN** the served model id is not yet `whisper-1`
- **THEN** the list holds exactly one entry with `id` `whisper-1` and `owned_by` `openai-internal`
- Proved by: host test `models_list_holds_whisper_1_alias` in `tests/models.rs`

#### Scenario: The alias and the engine's own id are accepted
- **WHEN** a transcription request names `whisper-1` as the model
- **THEN** validation accepts it as the served model
- Proved by: host test `whisper_1_alias_is_accepted` in `tests/models.rs`

#### Scenario: An unknown id is the reference's not-found
- **WHEN** a transcription request names a model id that is neither the served id nor `whisper-1`
- **THEN** the response is 404 with `error.param` `model`
- Proved by: host test `unknown_model_is_404` in `tests/models.rs`

#### Scenario: One constant behind the list and the validation
- **WHEN** the served model id changes
- **THEN** exactly one constant names it, read by the transcription validator and the models list responder alike
- Proved by: host test `one_constant_behind_list_and_validation` in `tests/models.rs`

### Requirement: Uploads are bounded and decoded to the engine's input

The server SHALL reject uploads over a configured size, decode accepted containers to 16 kHz mono f32, and refuse unsupported codecs.

#### Scenario: An over-cap body is refused before decode
- **WHEN** the body exceeds the configured byte limit
- **THEN** the response is 413 `invalid_request_error`
- Proved by: host test `oversize_body_is_413` in `tests/intake.rs`

#### Scenario: The accepted containers decode and the unsupported codecs are refused
- **WHEN** a request carries FLAC, WAV, MP3 or OGG audio, or a codec the server does not support
- **THEN** the first four decode to 16 kHz mono f32; the unsupported codec is 400 `invalid_request_error`
- Proved by: host tests `flac_decodes_to_f32`, `wav_decodes_to_f32`, `mp3_decodes_to_f32`, `ogg_decodes_to_f32`, and `unsupported_codec_is_400` in `tests/intake.rs`

#### Scenario: Overlong audio and multipart floods are refused
- **WHEN** the decoded audio exceeds the configured duration or the multipart body exceeds a configured byte limit
- **THEN** the response is 413 `invalid_request_error`
- Proved by: host test `overlong_audio_is_413` in `tests/intake.rs`

#### Scenario: The duration guard fires during decode
- **WHEN** the decoded stream exceeds the duration cap before the decode finishes
- **THEN** the guard stops the decode and the response is 413
- Proved by: host test `duration_guard_fires_during_decode` in `tests/intake.rs`

#### Scenario: An intake that runs past its deadline is answered 408 and its slot returns
- **WHEN** the intake's elapsed wall time exceeds the configured deadline
- **THEN** the response is 408 and the slot is released for the next request
- Proved by: host test `intake_past_deadline_is_408` in `tests/intake.rs`

#### Scenario: Intake concurrency is bounded
- **WHEN** the configured intake slots are all occupied
- **THEN** the next intake request is 429
- Proved by: host test `intake_concurrency_is_bounded` in `tests/intake.rs`

#### Scenario: Audio leaves no residue
- **WHEN** a decoded buffer is returned to its pool
- **THEN** the buffer carries no audio from the previous request
- Proved by: host test `audio_leaves_no_residue` in `tests/intake.rs`

### Requirement: Responses are encoded in the requested format

The server SHALL encode the transcription result in the requested format from the set {json, text, srt, vtt, verbose_json} and SHALL set the response Content-Type accordingly.

#### Scenario: The three json-and-text shapes
- **WHEN** a request names `json`, `text` or `verbose_json`
- **THEN** the response Content-Type is `application/json`, `text/plain; charset=utf-8`, or `application/json` respectively, and the body matches the format's specification
- Proved by: host tests `json_response_is_json_body`, `text_response_is_text_plain`, and `verbose_json_response_holds_segments` in `tests/encode.rs`

#### Scenario: The subtitle formats follow their conventions
- **WHEN** a request names `srt` or `vtt`
- **THEN** the response Content-Type is `text/plain; charset=utf-8` or `text/vtt; charset=utf-8` and the body matches the SubRip and WebVTT conventions
- Proved by: host tests `srt_response_is_srt` and `vtt_response_is_vtt` in `tests/encode.rs`

### Requirement: Streaming delivers segment deltas as windows complete

When `stream` is `true`, the server SHALL respond with `text/event-stream` carrying server-sent events whose `data` is a JSON segment delta and whose final event is `[DONE]`.

#### Scenario: Deltas arrive per window, in order
- **WHEN** a streaming request is made
- **THEN** each SSE `data` payload is a JSON object carrying the segment's `text`, `start`, `end`, and incrementing `seek`; the events arrive in monotonic seek order
- Proved by: host test `streaming_deltas_arrive_in_order` in `tests/stream.rs`

#### Scenario: The done event carries the full transcript and duration usage
- **WHEN** the stream finishes
- **THEN** the final `data` is `[DONE]` and the preceding segment holds the full concatenated transcript and the wall-clock processing duration
- Proved by: host test `streaming_done_event_holds_full_transcript` in `tests/stream.rs`

### Requirement: The server binds loopback by default and authenticates broader binds

The server SHALL bind loopback when the bind address is unset or loopback, SHALL refuse startup when the bind is not loopback and no token is set, and SHALL authenticate every request against a configured token in constant time.

#### Scenario: The default bind is loopback
- **WHEN** the bind address is unset or set to a loopback address
- **THEN** the server starts without requiring a token
- Proved by: host test `config_defaults_are_loopback` in `colcheia`

#### Scenario: Exposure without authentication refuses startup
- **WHEN** the bind address is not loopback and `COLCHEIA_API_TOKEN` is unset or empty
- **THEN** the server exits before serving and reports an error naming `COLCHEIA_API_TOKEN`
- Proved by: host test `non_loopback_without_token_refuses_startup` in `colcheia`

#### Scenario: A configured token is required and compared in constant time
- **WHEN** a token is configured and a request arrives
- **THEN** the `Authorization: Bearer` header is validated in constant time; a missing, malformed or wrong token is 401
- Proved by: host tests `missing_token_is_401`, `wrong_token_is_401`, and `correct_token_is_accepted` in `tests/auth.rs`

### Requirement: The serving limits are read from the environment

Every serving limit SHALL be read from an environment variable with the design's default, SHALL be validated at startup, and SHALL be enforced per-request.

#### Scenario: Every limit reads from the environment with the design's defaults
- **WHEN** the server starts
- **THEN** each limit variable is read, each absent variable takes its documented default, and an out-of-range value refuses startup
- Proved by: host test `limits_read_from_env_with_defaults` in `tests/limits.rs`

### Requirement: Admission is bounded by the device

The server SHALL bound concurrent admission to the device's capacity, SHALL answer a full queue with a status, and SHALL assign every phase a deadline.

#### Scenario: A full queue or an over-wait is a status, not a hold
- **WHEN** the device queue is full or the queued time exceeds the configured deadline
- **THEN** the response is 429 or 503, not an open-ended wait
- Proved by: host test `full_queue_is_429` and `over_wait_is_503` in `tests/admit.rs`

#### Scenario: Every phase has a deadline
- **WHEN** the server is processing a request
- **THEN** intake, queuing and inference each have a configured deadline and an elapsed phase that exceeds its deadline answers with a status
- Proved by: host test `every_phase_has_a_deadline` in `tests/admit.rs`

### Requirement: Logs carry request metadata, never content

Every request log line SHALL carry metadata (method, path, status, duration, request id) and SHALL never carry audio content, token values, or file names.

#### Scenario: A request's log line is metadata only
- **WHEN** a request is served
- **THEN** the log line carries the method, path, status, latency and request id, and no audio payload, token or filename
- Proved by: host test `request_log_is_metadata_only` in `colcheia`

### Requirement: Device absence and faults answer with status

The server SHALL fail fast when the device is absent at startup, SHALL latch on a device fault, and SHALL NOT latch on a request-validation error.

#### Scenario: Absence at startup is fail-fast
- **WHEN** the device is absent at startup
- **THEN** the server exits with a typed error naming the device
- Proved by: host test `device_absence_is_a_typed_error` in `colcheia`

#### Scenario: A fault latches; validation errors do not
- **WHEN** a device fault occurs during inference or a validation error occurs on a request
- **THEN** the fault latches and subsequent requests are 503; a validation error does not latch and the next request is served normally
- Proved by: host test `device_fault_latches_validation_does_not` in `colcheia`

### Requirement: The detector weights resolve from a local path or a remote reference

The server SHALL accept a weights reference in the form of a local filesystem path, a HuggingFace Hub repository, a git repository at a revision, or a GitHub release asset; SHALL refuse an empty value at startup; and SHALL default to the measured file pinned to its upstream home.

#### Scenario: Remote references carry their revisions inline
- **WHEN** the weights value is a remote reference
- **THEN** the reference carries its revision inline, in the grammar the design defines
- Proved by: host test `remote_references_carry_revisions_inline` in `colcheia`

#### Scenario: A local path loads the detector from disk
- **WHEN** the weights value is an absolute filesystem path to a `.silero-vad.onnx` file
- **THEN** the detector loads from that path
- Proved by: host test `local_path_loads_detector` in `colcheia`

#### Scenario: A hub reference fetches the file from the HuggingFace Hub
- **WHEN** the weights value is a `hub:` reference
- **THEN** the detector fetches the file through the HuggingFace Hub crate's cache
- Proved by: host test `hub_reference_fetches_from_hub` in `colcheia`

#### Scenario: A git reference fetches one file at one revision
- **WHEN** the weights value is a `git+https://` URL with an `@<rev>` suffix
- **THEN** the detector fetches that one file at that one revision through a shallow git clone
- Proved by: host test `git_reference_fetches_one_file_at_one_revision` in `colcheia`

#### Scenario: A release reference fetches a release asset
- **WHEN** the weights value is a `release:` reference
- **THEN** the detector fetches the asset from the GitHub Releases API
- Proved by: host test `release_reference_fetches_asset` in `colcheia`

#### Scenario: An empty weights value refuses startup
- **WHEN** `COLCHEIA_VAD_WEIGHTS` is set to the empty string
- **THEN** the server refuses startup with a typed error
- Proved by: host test `empty_weights_value_refuses_startup` in `colcheia`

#### Scenario: The default when the weights variable is unset is the measured file pinned to its upstream home
- **WHEN** `COLCHEIA_VAD_WEIGHTS` is unset
- **THEN** the detector uses the default file, pinned to a commit in the upstream git repository
- Proved by: host test `default_weights_is_pinned_file` in `colcheia`

#### Scenario: A fetch failure with no cached copy refuses startup
- **WHEN** the detector weights fetch fails and no cached copy exists
- **THEN** the server refuses startup with a typed error
- Proved by: host test `fetch_failure_without_cache_refuses_startup` in `colcheia`

### Requirement: Detector weights references carry their revisions

Every remote detector weights reference SHALL carry its revision inline.

#### Scenario: An inline hub revision selects the requested commit
- **WHEN** a `hub:` reference carries a revision
- **THEN** the Hub crate's API is called with that revision
- Proved by: host test `inline_hub_revision_selects_commit` in `colcheia`

#### Scenario: A hub reference without a revision selects the latest
- **WHEN** a `hub:` reference carries no revision
- **THEN** the Hub crate fetches the latest revision
- Proved by: host test `hub_without_revision_selects_latest` in `colcheia`

#### Scenario: A git reference without a revision is refused
- **WHEN** a `git+https://` reference carries no `@<rev>` suffix
- **THEN** the server refuses startup with a typed error
- Proved by: host test `git_without_revision_is_refused` in `colcheia`

### Requirement: The detector weights carry no digest check — the reference is the anchor

The server SHALL NOT compute a digest over fetched detector weights; git's own content addressing is the integrity anchor.

#### Scenario: A commit-pinned git reference is the file's content address
- **WHEN** the detector weights are fetched from a commit-pinned git reference
- **THEN** git's object store is the integrity check; no separate hash is computed over the fetched bytes
- Proved by: host test `commit_pinned_git_is_content_address` in `colcheia`

#### Scenario: A tag is the operator's accepted moving reference
- **WHEN** the detector weights reference uses a tag
- **THEN** the operator accepts that the tag may move; the server fetches whatever the tag resolves to
- Proved by: host test `tag_is_accepted_moving_reference` in `colcheia`

### Requirement: The detector weights resolution is logged at startup

The server SHALL log the resolved detector weights reference at startup and SHALL NOT log any part of it on a per-request basis.

#### Scenario: A local path is logged as local
- **WHEN** the detector weights are a local path
- **THEN** the startup log line records the source kind as `local` and the path
- Proved by: host test `local_path_logged_as_local` in `colcheia`

#### Scenario: A remote reference is logged with its repository and revision
- **WHEN** the detector weights are a remote reference
- **THEN** the startup log line records the source kind, the repository and the revision
- Proved by: host test `remote_reference_logged_with_repo_and_revision` in `colcheia`

#### Scenario: The request log carries no detector weights field
- **WHEN** a request is served
- **THEN** the request log line carries no detector weights field
- Proved by: host test `request_log_has_no_detector_weights_field` in `colcheia`

### Requirement: Credentials in a git reference URL are accepted as git accepts them

The server SHALL accept credentials in a git reference URL as git's own transport accepts them and SHALL never log them.

#### Scenario: A git URL with credentials fetches and nothing is logged of them
- **WHEN** a `git+https://user:token@host/repo.git@rev` reference is used
- **THEN** the fetch uses git's own credential passing; no log line carries the user or the token
- Proved by: host test `git_url_with_credentials_fetches_and_logs_nothing` in `colcheia`

#### Scenario: A private release asset is a typed not-found
- **WHEN** a `release:` reference points to a private repository the server has no credential for
- **THEN** the response is a typed not-found error, not a credential prompt
- Proved by: host test `private_release_asset_is_typed_not_found` in `colcheia`

### Requirement: The detector weights cache is read before the network, and served when the source is unreachable

The server SHALL read the detector weights cache before the network, SHALL serve the cached copy when the source is unreachable, and SHALL refuse startup when there is no cached copy and the source is unreachable.

#### Scenario: A pinned git source starts with no network after one fetch
- **WHEN** a commit-pinned git source has been fetched once
- **THEN** a subsequent start with the network unavailable uses the cached copy
- Proved by: host test `pinned_git_starts_with_no_network_after_one_fetch` in `colcheia`

#### Scenario: A pinned release-at-a-tag source starts from cache
- **WHEN** a tag-pinned release asset has been fetched once
- **THEN** a subsequent start with the network unavailable uses the cached copy
- Proved by: host test `pinned_release_at_tag_starts_from_cache` in `colcheia`

#### Scenario: A branch source serves the cached copy when the host is unreachable
- **WHEN** a branch reference has a cached copy and the host is unreachable
- **THEN** the server starts with the cached copy
- Proved by: host test `branch_source_serves_cache_when_host_unreachable` in `colcheia`

#### Scenario: A branch source serves the cached copy after a 503 response
- **WHEN** a branch reference has a cached copy and the host returns 503
- **THEN** the server starts with the cached copy
- Proved by: host test `branch_source_serves_cache_after_503` in `colcheia`

#### Scenario: A branch source with no cached copy refuses when the host is unreachable
- **WHEN** a branch reference has no cached copy and the host is unreachable
- **THEN** the server refuses startup with a typed error
- Proved by: host test `branch_without_cache_refuses_when_host_unreachable` in `colcheia`

#### Scenario: A hub pinned-revision source uses the hub crate's cache
- **WHEN** a `hub:` reference with a pinned revision has been fetched once
- **THEN** a subsequent start uses the Hub crate's cache without a network call
- Proved by: host test `hub_pinned_revision_uses_hub_cache` in `colcheia`

#### Scenario: A hub latest source falls back to the hub crate's cache on connection failure
- **WHEN** a `hub:` reference without a revision has a cached copy and the connection fails
- **THEN** the server starts with the Hub crate's cached copy
- Proved by: host test `hub_latest_falls_back_to_cache_on_connection_failure` in `colcheia`

#### Scenario: A hub pinned-tag source starts from the hub cache
- **WHEN** a `hub:` reference with a tag has been fetched once
- **THEN** a subsequent start uses the Hub crate's cache without a network call
- Proved by: host test `hub_pinned_tag_starts_from_hub_cache` in `colcheia`

#### Scenario: A hub branch serves the cached copy on a transient failure
- **WHEN** a `hub:` branch reference has a cached copy and a transient network failure occurs
- **THEN** the server starts with the cached copy
- Proved by: host test `hub_branch_serves_cache_on_transient_failure` in `colcheia`

#### Scenario: A hub moving reference without a cached copy fails on a transient failure
- **WHEN** a `hub:` moving reference has no cached copy and a transient network failure occurs
- **THEN** the server refuses startup with a typed error
- Proved by: host test `hub_moving_without_cache_fails_on_transient` in `colcheia`

#### Scenario: A hub refusal does not fall back
- **WHEN** a `hub:` reference receives a 403 or 404
- **THEN** the server refuses startup; the refusal is not treated as a transient failure and no fallback is attempted
- Proved by: host test `hub_refusal_does_not_fall_back` in `colcheia`

#### Scenario: A local path is never cached
- **WHEN** the detector weights are a local path
- **THEN** the server reads the file directly; no cache is involved
- Proved by: host test `local_path_is_never_cached` in `colcheia`
