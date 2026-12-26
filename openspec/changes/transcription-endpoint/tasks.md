# Tasks — transcription endpoint

Each item is one independently verifiable stage, ending in a `Gate:` that is a
host command failing on `main` today and passing once the item is built, or the
text the record must carry for a record item; run it at your tip with `HEAD` in
`main`'s place. No number is a gate; a device run is never a gate (a device
item's gate is its record's text). Every item clears the unbuilt-proof markers
of the proofs it builds, in its own commit — the parenthesized phrase the
deltas' proof lines carry; the close-out sweeps for it. Items run in order;
each is sized under an hour except the device measurement, which carries its
cap. Host tests declare their runtime in the crate's dev-dependencies and run
under plain `cargo test`; the device proof is the measurement item's container
session, never a host test. Every item that starts a container carries the
device discipline of the archived long-form performance design's section 5 and
the `AGENTS.md` Benchmarks rules; no item here starts one except the
measurement item.

## 1. The window segment reporting seam — host

- [x] Add `transcribe_long_form_reporting` to
  `crates/colcheia-whisper/src/long_form.rs`: the same composition body as
  `transcribe_long_form`, with a segment sink (`&mut dyn FnMut(&[TranscribedSegment])`)
  called once per window, in window order, with that window's
  recording-relative segments after its silence-map restoration and before
  the next window begins. The production entry points keep their signatures;
  the timing observer seam is untouched. Add host tests
  `reporting_entry_point_matches_production_output` (a stubbed detector and
  pieces without checkpoint weights, on the host backend: the composed
  recording with a no-op sink is byte-identical to the production call's) and
  `reporting_sink_receives_each_window_once` (the sink's calls equal the
  windows' recording-relative segments, in order, exactly once each).
  Acceptance: both tests pass under `cargo test`; the sink adds no device
  work and no synchronization. Clears the unbuilt-proof markers of the
  long-form delta's reporting requirement.
  Gate:
  `git grep -n -F 'transcribe_long_form_reporting' main -- crates/colcheia-whisper/src/long_form.rs`
  prints nothing today (exit 1), at the tip at least one line;
  `cargo test -p colcheia-whisper --lib -- reporting_entry_point_matches_production_output reporting_sink_receives_each_window_once`
  prints `test result: ok. 2 passed` at the tip (on `main` the names match
  nothing and the run reports 0 passed).

## 2. The server crate, its config and its device factory — host

- [x] Create `crates/colcheia-audio-server` (`Cargo.toml`, `src/main.rs`,
  `src/config.rs`, `src/device.rs`) and add it to the workspace members.
  Dependencies per the design §3: axum 0.8.9, the workspace tokio, symphonia
  0.6.1 (the named features), rubato 5.1.1, serde/serde_json,
  colcheia-whisper; dev-dependencies declare the portable host backend as the
  runtime the host tests run on. Config reads `WHISPER_CHECKPOINT`,
  `COLCHEIA_BIND` (default `127.0.0.1:8000`), `COLCHEIA_API_TOKEN` (optional);
  a non-loopback bind without a token is a startup refusal. The device
  factory reads the cubecl runtime trait's availability probe at the pin
  (`1f933c32852973c052e2eac3ae08eb62235aa725`) before naming the call, probes
  the compiled-in runtimes in a fixed declared order, takes the first present
  device at index 0, and returns a typed absence error when none is present —
  never a panic, never a silent CPU fallback. Add host tests
  `config_defaults_are_loopback`, `non_loopback_without_token_refuses_startup`,
  `device_absence_is_a_typed_error`. Acceptance: the crate builds; the three
  tests pass; the server crate names no backend and adds no runtime feature.
  Clears the unbuilt-proof markers of the bind and device-absence proofs.
  Gate:
  `git grep -n -F 'colcheia-audio-server' main -- Cargo.toml` prints nothing
  today (exit 1), at the tip at least one line;
  `cargo test -p colcheia-audio-server -- config_defaults_are_loopback non_loopback_without_token_refuses_startup device_absence_is_a_typed_error`
  prints `test result: ok. 3 passed` at the tip (the package does not exist on
  `main`, so the command fails there).

## 3. The served-model constant and the models endpoint — host

- [x] Add `crates/colcheia-audio-server/src/models.rs`: the served-model
  constant `SERVED_MODELS` — one entry: listed id `whisper-1`, alias
  `whisper-large-v3-turbo` (the engine's own model id), `created` 1797206400,
  `owned_by` `colcheia`, `shutdown_date` null — the list and model object
  serde types, the acceptance predicate (an entry's listed id or one of its
  aliases), and the `GET /v1/models` handler rendering the reference's list
  object from the constant (design §2 Models listing, §4.9). Add host tests
  `crates/colcheia-audio-server/tests/models.rs`:
  `models_list_shape_and_entry` (the handler through a test router: the 200
  list shape and the exact one entry with its metadata),
  `served_ids_accept_alias_and_engine_id` (the predicate accepts `whisper-1`
  and `whisper-large-v3-turbo`, refuses a third id) and
  `listed_ids_are_accepted_ids` (every listed id is accepted; every accepted
  id is a listed id or an alias of the same constant). Acceptance: all three
  pass under plain `cargo test`; the handler and the predicate read only the
  constant. Clears the unbuilt-proof markers of the models-listing
  requirement's list-shape, entry, accepted-ids and one-constant proofs (the
  unknown-id proof is the validation item's).
  Gate:
  `git grep -n -F 'SERVED_MODELS' main -- crates` prints nothing today
  (exit 1), at the tip at least one line;
  `cargo test -p colcheia-audio-server --test models` prints
  `test result: ok. 3 passed` at the tip (fails on `main`).

## 4. Audio intake: multipart, caps, decode, resample — host

- [x] Add `crates/colcheia-audio-server/src/intake.rs` and
  `crates/colcheia-audio-server/tests/fixtures/` (the engine crate's committed
  golden voice fixtures copied in — the 24.85 s LibriSpeech clip (FLAC) and
  the 21.54 s synthesized passage (WAV) — one small file per other accepted
  container generated once with a pinned tool, and one Opus file). Intake
  enforces the 25 MiB body cap (413), exactly one `file` part, at most 32
  non-file fields of at most 8 KiB each (400 over), decodes through symphonia
  incrementally — counting decoded duration as packets arrive, feeding each
  chunk to rubato as it arrives and retaining only the 16 kHz mono samples —
  refuses 400 as soon as the decoded duration passes 1800 s without decoding
  the remaining audio, and bounds concurrent intakes at 2 (a third intake is
  answered 429 with `Retry-After` before its body is read). Undecodable
  payloads (Opus, HE-AAC) answer 415. Audio lives in memory only and is
  dropped when the request ends. Add host tests
  `oversize_upload_is_413`, `unsupported_codec_is_415`,
  `decode_resamples_to_16k_mono` (the wav fixture's samples match the engine
  fixture's decoded samples within the resampler's passband tolerance, stated
  in the test), `overlong_audio_is_400`, `duration_guard_fires_during_decode`
  (a lossy fixture whose decoded duration passes the cap: the refusal fires
  with fewer packets consumed than the payload holds),
  `intake_concurrency_is_bounded` (two intakes hold the slots; a third is 429
  without its body read; a freed slot admits the next), and one decode test
  per accepted container fixture. Acceptance: every test passes under
  `cargo test`; no temporary file is written. Clears the unbuilt-proof markers
  of the intake requirement's proofs.
  Gate:
  `git grep -n -F 'intake' main -- crates/colcheia-audio-server` prints
  nothing today (exit 1; the crate is absent), at the tip at least one line;
  `cargo test -p colcheia-audio-server --test intake` prints
  `test result: ok` with at least 8 passed at the tip (fails on `main`, the
  package absent).

## 5. Request validation and the error envelope — host

- [x] Add `crates/colcheia-audio-server/src/validate.rs`: the allow-lists and
  rejections of the design §2 (model ids outside the served-model constant →
  404 `model_not_found`, through the models module's acceptance predicate;
  language `en`/omitted; temperature 0/omitted; response_format five formats;
  `timestamp_granularities` segment-only and verbose_json-only; prompt,
  include, chunking_strategy, diarization fields, word granularity, any other
  language or temperature → 400; unknown fields ignored), and the error
  envelope `{"error":{"message","type","param","code"}}` with the statuses of
  the design §2. Record the cited envelope shape in the module doc; the
  nesting is verified against the error-codes page, and the schema page's full
  field set is verified in the design's §2 Errors verification note.
  Add the table-driven
  host test `unsupported_field_is_400` (one row per rejected field, asserting
  status, type and param) and `unknown_model_is_404`. Acceptance: both pass;
  no validated value is ever used as a path. Clears the unbuilt-proof markers
  of the validation requirement's proofs and the models-listing requirement's
  unknown-id proof.
  Gate:
  `git grep -n -F 'validate' main -- crates/colcheia-audio-server` prints
  nothing today (exit 1), at the tip at least one line;
  `cargo test -p colcheia-audio-server --test validate` prints
  `test result: ok` with at least 2 passed at the tip (fails on `main`).

## 6. Response encoding: json, text, verbose_json, srt, vtt — host

- [x] Add `crates/colcheia-audio-server/src/encode.rs`: the five response
  bodies of the design §2 over the engine's segments — json `{"text"}`, plain
  text, the verbose_json subset (`task`, `language: "english"`, `duration`,
  `text`, segments with `id`, `start`, `end`, `text`, `temperature: 0.0`),
  SubRip and WebVTT with times floored to whole milliseconds. Add host tests
  `json_text_verbose_shapes` (the three bodies over a fixed segment list,
  asserted field by field), `srt_matches_subrip_convention` and
  `vtt_matches_webvtt_convention` (golden strings: numbering from 1, the
  comma/period millisecond separators, the `-->` lines, the blank-line block
  ends, the `WEBVTT` header). Acceptance: all pass; the omitted verbose_json
  fields are absent, never null or fabricated. Clears the unbuilt-proof
  markers of the encoding requirement's proofs.
  Gate:
  `git grep -n -F 'encode' main -- crates/colcheia-audio-server` prints
  nothing today (exit 1), at the tip at least one line;
  `cargo test -p colcheia-audio-server --test encode` prints
  `test result: ok` with at least 3 passed at the tip (fails on `main`).

## 7. The non-streaming endpoint, end to end — host

- [x] Add `crates/colcheia-audio-server/src/lib.rs` (the router and the
  request handler) and wire `POST /v1/audio/transcriptions` and
  `GET /v1/models` (the models module's handler): intake →
  validation → the engine call behind a trait seam (so host tests can stub
  the inference) → encoding. The engine call runs on the single blocking
  worker; the seam is the admission item's stub point. Add the host test
  `end_to_end_librispeech_fixture_json`: the real engine on the host backend
  with the committed 24.85 s LibriSpeech clip and its checkpoint, a multipart
  request, and the json body's text agreeing with the fixture's committed
  transcript at word level under the fixture's acceptance rule (the comparison
  the conformance record's voice-fixture section proves the engine's decode
  against). Acceptance:
  the test passes under plain `cargo test`; an unknown path answers 404; a
  missing file part answers 400; the models route answers the list object
  from the same constant the validation reads, behind the same auth gate.
  Clears the unbuilt-proof markers of the endpoint requirement's proofs.
  Gate:
  `git grep -n -F '/v1/audio/transcriptions' main -- crates/colcheia-audio-server`
  prints nothing today (exit 1), at the tip at least one line;
  `git grep -n -F 'route("/v1/models"' main -- crates/colcheia-audio-server/src`
  prints nothing today (exit 1);
  `git grep -n -F 'route("/v1/models"' HEAD -- crates/colcheia-audio-server/src`
  prints at least one line at the tip;
  `cargo test -p colcheia-audio-server --test endpoint end_to_end_librispeech_fixture_json`
  prints `test result: ok. 1 passed` at the tip (fails on `main`).
  Landed; the commits the task names, by
  `git log --format='%h %s' main -- crates/colcheia-audio-server/src/lib.rs crates/colcheia-audio-server/src/transcriber.rs crates/colcheia-audio-server/tests/endpoint.rs`:
  7df43ee feat(audio-server): wire transcription router
  1226b3b test(audio-server): prove the refusal paths through the route
  e35dfa1 feat(colcheia-audio-server): add long-form transcriber
  e05f10f test(colcheia-audio-server): add LibriSpeech engine endpoint test

## 8. Streaming: segment deltas over SSE — host

- [x] Add `crates/colcheia-audio-server/src/stream.rs`: `stream=true` answers
  `text/event-stream`, installs the reporting sink through the item-1 entry
  point, writes one `transcript.text.delta` per segment as its window
  completes, and ends with `transcript.text.done` carrying the full text,
  `languages: [{"code":"en"}]` and the duration usage. A client disconnect
  drops the request's audio and stops the sink. Add host tests
  `stream_deltas_arrive_per_window` (a stubbed multi-window composition
  through the seam: the delta order and payloads equal the windows' segments)
  and `stream_done_carries_full_text`. Acceptance: both pass; the done text
  equals the concatenation the non-streaming body carries. Clears the
  unbuilt-proof markers of the streaming requirement's proofs.
  Gate:
  `git grep -n -F 'transcript.text.delta' main -- crates/colcheia-audio-server`
  prints nothing today (exit 1), at the tip at least one line;
  `cargo test -p colcheia-audio-server --test stream` prints
  `test result: ok` with at least 2 passed at the tip (fails on `main`).

## 9. Authentication and the bind refusal — host

- [x] Add `crates/colcheia-audio-server/src/auth.rs`: when
  `COLCHEIA_API_TOKEN` is set, every request carries the matching bearer
  token or is answered 401 (constant-time comparison); the startup refusal of
  a non-loopback bind without a token is proven where it lives —
  `ensure_authenticated_if_exposed` in
  `crates/colcheia-audio-server/src/config.rs`, by
  `exposure_without_authentication_is_refused_from_a_flag_value` in
  `crates/colcheia-audio-server/tests/startup.rs` — and the token check lives
  in this module. Add
  host tests `token_required_when_configured` (no token → 401, wrong token →
  401, right token → served) and `wrong_token_is_401`. Acceptance: both pass;
  the token never appears in a log line or an error body. Clears the
  unbuilt-proof markers of the authentication proofs.
  Gate:
  `git grep -n -F 'auth' main -- crates/colcheia-audio-server` prints nothing
  today (exit 1), at the tip at least one line;
  `cargo test -p colcheia-audio-server --test auth` prints
  `test result: ok` with at least 2 passed at the tip (fails on `main`).

## 10. Admission: the queue, the deadlines, the fault latch — host

- [x] Add `crates/colcheia-audio-server/src/admit.rs`: the single inference
  worker, the bounded queue of 8, the 30 s queue-wait deadline (429 with
  `Retry-After`), the immediate 429 on a full queue, the 60 s upload deadline,
  the 600 s inference deadline (503 with `Retry-After`, the in-flight
  composition runs to completion), the 30 s response-write deadline applied
  per write (a single stalled write, never the stream's total life, which the
  inference deadline bounds; a mid-stream write deadline ends the stream),
  and the fault latch (an engine-call error answers 500 and latches; later
  requests answer 503 with `Retry-After`; no recovery is attempted). The 60 s
  upload deadline already exists in
  `crates/colcheia-audio-server/src/intake.rs` (`DEFAULT_MAX_INTAKE_SECONDS`),
  so this module owns the queue-wait, inference and per-write deadlines and
  the latch, and nothing is applied twice. Add host
  tests
  through the item-7 seam: `queue_overflow_is_429`,
  `queue_wait_timeout_is_429`, `inference_deadline_is_503`,
  `write_deadline_is_per_write` (a stubbed stream whose total life exceeds
  30 s while each write completes is served to completion; a single stalled
  write is abandoned at 30 s), `fault_latches_503` (a stubbed engine error
  latches; a later request is 503 without calling the engine). Acceptance:
  all pass; no request is held past its deadline. Clears the unbuilt-proof
  markers of the admission and device-fault proofs.
  Gate:
  `git grep -n -F 'admit' main -- crates/colcheia-audio-server` prints
  nothing today (exit 1), at the tip at least one line;
  `cargo test -p colcheia-audio-server --test admit` prints
  `test result: ok` with at least 5 passed at the tip (fails on `main`).

## 11. Logging: metadata only — host

- [x] Add `crates/colcheia-audio-server/src/log.rs`: one structured log
  line per request, metadata only, in the subscriber's standard text format
  on stdout, with the design §4.7 fields (timestamp, request
  counter, status, duration, queue wait, uploaded bytes, decoded seconds,
  model id, response format, stream flag, error class on failure). Add the
  host test `log_lines_carry_no_content`: drive a request whose transcript
  and prompt-bearing fields contain sentinel strings, capture the log lines,
  and assert no sentinel, no audio byte and no token appears, while the
  metadata fields are present. Acceptance: the test passes; the composition
  wall is among the logged fields (the measurement client pairs by request
  order). Clears the unbuilt-proof markers of the logging requirement's
  proofs.
  Gate:
  `git grep -n -F 'log' main -- crates/colcheia-audio-server/src` prints
  nothing today (exit 1), at the tip at least one line;
  `cargo test -p colcheia-audio-server --test log log_lines_carry_no_content`
  prints `test result: ok. 1 passed` at the tip (fails on `main`).

## 12. The endpoint measurement — device, one session, cap 5400 s

- [x] Measure the served line under the `rtf-measurement` protocol and the
  archived long-form performance design's section 5 discipline: one session,
  the faster-whisper baseline arm and the endpoint arm interleaved on the same
  GPU, the committed 24.85 s LibriSpeech clip and the 21.54 s synthesized
  passage (both single-window), both stream modes, ten warm-ups and five
  repetitions per cell, min and median, the quiet-window predicate,
  co-tenant snapshots before and after each repetition, the memory watchdog
  as the entrypoint with its interval beside every peak, autotune on by
  build at the measured tree (the autotune-off arm is not measured). The
  server runs in its arm's container bound to loopback inside it; the client
  runs in the same container over that loopback and lives in the measurement
  host's own tooling (nothing committed here). Extend the host tooling's
  runner with the endpoint client; commit the record section in
  `crates/colcheia-whisper-harness/results/rtf.md`: per fixture and mode the engine
  composition line, first-byte and last-byte min/median, the endpoint
  overhead (last byte minus composition wall), the endpoint RTF, the
  same-session baseline ratio, the streaming first-delta latency — on these
  single-window fixtures the first delta is the only delta, so that figure is
  the whole composition's latency, and the record states that multi-window
  first-delta latency is not measured — the co-tenant and watchdog evidence,
  and what remains to parity. Acceptance:
  the record carries every named figure with its conditions; the session's
  wall stays under the 5400 s cap. This item carries the device discipline
  and the fault rule; it is its own landing unit. Clears the unbuilt-proof
  markers of the measurement requirement's proofs.
  Gate (the record's text): the new dated section of
  `crates/colcheia-whisper-harness/results/rtf.md` names both fixtures, both stream
  modes, the first-byte and last-byte min/median per cell, the overhead
  derivation, the same-session baseline ratio and what remains to parity;
  `git grep -n -F 'endpoint overhead' main -- crates/colcheia-whisper-harness/results/rtf.md`
  prints nothing today (exit 1), at the tip at least one line.

## 13. The crate README — host

- [x] Write `crates/colcheia-audio-server/README.md`: the invocation
  (environment, checkpoint, build), the served API surface with the design's
  deviations named (the verbose_json subset, the codec gaps, the rejected
  fields, the English-only line, the models list, the compatibility alias),
  the security
  posture (loopback default, token rule, caps, queue, deadlines, latch), and
  the measurement pointer to the record. Acceptance: a reader with the
  repository and nothing else can build, configure and call the server.
  Gate:
  `git ls-tree --name-only main crates/colcheia-audio-server/README.md`
  prints nothing today (exit 0 with empty output), at the tip the path;
  `grep -c 'COLCHEIA_BIND\|whisper-1\|415' crates/colcheia-audio-server/README.md`
  prints at least 3 at the tip (the file is absent on `main`).

## 14. Close-out: the full gate and the archive — host

- [ ] Run the full gate at the tip: `bash scripts/openspec-validate.sh`
  prints `openspec: OK`; `uvx --from pre-commit pre-commit run --all-files`
  passes; the added lines carry no local path, no tracking identifier and no
  process word; every preceding
  item is ticked with its gate's output saved; sweep
  `grep -rn 'planned; not built' openspec/specs openspec/changes --include='spec.md'`
  and clear every remaining marker this change built. Then archive through
  the pinned CLI (`openspec archive transcription-endpoint --yes`, the gate
  script's version), and verify `validate --all --strict` stays clean on the
  folded store. Acceptance: the archive line names the change; the folded
  store validates; no marker remains.
  Gate: `bash scripts/openspec-validate.sh` prints `openspec: OK` at the tip
  after the archive (on `main` today the change directory is absent, so the
  archive command finds no change and prints no archive line); the archive's
  own output line `Change 'transcription-endpoint' archived as …` is present.
