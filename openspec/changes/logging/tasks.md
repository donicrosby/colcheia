## 1. Runtime filter

- [ ] Enable `env-filter` on the server's pinned `tracing-subscriber` dependency and install the standard full-text subscriber on stdout with `RUST_LOG`, defaulting `xet_client`, `xet_data`, `xet_runtime`, and `xet_telemetry` to `warn` and every other crate to `info`; keep the crate's writer, format, styling, and sanitization defaults.
- [ ] Gates: the suites as they stand, `cargo clippy --workspace --all-targets -- -D warnings`, `uvx --from pre-commit pre-commit run --all-files`, the publication scan over the change range, and `bash scripts/openspec-validate.sh`.

## 2. Startup lifecycle logging

- [ ] Add typed startup log records and one event for configuration, checkpoint resolution, device open, model load, listener bind, readiness, and startup failure, carrying only redacted configuration, identifiers, enum kinds, durations, and source chains; replace the direct listener print with the standard subscriber event.
- [ ] Gates: the suites as they stand, `cargo clippy --workspace --all-targets -- -D warnings`, `uvx --from pre-commit pre-commit run --all-files`, the publication scan over the change range, and `bash scripts/openspec-validate.sh`.

## 3. Request span and phase events

- [ ] Create the request span at the route boundary, carry it through intake, validation, admission, inference, and response composition, propagate it across the admission queue for streamed work, and keep the existing `RequestLog` event as the span's closing line.
- [ ] Add typed intake, inference, and response phase records carrying bytes, codec or container kind, audio seconds, decode and resample milliseconds, window and decode-step counts, outcome, segment or byte counts, and milliseconds.
- [ ] Gates: the suites as they stand, `cargo clippy --workspace --all-targets -- -D warnings`, `uvx --from pre-commit pre-commit run --all-files`, the publication scan over the change range, and `bash scripts/openspec-validate.sh`.

## 4. Boundary refusal and fault logging

- [ ] Emit one `warn` event where each typed request refusal becomes an HTTP status, naming the refusal rule and typed error display; emit one `error` event where each internal fault becomes a status, carrying the source chain.
- [ ] Cover queue full, wait over the limit, deadline exceeded, intake over a cap, unsupported codec, unauthenticated, unhealthy, malformed requests, and response-composition failures without logging request content.
- [ ] Gates: the suites as they stand, `cargo clippy --workspace --all-targets -- -D warnings`, `uvx --from pre-commit pre-commit run --all-files`, the publication scan over the change range, and `bash scripts/openspec-validate.sh`.

## 5. Admission lifecycle logging

- [ ] Add typed admission records and `info` events for admitted, queued with position, picked up with waited milliseconds, and refused with the refusal rule, without payload fields.
- [ ] Gates: the suites as they stand, `cargo clippy --workspace --all-targets -- -D warnings`, `uvx --from pre-commit pre-commit run --all-files`, the publication scan over the change range, and `bash scripts/openspec-validate.sh`.

## 6. Engine progress logging

- [ ] Add one `debug` event per long-form window and one `trace` event per decode step in the executor and Whisper paths, carrying indices, counts, durations, and outcomes only; keep model-load, checkpoint-resolution, device-open, voice-activity, and audio-decode events at library levels.
- [ ] Gates: the suites as they stand, `cargo clippy --workspace --all-targets -- -D warnings`, `uvx --from pre-commit pre-commit run --all-files`, the publication scan over the change range, and `bash scripts/openspec-validate.sh`.

## 7. Shutdown logging

- [ ] Add shutdown reason, in-flight count, drained count, drain milliseconds, and typed failure logging while preserving the existing serving and error behavior.
- [ ] Gates: the suites as they stand, `cargo clippy --workspace --all-targets -- -D warnings`, `uvx --from pre-commit pre-commit run --all-files`, the publication scan over the change range, and `bash scripts/openspec-validate.sh`.

## 8. Operator documentation

- [ ] Document `RUST_LOG`, the `info` default, the standard text output, and the target names worth filtering by in the server README, with target-level examples and no version or history prose.
- [ ] Gates: `uvx --from pre-commit pre-commit run --all-files`, the publication scan over the change range, and `bash scripts/openspec-validate.sh`.

## 9. Change-wide verification

- [ ] Review every emission site against the metadata-only field rule, the level scheme, the bounded engine-progress rule, and the stored-voice prohibition; confirm no log-capture or line-shape test was added.
- [ ] Run the suites as they stand, `cargo clippy --workspace --all-targets -- -D warnings`, `uvx --from pre-commit pre-commit run --all-files`, the publication scan over the change range, and `bash scripts/openspec-validate.sh` at the final tip.
