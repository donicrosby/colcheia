## Why

The program emits exactly one request-summary line. Startup, intake, admission decisions, inference phases, every refusal turned into an HTTP status, and shutdown are otherwise silent, so an operator cannot reconstruct what the program did or why a request failed. One line is not logging.

## What Changes

- Add operational logging throughout the server and engine: startup steps, request phases, admission decisions, boundary refusals and faults, bounded engine progress, and shutdown.
- Correlate every line for one request through a `tracing` span keyed by its request id; the existing request-summary event remains the span's closing line.
- Install `tracing-subscriber`'s standard full-text subscriber on stdout with `env-filter` so `RUST_LOG` selects levels and targets, defaulting to `info`.
- Keep libraries at `debug` and `trace`; keep the binary's lifecycle and admission decisions at `info`; emit refusals at `warn` and faults at `error`.
- Build every event from typed metadata fields so transcript text, prompt text, audio, bearer tokens, uploaded filenames, and other user content cannot enter a log line.
- Document `RUST_LOG`, the default, and the target names worth filtering by in the server README.

## Impact

- Affected code: the server binary and its startup, router, authentication, intake, validation, admission, response, and shutdown paths; the executor's checkpoint, device, model-start, and pipeline paths; the Whisper long-form and decode paths; the audio decode crate; the voice-activity detector.
- Affected specs: adds the `operational-logging` capability. The active transcription endpoint's request-summary requirement remains the owning requirement for its route-specific facts; the logging capability states its own stored-voice prohibition.
- Operational behavior: no HTTP route, request shape, response shape, limit, status code, or error envelope changes. The default output remains one standard text line per event on stdout; `RUST_LOG` changes verbosity without a rebuild.
- Dependencies: no new direct logging dependency; the server adds the `env-filter` feature to its pinned `tracing-subscriber` dependency (which it already depends on, without the feature).
- Non-goals: no JSON formatter, custom writer, custom format or styling, log-capture tests, metrics pipeline, distributed trace exporter, per-token text logging, per-sample logging, or restatement of the stored-voice prohibition.
