## Context

The server installs `tracing_subscriber::fmt().init()` and emits one typed `RequestLog` event when a transcription request is answered. The rest of the program reports through return values only: startup steps, intake and validation outcomes, admission, engine progress, boundary refusals, and shutdown leave no line. The existing `RequestLog` is the construction pattern: fields are typed request metadata, and no test captures or parses the formatted line.

This change adds a program-wide operational surface without changing the HTTP API. It adds one capability, `operational-logging`, rather than editing the transcription endpoint's active `audio-serving` capability. The transcription endpoint continues to own the request-summary requirement. The logging capability states its own stored-voice prohibition.

## Goals

- Make every lifecycle step, request phase, admission decision, boundary refusal, fault, engine unit of progress, and shutdown observable.
- Correlate every event for one request with the request id already used by `RequestLog`.
- Keep the output in `tracing-subscriber`'s standard full-text format on stdout.
- Let `RUST_LOG` select levels and targets, with `info` as the default.
- Keep user content out of logs by construction.

## Non-goals

- No JSON output, custom formatter, custom writer, custom styling, metrics pipeline, trace exporter, or log-capture test.
- No transcript text, prompt text, reference text, audio bytes, bearer token, uploaded filename, voice content, or arbitrary request string in a field.
- No per-token text event and no per-sample event.
- No change to routes, request or response bodies, limits, status codes, or error envelopes.
- No duplicate stored-voice logging rule; the logging spec states its own prohibition on reference audio, reference text, embedding bytes, and codec tokens.

## Decisions

### Standard subscriber and runtime filter

The server binary adds the `env-filter` feature to its pinned `tracing-subscriber` dependency (which it already depends on, without the feature) and installs the standard subscriber as the crate designs it:

```rust
const DEFAULT_FILTER: &str = concat!(
    "info,",
    "xet_client=warn,",
    "xet_data=warn,",
    "xet_runtime=warn,",
    "xet_telemetry=warn",
);

fn runtime_filter(rust_log: Option<&str>) -> tracing_subscriber::EnvFilter {
    let directives = match rust_log {
        Some(directives) if !directives.trim().is_empty() => {
            format!("{DEFAULT_FILTER},{directives}")
        }
        _ => DEFAULT_FILTER.to_owned(),
    };
    tracing_subscriber::EnvFilter::builder()
        .with_default_directive(tracing_subscriber::filter::LevelFilter::INFO.into())
        .parse_lossy(directives)
}
```

`runtime_filter` overlays the `RUST_LOG` directives on the `DEFAULT_FILTER` set and parses both in one `parse_lossy` call; `install_subscriber` installs that filter through `fmt().with_env_filter(...).init()`. `DEFAULT_FILTER` carries the explicit serving default: its `info` directive enables the program's own lines, and the four `xet_*` directives lower the download client. The builder's `INFO` default directive is the fallback the crate uses when a filter carries no valid directive, in place of the `ERROR` fallback `EnvFilter::from_default_env()` would use. Writer, stream, format, timer, field styling, and ANSI sanitization keep the crate defaults. No library installs a subscriber; libraries emit `tracing` events and leave subscriber selection to the binary.

The four `xet_*` directives silence the hub download client's transfer-progress chatter.
`xet_client`, `xet_data`, `xet_runtime`, and `xet_telemetry` each log transfer progress,
concurrency control, reconstruction, and telemetry at `info`, producing over a hundred
lines per download. They are named individually because a blanket `xet=warn` directive
would also silence the `xet` crate itself, whose session-lifecycle events are only a few
lines and worth keeping; a prefix directive does not select a single sibling crate root.
An operator who needs the download detail sets `RUST_LOG=xet_client=info` to restore it
without lifting the others.

### `RUST_LOG` behavior

- `RUST_LOG` is the filter variable.
- With `RUST_LOG` unset or empty, the explicit default directive enables `info`.
- A valid directive set is merged onto the default, not substituted for it: it selects levels for the targets it names and leaves every other target at its default level, so `colcheia_whisper=debug` raises that target without changing the others.
- An invalid directive is ignored by the crate's lossy parser and produces the crate's `ignoring ...` diagnostic on stderr. Valid directives beside it still apply. If every directive is invalid, the `info` default applies.
- This fallback is accepted because the crate emits a diagnostic; it is not a silent fallback. The strict `try_from_env` API is not used, keeping the crate's documented serving behavior and avoiding a new startup failure mode.

### Level scheme

`tracing-core` defines `ERROR` for very serious errors, `WARN` for hazardous situations, `INFO` for useful information, `DEBUG` for lower-priority information, and `TRACE` for very low-priority, often extremely verbose information. Its filtering guidance places production defaults at `INFO` and library diagnostics at `DEBUG` and `TRACE`; this change follows that guidance.

- `info`: binary lifecycle steps, readiness, admission decisions, request summaries, and shutdown.
- `debug`: request phase details and coarse engine progress, including one event per long-form window.
- `trace`: one event per decode step, carrying step metadata only.
- `warn`: a request or health refusal at the boundary that selects its status.
- `error`: a fault at the boundary that selects its status, or a startup/shutdown failure, with the typed source chain.

### Request span shape

Every transcription request runs in one request span created at the route boundary with the monotonically assigned request id. Intake, validation, admission, inference, and response events inherit that span. `#[instrument]` is used where its designed function-span behavior fits and payload arguments are skipped; an explicit span handle is used where the request crosses the admission queue. The span's fields remain metadata: request id, model id when validated, response format, and stream flag.

For a buffered response, the existing `RequestLog` event remains at answer composition and closes the span. For a streamed response, the span handle and `RequestLog` travel with the admission job; the worker emits terminal stream events and then the existing `RequestLog`, so the summary remains the closing line even though the response headers were sent when the stream began. The summary's field meanings do not change.

### Typed fields only

Every event is assembled from a typed log record or a typed error. Field types are integers, durations, booleans, enum kinds, request ids, model ids, architecture ids, shorthash identifiers, bind addresses, and already-redacted configuration values. String fields are limited to values already owned by those typed records or to typed error displays. There is no formatting of arbitrary multipart fields, uploaded filenames, prompts, transcripts, reference text, voice data, bearer tokens, or audio into an event.

The startup configuration event carries the typed admission limits, intake caps, model and checkpoint settings, bind address, and an `auth_configured` boolean. It never carries the token. A configured checkpoint path may be logged as configuration; a path supplied by a request is not logged.

### Field rendering and forgery resistance

Operator-controlled identifiers and names are recorded with `tracing`'s `?` sigil, which records the value through `fmt::Debug`; Rust's string `Debug` representation quotes the value and escapes newlines and control characters, so one identifier cannot split or forge another log line. The `%` sigil records through `fmt::Display` and is reserved for typed errors and redacted configuration values whose display is already owned by the program; `%` is never used for a raw multipart value. Typed errors are recorded through the standard formatter's error path, which applies its ANSI escape guard before recording the display. The standard formatter's ANSI sanitization remains enabled for both forms.

Numeric fields, booleans, durations, and enum kinds carry their typed values directly. A future field that cannot be represented without operator-controlled free text is not added; the owning type gains an enum or identifier instead.

### Boundary placement

The event is emitted where the typed error becomes an HTTP response, not deep inside a parser or queue. Refusals emit one `warn` event naming the refusal rule and the typed error's display; faults emit one `error` event with the error display and source chain. The existing request summary still records the final status and error class, so the boundary line explains the decision and the summary closes the request.

### Engine progress bounds

Long-form inference emits one `debug` event per window with window index, window count, window duration, inference milliseconds, and outcome. The decode loop emits one `trace` event per decode step with window index, step index, step milliseconds, and outcome. These are the loops' own units; events never carry token text, token values, audio samples, or waveform content.

### Documentation

The server README gains a logging section naming `RUST_LOG`, the `info` default, the standard text output, and the useful filter targets:

- `colcheia_audio_server`
- `colcheia_executor`
- `colcheia_whisper`
- `colcheia_audio_decode`
- `colcheia_voice_activity`
- `colcheia`

The section gives examples by target and level only; it does not restate dependency versions or implementation history.

## Event catalog

| Concern | Level | Fields |
| --- | --- | --- |
| configuration | `info` | bind address, auth configured, admission limits, intake caps, model id, checkpoint source kind, revision kind |
| checkpoint resolution | `info` | source kind, short hash when pinned, resolution milliseconds |
| device open | `info` | backend, device kind, open milliseconds |
| model load | `info` | model id, architecture id, load milliseconds |
| listener bound | `info` | bind address |
| ready | `info` | total startup milliseconds |
| startup failure | `error` | failed step, typed error display, source chain, elapsed milliseconds |
| request intake | `debug` | request id, uploaded bytes, codec or container kind, audio seconds, decode milliseconds, resample milliseconds |
| request inference | `debug` | request id, window count, decode step count, inference milliseconds, outcome |
| request response | `debug` | request id, status, segment count or body bytes, response milliseconds |
| admission admitted | `info` | request id |
| admission queued | `info` | request id, queue position |
| admission picked up | `info` | request id, waited milliseconds |
| admission refused | `info` | request id, refusal rule |
| refusal boundary | `warn` | request id when assigned, status, refusal rule, error class, typed error display |
| fault boundary | `error` | request id when assigned, status, error class, typed error display, source chain |
| window progress | `debug` | window index, window count, window milliseconds, outcome |
| decode-step progress | `trace` | window index, step index, step milliseconds, outcome |
| shutdown requested | `info` | shutdown reason, in-flight count |
| shutdown drained | `info` | drained count, drain milliseconds |
| shutdown failure | `error` | typed error display, source chain |

## Evidence read at the pins

All external-behavior claims below are VERIFIED against the named upstream source.

- VERIFIED: `tracing-subscriber` tag `tracing-subscriber-0.3.24`, `src/filter/env/mod.rs:243-249` — `EnvFilter::DEFAULT_ENV` is `RUST_LOG`.
- VERIFIED: the same tag, `src/filter/env/mod.rs:266-293` — `EnvFilter::from_default_env()` is lossy and uses an `ERROR` default directive.
- VERIFIED: the same tag, `src/filter/env/builder.rs:42-63` and `65-78` — a builder default directive is used for an empty filter and not when valid directives are present; lossy parsing falls back to the default when all directives are invalid.
- VERIFIED: the same tag, `src/filter/env/builder.rs:139-158` and `181-190` — `parse_lossy` prints `ignoring ...` to stderr for each invalid directive, and `from_env_lossy` reads the configured environment variable with an unset variable treated as empty.
- VERIFIED: the same tag, `src/fmt/mod.rs:910-969` and `1248-1264` — `fmt().with_env_filter(filter).init()` is the crate's documented subscriber installation when `env-filter` is enabled.
- VERIFIED: the same tag, `src/fmt/mod.rs:640-646` — ANSI control-character sanitization defaults to true.
- VERIFIED: `tracing-core` tag `tracing-core-0.1.36`, `src/metadata.rs:92-124` and `509-529` — level ordering, filtering guidance, and the semantic definition of each level.
- VERIFIED: `tracing` tag `tracing-0.1.45`, `src/instrument.rs:14-46` and `src/span.rs:342-350` — futures are instrumented by attaching a span that is entered when polled, and a `Span` is the crate's span handle.
- VERIFIED: `tracing` tag `tracing-0.1.45`, `src/lib.rs:326-361` — `%` records a field with `fmt::Display` and `?` records it with `fmt::Debug`.
- VERIFIED: `tracing-subscriber` tag `tracing-subscriber-0.3.24`, `src/fmt/format/mod.rs:1263-1296` and `1299-1339` — the standard formatter records strings, errors, and debug fields through `record_debug`, wraps error displays in its ANSI escape guard, and writes fields as `key=value` with `{:?}`.

## Security and privacy

- Authentication state is logged as a boolean, never as the bearer token or a token suffix.
- Request, prompt, transcript, reference, voice, and audio content has no field in any typed log record. The stored-voice prohibition is stated in the operational-logging spec's metadata-only requirement.
- Uploaded filenames and arbitrary multipart values are not fields; validation logs field names and typed rule identifiers only.
- ANSI sanitization remains enabled by default, so logged values cannot write terminal control sequences through the standard formatter.
- Event volume is bounded by startup steps, requests, admission transitions, long-form windows, and decode steps; it is not bounded by audio samples or token text. `RUST_LOG` controls verbosity without code changes.
- No test captures stdout, stderr, or a formatted line. Proof is the typed field construction, the unchanged suite's behavior checks, and review of every emission site.

## Risks and trade-offs

- Propagating a span through the admission queue requires storing the span handle beside the job. The typed job field is preferable to reconstructing a request id later because it preserves parentage for streamed work.
- The lossy filter accepts a partially invalid `RUST_LOG`. Its stderr diagnostic and retained valid directives are the crate's designed behavior; rejecting the whole variable would add a startup refusal the serving surface does not otherwise have.
- Decode-step events can be numerous at `trace`. They are bounded by the decode loop's step count, disabled at the `info` default, and carry fixed-size metadata only.
- Logging adds work on hot paths. Fields are already-owned metadata, events are level-gated by the subscriber, and no payload is copied for logging.

## Open questions

None.
