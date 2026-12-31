## Purpose

Operational logging makes the server's lifecycle, request decisions, and engine progress observable without exposing user content. The capability defines the standard text output, the level scheme, request correlation, bounded engine progress, and the metadata-only construction every event must follow.

## ADDED Requirements

### Requirement: Startup steps are logged

Each startup attempt SHALL emit one event for configuration, checkpoint resolution, device open, model load, listener bind, and readiness. The readiness event SHALL carry total startup milliseconds. A failed step SHALL emit an `error` event carrying the typed error display and source chain before the typed startup error is returned.

#### Scenario: A successful startup leaves one line per step

- **WHEN** the server settles configuration, resolves the checkpoint, opens the device, loads the model, binds the listener, and becomes ready
- **THEN** each step emits one `info` event with its typed metadata, and the ready event carries total startup milliseconds — proved by the typed startup log records and review of every startup emission site

#### Scenario: A failed startup step leaves an error line

- **WHEN** any startup step refuses before the listener serves
- **THEN** an `error` event names the failed step and carries the typed error display and source chain before the typed startup error is returned — proved by the typed startup failure record and review of the startup error path

### Requirement: Requests are correlated by one span

Every transcription request SHALL run in a `tracing` span keyed by its request id. Intake, inference, response, refusal, and fault events SHALL inherit that span, and the existing request-summary event SHALL remain the span's closing line. Span and event fields SHALL be request metadata only.

#### Scenario: A successful request leaves correlated phase events

- **WHEN** a request completes intake, inference, and response composition
- **THEN** the intake event carries bytes, codec or container kind, audio seconds, decode milliseconds, and resample milliseconds; the inference event carries windows, decode steps, milliseconds, and outcome; the response event carries segments or bytes and milliseconds; and all carry the request id — proved by the typed request phase records and review of the request span

#### Scenario: A streamed request closes its span at the terminal outcome

- **WHEN** a streamed request completes, is refused after pickup, or ends after client disconnect
- **THEN** the terminal inference event and the request-summary event carry the same request id, with the summary closing the span — proved by the typed stream and request-summary records and review of the span handoff

### Requirement: Boundary refusals and faults are logged

At the boundary where a typed error becomes an HTTP status, a refusal SHALL emit one `warn` event naming the refusal rule and typed error display, and a fault SHALL emit one `error` event carrying the typed error display and source chain. No typed request error SHALL reach a status silently.

#### Scenario: A refusal names its rule

- **WHEN** the boundary answers queue full, wait over the limit, a deadline exceeded, intake over a cap, an unsupported codec, unauthenticated, unhealthy, or another typed request refusal
- **THEN** one `warn` event carries the request id when assigned, status, refusal rule, error class, and typed error display — proved by the typed boundary refusal record and review of every status-selection site

#### Scenario: A fault carries its source chain

- **WHEN** the boundary answers an internal fault
- **THEN** one `error` event carries the request id when assigned, status, error class, typed error display, and source chain — proved by the typed boundary fault record and review of the response conversion

### Requirement: Admission decisions are visible

Admission SHALL emit `info` events for admitted, queued, picked-up, and refused requests. Queued events SHALL carry queue position, picked-up events SHALL carry waited milliseconds, and refused events SHALL carry the refusal rule. No admission event SHALL carry request content.

#### Scenario: A request is admitted without a wait

- **WHEN** admission accepts a request immediately
- **THEN** an `info` event carries the request id and the admitted decision — proved by the typed admission record and review of the admission seam

#### Scenario: A request waits in the queue

- **WHEN** admission queues a request and later picks it up
- **THEN** the queued event carries the request id and queue position, and the picked-up event carries the request id and waited milliseconds — proved by the typed admission queue records and review of the queue handoff

#### Scenario: Admission refuses a request

- **WHEN** admission refuses because the queue is full, a wait or deadline limit is exceeded, or the worker is unhealthy
- **THEN** an `info` event carries the request id and refusal rule before the response boundary emits its refusal event — proved by the typed admission refusal record and review of the refusal path

### Requirement: Engine progress is bounded by engine units

Long-form inference SHALL emit one `debug` event per window. The decode loop SHALL emit one `trace` event per decode step. These events SHALL carry indices, counts, durations, and outcomes, and SHALL NOT carry token text, token values, audio samples, or waveform content.

#### Scenario: A long-form composition reports each window

- **WHEN** long-form inference processes windows
- **THEN** each window emits one `debug` event carrying window index, window count, window milliseconds, and outcome — proved by the typed window progress record and review of the long-form loop

#### Scenario: A decode run reports each step

- **WHEN** the decode loop runs for a window
- **THEN** each decode step emits one `trace` event carrying window index, step index, step milliseconds, and outcome — proved by the typed decode-step record and review of the decode loop

### Requirement: Shutdown is logged

A shutdown SHALL emit an `info` event naming the reason and the in-flight request count, and another `info` event when in-flight work has drained with the drained count and milliseconds. A shutdown failure SHALL emit an `error` event with the typed error display and source chain.

#### Scenario: A graceful shutdown drains requests

- **WHEN** shutdown begins with in-flight requests and those requests finish or are refused by rule
- **THEN** the requested and drained events carry the reason, in-flight count, drained count, and drain milliseconds — proved by the typed shutdown records and review of the shutdown path

#### Scenario: Shutdown fails

- **WHEN** listener shutdown or request draining returns a typed failure
- **THEN** an `error` event carries the typed error display and source chain — proved by the typed shutdown failure record and review of the shutdown error path

### Requirement: Runtime filtering follows `RUST_LOG`

The server SHALL install the standard full-text `tracing-subscriber` on stdout with `env-filter`. An unset or empty `RUST_LOG` SHALL select `info`; valid directives SHALL select levels by target; invalid directives SHALL follow the crate's diagnosed lossy behavior with the `info` fallback when none is valid.

#### Scenario: `RUST_LOG` is unset

- **WHEN** the server starts without `RUST_LOG`
- **THEN** lifecycle and admission `info` events are enabled and library `debug` and `trace` events remain disabled — proved by the installed filter construction and review of the binary startup

#### Scenario: `RUST_LOG` names targets

- **WHEN** `RUST_LOG` selects a crate target and level
- **THEN** that target's events are enabled at the selected level without changing other targets — proved by the `env-filter` construction and review of the target names

#### Scenario: `RUST_LOG` contains an invalid directive

- **WHEN** the filter value contains an invalid directive beside valid directives, or contains no valid directive
- **THEN** the crate's lossy parser emits its diagnostic, valid directives still apply, and an all-invalid value falls back to `info` — proved by the filter construction and review of the recorded acceptance

### Requirement: The default filter silences the hub download client

The default filter SHALL lower `xet_client`, `xet_data`, `xet_runtime`, and `xet_telemetry` to `warn`, silencing their transfer-progress chatter so that a hub model download produces a known-quiet startup at the default level.

#### Scenario: The default silences download chatter

- **WHEN** the server starts without `RUST_LOG` and performs a hub model download
- **THEN** the server's own `info` events reach the output and none of `xet_client`, `xet_data`, `xet_runtime`, or `xet_telemetry` emit an `info` event — proved by the default filter construction's test and the mutation run that mistypes a default directive, in which that test fails

#### Scenario: An operator restores download detail

- **WHEN** `RUST_LOG=xet_client=info` is set
- **THEN** `xet_client` transfer-progress events reach the output at `info` without changing the level of `xet_data`, `xet_runtime`, or `xet_telemetry` — proved by the overlay construction's test and the mutation run that reverts the overlay to a replacement, in which that test fails

### Requirement: Log fields are metadata-only by construction

Every event's fields SHALL come from a typed log record or typed error whose values are counts, durations, sizes, booleans, enum kinds, request ids, model ids, shorthash identifiers, bind addresses, or redacted configuration values. No event SHALL accept transcript text, prompt text, reference text, audio, a bearer token, an uploaded filename, voice content, or a path supplied by a request.

#### Scenario: Request events cannot carry content

- **WHEN** request, intake, inference, response, refusal, and fault events are assembled
- **THEN** their typed records have no field capable of holding transcript text, prompt text, audio, a bearer token, an uploaded filename, or arbitrary multipart content — proved by the typed field declarations and review of every event site

#### Scenario: Startup events cannot carry the token

- **WHEN** the startup configuration event is assembled
- **THEN** it carries authentication as a configured/not-configured boolean and carries the typed limits and model settings, never the token — proved by the typed startup configuration record and review of the configuration mapping

#### Scenario: Stored voice content is prohibited by this spec

- **WHEN** a route logs a request involving a stored voice
- **THEN** no event SHALL carry reference audio, reference text, embedding bytes, or codec tokens — proved by the typed field declarations and review of every voice-related event site
