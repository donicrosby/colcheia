# audio-serving Delta

## MODIFIED Requirements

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
- Proved by: a host test with a fake transcriber that reports a delta before returning an error.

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

## ADDED Requirements

### Requirement: Fault state is reported by both probes

A latched engine SHALL make both `GET /health` and `GET /ready` answer 503
until the process restarts. Probe behavior otherwise follows the `probes`
capability.

#### Scenario: A fault is visible independently of admission
- **WHEN** an engine call fails after startup
- **THEN** both probe endpoints answer 503 `unhealthy` while the server stays running
- **AND** probes do not enter the inference queue or disclose error details
- Proved by: nothing pins it yet; the probes integration task's evidence will.

#### Scenario: A fresh engine becomes ready
- **WHEN** a restarted server has loaded its new engine and is accepting work
- **THEN** `GET /ready` answers 200 `ready` and new inference may be admitted
- **AND** before that point inference is refused rather than served by an unready engine
- Proved by: nothing pins it yet; the probes integration task's evidence will.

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
