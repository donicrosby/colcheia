# probes Specification

## Purpose

How the server reports its state to the platform that runs it: a liveness
answer — is the process running and the engine healthy — and a readiness
answer — can it serve a request now — truthful at every phase of the
process's life.

## Requirements

### Requirement: Shutdown drains with readiness withdrawn

On termination the server SHALL report `stopping` on `GET /ready`, keep
`GET /health` answering per the latch, refuse new transcription requests 503
with `Retry-After`, and allow in-flight requests to finish or reach their
existing deadlines before exiting. Uncancellable device work SHALL NOT extend
the shutdown indefinitely.

#### Scenario: The server drains
- **WHEN** the termination signal arrives with a request in flight
- **THEN** `GET /ready` answers 503 `stopping`, `GET /health` answers per the latch, and a new transcription request is refused 503 with `Retry-After`
- **AND** the in-flight request completes or receives its existing deadline response, and the process exits without waiting indefinitely for uncancellable device work
- Proved by: nothing pins the probe-route behavior yet; the probes integration task's evidence will. The uncancellable device-call bound is tested by `a_signal_ends_a_blocked_engine_call_at_its_deadline_and_exits_bounded` in `tests/shutdown.rs`.
