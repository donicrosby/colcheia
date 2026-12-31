# probes Delta

## MODIFIED Requirements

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
- Proved by: host test `shutdown_drains_with_stopping` in `crates/colcheia-audio-server/tests/probes.rs` and a host test of the uncancellable-call deadline.
