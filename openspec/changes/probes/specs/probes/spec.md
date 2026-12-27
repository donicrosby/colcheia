# probes Delta

## Purpose

How the server reports its state to the platform that runs it: a liveness
answer — is the process running and the engine healthy — and a readiness
answer — can it serve a request now — truthful at every phase of the
process's life.

## ADDED Requirements

### Requirement: The server answers health and readiness probes

The server SHALL answer `GET /health` and `GET /ready` with a status code
and a one-word state body — the word is the whole body — SHALL NOT list
the paths in `GET /v1/models`, and a probe SHALL touch no engine work: no
inference, no device work, no queue.

#### Scenario: The two probe paths answer GET with a state word
- **WHEN** `GET /health` or `GET /ready` arrives
- **THEN** the answer is the phase's status code and one-word body, and a POST to either path is answered 405
- Proved by: host tests `health_is_healthy_when_ready`, `ready_is_ready_when_loaded` and `probe_methods_are_405` in `crates/colcheia-audio-server/tests/probes.rs`

#### Scenario: Probes are not models and do no engine work
- **WHEN** `GET /v1/models` is answered and a probe request arrives
- **THEN** the models body names no probe path, and the probe takes no queue slot, calls no engine and does no device work
- Proved by: host test `the_models_list_names_no_probe_path` in `crates/colcheia-audio-server/tests/probes.rs`; by construction — the probe handlers render the serving state and hold no engine, queue or device handle

### Requirement: Health reports liveness and the fault latch

`GET /health` SHALL answer 200 `healthy` while the process runs and the
engine is not latched, and 503 `unhealthy` once the fault latch is set,
and SHALL NOT depend on the model's state beyond the latch — a model still
loading is not a liveness failure.

#### Scenario: A ready and unlatched server is healthy
- **WHEN** the engine is loaded and no fault is latched
- **THEN** `GET /health` answers 200 `healthy`
- Proved by: host test `health_is_healthy_when_ready` in `crates/colcheia-audio-server/tests/probes.rs`

#### Scenario: A latched fault is unhealthy
- **WHEN** the fault latch is set
- **THEN** `GET /health` answers 503 `unhealthy`
- Proved by: host test `latched_health_is_unhealthy` in `crates/colcheia-audio-server/tests/probes.rs`

### Requirement: Probe methods are the router's defaults

The server SHALL answer HEAD as GET does (the body stripped — VERIFIED,
axum 0.8.9 src/routing/method_routing.rs:55-56) and SHALL refuse all other
methods with 405 (the router's default — VERIFIED, axum 0.8.9
src/routing/method_routing.rs:750-751). The server's contract is that
nothing overrides these defaults.

#### Scenario: The router's defaults answer HEAD and refuse others

- **WHEN** a HEAD request arrives at `/health` or `/ready`
- **THEN** the answer is the same as GET with the body removed
- **WHEN** a method other than GET or HEAD arrives at either path
- **THEN** the answer is 405 Method Not Allowed

### Requirement: Probe answers are not cached

Each probe answer SHALL carry `Cache-Control: no-store`, so a proxy cannot
serve a stale answer — a stored 200 `ready` would route traffic to a server
that has latched or is stopping, the failure the liveness/readiness split
exists to prevent.

#### Scenario: The probe answers carry Cache-Control: no-store
- **WHEN** `GET /health` or `GET /ready` arrives
- **THEN** the answer carries `Cache-Control: no-store`
- Proved by: host tests `health_carries_no_store` and `ready_carries_no_store` in `crates/colcheia-audio-server/tests/probes.rs`

### Requirement: Readiness reports whether the server can serve

`GET /ready` SHALL answer 503 `starting` until the engine is loaded, 200
`ready` once loaded and healthy, 503 `unhealthy` once the fault latch is
set, and 503 `stopping` while the server drains, and SHALL never reflect
queue depth or an in-flight request.

#### Scenario: A loaded and unlatched server is ready
- **WHEN** the engine is loaded and no fault is latched
- **THEN** `GET /ready` answers 200 `ready`
- Proved by: host test `ready_is_ready_when_loaded` in `crates/colcheia-audio-server/tests/probes.rs`

#### Scenario: A latched server is not ready
- **WHEN** the fault latch is set
- **THEN** `GET /ready` answers 503 `unhealthy`
- Proved by: host test `latched_ready_is_unhealthy` in `crates/colcheia-audio-server/tests/probes.rs`

#### Scenario: Load is not readiness
- **WHEN** the admission queue is full or a request is in flight while the server is loaded and not latched
- **THEN** `GET /ready` still answers 200 `ready`
- Proved by: host test `load_does_not_change_readiness` in `crates/colcheia-audio-server/tests/probes.rs`

### Requirement: The listener binds before the engine loads

The listener SHALL bind after the configuration is read and accepted — a
configuration refusal still refuses startup before anything binds — and
before the device opens and the model loads, so both probes answer
throughout startup. A transcription request during the load SHALL be
refused 503 with `Retry-After`, and a failed load SHALL still end the
process with the typed startup error.

#### Scenario: Probes answer during the load
- **WHEN** the configuration is accepted and the load is still in progress
- **THEN** the listener is bound, `GET /health` answers 200 `healthy` and `GET /ready` answers 503 `starting`
- Proved by: host test `probes_answer_during_the_load` in `crates/colcheia-audio-server/tests/probes.rs`

#### Scenario: Work during the load is refused and a failed load exits
- **WHEN** a transcription request arrives during the load, or the load fails
- **THEN** the request is answered 503 with `Retry-After`, and the failed load ends the process with the typed startup error
- Proved by: host tests `transcription_during_load_is_503` and `a_failed_load_exits_with_the_typed_error` in `crates/colcheia-audio-server`

### Requirement: Probes answer without authentication

The two probe paths SHALL answer without the bearer token when a token is
configured; every other path keeps the token requirement. The probes
expose only the state word.

#### Scenario: No token on the probe paths
- **WHEN** a token is configured and a probe request arrives without it
- **THEN** the answer is the phase's status and state word, never 401, and a tokenless request to a served path is still 401
- Proved by: host test `probes_answer_without_a_token` in `crates/colcheia-audio-server/tests/probes.rs`

### Requirement: Probes bypass admission and the request log

A probe request SHALL never take a queue slot, never count against any
limit or the request counter, and never appear in the request log at
`info` — at most a `debug` line, so a probe's period cannot flood the log.

#### Scenario: A probe leaves admission and the log untouched
- **WHEN** probe requests arrive at any rate
- **THEN** no queue slot is taken, no limit or counter moves, and no `info` request-log line is emitted
- Proved by: by construction — the probe handlers render the serving state, and the request log is begun only in the transcription handler

### Requirement: The listener-only build answers the probes

The listener-only build, which carries no engine, SHALL answer
`GET /health` 200 `healthy` and `GET /ready` 200 `ready` once bound:
nothing loads and nothing latches in that build.

#### Scenario: The listener-only build is healthy and ready
- **WHEN** the listener-only build is bound
- **THEN** `GET /health` answers 200 `healthy` and `GET /ready` answers 200 `ready`
- Proved by: host test `listener_only_probes_are_healthy_and_ready` in `crates/colcheia-audio-server` run with `--no-default-features`

### Requirement: Deployments probe the two paths

The serving image's and any deployment's probe configuration SHALL point
liveness at `GET /health` and readiness at `GET /ready`, each expecting
200, with the startup protection the platform offers for slow loads; the
period and failure budget SHALL cover the load's expected duration so a
slow load is never read as a liveness failure.

#### Scenario: The deployment contract references the probe paths
- **WHEN** the serving image's or a deployment's probe configuration is written
- **THEN** liveness references `GET /health`, readiness references `GET /ready`, and any startup protection references `GET /ready`
- Proved by: nothing pins it — the image and deployment specifications carry the reference when they land

### Requirement: Shutdown drains with readiness withdrawn

On the termination signal the server SHALL report `stopping` on
`GET /ready`, keep `GET /health` answering per the latch, refuse new
transcription requests 503 with `Retry-After`, let in-flight requests run
to completion, and then exit.

#### Scenario: The server drains
- **WHEN** the termination signal arrives with a request in flight
- **THEN** `GET /ready` answers 503 `stopping`, `GET /health` answers per the latch, a new transcription request is refused 503 with `Retry-After`, the in-flight request completes, and the process exits
- Proved by: host test `shutdown_drains_with_stopping` in `crates/colcheia-audio-server/tests/probes.rs`
