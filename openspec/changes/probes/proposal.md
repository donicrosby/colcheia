# Proposal: probes — readiness and health endpoints

## Why

A container platform's probes, a load balancer, or a service manager's
check running the server in production must ask whether the process is
running, healthy and ready to serve, and get a truthful answer at every
phase of the process's life. Today nothing answers that question.
While the model loads there is no listener, so a probe meets a refused
connection; and once the engine's fault latch makes the server unhealthy,
only a transcription request finds out, answered 503. A platform that
cannot read the server's state cannot route traffic away from it or restart
it on the right condition.

## What Changes

- Add `GET /health` and `GET /ready`. Each answers a status code and a
  one-word state body; the word is the whole body. `/health` reports
  liveness and the fault latch; `/ready` reports whether the server can
  serve a request now. Other methods on the two paths are refused 405, and
  neither path touches the engine.
- The listener binds after the configuration is read and accepted and
  before the device opens and the model loads, so both probes answer
  throughout startup. A transcription request during the load is refused
  503 with `Retry-After`; a failed load still ends the process with the
  typed startup error.
- Both probes answer without the bearer token and never enter admission:
  no queue slot, no limit, no request counter, no `info` request-log line.
- The process gains a shutdown phase: on the termination signal readiness
  reports `stopping`, in-flight requests drain, and the process exits.
- One shared serving-state value carries the truth the probes render; the
  fault latch is its unhealthy state.

## Non-goals

- No probe detail beyond the state word: no metrics, no queue or model
  introspection, no per-component breakdown.
- No device-health probing beyond the fault latch: the probes never touch
  the device.
- The speech-synthesis change adds no probe of its own; its admission
  limits govern synthesis requests, not these paths.
- No change to the request log's fields or to the admission limits.

## Impact

- Affected specs: a new capability `probes`; in `audio-serving`, the
  authentication requirement is refined so the two probe paths answer
  without the bearer token. This change archives after the changes that
  author `audio-serving`'s requirements — the transcription endpoint and
  the engine executor — because its MODIFIED block targets a requirement
  those changes add.
- Affected code, in the build cards: `crates/colcheia-audio-server` — the
  startup order, the router, the serving state beside admission, graceful
  shutdown, the listener-only build — and the server's README.
- The engine-executor change's bind-after-load order and its
  `bind_follows_warm_up` proof reconcile to this change's order when both
  land: the bind follows the accepted configuration and precedes the device
  open and the load, and readiness turns `ready` only once the engine is
  loaded and warm.
- Operations: the serving image's and deployments' probe configurations
  point liveness at `GET /health` and readiness at `GET /ready`; the design
  states the contract they reference.
