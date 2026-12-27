# Design — readiness and health endpoints

## 1. Context

Facts read at the reviewed base (`38fdf2fe284d22a7107d5dfabed5244c73d58298`):

- The startup order today: `main` → `run()` calls `start(...)` and then
  `serve_started(started)` (`crates/colcheia-audio-server/src/main.rs:43-54`).
  `start` parses the arguments and delegates to `start_with_config`
  (`crates/colcheia-audio-server/src/startup.rs:11-29`), which validates the
  configuration, resolves the checkpoint, opens the device and starts the
  engine through the registry (`src/startup.rs:30-62`). Only then does
  `serve_started` bind the `TcpListener` and serve (`src/main.rs:55-90`,
  the bind at lines 69-71). While the model loads, no listener exists and a
  probe meets a refused connection.
- The fault latch is `Admission`'s `Shared.latched: AtomicBool`
  (`src/admit.rs:88-89`); the worker loop sets it on any engine-call error
  (`src/admit.rs:267-268` and `src/admit.rs:285-286`), and
  `refuse_if_latched` (`src/admit.rs:204-211`) answers every later request
  503 `service_unavailable_error` with `Retry-After: 30`
  (`RETRY_AFTER_SECONDS`, `src/admit.rs:30`; the error constructor
  `src/error.rs:118-124`). Only a transcription request discovers the
  latched state.
- The router registers `/v1/audio/transcriptions` and `/v1/models`, a 404
  fallback, the body limit, and the bearer-token middleware as a layer over
  everything registered before it (`src/lib.rs:114-141`). axum applies a
  router layer only to the routes registered before the call; routes added
  afterwards are not covered (VERIFIED — axum 0.8 API documentation,
  `Router::layer`: the middleware is only applied to existing routes, and
  routes added after the call do not have it).
- The request log is a `RequestLog` begun in the transcription handler and
  emitted once at the request's answer (`src/lib.rs:153-167`;
  `src/log.rs:25-141`). The request counter increments at the transcription
  boundary (`src/lib.rs:150-152`).
- Admission is a bounded queue of 8 with deadlines; overload and over-wait
  answer 429 with `Retry-After` (`src/admit.rs`).
- There is no shutdown handling at the base: `axum::serve` runs without a
  graceful-shutdown trigger in both builds (`src/main.rs:80-89` and
  `src/main.rs:106-108`), so the process ends on the signal with in-flight
  work dropped.
- The listener-only build (`--no-default-features`) parses and validates
  the configuration, binds, and serves an empty router
  (`src/main.rs:93-109`); it exists for host tests of the listener surface.

## 2. Platform guidance

The design follows the Kubernetes documentation's "Liveness, Readiness, and
Startup Probes" and "Configure Liveness, Readiness and Startup Probes"
(VERIFIED — kubernetes.io, read at the current publication): liveness
answers whether the container should be restarted, so a liveness check must
report only unrecoverable failure; readiness answers whether the container
receives traffic, runs during the container's whole life, and suits
time-consuming initial work such as loading large data; a startup probe
shields a slow start from the liveness check; an HTTP probe counts any
status from 200 to 399 as success; on termination the endpoint's ready
condition goes false so traffic drains away.

## 3. The state machine

| Phase     | Condition                                             | `/health`         | `/ready`          |
| --------- | ----------------------------------------------------- | ----------------- | ----------------- |
| starting  | listener bound, engine not yet loaded                 | 200 `healthy`     | 503 `starting`    |
| ready     | engine loaded, no latched fault                       | 200 `healthy`     | 200 `ready`       |
| unhealthy | fault latch set                                       | 503 `unhealthy`   | 503 `unhealthy`   |
| stopping  | termination signal received, draining                 | 200 `healthy`     | 503 `stopping`    |

Transitions: starting → ready when the load (and warm-up) completes;
starting → process exit with the typed startup error when the load refuses;
ready → unhealthy when an engine-call error latches; any phase → stopping
on the termination signal; stopping → process exit when drained. The latch
is reachable only from the request path once serving, so starting never
latches: a load or warm-up refusal is a typed startup error and the process
ends.

## 4. Decisions

- *Two endpoints, named for what they answer.* `GET /health` — is the
  process running and the engine healthy (liveness plus the fault latch);
  `GET /ready` — can the server serve a request now (readiness). Each
  answer is a status code plus a one-word state body; the word is the whole
  body. Discarded alternatives: the platform-convention paths `/healthz`
  and `/readyz` (no plainer, and the plain names read as what they answer)
  and one endpoint with a JSON detail body (no consumer for the detail,
  and the disclosure surface is the state itself).
- *The listener binds before the engine loads.* The bind moves to after
  the configuration is read and accepted — a configuration refusal still
  refuses startup before anything binds — and before the device opens and
  the model loads, so both probes answer with honest status once the listener binds; the pre-bind window (configuration parsing only) is brief, and what protects the process during that window is the platform's startup protection (a deployment's `startupProbe` or `initialDelaySeconds`, as §2 and the deployment contract name). A
  transcription request during the load is refused 503 with the standard
  `service_unavailable_error` body and `Retry-After` (30 s, the same retry
  hint the latched and inference-deadline refusals carry): the server is
  temporarily unable, and the hint tells the client what to do about it. A
  failed load still ends the process with the typed startup error. This
  moves the bind earlier than the engine-executor change's startup pattern;
  when both land, the bind follows the accepted configuration and
  readiness turns `ready` only once the engine is loaded and warm.
- *One shared serving-state value.* The truth the probes render is one
  process-wide value written by the startup (starting → ready), the worker
  loop's fault latch (→ unhealthy) and the shutdown trigger (→ stopping);
  the admission's latched refusal reads the same value, so the probes and
  the served refusal can never disagree. Alternative discarded: a second
  readiness flag beside the latch — two sources of truth for one fact.
- *Unauthenticated by design.* Probes carry no credentials in common
  container platforms, so the two paths answer without the bearer token,
  under the token requirement otherwise: the probe routes are registered
  outside the bearer layer's coverage (the axum fact in §1). The
  disclosure is the state word itself — accepted, and recorded here as
  the accepted disclosure.
- *Probes are not admission.* A probe never takes a queue slot, never
  counts against any limit or the request counter, and never appears in
  the request log at `info` — at most a `debug` line, so a probe's period
  cannot flood the log. The exclusion holds by construction: the
  `RequestLog` is begun only in the transcription handler (§1). The
  request-span requirement lives with the logging change, which had not
  landed at this base; this change therefore carries no delta to it, and
  the probes' own requirement states the exclusion.
- *Probe answers carry `Cache-Control: no-store`.* A stored 200 `ready`
  routes traffic to a server that has latched or is stopping — the
  failure the liveness/readiness split exists to prevent, introduced by
  a cache rather than the server.
- *Readiness is not load.* `/ready` never reflects queue depth or an
  in-flight request: a full queue is a 429 with `Retry-After`, admission's
  business (the audio-serving requirement "Admission is bounded by the
  device"). Liveness does not depend on the model's state beyond the latch
  — a liveness failure means restart, and a slow load must not cause a
  restart loop (§2).
- *The listener-only build answers both probes.* That build has no engine:
  nothing loads and nothing latches, so it answers `/health` 200 `healthy`
  and `/ready` 200 `ready` once bound. Recorded as a decision because the
  build exists for host tests only.
- *Shutdown drains with readiness withdrawn.* On the termination signal
  the state becomes stopping: `/ready` answers 503 `stopping` (platforms
  route traffic away from a not-ready endpoint, §2), new transcription
  requests are refused 503 with `Retry-After`, in-flight requests run to
  completion, and the process exits. `/health` keeps answering per the
  latch — 200 `healthy` unless latched — because the process is running,
  and a liveness failure would restart a process that is already leaving.
- *Deployment contract.* The serving image's and any deployment's probe
  configuration points liveness at `GET /health` and readiness at
  `GET /ready`, each expecting 200. Where the platform offers a startup
  probe, it points at `/ready` so a slow load is never read as a liveness
  failure; the period and failure budget are the platform's own, chosen to
  cover the load's expected duration — no numbers recorded here that would
  go stale. The image is owned by the CI/release specification; this change
  states the contract it points at.

## 5. Risks and trade-offs

- The early bind opens a window in which the port answers but transcription
  is 503: a client that probes only the port's openness sees "up" before
  "ready". That is exactly what `/ready` reports, and the platform guidance
  directs traffic gating to readiness (§2).
- The auth refinement is a MODIFIED block against a requirement the
  transcription-endpoint change adds; this change archives after the
  audio-serving changes so the fold applies cleanly (the proposal's
  Impact).
- A latched engine reports unhealthy on both probes until the process is
  restarted: intended — the latch is the unrecoverable state the platform
  guidance assigns to liveness.
