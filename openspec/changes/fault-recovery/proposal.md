# Proposal: Recover from an engine fault

## Why

An engine-call error latches admission, but a running container is not
restarted merely because its health check fails. Without a recovery actor,
the service stays unavailable until an operator restarts it.

## What Changes

- Keep the server alive and latched only while draining after an engine-call failure, report its
  cause in a redacted error log, and return the existing failure response when
  the HTTP response has not started. A started stream ends under its existing
  error-termination contract.
- Make `/health` and `/ready` report the latched engine, and withdraw readiness
  during a bounded graceful shutdown.
- After the drain, the process exits with a failure code so the Compose
  `restart: unless-stopped` policy starts a fresh container. The process itself
  triggers the restart by exiting.

## Non-goals

- Changing the engine's cancellation behavior, trying to repair it in process,
  or changing the response protocol for an already-started stream.
- Replacing Compose with a container orchestration platform or changing device selection.

## Capabilities

### Modified Capabilities

- `audio-serving`: fault responses, the persistent latch, probes and drain.
- `probes`: graceful shutdown bounded by request deadlines.
- `serving-deployment`: health-based restart of the serving service.

## Impact

The audio server's admission, probe and shutdown paths, the Compose file and
deployment documentation are affected. The active `probes` change defines early
bind, probe routes and graceful shutdown; those features are not yet
implemented and must be integrated with this change. Archive `probes` before
this change so its probe requirements exist before the deltas that refine them
are folded. No runtime-specific engine code is needed.
