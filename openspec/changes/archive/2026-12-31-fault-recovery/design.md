# Design: Engine fault recovery

## Context

A returned engine error sets the shared admission latch. The worker refuses
later inference with 503 and `Retry-After`; the server does not repair the
engine. The existing fault requirement also says nothing restarts it. A running
container can therefore stay unavailable indefinitely.

The `probes` change defines a shared serving state, `/health`, `/ready`, early
bind and graceful shutdown. Its implementation tasks are still unticked. The
recovery below depends on those features; they are not claimed as implemented.
The current admission worker's blocking call is not cancellable. The existing
streaming path can send HTTP 200 before that call reports an error.

## Fault and request behavior

The existing operational constraints continue to apply: all waits and writes
retain their deadlines, device selection remains deterministic, and the server
and admission changes are runtime-agnostic. The scope is the current serving
surface and its Compose deployment, not a new model or protocol. External
behavior is cited at a source pin where available and otherwise marked ASSUMED
until an integration run confirms it.

An error returned by an engine call sets one process-wide latch before its
result is reported. Log the error cause with the existing redaction rules;
never log audio, transcript, prompt, credentials or unrestricted backend
strings that may contain them. If no HTTP response has been committed, answer
the failing request 500 using the existing redacted internal-error envelope.
Once HTTP 200 headers have been committed, do not attempt to replace them with
500: end the event stream without a `transcript.text.done` event. This is the
existing mid-stream failure termination in
`src/server/stream.rs`; it is consistent with
`openspec/specs/audio-serving/spec.md`, requirement "Streaming delivers
segment deltas as windows complete". If an inference deadline already answered
a request before a late engine error, its completed response cannot be changed.

Once latched, admission refuses new transcription requests with 503 and
`Retry-After`. A previously accepted queued request must be checked again at
pickup: do not call a latched engine. Answer an uncommitted queued request 503
with `Retry-After`, or end an already-started stream by its existing error
termination. No request begins a new engine call on a known-bad engine. An engine fault never panics. After the latch, the server refuses new transcription requests with
the existing shutdown response, lets every in-flight request finish or reach
its existing queue, inference and write deadlines, and then exits with a
failure exit code so the Compose restart policy starts a fresh container. The
engine is never reused after a fault; a restart constructs a new one. Existing
validation and decode errors retain their 4xx responses and do not latch.

## Probes and shutdown

The latch and probe handlers share one serving-state source. A running latched
server answers `/health` and `/ready` 503 `unhealthy`. Before any fault,
`/health` remains 200 during a slow startup; `/ready` remains 503 until the new
engine is loaded and the existing readiness prerequisites are met. After a
restart, the engine is newly constructed, not a latch reset on the old engine.
The probes change defines the probe bodies, authentication exceptions and
routing; this design does not add a second state flag or readiness prerequisite.

On termination, readiness becomes 503 `stopping`, health continues to report
the latch, and new transcription is refused. In-flight requests that can finish
within their existing queue, inference and per-write deadlines do so; otherwise
they receive the deadline's existing response, or an already-started stream is
terminated. The client deadline is not cancellation: the blocking device call
may continue after the response, so it must not be awaited indefinitely during
shutdown. Docker's eventual forced stop bounds the process, conditional on a
functioning daemon. This refines the probes change's otherwise
unbounded promise to wait for completion.

## Compose health and restart

`compose.yaml` probes `/health` every 30 s with a 5 s timeout, three retries,
a 30 minute startup period, and an 11 minute stop grace. The default inference
deadline is 600 s in `AdmissionLimits::MAX_INFERENCE`, not a value declared in
`compose.yaml`; the 660 s stop grace exceeds it by 60 s. The environment can override the
deadline, so that comparison is valid for the default deployment only: operators
who change it must keep the actual stop grace greater than their inference
deadline or accept interrupted work. The README must say so.

VERIFIED -- [Docker's restart-policy reference](https://docs.docker.com/engine/containers/start-containers-automatically/)
relates restart policies to container exit or daemon restart, not a running
container's health. [Namju Kim's Compose health and restart investigation](https://namju.kim/en/posts/docker-compose-healthcheck-restart/)
shows an unhealthy running container remaining up with no restart, and
independently confirms the policy cannot restart a running container on health
status alone. The process must exit for the restart to happen, and it does
under the latch rule above: after a latched fault the server drains in-flight
work and exits with a failure code, so the `restart: unless-stopped` policy starts a
fresh container.

The healthcheck stays: it is what `docker ps` and the probes show, and the
probes' 503 is the signal the exit follows.

VERIFIED -- [Docker's HEALTHCHECK reference](https://docs.docker.com/reference/dockerfile/#healthcheck)
says checks run after the previous check finishes and that a first success
inside the startup period causes later failures to count. Given a healthy
container whose probe no longer returns success once the fault latches, the
nominal health transition is three times 30 s, or 90 s, when each check answers
immediately. A conservative bound allowing each of those three checks to take
its full 5 s timeout is 3 * (30 + 5) = 105 s, assuming Docker schedules checks
and enforces its timeouts. Faults before the first successful healthcheck are
different: failures are suppressed during the remaining startup period, so
there is no 105 s bound from such a fault. At worst the remaining 30 minutes
plus the timeout-inclusive check budget applies, assuming the same daemon
scheduling. A fault may occur just after readiness but before the first healthy
probe, so this distinction matters.

## Exit and restart

After a latched engine fault, the process drains in-flight requests under their
existing inference and write deadlines (600 s and 30 s by default), then exits
with a failure exit code. The drain is bounded by what the server controls: a
device call that outlives the deadline is abandoned; the Compose
`stop_grace_period` stays as the hard bound for SIGTERM. The `restart: unless-stopped`
policy on the serving service starts a fresh container; the new engine loads
and `/ready` answers 200 once it is accepting work.

This is distinct from a cold-boot startup failure (missing device or
unreachable model), which the restart policy does not cover: per the cited
Docker reference, the policy takes effect only after the container has started
successfully and remained running for at least 10 seconds. A failure that ends the process within its first ten seconds of uptime is not
covered by the policy; a startup failure that exits after ten seconds of uptime
(an unreachable-model fetch that outlasts ten seconds) restarts and loops under
the backoff. A latched engine fault always occurs after a successful start:
a latched fault can only occur after serving began, so the container's uptime
far exceeds the monitoring threshold when it exits.

## Verification and risks

- Loaded vs. incremental: the engine's own warm-up step is not restarted for
  measurement until the `probes` change is built; the restart covers loading
  only.
- The drain bound is the inference deadline plus per-write deadlines; a
  stale device call cannot be cancelled and the hard bound is the Compose
  `stop_grace_period`. A long device call may make the container exit slower
  than expected; this is not a new condition — the same call survives
  SIGTERM today.
- Docker applies an increasing delay before each restart attempt: 100 ms,
  doubling each time, capped at one minute. If a container has been running for
  at least ten seconds before exiting, the delay resets. This bounds the loop
  rate without any external state. VERIFIED — [docker container run reference](https://docs.docker.com/reference/cli/docker/container/run/#restart-policies---restart)
  documents the delay under "Restart policies (--restart)".
