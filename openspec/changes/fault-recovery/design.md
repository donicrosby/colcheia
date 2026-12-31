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
`crates/colcheia-audio-server/src/stream.rs`; it is consistent with
`openspec/specs/audio-serving/spec.md`, requirement "Streaming delivers
segment deltas as windows complete". If an inference deadline already answered
a request before a late engine error, its completed response cannot be changed.

Once latched, admission refuses new transcription requests with 503 and
`Retry-After`. A previously accepted queued request must be checked again at
pickup: do not call a latched engine. Answer an uncommitted queued request 503
with `Retry-After`, or end an already-started stream by its existing error
termination. No request begins a new engine call on a known-bad engine. An
engine fault never panics or exits the server. Existing validation and decode
errors retain their 4xx responses and do not latch.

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
functioning daemon and healer. This refines the probes change's otherwise
unbounded promise to wait for completion.

## Compose health and restart

`compose.yaml` probes `/health` every 30 s with a 5 s timeout, three retries,
a 30 minute startup period, and an 11 minute stop grace. The default inference
deadline is 600 s in `AdmissionLimits::MAX_INFERENCE`, not a value declared in
`compose.yaml`; 660 s exceeds it by 60 s. The environment can override the
deadline, so that comparison is valid for the default deployment only: operators
who change it must keep the actual stop grace greater than their inference
deadline or accept interrupted work. The README must say so.

VERIFIED -- [Docker's restart-policy reference](https://docs.docker.com/engine/containers/start-containers-automatically/)
relates restart policies to container exit or daemon restart, not a running
container's health. [Namju Kim's Compose health and restart investigation](https://namju.kim/en/posts/docker-compose-healthcheck-restart/)
shows an unhealthy running container remaining up with no restart, and
independently confirms the need for a separate healer. A restart policy alone
is insufficient; keep it for process exits and add the healer below.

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

## Healer and scope

Use `willfarrell/autoheal:1.2.0` pinned by the registry's multi-platform index
digest as a separate service with `restart: unless-stopped` and
`network_mode: none`. Keep the tag alongside the digest so Dependabot can
select later releases. Set `AUTOHEAL_CONTAINER_LABEL` to
`colcheia.autoheal`, `AUTOHEAL_INTERVAL` to `5`,
`AUTOHEAL_DEFAULT_STOP_TIMEOUT` to `660`, and `CURL_TIMEOUT` to `690`. Set
`colcheia.autoheal: "true"` on the serving service only, and set its
`autoheal.stop.timeout: "660"` explicitly. Do not use the special selector
`all`. The configured label scopes normal healer action, not Docker authority:
any other host container manually carrying the same selector label also matches.
The healer itself carries no selector label. Do not expose a network port.

VERIFIED -- [Autoheal's `1.2.0` README](https://github.com/willfarrell/docker-autoheal/blob/1.2.0/README.md)
and [entrypoint](https://github.com/willfarrell/docker-autoheal/blob/1.2.0/docker-entrypoint)
select containers using both `health=unhealthy` and the configured label with
value `true`; the entrypoint sends a Docker restart API request with the stop
timeout taken from `autoheal.stop.timeout`, defaulting to ten seconds. Its
poll loop waits five seconds between completed passes. Starting and healthy
containers are not selected. The explicit 660 s override is essential:
`stop_grace_period` alone does not override autoheal's explicit API timeout.
VERIFIED -- [Docker restart](https://docs.docker.com/reference/cli/docker/container/restart/)
uses the configured stop signal, or SIGTERM if none is set, and sends SIGKILL
if the specified stop timeout expires. The serving image must retain the default
SIGTERM and its server must handle it gracefully.

The timeout-inclusive healthy-to-unhealthy estimate is 105 s. Under a healthy,
responsive daemon and an available healer with no earlier blocked pass, add up
to one 5 s polling interval, Docker API latency and 660 s stop grace: the
nominal accounting is 770 s plus API and scheduling latency. The explicit 690 s curl timeout exceeds the 660 s stop grace, rather than
using the healer's 30 s default. This avoids a normal stop taking more than
30 s producing premature client timeouts and repeated restart requests. The
same timeout also bounds list requests, so a stalled list may delay a poll by
up to 690 s; it is not part of the nominal 770 s accounting. VERIFIED -- [Moby
v28.0.0 `containerRestart`](https://github.com/moby/moby/blob/v28.0.0/daemon/restart.go)
detaches stop-and-start from request cancellation. A sufficiently slow restart
can therefore continue after the healer times out and may overlap a later poll.
ASSUMED -- overlapping requests on the target daemon do not prevent eventual
readiness; verify in an isolated integration run. This is not a hard wall-clock
bound from a fault: a stalled daemon, failed restart, busy or dead healer,
pre-first-success startup period, or a compromised container can delay it. The
healer logs failed attempts and retries on later passes; device work is forcibly
ended only if Docker actually executes the restart and its grace expires.

## Supply chain and socket authority

VERIFIED -- GitHub's [Dependabot supported ecosystems](https://docs.github.com/en/code-security/reference/supply-chain-security/supported-ecosystems-and-repositories)
lists Docker Compose separately as `docker-compose`; its [options reference](https://docs.github.com/en/code-security/reference/supply-chain-security/dependabot-options-reference)
requires a directory and schedule. The existing `docker` entries cover image
build directories, not the root Compose manifest. Configure a weekly
`docker-compose` update for `/` with the existing seven-day cooldown. The
[Dependabot Compose file fetcher at commit ffd081f7a9ac86b269fad3571073a15e0337cdf4](https://github.com/dependabot/dependabot-core/blob/ffd081f7a9ac86b269fad3571073a15e0337cdf4/docker_compose/lib/dependabot/docker_compose/file_fetcher.rb)
matches `compose.yaml`. VERIFIED -- the [Compose update checker at the same commit](https://github.com/dependabot/dependabot-core/blob/ffd081f7a9ac86b269fad3571073a15e0337cdf4/docker_compose/lib/dependabot/docker_compose/update_checker.rb)
checks an existing image digest and obtains an updated digest for a versioned
tag. ASSUMED -- the hosted job can parse this repository's manifest and apply
updates; verify its run after publication. VERIFIED -- the pulled image's entrypoint matches the `1.2.0` source tag.
At implementation, resolve the published multi-platform index digest for the
same tag and pin it in `compose.yaml`; do not place digests in documents.
The numbered image is old and may have outdated base packages; Dependabot
cannot invent a new upstream version. Security review must decide whether its
maintenance and Docker-socket authority are acceptable.

Mount the Docker socket read-write into the healer only. VERIFIED -- [Docker
Engine security](https://docs.docker.com/engine/security/) explains that daemon
control can mount and alter the host filesystem: access to a rootful daemon is
host-root-equivalent, regardless of the label filter. A compromised healer can
control other containers and the host; a label is an operational selection,
not a security boundary. This deployment accepts that authority to provide
unattended recovery on standalone Compose. A host systemd unit watching
Docker's `health_status` events was rejected because it requires an independently
installed host service outside the repository's deployment. Operators unable to
trust the image or give it daemon access must rely on orchestration outside Compose and
not this Compose healer.

## Verification and risks

Host tests use this repository's fake transcriber and controlled clocks to prove
both response states, the latch race, redacted logs, probe transitions and the
deadline-bound drain without a GPU. A deployment integration test on a compatible
isolated Docker host observes a deliberately unhealthy labeled service restart,
a fresh server reach readiness, and unlabeled, starting and healthy controls
remaining untouched. It also verifies the actual stop timeout and a delayed or
failing daemon call. This exercise measures the external integration; it does
not assert the healer's internal implementation. Do not use a live shared host
or restart unrelated containers. Document repeated failures and restart loops:
a fresh engine is attempted, but recovery is not guaranteed if the underlying
fault persists.
