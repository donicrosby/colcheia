# Tasks: fault recovery

## Faults and admission

- [ ] Preserve a single, persistent engine-fault latch across admission and
  probes. Recheck queued work at pickup so no new engine call starts after the
  latch; retain the existing queue and inference deadlines. Host tests use a
  controllable fake transcriber to prove a fault, a queued request and a racing
  submission cannot call the engine again, and that validation/decode failures
  do not latch. Gate: `cargo test -p colcheia-audio-server --test admit`.
- [ ] Return the existing redacted 500 when an engine error arrives before
  response commitment; keep the existing failed-stream termination without a
  done event once committed. Log a safe cause even when the request has already
  timed out or a streaming response has started; ensure request data and secrets
  cannot appear. Host tests cover non-streaming, both stream timing cases, and
  late errors with sentinel secrets. Gate: `cargo test -p colcheia-audio-server
  --test admit` and `cargo test -p colcheia-audio-server --test stream`.

## Probes and drain

- [ ] Integrate the active `probes` change's shared state and probe routes with
  the admission latch. Test both probe endpoints, the 503 admission refusal,
  startup readiness and a fresh instance becoming ready. Probe tests must not
  require a device. Gate: `cargo test -p colcheia-audio-server --test probes`.
- [ ] Refine SIGTERM shutdown so it withdraws readiness, refuses new work and
  lets requests finish or reach their existing deadlines without waiting
  indefinitely for an uncancellable engine call. Use a fake transcriber that
  outlives the deadline and verify the response and bounded shutdown separately.
  Gate: `cargo test -p colcheia-audio-server --test probes`.

## Compose and operations

- [ ] Add the label-scoped autoheal service, its explicit 660-second restart
  timeout, network isolation, restart policy and Docker socket access described
  in the design. Resolve and pin the image's multi-platform digest and verify
  that its entrypoint matches the cited tag; keep the serving service's existing
  healthcheck and grace. Gate: `docker compose config` with example required
  values, inspection of selector and socket scope, and an image/source match.
- [ ] Add the root `docker-compose` Dependabot ecosystem with weekly scheduling
  and the existing seven-day cooldown. Check the configured manifest path and
  that the image is versioned. Gate: inspect `.github/dependabot.yml` and the
  rendered Compose configuration; a future Dependabot run is the proof of
  remote update discovery.
- [ ] Document the root-equivalent daemon authority, the label's limited
  selection scope, the need for the healer, startup grace and timing assumptions,
  and the operator obligation to keep the stop grace longer than any configured
  inference deadline. Include how to identify repeated faults or failed restarts.
  Gate: inspect the deployment README against the design.
- [ ] On an isolated compatible Docker host, run a disposable deployment that
  injects an engine fault, observes the failing request and in-flight outcome,
  both probes at 503, Docker `unhealthy`, a healer restart and fresh `/ready`.
  Include an unlabeled unhealthy control and starting/healthy controls. Observe
  the actual restart stop timeout and separately exercise a slow or failed API
  call; record measured times and any deviations. Never use a live shared host.
  Gate: the integration evidence records each observed state and control.

## Close-out

- [ ] Run `cargo test -p colcheia-audio-server` in both feature sets,
  `cargo clippy -p colcheia-audio-server --all-targets -- -D warnings`,
  `cargo fmt --check`, `bash scripts/openspec-validate.sh`, and
  `uvx --from pre-commit pre-commit run --all-files`. Gate: all commands exit 0.
