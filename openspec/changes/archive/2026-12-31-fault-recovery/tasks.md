# Tasks: fault recovery

## Faults and admission

- [x] Preserve a single, persistent engine-fault latch across admission and
  probes. Recheck queued work at pickup so no new engine call starts after the
  latch; retain the existing queue and inference deadlines. Host tests use a
  controllable fake transcriber to prove a fault, a queued request and a racing
  submission cannot call the engine again, and that validation/decode failures
  do not latch. Gate: `cargo test -p colcheia --test admit`.
- [x] Return the existing redacted 500 when an engine error arrives before — proven 2027-01-01: the faulted request returned the redacted 500 (`results/exit-and-restart-2027-01-01/transitions.txt`)
  response commitment; keep the existing failed-stream termination without a
  done event once committed. Log a safe cause even when the request has already
  timed out or a streaming response has started; ensure request data and secrets
  cannot appear. Host tests cover non-streaming, both stream timing cases, and
  late errors with sentinel secrets. Gate: `cargo test -p colcheia
  --test admit` and `cargo test -p colcheia --test stream`.

## Probes and drain

- [x] Integrate the active `probes` change's shared state and probe routes with
  the admission latch. Test both probe endpoints, the 503 admission refusal,
  startup readiness and a fresh instance becoming ready. Probe tests must not
  require a device. Gate: `cargo test -p colcheia --test probes`.
- [x] Refine SIGTERM shutdown so it withdraws readiness, refuses new work and
  lets requests finish or reach their existing deadlines without waiting
  indefinitely for an uncancellable engine call. Use a fake transcriber that
  outlives the deadline and verify the response and bounded shutdown separately.
  Gate: `cargo test -p colcheia --test shutdown`.

## Compose and operations

- [x] On an isolated compatible Docker host, run a disposable deployment that — run 2027-01-01 on the Docker host: `results/exit-and-restart-2027-01-01/README.md`
  injects an engine fault, observes the failing request and in-flight outcome,
  both probes at 503, the container exit with a failure code, the restart under
  the `restart: unless-stopped` policy, and a fresh `/ready` answering 200. Include
  starting and healthy controls. Observe the actual drain and stop timing and
  separately exercise a slow or failed API call; record measured times and any
  deviations. Never use a live shared host. The README stop-grace constraint
  (660 s > 600 s inference deadline) must hold. Gate: the integration evidence
  records each observed state and control, including `docker inspect` state
  transitions.

## Close-out

- [x] Run `cargo test -p colcheia` in both feature sets, — run 2026-12-31 on the fake-engine branch: both feature sets green (`tests/fake_engine.rs` gates)
  `cargo clippy -p colcheia --all-targets -- -D warnings`,
  `cargo fmt --check`, `bash scripts/openspec-validate.sh`, and
  `uvx --from pre-commit pre-commit run --all-files`. Gate: all commands exit 0.
