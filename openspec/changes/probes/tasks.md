# Tasks: probes

Every item is one card's concern and ends in a `Gate:` run at the item's
tip. The host tests are the proof; a device run is never a gate.

## 1. The serving state and the two probe routes

- [ ] 1.1 Add the process-wide serving-state value — starting, ready,
  unhealthy (the fault latch), stopping — written by the startup, the
  worker loop's latch and the shutdown trigger, and rendered by the two
  probe handlers; the admission's latched refusal reads the same value.
  Files: `crates/colcheia-audio-server/src/admit.rs` (the latch folds into
  the state) and a new `crates/colcheia-audio-server/src/probes.rs`. Add
  `GET /health` and `GET /ready`, each answering the phase's status and
  one-word body, registered outside the bearer middleware; other methods
  answer 405; the paths appear nowhere in `GET /v1/models`; a probe
  touches no engine, queue, counter or limit and emits no `info`
  request-log line. Host tests in
  `crates/colcheia-audio-server/tests/probes.rs`:
  `health_is_healthy_when_ready`, `ready_is_ready_when_loaded`,
  `probe_methods_are_405`, `probes_answer_without_a_token`,
  `load_does_not_change_readiness`, `the_models_list_names_no_probe_path`.
  Gate: `cargo test -p colcheia-audio-server --test probes`

## 2. The listener binds before the engine loads

- [ ] 2.1 Reorder the startup: the listener binds after the configuration
  is read and accepted and before the device opens and the model loads;
  `GET /ready` answers 503 `starting` and `GET /health` 200 `healthy`
  throughout the load; a transcription request during the load is refused
  503 `service_unavailable_error` with `Retry-After`; a failed load still
  ends the process with the typed startup error. The engine-executor
  change's bind-after-load order and its `bind_follows_warm_up` proof
  reconcile to this order when both land; readiness turns `ready` once the
  engine is loaded and warm. Files:
  `crates/colcheia-audio-server/src/main.rs`,
  `crates/colcheia-audio-server/src/startup.rs`. Host tests:
  `probes_answer_during_the_load`, `transcription_during_load_is_503`,
  `a_failed_load_exits_with_the_typed_error`.
  Gate: `cargo test -p colcheia-audio-server --test probes`

## 3. The latch renders unhealthy on both probes

- [ ] 3.1 With the fault latch set, `GET /health` and `GET /ready` answer
  503 `unhealthy`, and the latched process keeps answering probes. Host
  tests: `latched_health_is_unhealthy`, `latched_ready_is_unhealthy`.
  Gate: `cargo test -p colcheia-audio-server --test probes`

## 4. Graceful shutdown drains with readiness withdrawn

- [ ] 4.1 On the termination signal the state becomes stopping:
  `GET /ready` answers 503 `stopping`, `GET /health` keeps answering per
  the latch, new transcription requests are refused 503 with
  `Retry-After`, in-flight requests run to completion, and the process
  exits. Files: `crates/colcheia-audio-server/src/main.rs`. Host tests:
  `shutdown_drains_with_stopping`, `a_new_request_during_drain_is_503`.
  Gate: `cargo test -p colcheia-audio-server --test probes`

## 5. The listener-only build answers the probes

- [ ] 5.1 The `--no-default-features` build serves the two probe routes,
  answering 200 `healthy` and 200 `ready` once bound: nothing loads and
  nothing latches in that build (the design records the decision). Files:
  `crates/colcheia-audio-server/src/main.rs`. Host test:
  `listener_only_probes_are_healthy_and_ready`.
  Gate: `cargo test -p colcheia-audio-server --no-default-features --test probes`

## 6. The server README documents the probes

- [ ] 6.1 The server README documents the two endpoints and their state
  words — evergreen: no figure, no date, no build detail. Files:
  `crates/colcheia-audio-server/README.md`.
  Gate: `grep -q '/health' crates/colcheia-audio-server/README.md && grep -q '/ready' crates/colcheia-audio-server/README.md`

## 7. Close-out

- [ ] 7.1 Run the full gates at the tip: `cargo test -p
  colcheia-audio-server` in both feature sets, `cargo clippy -p
  colcheia-audio-server --all-targets -- -D warnings`, `cargo fmt
  --check`, `bash scripts/openspec-validate.sh`, and `uvx --from
  pre-commit pre-commit run --all-files`.
  Gate: every command above exits 0.
