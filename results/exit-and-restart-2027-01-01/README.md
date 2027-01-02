# Exit and restart under the restart policy — proof record (2027-01-01)

A disposable container ran the fake-engine build (`--features fake-engine`, never
the serving image) as its only process, under the same restart policy the compose
file sets (`restart: unless-stopped`) and a healthcheck of the same shape. The
binary was built from the tree at `1d3b7f63` (the base image matched the build
host's libc). Nothing else on the host was touched; the container was removed
afterwards. The raw transcript is `transitions.txt` beside this file.

## Sequence

1. Start. `the transcription engine is constructed engine=fake`, `colcheia listening
   on 0.0.0.0:8000`; `/ready` 200, `/health` 200; the healthcheck reports `healthy`.
2. Baseline request: 200 `{"text":"Good morning."}`.
3. Inject: `touch /tmp/colcheia-fault` inside the container.
4. The next request: the fake reports an engine fault. The request gets the
   existing redacted 500 (`status=500 error_class="server_error"`); the latch
   fires; the server logs `shutting down after an engine fault trigger="engine_fault"`
   and, when the drain completes, `shutdown drained drain_ms=0` (no in-flight
   work at that moment). The process exits with a failure code — the
   `fake-engine` feature test asserts the code (`tests/fake_engine.rs`: exit
   within 10 s of the marker).
5. The daemon restarts the container under the policy: `restarts 0 -> 1`, the
   finished and started timestamps 0.4 s apart.
6. Fresh start: `engine=fake` again, listening; `/ready` 200, `/health` 200.

The marker file persists across the restart (the container's filesystem is kept),
so the restarted server faults on its next request by design; the restart policy
then restarts it again — the loop the design describes, bounded by Docker's own
restart backoff (doubling from 100 ms, capped at one minute).

## What this proves and what it does not

Proven: a latched engine produces the redacted 500, the drain, the process exit,
the restart under `unless-stopped`, and a fresh ready server — the fault-recovery
requirement's recovery scenario, on a real container runtime. Not exercised here:
an in-flight stream at the moment of the fault (the process-level tests cover it:
a request in flight is answered by its existing deadline or error path) and the
failure exit code itself, which the feature test asserts on the same binary.
