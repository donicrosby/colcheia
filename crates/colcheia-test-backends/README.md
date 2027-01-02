# colcheia-test-backends

Run-time backend selection for the integration tests and the benchmark
harness: one environment variable names the runtime, and every test
reports which runtime produced its result.

## What it does

`COLCHEIA_BACKEND` names the runtime the tests run on: `cpu`, `hip` or
`cuda`. Unset or empty selects the CPU runtime. The build compiles all
three runtimes in unconditionally — each resolves its driver library at
run time — so the variable alone switches runtimes: no feature flag and
no rebuild.

A named runtime is a requirement, never a suggestion. The driver library
is probed first, the device count second, and only then is the framework
device constructed. An unknown name, a driver library that cannot be
loaded and a runtime with zero devices each fail every test with one
message naming the runtime and what to fix; nothing falls back to the
CPU and nothing is skipped, because a run that quietly used another
runtime would report a result it did not produce.

## What lives here

- `Backend` and its resolution (`resolve`, `selected`), the probed device
  construction (`device`, `try_device`), and `BackendError` — each
  refusal carries its remedy.
- `report`: the one call a test makes first; it prints
  `<test name> [<runtime>]` and returns the selected `Backend`.
- `BACKEND_VAR`: the variable's name, defined once.
- `FaultOnMarker` and `FAULT_MARKER`: the fake transcription engine.

Belongs elsewhere: production code never names a runtime — the variable
is where a runtime is declared. The serving device factory in
`colcheia-executor` runs its own probe with its own refusal.

## The fake transcription engine

`FaultOnMarker` answers one fixed segment per call, or fails with the
device fault the server's engine-fault latch recognizes. A call fails
while the marker file `/tmp/colcheia-fault` exists at call time; the
serving tests configure the engine to fail every call instead, recording
each call to a file and holding it in flight before it fails.

The server's opt-in `fake-engine` build constructs this engine in place
of the model load, so a deployment proof can fault the server without a
checkpoint or a device.

## Using it

A test calls `report("the_test_name")` as its first statement and takes
its device from the returned `Backend`. The selection is read once per
process, so every test in a run selects the same runtime. `selected`
panics with the refusal message when the variable names an unusable
runtime: the panic is the run's failure message, repeated for every
test, and that is deliberate.

## What it does not do

It installs no drivers and skips no test: a machine without the named
runtime fails loudly. It is a test-and-benchmark facility; the server
compiles it in only under the opt-in `fake-engine` feature.
