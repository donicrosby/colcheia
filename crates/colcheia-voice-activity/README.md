# Voice-activity detector

A model-independent voice-activity detector: one speech probability per
512-sample frame of 16 kHz audio, with streaming context and recurrent state
carried across frames. Two weights files are supported — the detector release's
safetensors export and the speed baseline's bundled ONNX file — and the
repository bundles neither; `src/lib.rs` carries the design and the loader that
proves every tensor key before any weights load.

## Running the tests

One environment variable names the runtime, and the whole suite is one command:

```
COLCHEIA_BACKEND=hip cargo test -p colcheia-voice-activity
```

The variable accepts `cpu`, `hip` and `cuda`. Unset or empty selects the CPU
runtime, so plain `cargo test -p colcheia-voice-activity` is the same suite on
the CPU. The test build compiles all three runtimes in unconditionally — each
resolves its driver library at run time — so the variable alone switches
runtimes: no feature flag and no rebuild.

Every integration test prints `<test name> [<runtime>]` as its first output
line; `cargo test -p colcheia-voice-activity -- --nocapture` shows it, so a
run's output names the runtime that produced each result.

### A named runtime fails loudly, never silently

The variable is a requirement, never a suggestion: nothing falls back to the
CPU and nothing is skipped, because a run that quietly used another runtime
would report a result it did not produce. A selection that cannot be honoured
fails every test with one message naming the runtime and what to fix.

- A value the build does not know is rejected with the names it does know:
  `COLCHEIA_BACKEND value "rocm" names no compiled-in runtime; known runtime
  names are cpu, hip, cuda`.
- A named runtime whose driver library cannot be loaded names the fix —
  `hip driver library could not be loaded: install ROCm or set
  ROCM_PATH/HIP_PATH` for `hip`, `cuda driver library could not be loaded:
  install the CUDA driver (libcuda) or set LD_LIBRARY_PATH to the directory
  that holds it` for `cuda` — with the driver's own error appended when it
  reports one.
- A driver that loads but finds no device fails with
  `hip device absent: 0 devices`, or `cuda device absent: 0 devices`.

### Fixture variables

Inputs that are not committed are named by environment variables; a test whose
variable is unset prints which one to set and passes without asserting, so a
checkout without the weights still runs the rest of the suite.
`golden/PROVENANCE.json` records each weights file's sha256 and byte count and
every committed fixture's digest.

- `VOICE_ACTIVITY_RELEASE_WEIGHTS` — the detector release's safetensors
  weights file.
- `VOICE_ACTIVITY_BASELINE_WEIGHTS` — the speed baseline's bundled ONNX
  weights file.
- `VOICE_ACTIVITY_GOLDEN_DIR` — the crate's golden directory, which the device
  integration tests read their waveforms and oracle dumps from.
- `VOICE_ACTIVITY_PROBABILITY_DIR` — a writable directory the default-device
  test writes its probability arrays into; the F16 test reads them back, so
  the default-device test runs first.
- `VOICE_ACTIVITY_GOLDEN_DIFFERENCES` — a directory the golden tests write
  every measurement into as JSON; the golden's provenance takes its numbers
  from there.

The dated record of the suite's device run — conditions, counts, the memory
watchdog's reading and the co-tenant state — is `results/device-run.md`.

## The boundary with timing measurement

The suite is a correctness instrument, not a timing instrument: its device use
is a check inside its own process, and a passing run says the detector agrees
with its oracles on the selected runtime, not how fast the machine runs it.

Timing follows its own discipline, in the benchmark harness: the clock stops
only after the device has finished, through the selected runtime's own
synchronization, and a figure is compared against a baseline saved on the same
runtime in the same session — never across runtimes.
