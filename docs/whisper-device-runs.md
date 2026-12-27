# Whisper device runs

How to build, test and benchmark the Whisper engine on a ROCm GPU.

## Running on the GPU

The crate builds and runs inside a dedicated ROCm image. The image is
multi-stage: the build stage carries the toolchain and sources, the final
stage carries only the runtime userspace and the binaries. No toolchain,
source tree, build directory or package cache ships in the final image.

The container needs the ROCm devices (`/dev/kfd`, `/dev/dri`) and the
checkpoint mounted at a path the binary reads through an environment
variable. The image runs as a non-root user.

### Smoke test

After the image is built, confirm the engine loads and decodes a short clip
under the conformance harness. The binary is `whisper-conform` from the
harness crate (`crates/colcheia-whisper-harness`), built in release mode
with `--no-default-features` (autotune off):

```sh
cargo build --locked -p colcheia-whisper-harness \
  --no-default-features --release --bin whisper-conform
```

**Marking:** run at the tip — binary and subcommands verified via `cargo run -p colcheia-whisper-harness --no-default-features --bin whisper-conform -- --help` (output in evidence).

The smoke test runs inside the container:

```sh
docker run --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" \
  --security-opt seccomp=unconfined \
  -e MODEL=/checkpoint \
  -v "$WHISPER_CHECKPOINT_HOST:/checkpoint:ro" \
  "$WHISPER_IMAGE" \
  whisper-conform golden
```

**Marking:** device-only — binary and `golden` subcommand verified via `--help` (output in evidence).

The `golden` subcommand runs every committed golden case and reports the
per-case logit-margin mean and minimum. A passing run prints a summary line
with the count of cases and the gate threshold; a failing case names the
file and the margin.

## The full-length conformance run

The full conformance harness proves the engine against the reference
implementation on a longer fixture. It runs three scoring modes:

- **Golden** (`golden`): the committed reference tensors, byte for byte,
  on a short clip. The gate is the logit-margin mean across cases.

- **Frontend** (`frontend`): the log-mel spectrogram against the reference
  model's own frontend output, on the full-length fixture. The gate is the
  per-bin absolute error against the reference spectrogram.

- **Property** (`property`): every property the spec names — the token
  identity of the encoder's output under greedy decode, the per-layer
  encoder hidden-state correlation, the cross-attention key-value cache
  identity at every layer and every step, the decoder's per-step logit
  identity and the final transcript identity — all on the full-length
  fixture.

Run from the container:

```sh
docker run --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" \
  --security-opt seccomp=unconfined \
  -e MODEL=/checkpoint \
  -v "$WHISPER_CHECKPOINT_HOST:/checkpoint:ro" \
  "$WHISPER_IMAGE" \
  whisper-conform golden
```

**Marking:** device-only — binary and `golden` subcommand verified via `--help` (output in evidence).

The conformance sub-tests are `golden`, `frontend`, `property`, `loader`,
`decoder-golden`, `decoder-golden-incremental`, `decoder-cache-identity`,
`decoder-greedy`, `decoder-beam <width>`, `decoder-batch-invariance`,
`decoder-timestamped`, `frontend-short`, `long-form`, and `detector`. There
is no `all` subcommand; each sub-test is run individually. The record of
truth is `crates/colcheia-whisper-harness/results/conformance.md`.

### Per-layer scoring

The `--layers` flag on `golden` or `decoder-golden` scores each layer's
hidden state against the reference, independently of the other layers:

```sh
whisper-conform golden --layers
```

**Marking:** device-only — subcommand and `--layers` flag verified via `--help` (output in evidence).

The record carries the per-layer correlation figures with their conditions
(model, precision, fixture length).

## Pre-tuning the autotuner

CubeCL's autotuner profiles each kernel at its first invocation and caches
the chosen configuration. A cold run pays the profile cost on the first
request. Pre-tuning runs every kernel the engine calls on a representative
input so the cache is warm before the first client request.

Pre-tuning is done by running `whisper-rtf` in `serve` mode with autotune on
(default features) and sending a `{"operation":"warmup"}` command on stdin.
It drives one encoder forward pass, one decode step and one long-form window
through the detector, the frontend, the encoder and the decoder, covering
every autotuned kernel. Build it in release mode with default features
(autotune on):

```sh
cargo build --locked -p colcheia-whisper-harness \
  --release --bin whisper-rtf
```

**Marking:** run at the tip — binary and subcommands verified via `cargo run -p colcheia-whisper-harness --bin whisper-rtf -- --help` (output in evidence).

Run inside the container with a persistent cache directory:

```sh
docker run --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" \
  --security-opt seccomp=unconfined \
  -e MODEL=/checkpoint \
  -e XDG_CACHE_HOME=/cache \
  -v "$WHISPER_CHECKPOINT_HOST:/checkpoint:ro" \
  -v "$WHISPER_CACHE_HOST:/cache" \
  "$WHISPER_IMAGE" \
  sh -c 'printf '\''{"operation":"warmup"}\n'\'' | whisper-rtf serve'
```


**Marking:** device-only — binary and `serve` subcommand verified via `--help` (output in evidence).

The cache directory persists across runs; mount it read-write. The CubeCL
cache lives under `$XDG_CACHE_HOME/cubecl` (`burn.toml` enables the
persistent kernel cache).

## RTF measurement

The real-time factor (RTF) measurement compares the engine's wall time
against the CTranslate2 baseline on the same GPU in the same session.
The measurement runs through the harness binary `whisper-rtf` and a host
runner that interleaves the arms.

### Encoder-line RTF

The encoder-line measurement times the encoder's forward pass on the
full-length fixture's mel spectrogram. The baseline is the CTranslate2
encoder in a dedicated container. Both arms read the same mel spectrogram
from a file the baseline writes once at the start of the session.

Build `whisper-rtf` in release mode with `--no-default-features`:

```sh
cargo build --locked -p colcheia-whisper-harness \
  --no-default-features --release --bin whisper-rtf
```

**Marking:** run at the tip — binary and subcommands verified via `cargo run -p colcheia-whisper-harness --no-default-features --bin whisper-rtf -- --help` (output in evidence).

The `serve` subcommand runs the encoder once and reports the wall
time. The host runner interleaves ten warm-up repetitions and five timed
repetitions per arm, applies a quiet-window predicate between repetitions,
and records co-tenant snapshots and host-memory use at each repetition.

### Decode-line RTF

The decode-line measurement times the cross-attention decode loop on the
full-length fixture's encoder hidden state. The `decode-serve` subcommand
runs one decode and reports the wall time and launch counts. The host
runner applies the same interleaving and quiet-window discipline as the
encoder line.

### Long-form RTF

The long-form measurement times the full pipeline — detector, windowing,
frontend, encoder and timestamped greedy loop — on a longer fixture. The
`long-form-serve` subcommand runs the composition and reports the wall time.
The host runner interleaves ten warm-ups and five timed repetitions per arm
against the CTranslate2 baseline's own chunked transcription, on the same
fixture recording.

The baseline image decodes the fixture's committed audio with the library's
own reader and writes the `(1, N)` little-endian f32 `.npy` file into the
run's scratch directory; both arms read that file. The detector weights are
mounted from the host and read through the `VOICE_ACTIVITY_BASELINE_WEIGHTS`
variable.

### The runner

The measurement tooling outside the repository includes a host runner that
starts the baseline and candidate containers in turn, interleaves the arms,
applies the quiet-window predicate and memory watchdog to every repetition,
and writes raw per-repetition evidence and summary JSON files.

The runner records RSS and GTT delta in its per-call watchdog output. Both
watchdogs abort when host memory use exceeds 90 percent of the system's or a
reading cannot be taken, including during warm-ups.

The record of truth is `crates/colcheia-whisper-harness/results/rtf.md`.
Each figure's conditions — model, batch size, precision, fixture length,
beam size where applicable — are stated beside it.

### Beam-search RTF

With `--beams N` (N ≥ 2), the decode runs beam search instead of greedy
decoding. The launch-count report adds `num_beams`; the timed decode sample
names `num_beams` and the top beam's generated length.

## Host test suite

The scripts' host suite runs by discovery:

```sh
uvx --with numpy python -m unittest discover -s crates/colcheia-whisper/scripts/tests
```

**Marking:** run at the tip — 5 tests OK in 0.028 s (output in evidence).

The `test_frontend_rule_derivation.py` module needs `numpy`; the plain
interpreter's error at that module's import is the missing dependency, not a
failing test.

The measurement automation's own suite runs from the measurement tooling
against a repository checkout:

```sh
uvx --with numpy python -m unittest discover -s "$MEASUREMENT_TOOLING/tests"
```

**Marking:** argv copied from the measurement tooling's own runner — `$MEASUREMENT_TOOLING` is an external path outside the repository; the command exists but the tooling path is not in this repo.
