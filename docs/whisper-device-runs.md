# Whisper device runs

How to build, test and benchmark the Whisper engine on a ROCm GPU.

## Running on the GPU

The crate builds and runs inside a dedicated ROCm image. The image is
multi-stage: the build stage carries the toolchain and sources, the final
stage carries only the runtime userspace and the binaries.

The container needs the ROCm devices (`/dev/kfd`, `/dev/dri`) and the
checkpoint mounted at a path the binary reads through an environment
variable. The image runs as a non-root user.

### Smoke test

After the image is built, confirm the engine loads and decodes a short clip
under the conformance harness:

```sh
cargo build --locked -p colcheia-whisper-harness \
  --no-default-features --release --bin whisper-conform
```

**Marking:** run at the tip — binary and subcommands verified via `cargo run -p colcheia-whisper-harness --no-default-features --bin whisper-conform -- --help` (output in evidence).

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

## The full-length conformance run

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

```sh
whisper-conform golden --layers
```

**Marking:** device-only — subcommand and `--layers` flag verified via `--help` (output in evidence).

## Pre-tuning the autotuner

Build `whisper-rtf` in release mode with default features (autotune on):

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
cache lives under `$XDG_CACHE_HOME/cubecl`.

## RTF measurement

### Encoder-line RTF

Build `whisper-rtf` in release mode with `--no-default-features`:

```sh
cargo build --locked -p colcheia-whisper-harness \
  --no-default-features --release --bin whisper-rtf
```

**Marking:** run at the tip — binary and subcommands verified via `cargo run -p colcheia-whisper-harness --no-default-features --bin whisper-rtf -- --help` (output in evidence).

The `serve` subcommand runs the encoder once and reports the wall time. The
host runner interleaves warm-up repetitions and timed repetitions per arm,
applies a quiet-window predicate between repetitions, and records co-tenant
snapshots and host-memory use at each repetition.

### Decode-line RTF

The `decode-serve` subcommand runs one decode and reports the wall time and
launch counts.

### Long-form RTF

The `long-form-serve` subcommand runs the full pipeline — detector,
windowing, frontend, encoder and timestamped greedy loop — and reports the
wall time. The baseline image decodes the fixture's committed audio and
writes a `.npy` file into the run's scratch directory; both arms read that
file.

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

**Marking:** run at the tip — 5 tests OK (output in evidence).

The `test_frontend_rule_derivation.py` module needs `numpy`; the plain
interpreter's error at that module's import is the missing dependency, not a
failing test.

The measurement automation's own suite runs from the measurement tooling
against a repository checkout:

```sh
uvx --with numpy python -m unittest discover -s "$MEASUREMENT_TOOLING/tests"
```

**Marking:** argv copied from the measurement tooling's own runner — `$MEASUREMENT_TOOLING` is an external path outside the repository; the command exists but the tooling path is not in this repo.
