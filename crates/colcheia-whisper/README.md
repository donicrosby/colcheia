# Whisper encoder

## Running on the GPU

Run the ignored encoder smoke test in a throwaway ROCm container. Set
`WHISPER_CHECKPOINT` to a host directory containing `model.safetensors`,
`XDG_CACHE_HOME` to a persistent host cache directory,
`WHISPER_IMAGE` to the pinned ROCm image. `WHISPER_GPU_GID` is the host group
that can access `/dev/kfd` and `/dev/dri`.

The smoke-test container has a 6 GiB memory limit and no swap allowance. Its
watchdog aborts at the 3 GiB process-tree RSS budget or 6 GiB of GTT growth
(whichever is reached first); the host must have at least 40 GiB
`MemAvailable` before and during the autotune-off run. The full-length
conformance results record a 1.79 GB process-tree RSS / 1.72 GB GTT-delta peak
under a 12 GiB cgroup limit.
The 40 GiB `MemAvailable` floor is a separate host-availability guard, not a
measure of either cgroup use or GTT growth. The GTT bound is sampled against
`/sys/class/drm` inside the container. The probe's default floor is 80 GiB;
the autotune-off invocation below explicitly overrides it to 40 GiB. Build the
test with `--no-default-features` to disable the Burn-CubeCL attention
autotuner.
`burn.toml` bounds kernel compile parallelism to one and enables the persistent
CubeCL kernel cache; `XDG_CACHE_HOME` places it under the mounted cache
directory.

The autotuner is the observed memory and time cost: the autotune-on full-length
forward did not complete within 43 minutes, while the same full-length
forward with autotuning disabled completed at 1.79 GB RSS and 1.72 GB GTT
delta under a 12 GiB cgroup. The 40 GiB `MemAvailable` floor is rechecked by
the watchdog throughout the run.

```sh
docker run --rm \
  --device /dev/kfd --device /dev/dri \
  --group-add video --group-add "${WHISPER_GPU_GID}" \
  --memory=6g --memory-swap=6g \
  --workdir /repo/crates/colcheia-whisper \
  -e XDG_CACHE_HOME=/cache \
  -e LD_LIBRARY_PATH=/opt/rocm/core-7.13/lib \
  -e WHISPER_CHECKPOINT=/checkpoint \
  -e WHISPER_PROBE_MAX_RSS_BYTES=3221225472 \
  -e WHISPER_PROBE_MAX_GTT_DELTA_BYTES=6442450944 \
  -e WHISPER_PROBE_MIN_MEM_AVAILABLE_BYTES=42949672960 \
  -v "${WHISPER_CHECKPOINT}:/checkpoint:ro" \
  -v "${XDG_CACHE_HOME_HOST}:/cache" \
  -v "${WHISPER_REPO}:/repo:ro" \
  -v "${WHISPER_TARGET}/debug/deps:/test-bin:ro" \
  "${WHISPER_IMAGE}" sh -c '
    mkdir -p /cache/cubecl
    python3 scripts/whisper_memory_probe.py \
      /tmp/whisper-memory.jsonl -- \
      /test-bin/colcheia_whisper-<test-hash> \
      loader::tests::checkpoint_load_and_zero_mel_forward_produce_finite_encoder_output \
      --exact --ignored --test-threads=1'
```

The `<test-hash>` binary is produced by `cargo test --locked --no-run`; use the
matching `colcheia_whisper-*` executable in the target directory. The probe
record is written under `/tmp` in the container and is not committed. Build
with `cargo test --locked --no-default-features --no-run --package
colcheia-whisper`; a measurement build is the default build (the attention
autotuner is a default feature).

## The full-length conformance run

`whisper-conform` runs the conformance sub-tests (`golden`, `frontend`,
`property`) on the same container invocation. The full-length `golden` sub-test
peaks at 1.79 GB process-tree RSS and 1.72 GB GTT delta on the
`--no-default-features` build, so it fits the smoke budget. Build it with
`cargo build --locked --no-default-features --bin whisper-conform` and mount
the binary at `/conform`; the candidate tensors are written under
`results/raw/` in the mounted repository.

```sh
docker run --rm \
  --device /dev/kfd --device /dev/dri \
  --group-add video --group-add "${WHISPER_GPU_GID}" \
  --memory=6g --memory-swap=6g \
  --workdir /repo/crates/colcheia-whisper \
  -e XDG_CACHE_HOME=/cache \
  -e LD_LIBRARY_PATH=/opt/rocm/core-7.13/lib \
  -e WHISPER_CHECKPOINT=/checkpoint \
  -e CONFORM_RESULTS_DIR=/out \
  -v "${WHISPER_CHECKPOINT}:/checkpoint:ro" \
  -v "${XDG_CACHE_HOME_HOST}:/cache" \
  -v "${WHISPER_REPO}:/repo:ro" \
  -v "${WHISPER_TARGET}/debug/whisper-conform:/conform:ro" \
  -v "${WHISPER_REPO}/crates/colcheia-whisper/results/raw:/out" \
  "${WHISPER_IMAGE}" sh -c '
    mkdir -p /cache/cubecl
    /conform golden'
```

The default (autotune-on) build of the same sub-test does not complete in
45 minutes at a 12 GiB budget on this box, and aborts the 6 GiB budget at
6.46 GB RSS; `results/conformance.md` carries the measured numbers.

## Encoder-line RTF

`whisper-rtf` times a full encoder forward and produces the instrumented
breakdown; `scripts/run_rtf_measurement.py` drives it against the CTranslate2
baseline in a throwaway container and writes the raw per-rep evidence under
`results/raw/rtf-host/`. The measured record is `results/rtf.md`.

Build the candidate binary inside the pinned ROCm image as a release build with
`--no-default-features` (the autotune-off path every conformance number uses):

```sh
cargo build --locked --no-default-features --release --bin whisper-rtf
```

Then run the guarded host runner with the same host variables the smoke test
uses plus the checkpoint's sha256 sidecar; it starts the candidate and the
baseline container in turn, interleaves the arms, applies the quiet-window
predicate and the memory watchdog to every rep, and writes
`results/raw/rtf-host/raw.jsonl` plus a `timing-summary.json`:

```sh
WHISPER_CHECKPOINT_HOST=<checkpoint dir> \
WHISPER_CHECKPOINT_SHA=<checkpoint dir>/<name>.sha256 \
WHISPER_CACHE_HOST=<persistent cache dir> \
WHISPER_TARGET_HOST=<cargo target dir> \
WHISPER_GPU_GID=<host group for /dev/kfd and /dev/dri> \
WHISPER_RTF_BINARY=/target/release/whisper-rtf \
python3 scripts/run_rtf_measurement.py
```

`scripts/autotune_characterization.py` runs one bounded autotune-on forward
under the documented cgroup and watchdog with `CUBECL_DEBUG_LOG` set, and
records where the tuner was when its wall cap fired. Both scripts are
development tooling and are not part of the crate's shipped dependency set.