# Whisper encoder

## Running on the GPU

Run the ignored encoder smoke test in a throwaway ROCm container. Set
`WHISPER_CHECKPOINT` to a host directory containing `model.safetensors`,
`XDG_CACHE_HOME` to a persistent host cache directory,
`WHISPER_IMAGE` to the pinned ROCm image. `WHISPER_GPU_GID` is the host group
that can access `/dev/kfd` and `/dev/dri`.

The container has a 6 GiB memory limit and no swap allowance. The test
watchdog aborts at 3 GiB process-tree RSS or 6 GiB GTT growth (whichever is
reached first); the host must have at least 80 GiB `MemAvailable` before and
during the run. The GTT bound is sampled against `/sys/class/drm` inside the
container. Build the test with `--no-default-features` to disable the
Burn-CubeCL attention autotuner. `burn.toml` bounds kernel compile
parallelism to one and enables the persistent CubeCL kernel cache; `XDG_CACHE_HOME`
places it under the mounted cache directory.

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
  -e WHISPER_PROBE_MIN_MEM_AVAILABLE_BYTES=85899345920 \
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
colcheia-whisper`; then enable `--features autotune` only for measurement runs.