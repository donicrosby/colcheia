# Startup measurement — engine-executor candidate vs the pre-refactor server

Both arms were measured in the same session on the same GPU, one after the
other, under the conditions below. Every figure is min and median over five
measured repetitions preceded by one warm-up run whose figures are discarded.

## Conditions a reader needs for these numbers

- Device: one AMD Strix Halo gfx1151 iGPU, ROCm/HIP runtime via the host
  docker socket; the server container binds `/dev/kfd` and `/dev/dri`.
- Measurement image: `docker/test-images/rocm.Dockerfile` (`colcheia-tests-rocm`
  final stage for the run, `-build` stage for the release builds; both binaries
  built `--locked --offline` inside the build stage). The candidate binary is
  built with `--no-default-features --features real-engine` (autotune off); the
  baseline binary with default features.
- Candidate: the engine-executor tree (post-refactor server: configuration →
  resolve → device → load → slot allocation → warm-up → bind; warm-up shapes
  `frontend`/`encoder`/`decoder` are compiled before the listener opens).
- Baseline: the pre-refactor server (parent of the first engine-executor
  commit): settles configuration and the device, then binds; it loads no
  engine, warms nothing, and serves no transcription route. It is env-configured
  (`WHISPER_CHECKPOINT`, `COLCHEIA_BIND`); there is no CLI.
- Model: `whisper-large-v3-turbo` local checkpoint directory; detector weights
  `silero_vad_v6.onnx` (the baseline asset) resolved beside the checkpoint.
- Compute precision: the candidate serves the model at F16 — the loader
  configures the device for the checkpoint's default float dtype, which the
  checkpoint's configuration declares as float16; the baseline loads no
  engine, so no model compute precision applies to it.
- `burn.toml` bounds kernel compile parallelism to one and keeps the
  persistent CubeCL kernel cache on; `XDG_CACHE_HOME` places it.
- Server container limits: `--memory=12g --memory-swap=12g --cpus=4`,
  `--cap-drop ALL --security-opt no-new-privileges`, `--network host`, bound to
  `127.0.0.1:18080` (a co-tenant service already holds host port 8000).
- Compile-cache states: `cold` wipes the cache directory before every run;
  `warm` reuses the directory the warm-up run populated, across all five
  measured reps.
- Each measured run serves two identical transcription requests after READY:
  mono 16-bit PCM WAV, 24 kHz, about 3.7 s, model id `whisper-1`. Request
  latency is curl's `time_total` from the host network namespace.
- Co-tenant state (docker stats for the GPU-sharing containers, amdgpu
  `mem_info_vram_used` / `mem_info_gtt_used` / `gpu_busy_percent`) was
  snapshotted before and after every run and stays in the session evidence, not
  in this document.

## Startup wall (process start to the `listening on` line), milliseconds

| arm | compile cache | n | min | median | ratio vs baseline median (same session) |
|---|---|---|---|---|---|
| candidate | cold | 5 | 1232 | 1383 | 1.38 |
| candidate | warm | 5 | 1076 | 1128 | 1.12 |
| baseline | cold | 5 | 1003 | 1003 | 1.00 |
| baseline | warm | 5 | 1002 | 1003 | 1.00 |

The pre-refactor line settles configuration and the device and binds in about
one second whether or not a compile cache exists, because it never compiles a
kernel. The candidate adds checkpoint load and the three warm-up shapes before
the listener opens; that work costs roughly 120–380 ms over the baseline at
this model, and the cold-cache penalty at startup is about a quarter of a
second (the warm-up shapes compile quickly).

## First vs second request latency after startup, seconds

| arm | compile cache | n | first request min | first request median | second request min | second request median |
|---|---|---|---|---|---|---|
| candidate | cold | 5 | 172.4 | 179.2 | 0.518 | 0.524 |
| candidate | warm | 5 | 38.4 | 40.3 | 0.532 | 0.543 |

The first request on a fresh server process pays a large one-time cost; a warm
compile cache removes most of it (about 4.4x less), but not all of it. From the
second request on, latency is stable at roughly half a second for this fixture.
The baseline arm is absent from this table because the pre-refactor router has
no transcription route: both protocol requests answer HTTP 404 in under a
millisecond. First/second request latency against the baseline is therefore
recorded as not served, not as a number.

## A served request pays no compilation

Verified with a full-depth file count of the compile-cache directory (not a
top-level count) around three served requests, twice: on a warm cache and
again on a wiped cache. Warm run: 7 files before the first request, 7 after
it, 7 after the second, 7 after the third (200, 39.0 s, then 0.54 s, 0.56 s).
Cold run (cache directory wiped first): 7 files before the first request, 7
after it, 7 after the second, 7 after the third (200, 188.8 s, then 0.53 s,
0.53 s). Serving a request writes no cache entry in either state. The
first-request cost above is startup-deferred work (kernel compilation and
one-time device state that the warm-up shapes do not cover); none of it is
written to the persistent cache while a request is served. The mechanism of
the first-request shrink is not established by this session.

The warm arm's first run is a first-request outlier — 187.1 s against the
warm arm's other four first requests at 38.4-40.7 s — and the warm median
above is computed over all five runs; the outlier is surfaced here rather
than silently absorbed into that median.

## What is not measured

- Baseline first/second request latency: the pre-refactor server serves no
  transcription route (404), so there is no baseline latency to compare.
- The mechanism of the first-request shrink: the session establishes that
  none of the cost is written to the persistent cache during a served
  request, not what makes the warm first request faster.
- Composition of the first-request cost: no profiler was attached, so the split between deferred kernel compilation and one-time device state is inferred from the cold/warm cache difference, not attributed per kernel.
- Cache-entry accounting above counts files only; it does not weigh them.
- Steady-state throughput and concurrency: one request at a time, one fixture.
- Any backend other than gfx1151 HIP, and any GPU other than this one.
- The wall a cold model home pays for the checkpoint download: not measured,
  and it joins no document. At this tree the figure does not exist to measure
  — checkpoint resolution refuses a remote reference (checkpoint resolution
  is not built here; building it is not part of this measurement), so a cold
  home cannot reach the download. The download path was attempted once and
  refused; the runner discarded the attempt's output — the session evidence
  holds only a zero-byte cold-home.out — so the refusal is not preserved.

`session.json` beside this file carries the machine-readable per-run figures
and the co-tenant snapshot references.
