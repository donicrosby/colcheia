# Whisper encoder

Every module is built from the checkpoint's configuration — the
`config.json`, `generation_config.json` and `preprocessor_config.json` files
beside `model.safetensors` — and the engine refuses a configuration it does
not build. Every dimension the modules are built to — the model width, the
layer and head counts, the mel-bin count, the position tables — is read from
that record rather than compiled into the crate. On every build the attention
call launches the fused routine directly through cubek's selection at the
pins, without the tuner.

## Running on the GPU

Run the ignored encoder smoke test in a throwaway ROCm container. Set
`WHISPER_CHECKPOINT` to a host directory containing `model.safetensors`,
`config.json`, `generation_config.json` and `preprocessor_config.json`,
`XDG_CACHE_HOME` to a persistent host cache directory,
`WHISPER_IMAGE` to the pinned ROCm image. `WHISPER_GPU_GID` is the host group
that can access `/dev/kfd` and `/dev/dri`; `WHISPER_REPO_HOST` is the engine
repository's checkout and `WHISPER_TOOLING_HOST` the measurement tooling
directory, and the measurement commands below read both.

`whisper-conform` refuses a checkpoint whose `config.json` sha256 is not the one
`golden/PROVENANCE.json` records: the expected shapes it reads from the record
belong to the committed golden fixture, so the guard names both hashes and exits
before any sub-test runs a forward. The field is the generator's `config_sha256`
(`scripts/make_golden.py` records it beside `model_revision`).

The smoke-test container has a 6 GiB memory limit and no swap allowance. The
probe aborts the run when the host's memory in use exceeds 90 percent of the
system's; the process tree's resident memory, the GTT delta and VRAM are
recorded and never trip it. The full-length conformance results
record a 1.79 GB process-tree RSS / 1.72 GB GTT-delta peak under a 12 GiB
cgroup limit; with the stem as an F32 unfold + GEMM (spec §4.2) the same
sub-test peaks at 1.70 GB RSS / 1.80 GB GTT delta.
The autotune-on forward measured 7.0 GB process-tree RSS / 1.5 GB GTT delta
under its 12 GiB cgroup. The GTT and VRAM counters are read from
`/sys/class/drm` inside the container. The attention call launches the fused
routine directly on every build; a call the routines decline runs burn's
attention (the fallback) for that call and is counted, and the conformance and
timing summaries carry the count. Each decoder LayerNorm launches the engine's
fused kernel on every build; a call it declines runs burn's composed LayerNorm
for that call and is counted. Build the
test with `--no-default-features`, which still disables the tuner for the
other ops and remains the measured build.
`burn.toml` bounds kernel compile parallelism to one and enables the persistent
CubeCL kernel cache; `XDG_CACHE_HOME` places it under the mounted cache
directory.

The autotuner is the observed memory and time cost: the autotune-on full-length
forward did not complete within 43 minutes, while the same full-length
forward with autotuning disabled completed at 1.79 GB RSS and 1.72 GB GTT
delta under a 12 GiB cgroup. The probe aborts the run when the host's memory
in use exceeds 90 percent of the system's; the process tree's resident memory,
the GTT delta and VRAM are recorded and never trip it.

Both commands run with autotuning disabled (`--no-default-features`). The
new ignored device test, `device_fused_layernorm_matches_composed`, lives in
`tests/layernorm_direct.rs` and is run separately with `--nocapture` to retain its
per-shape evidence lines. The checkpoint tests are
split so no two share a process: the header, key-proof and host `flex` loader
tests run together on the host, and the device smoke test runs alone in the
container (a sibling `flex` test would lock the process-wide default float
dtype before the F16 load configuration). First, every non-device checkpoint
test runs in one host command; `--skip device_` names the new device test, and
the other skips name the encoder smoke test and attention-counts byte-identity
test for their separate invocations below:

```sh
WHISPER_CHECKPOINT=<checkpoint dir> \
  cargo test --locked -p colcheia-whisper --no-default-features -- \
  --ignored --skip zero_mel_forward_produces_finite_encoder_output \
  --skip hoisted_counts_are_byte_identical --skip device_
```

That command also runs the second-configuration state-name proof
(`second_checkpoint_state_names_match_reference`): it builds the encoder and
decoder from the committed `openai/whisper-small` configuration and compares the
module tree's state paths against the reference's own `state_dict()` keys
(committed under `golden/second_config/`). It reads the fixture and needs no
`WHISPER_CHECKPOINT`; run it alone with:

```sh
cargo test --locked -p colcheia-whisper --no-default-features -- \
  --ignored second_checkpoint_state_names_match_reference
```

Then the device smoke test alone, in the throwaway ROCm container:

```sh
docker run --rm \
  --device /dev/kfd --device /dev/dri \
  --group-add video --group-add "${WHISPER_GPU_GID}" \
  --memory=6g --memory-swap=6g \
  --workdir /repo/crates/colcheia-whisper \
  -e XDG_CACHE_HOME=/cache \
  -e LD_LIBRARY_PATH=/opt/rocm/core-7.13/lib \
  -e WHISPER_CHECKPOINT=/checkpoint \
  -e WHISPER_PROBE_MAX_SYSTEM_MEM_USED=0.90 \
  -v "${WHISPER_CHECKPOINT}:/checkpoint:ro" \
  -v "${XDG_CACHE_HOME_HOST}:/cache" \
  -v "${WHISPER_REPO_HOST}:/repo:ro" \
  -v "${WHISPER_TOOLING_HOST}:/tooling:ro" \
  -v "${WHISPER_TARGET}/debug/deps:/test-bin:ro" \
  "${WHISPER_IMAGE}" sh -c '
    mkdir -p /cache/cubecl
    python3 /tooling/whisper_memory_probe.py \
      /tmp/whisper-memory.jsonl -- \
      /test-bin/device_smoke-<test-hash> \
      zero_mel_forward_produces_finite_encoder_output \
      --exact --ignored --test-threads=1'
```

The `<test-hash>` binary is produced by
`cargo test --locked --no-default-features --no-run --test device_smoke --package
colcheia-whisper`; use the matching `device_smoke-*` executable in the target
directory. The probe record is written under `/tmp` in the container and is not
committed. A measurement build is the `--no-default-features` build (the
attention autotuner is a default feature, but it no longer decides the
attention path).


## The full-length conformance run

`whisper-conform` runs the conformance sub-tests (`golden`, `frontend`,
`property`, the decoder set `decoder-golden`, `decoder-golden-incremental`,
`decoder-cache-identity [--beams <width>]`, `decoder-greedy`, `decoder-beam <width>`,
`decoder-batch-invariance`, and the long-form set `decoder-timestamped`,
`frontend-short`, `long-form`, `detector`) on the same container invocation. A
voice fixture set is selected through
`CONFORM_GOLDEN_DIR=golden/voice/<name>/`, and the guard reads the golden root's
`PROVENANCE.json` under `CONFORM_GOLDEN_ROOT` (default `golden`). The full-length
`golden` sub-test
peaks at 1.79 GB process-tree RSS and 1.72 GB GTT delta on the
`--no-default-features` build (1.70 GB / 1.80 GB with the stem as an F32
unfold + GEMM), so it fits the smoke budget; the decoder sub-tests peak at
1.7 GB process-tree RSS and 2.06 GiB (2.21 GB) GTT delta; the decoder line's
decode run (encoder + greedy decode of the golden mel) peaks at 1.084 GiB
(1.164 GB) process-tree RSS and 1.930 GiB (2.072 GB) GTT delta. Build it with
`cargo build --locked --no-default-features --bin whisper-conform` and mount
the binary at `/conform`; the candidate tensors are written under
`results/raw/` in the mounted repository.

Token-ID-to-text decoding uses the checkpoint's `tokenizer/tokenizer.json`
(committed under `crates/colcheia-whisper/tokenizer/`, sha256
`297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd`), parsed
with `serde_json`: the byte-level vocabulary the file defines, special tokens
dropped as `decode(skip_special_tokens=True)` does, no tokenizer dependency.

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

Substitute any sub-test name for `golden` in the same invocation. Run each
device sub-test alone on the GPU, with a co-tenant snapshot before and after
(`docker stats --no-stream` plus `mem_info_vram_used`, `mem_info_gtt_used`
and `gpu_busy_percent` under `/sys/class/drm/card*/device`): the GTT delta is
recorded, but it does not trip the host-memory watchdog.

### The long-form sub-tests

The four long-form sub-tests read their references from the fixture set the
golden-directory variable selects and the files the variable names:

- `CONFORM_GOLDEN_DIR=golden/voice/<name>/ CONFORM_GOLDEN_ROOT=golden
  whisper-conform decoder-timestamped` runs the timestamped greedy loop on the
  set's `mel_input_f16.npy` and compares the post-prefix ids and the paired
  segments with `decoder_timestamped_fp32.npy` and
  `decoder_timestamped_segments.json`.
- `CONFORM_GOLDEN_DIR=golden/voice/librispeech-scarlet-letter-window/
  whisper-conform frontend-short` reads the set's `waveform_f32.npy`
  `(1, 96000)`, `frontend_logmel_fp64.npy` and `frontend_logmel_fp32.npy`,
  runs the padded frontend and reports the padding region's maximum absolute
  difference (frames 602 and on) beside the whole-mel percentiles.
- `long-form` runs the long-form entry point with its defaults on the fixture's
  waveform. `CONFORM_WAVEFORM` names a `(1, N)` little-endian f32 `.npy` of the
  fixture's samples; its data bytes must hash to the input sha256 the set's
  `decoder_timestamped_windows.json` records, or the sub-test refuses before
  any decode. `VOICE_ACTIVITY_BASELINE_WEIGHTS` names the detector file (an
  operator-supplied input, never committed). The window set's committed
  `waveform_f32.npy` is used directly; each other set's waveform is written to
  scratch from its committed audio by the baseline image's own reader, and
  nothing of it is committed:

  ```sh
  docker run --rm --network none --memory 4g --memory-swap 4g \
    -v "<the fixture set's directory>:/audio:ro" \
    -v "<a scratch directory>:/out" \
    ghcr.io/donicrosby/speakeasy:rocm@sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e \
    /app/.venv/bin/python3 -c '
  import numpy as np
  from faster_whisper.audio import decode_audio
  samples = decode_audio("/audio/<the set\'s audio file>", sampling_rate=16000)
  np.save("/out/waveform.npy", np.asarray(samples, dtype="<f4").reshape(1, -1))
  '
  ```

  The sub-test writes each window's post-prefix ids beside its summary
  (`ids_window_NN.npy`), so the ids can be compared with the reference arrays
  without a device.
- `detector` takes `VOICE_ACTIVITY_GOLDEN_DIR` (the detector crate's golden
  directory) and either or both of `VOICE_ACTIVITY_RELEASE_WEIGHTS` and
  `VOICE_ACTIVITY_BASELINE_WEIGHTS`; each file runs against its own oracle
  dumps. The device is configured for the checkpoint before the detector is
  constructed, as every long-form path does, and the summary's
  `device_default_float_dtype` names the dtype the run used. The summary
  names the weights file by its sha256, never by a path, and each input's
  probabilities and verdict are written under `<input>/` (`probabilities.npy`,
  `summary.json`). The pass is both chunk lists equal (the windowing machine
  at the library's defaults), the maximum absolute difference at most 1e-4 and
  no NaN or Inf.

## Pre-tuning the autotuner

The autotuner keys on shapes, so its persistent cache is warmed once per shape
before a measurement run: the pre-tune drive in the measurement tooling starts
the autotune-on build in its `serve` mode inside a throwaway container with the
cache mounted and `CUBECL_DEBUG_LOG` on, and drives the harness's warm-up path
at each batch. The autotune-off build needs no pre-tune. The cache lives under
`$XDG_CACHE_HOME/cubecl` (`burn.toml` sets `cache = true` and the container
mounts the cache directory at `/cache`), so a mounted host cache directory
makes a warm cache the normal case.

On this box the pre-tune does not complete for the batch-1 shapes within an
hour and a half: the attention autotune compiles its candidate kernels at
roughly two to sixteen minutes each in-process, and a 90-minute attempt
compiled 37 of them without the tune reaching a decision. The measurement
record carries the full cost table (`results/rtf.md`, "Pre-tune (autotune on)").

`--line long-form` warms the long-form line instead: it starts the
autotune-on build in `long-form-serve` once per committed voice fixture, with
the fixture's waveform and the detector weights mounted, sends the batchless
`{"operation":"warmup"}` and waits for the long-form
`{"event":"warmed","calls":10}` reply (that reply names no batch; a batched
reply is refused; the long-form serve loop's `warmup` arm). A repeated
`--fixture NAME` warms only the named committed fixtures, in the order given.
A fixture's waveform is its committed `waveform_f32.npy` where it has one, and
otherwise comes from the baseline image's own reader over the committed
audio, which runs without a device. The bounds are the batch drive's —
5400 s wall cap and a 12 GiB cgroup; each fixture's record carries the cache
size before and after, the kernels compiled, the peaks and where the log
stopped. No measurement is taken.

```sh
WHISPER_REPO_HOST=<repository checkout> \
WHISPER_TOOLING_HOST=<measurement tooling directory> \
WHISPER_CHECKPOINT_HOST=<checkpoint dir> \
WHISPER_CACHE_HOST=<persistent cache dir> \
WHISPER_TARGET_HOST=<cargo target dir with release/whisper-rtf> \
WHISPER_GPU_GID=<host group for /dev/kfd and /dev/dri> \
WHISPER_PRETUNE_BATCHES=1,16 \
python3 "<measurement tooling directory>/pretune.py"
```

```sh
WHISPER_REPO_HOST=<repository checkout> \
WHISPER_TOOLING_HOST=<measurement tooling directory> \
WHISPER_CHECKPOINT_HOST=<checkpoint dir> \
WHISPER_CACHE_HOST=<persistent cache dir> \
WHISPER_TARGET_HOST=<cargo target dir with the autotune-on release/whisper-rtf> \
WHISPER_GPU_GID=<host group for /dev/kfd and /dev/dri> \
WHISPER_DETECTOR_WEIGHTS_HOST=<detector weights file> \
python3 "<measurement tooling directory>/pretune.py" --line long-form
```

## Encoder-line RTF

`whisper-rtf` times a full encoder forward and produces the instrumented
breakdown; the guarded runner in the measurement tooling drives it against the
CTranslate2 baseline in a throwaway container and writes the raw per-rep
evidence under `results/raw/rtf-host/`. The measured record is `results/rtf.md`;
the stem runs as an F32 unfold + GEMM (spec §4.2) and the record carries the
batch-1 and batch-16 tables, the breakdown and the peaks. The record's older
sections are the composed fallback's figures; the "Direct-launch attention" section is
the current build's — on every build the attention call launches the fused
routine directly through cubek's selection, and a call the routines decline
runs burn's attention for that call and is counted
(`openspec/specs/whisper-encoder/spec.md`).

`whisper-rtf decode` measures the decoder line: the same window's encoder
forward plus the production greedy decode of the fixture's 444 tokens against
CTranslate2 `Whisper.generate(beam_size=1)` on the same mel, one interleaved
session. Its tables are in the same `results/rtf.md`: the "Decoder line with
the fused LayerNorm" section carries the current build's — the end-to-end
ratio 1.438× (worth building, the line clearing twice the baseline), the
encoder/decoder breakdown at 2.795 ms a step and the measured 132 kernel
launches per step, all with zero declines — the "Direct-launch attention"
section carries the previous build's (2.187×, 4.221 ms a step, 288 launches)
— and the "Decoder line (greedy, autotune off)" section carries the
fallback build's (5.276×, 380 launches).

`whisper-rtf decode --beams <width>` runs the one-shot decode line with
`beam_decode` at that width instead of greedy decoding, on the same mel and
with the reference's length penalty 1.0. With `--launch-count` the execution
observer wraps `beam_decode`, the launch-count report adds `num_beams`
(`forwards` stays `generated + prefix_forwards`, so the per-forward figure is
still `total_launches` over `forwards`), and the timed decode sample names
`num_beams` and the top beam's generated length. Without `--beams` both JSON
lines are unchanged; `decode-serve` does not take `--beams`.

`whisper-rtf long-form-serve` and the measurement tooling's runner with
`--line long-form --fixture <set>` measure the long-form entry point — the
detector, the windowing machine, the frontend, the encoder and the timestamped
greedy loop in one composition — against the standard's own chunked transcription
(`WhisperModel.transcribe` with `language="en"`, `vad_filter=True` and the
library's VAD defaults), on the same fixture recording in one interleaved
session: ten warm-ups per arm, five timed repetitions, the quiet window, the
co-tenant snapshots and the memory watchdogs. The runner first has the
baseline image decode the fixture's committed audio with the library's own
reader and write the `(1, N)` little-endian f32 `.npy` into the run's
scratch directory, and asserts the window set's committed
`waveform_f32.npy` byte for byte; both arms read that file through
`WHISPER_LONG_FORM_WAVEFORM`, and the candidate's detector weights are
mounted from the host's `WHISPER_DETECTOR_WEIGHTS_HOST` and read through
`VOICE_ACTIVITY_BASELINE_WEIGHTS`. The summary reports each arm's minimum and
median seconds, its real-time factor over the fixture's audio seconds —
taken from the waveform's sample count — and their ratio. The arms do not
share a decoder: the engine's timestamped segments come from its own greedy
loop and the baseline's from its own search and its own timestamps, so no
token identity is claimed between them.

Build the candidate binary inside the pinned ROCm image as a release build with
`--no-default-features` (the autotune-off path every conformance number uses):

```sh
cargo build --locked --no-default-features --release --bin whisper-rtf
```

Then run the guarded host runner from the measurement tooling with the same
host variables the smoke test uses plus the checkpoint's sha256 sidecar; it
mounts the tooling directory read-only at `/tooling` and starts the baseline
service script from there, starts the candidate and the baseline container in
turn, interleaves the arms, applies the quiet-window predicate and the memory
watchdog to every rep, and writes each run's raw per-rep evidence to its own
run-id-named file under `results/raw/rtf-host/` plus a summary JSON —
`timing-summary.json`
on the encoder line, `decode-timing-summary.json` on the decode line:

```sh
WHISPER_REPO_HOST=<repository checkout> \
WHISPER_TOOLING_HOST=<measurement tooling directory> \
WHISPER_CHECKPOINT_HOST=<checkpoint dir> \
WHISPER_CHECKPOINT_SHA=<checkpoint dir>/<name>.sha256 \
WHISPER_CACHE_HOST=<persistent cache dir> \
WHISPER_TARGET_HOST=<cargo target dir> \
WHISPER_GPU_GID=<host group for /dev/kfd and /dev/dri> \
WHISPER_RTF_BINARY=/target/release/whisper-rtf \
python3 "<measurement tooling directory>/run_rtf_measurement.py"
```

The runner records RSS and GTT delta in its per-call `watchdog_peak`, while
its host-memory fraction appears in the same record. Each pre-tune session
records RSS, GTT delta and the host-memory fraction in `watchdog_peaks`. Both
watchdogs abort when host memory use exceeds 90 percent of the system's or a
reading cannot be taken, including during warm-ups and breakdowns.

Before a device session whose baseline service script changed, the CPU-only
ready probe in the measurement tooling exercises the script's ready path
against the real library — no device flag, no GPU group, no network — and
prints one JSON line per fact, including the script's sha256, its own peak RSS
and wall time. It exits nonzero unless both ready records are produced and
every field the runner reads from them is present. The probe runs from the
tooling mount, with the repository and the tooling mounted read-only and the
launcher variables naming the mounts:

```sh
docker run --rm --network none --memory 8g --memory-swap 8g \
  -v speakeasy_speakeasy_models:/models:ro \
  -v "${WHISPER_REPO_HOST}:/repo:ro" \
  -v "${WHISPER_TOOLING_HOST}:/tooling:ro" \
  -e WHISPER_REPO_HOST=/repo \
  -e WHISPER_TOOLING_HOST=/tooling \
  ghcr.io/donicrosby/speakeasy:rocm@sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e \
  /app/.venv/bin/python3 /tooling/ready_probe.py
```

The ready probe is development tooling and is not part of the crate's shipped
dependency set.

The scripts' host suite runs by discovery and needs `numpy` for one module,
`test_frontend_rule_derivation.py`, which this image's `python3` does not
carry; run it as
`uvx --with numpy python -m unittest discover -s crates/colcheia-whisper/scripts/tests`
(46 tests at this revision). The plain interpreter's error at that module's
import is the missing dependency, not a failing test.

The measurement automation's own suite runs from the measurement tooling
against a repository checkout and collects 123 tests:

```sh
WHISPER_REPO_HOST=<repository checkout> \
WHISPER_TOOLING_HOST=<measurement tooling directory> \
  uvx --with numpy python -m unittest discover -s "<measurement tooling directory>/tests"
```
