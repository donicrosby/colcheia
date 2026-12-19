# Whisper encoder RTF against the CTranslate2 baseline

Encoder-line timing for the conformant Burn encoder (`WhisperEncoder`, F16,
autotune off) against `WhisperModel.encode` from CTranslate2 in a throwaway
container, with a per-stage breakdown. One session, interleaved arms, five
timed repetitions after a ten-call warm-up, `client.sync()` before and after
every timed forward.

The autotune-off tables are the landed measurement. This record also carries
the autotune-on pre-tune: a warm-cache autotune-on comparison was attempted
under the pre-tune budget and the pre-tune did not complete, so the tuned number
does not exist — see [Autotune on, warm cache](#autotune-on-warm-cache) and
[Pre-tune (autotune on)](#pre-tune-autotune-on).


## Protocol

- Candidate: `whisper-rtf` from the pinned ROCm image
  (`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c38750…b3f697`,
  the engine on HIP 7.13.99004, the toolkit on its loader path; the image's
  torch 2.10.0+rocm7.13.0a20260513 runs on HIP 7.13.26183, a build the
  engine does not load), built `--no-default-features`
  (Burn-CubeCL attention autotuner disabled), behind the documented 12 GiB
  cgroup and the 3 GiB RSS / 6 GiB GTT-delta watchdog. Batch 16 re-runs the
  same binary in a 36 GiB cgroup with a 34 GiB RSS / 32 GiB GTT budget; no
  watchdog abort occurred at either batch. The current runner's batch-1 RSS
  default is 10 GiB; this recorded autotune-off run used 3 GiB.
- Baseline: `WhisperModel.encode(features)` with `features` a `(128, 3000)`
  float32 mel — the caller must NOT pre-batch, `encode` adds the batch
  dimension itself — in a throwaway container from
  `ghcr.io/donicrosby/speakeasy:rocm` (CTranslate2 4.8.2, faster-whisper 1.2.1,
  torch 2.14.0+rocm10.1.0, HIP 7.16.26385), the model the
  `mobiuslabsgmbh/faster-whisper-large-v3-turbo` snapshot, with the models
  volume mounted read-only, `compute_type="float16"`.
  Ten-call warm-up, wall clock between `torch.cuda.synchronize()` brackets.
- Both arms consume the same committed mel (`golden/mel_input_f16.npy`).
- Arms interleave candidate, baseline, candidate, baseline … so drift hits
  both; every ratio is against the baseline measured in the same session on
  the same GPU. The two userspace stacks are comparable only because they
  share one kernel driver and one GPU.
- Quiet window, as ruled after this box was measured: the driver's
  `gpu_busy_percent` is not a quiet signal here — it reads 100 for any
  resident HIP context while the clock idles and drops to 0 only when the
  process exits — so it is recorded per rep and never gated on. The gate is:
  no GPU-device-holding container other than the arm's own above 10 % CPU,
  and no other bench or build running. All ten batch-1 reps and all five
  batch-16 reps passed it (`co_tenant_cpu_violations` empty).
- `results/raw/` is ignored; the raw per-rep JSON lives there.


## Encoder line on the 30-second window, batch 1 (base build): results

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16 | 0.614467 | 0.622206 | 0.020740 | 0.614467, 0.645510, 0.624900, 0.614920, 0.622206 |
| CTranslate2 4.8.2, float16 | 0.217995 | 0.219122 | 0.007304 | 0.217995, 0.218594, 0.221511, 0.219870, 0.219122 |


## Encoder line on the 30-second window, batch 16 (base build): results

| Arm | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16 | 9.355627 | 9.368637 | 0.312288 | 9.421838, 9.393895, 9.355627, 9.356709, 9.368637 |
| CTranslate2 4.8.2, float16 | not measured | not measured | not measured | — |


## Encoder line with the unfold + GEMM stem: results

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, stem as unfold + GEMM | 0.321252 | 0.326819 | 0.010894 | 0.326819, 0.321252, 0.330165, 0.326650, 0.339177 |
| CTranslate2 4.8.2, float16 | 0.220058 | 0.224673 | 0.007489 | 0.222989, 0.224673, 0.220058, 0.229845, 0.228603 |

| Arm | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, stem as unfold + GEMM | 5.780469 | 5.813290 | 0.193776 | 5.986649, 5.806873, 5.813290, 5.780469, 5.842234 |
| CTranslate2 4.8.2, float16 | not measured | not measured | not measured | — |

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total | Share of the 30 s window |
|---|---:|---:|---:|---:|
| full forward (sync overhead included) | 0.342652 | 0.348891 | 100.00 % | 1.163 % |
| stem + positional embedding | 0.011070 | 0.011649 | 3.34 % | 0.039 % |
| block loop (32 blocks) | 0.330614 | 0.336018 | 96.31 % | 1.120 % |
| final layer norm | 0.000357 | 0.000380 | 0.11 % | 0.001 % |
| block 0 attention | 0.008695 | 0.008992 | 81.4 % of the sampled block | — |
| block 0 MLP | 0.002040 | 0.002052 | 18.6 % of the sampled block | — |

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total | Share of the 30 s window |
|---|---:|---:|---:|---:|
| full forward (sync overhead included) | 5.819770 | 7.427062 | 100.00 % | 24.76 % |
| stem + positional embedding | 0.285876 | 0.293782 | 3.96 % | 0.979 % |
| block loop (32 blocks) | 5.508982 | 7.124782 | 95.93 % | 23.75 % |
| final layer norm | 0.009845 | 0.010186 | 0.14 % | 0.034 % |
| block 0 attention | 0.135721 | 0.156239 | 80.4 % of the sampled block | — |
| block 0 MLP | 0.036426 | 0.038201 | 19.6 % of the sampled block | — |


## Decoder line on the 30-second window (base build): results

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder + greedy decoder, autotune off, F16 | 5.822075 | 5.993635 | 0.199788 | 6.726099, 6.430426, 5.993635, 5.822075, 5.827483 |
| CTranslate2 4.8.2, greedy (`beam_size=1`), float16 | 1.101261 | 1.136068 | 0.037869 | 1.146911, 1.102800, 1.210176, 1.136068, 1.101261 |

| Quantity | Value |
|---|---|
| Encoder median | 0.342473 s (min 0.336733) |
| Decoder median (444 generated tokens) | 5.655289 s (min 5.455924) |
| Per-step mean (decoder median / 444) | 12.737 ms |
| Tokens per second (444 / decoder median) | 78.51 |
| End-to-end median | 5.993635 s |
| RTF, end to end (median / 30) | 0.199788 |


## Instrumented window breakdown (base build): results

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total | Share of the 30 s window |
|---|---:|---:|---:|---:|
| full forward (sync overhead included) | 0.625728 | 0.625925 | 100.00 % | 2.086 % |
| stem + positional embedding | 0.304234 | 0.305493 | 48.80 % | 1.018 % |
| block loop (32 blocks) | 0.319151 | 0.319931 | 51.11 % | 1.066 % |
| final layer norm | 0.000331 | 0.000359 | 0.06 % | 0.001 % |
| block 0 attention | 0.008525 | 0.008801 | 82.0 % of the sampled block | — |
| block 0 MLP | 0.001908 | 0.001934 | 18.0 % of the sampled block | — |

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total | Share of the 30 s window |
|---|---:|---:|---:|---:|
| full forward (sync overhead included) | 9.368479 | 9.374683 | 100.00 % | 31.25 % |
| stem + positional embedding | 4.377153 | 4.389749 | 46.83 % | 14.63 % |
| block loop (32 blocks) | 4.973013 | 4.988264 | 53.21 % | 16.63 % |
| final layer norm | 0.008712 | 0.008856 | 0.09 % | 0.030 % |
| block 0 attention | 0.122054 | 0.122374 | 78.3 % of the sampled block | — |
| block 0 MLP | 0.033765 | 0.033943 | 21.7 % of the sampled block | — |


## Dtype of the comparison

Both arms run the checkpoint's own F16 weights and `float16` compute. The
candidate is the autotune-off build, which is the path every conformance
number was taken on. A bf16 comparison arm is named in the design spec
(§3, M1.4) but is **not measured** here.


## Not measured

- The frontend (audio → mel), §7.4's stage 1: this is an encoder-only window
  that starts at the committed mel input, so the frontend's share of the 30 s
  window — Decision 3's 1 percent reversal line — is out of this breakdown and
  is not this window's to measure.
- Autotune-on RTF: the pre-tune did not complete (see [Pre-tune](#pre-tune-autotune-on)),
  so no candidate or baseline number with the autotuner on exists and the
  tuned table has no rows.
- The batch-16 pre-tune: batch 16's shapes were never warmed, so the
  autotune-on batch-16 forward is out of reach for the same reason, and its
  pre-tune cost was not measured.
- The attention autotune's candidate count, its per-candidate times and its
  winner: no attention tune reached a decision.
- A separate process-tree RSS read of the candidate: the RSS figures are the
  container's cgroup memory (`docker stats`), because the runner's namespace
  does not expose the host PID of the container it started.
- The baseline's batch-16 time: `WhisperModel.encode` takes one unbatched
  `(128, 3000)` mel and adds batch size 1 internally; no batch-16 API is
  invoked by the live server either.
- The resident LLM's attributed GTT per rep: its process namespace exposes no
  DRM fdinfo allocation, so only the aggregate system GTT is recorded.
- The bf16 comparison arm the design spec names for M1.4.
- Any numerics comparison in this record: the encoder's numerics are the
  conformance record's (`results/conformance.md`), not re-run here.
- The batch-16 exact peak GTT delta of the stem-as-unfold+GEMM forward: a
  single batch-16 forward aborted the probe at 18.758 GB with the limit
  raised to 18 GB (and at 6.875 GB under the documented 6 GiB budget), and
  the integrated batch-16 run completed under the 32 GiB GTT-delta budget, so
  the peak sits between those bounds and is not measured.
- A quiet window for the stem-as-unfold+GEMM session's batch-1 counter step:
  a co-tenant grew GTT between reps 4 and 5 of the batch-1 arm, so the
  aggregate GTT figures are a range rather than one value. The quiet
  predicate (no GPU-holding co-tenant above 10 % CPU, no other bench or
  build) passed on all ten batch-1 and all five batch-16 reps.


### Not measured (decoder line)

- The frontend (audio → mel), §7.4's stage 1: this window starts at the
  committed mel input, as the encoder line's does.
- The autotune-on decoder line: no tuned decoder number exists for the same
  reason the encoder line has none (the pre-tune does not complete).
- An isolated per-launch floor (a trivial kernel's cost on this box): the
  33.5 µs per-launch figure is the step time divided by the measured launch
  count, not an isolated launch measurement.
- The decoder's own isolated footprint: the probe is whole-process.
- The dev-profile binary's warm figure for this sub-test, the device clock of
  the 52.285 s run, and the cause of the residual harness-versus-conform warm
  gap — the 4.4-4.6 ms a step the 2026-12-05 attribution left unexplained
  (see above).
- The decode line at batch > 1.

### Not measured (direct-launch attention)

- The encoder line above batch 16 and the decoder line above batch 1.
- The baseline's batch-16 encoder time: `WhisperModel.encode` takes one
  unbatched mel.
- The autotune-on lines: the pre-tune does not complete (see
  [Pre-tune (autotune on)](#pre-tune-autotune-on)), so no tuned figure exists
  for either attention path.
- The routine's first-run compile cost: the warm-up covers it; no cold/warm
  pair was run.
- The batch-16 exact peak GTT delta (above).

### Not measured (fused LayerNorm record)

- The decode line at batch > 1 and the lines with the autotuner on (the
  pre-tune does not complete, as the record above states).
- A cold-compilation-cache figure for this build (the warm-up covers it).
- A whole-run probe pass over the timed session (the per-rep watchdogs are
  the in-run guard; the trace run's probe figures stand beside them).
- An isolated per-launch floor: 21.2 µs per launch is the step time divided
  by the measured launch count, arithmetic as the direct-launch record's.
- The upload count's per-step attribution at the decode boundary: the trace
  records a median of 2 uploads a generated step, and some boundary steps
  read 0 or carry a prefill upload; the figure stated is the per-step median
  over 888 steps.
- The first generated step of a decode separately (cross counts upload once
  a decode; not isolated per step).
- Any numerics figure: the conformance oracles on this build are the
  change's numerics-guard record (`results/conformance.md`, "Fused
  LayerNorm numerics"), not re-run here.

### Not measured (voice-fixture record)

- The baseline's encoder inside the decoder line, and the baseline's decoder
  time on its own — a baseline per-token figure above is the subtraction the
  record names, not a measurement of the baseline's decoder.
- The decoder line on the synthesized passage in a second session (one run
  per fixture, this session).
- The autotune-on decoder line (the pre-tune does not complete, as the record
  above states).

### Not measured (long-form line)

- The baseline's generated-token counts: its reply carries segment records
  only, written as not measured, never estimated.
- Process RSS and GTT peaks at a finer granularity than the watchdog's
  one-second sample: every call finished inside one sample.
- The first synthesized-passage attempt's stop reason beyond the exit code:
  the runner then in use reported the exit only; its raw record stands.
- The candidate's encoder time and decoder time separately inside the
  long-form composition — the line times the whole call — and the detector's
  device cost inside it.
- The autotune-on long-form line: the build is autotune off, as every
  conformance number is.

### Not measured (long-form breakdown)

- Process RSS and GTT peaks at a finer granularity than the watchdog's
  one-second sample: the zero cells above are not measured, never a small
  peak.
- The multiplication of the per-window overhead across windows: every
  committed fixture yields one window, and no constructed multi-window input
  is measured.
- The baseline's generated-token counts: its reply carries segment records
  only.
- The autotune-on line's numerics: it is timed, never judged against the
  reference.
- The instrument's cost on the passage: the instrumented total read 0.48 %
  below the uninstrumented median, inside that session's spread.
- The pre-tunes' kernel selection in a quiet window: all three records read
  `quiet: false`, and the difference from a quiet-window selection is not
  measured.

### Not measured (detector fix)

- Process RSS and GTT peaks at a finer granularity than the watchdog's 1.0 s
  sample: the zero cells above are not measured, never a small peak.
- The host-to-device crossings inside the fixed `score_recording`: not
  host-observable on this backend, and no figure for them is written.
- The human clip's and the passage's waveform bytes: neither carries a
  committed `waveform_f32.npy`, so no byte-for-byte assertion applies; their
  decoded waveform sha256s are recorded above.
- The baseline arms' generated-token counts: the reply carries segment records
  only.

### Not measured (tokenizer fix)

- Process RSS and GTT peaks at a finer granularity than the watchdog's 1.0 s
  sample: the zero and null cells above are not measured, never a small peak.
- The baseline arms' generated-token counts: the reply carries segment records
  only.
- The human clip's and the passage's waveform bytes: neither carries a
  committed `waveform_f32.npy`, so no byte-for-byte assertion applies; their
  decoded waveform sha256s are recorded above.

### Not measured (long-form re-measure)

- Process RSS and GTT peaks at a finer granularity than the watchdog's 1.0 s
  sample: the zero and null cells above are not measured, never a small peak.
- The baseline arms' generated-token counts: the reply carries segment records
  only.
- The autotune-on line on the final engine with both fixes: every fix-stage
  session ran autotune off, and the pre-fix pre-tunes ran `quiet: false`.
- The multiplication of the per-window overhead across windows: every
  committed fixture yields one window, and no constructed multi-window
  recording is measured.
- The host-to-device crossings inside the fixed `score_recording`: not
  host-observable on this backend, and no figure for them is written.
- The human clip's and the passage's waveform bytes: neither carries a
  committed `waveform_f32.npy`, so no byte-for-byte assertion applies; their
  decoded waveform sha256s are recorded above.
- Token identity between the arms: the decoders differ, and no identity is
  claimed.

The per-window overhead is the window-independent part of the per-window
stages: the frontend pads to the sample window, and the encoder runs the
padded positions whatever the window's length. Read from the autotune-off
breakdowns, the six-second cut's frontend median is 0.009089 s and its
encoder median 0.170649 s; the near-thirty-second human clip (24.85 s) reads
0.009143 s and 0.166589 s. The frontend moves by −0.000055 s and the encoder
by +0.004060 s (2.4 %) between the two lengths, so the fixed part both stages
carry is about 9 ms of frontend and 0.17 s of encoder per window. The
multiplication across windows is not measured: every committed fixture yields
one window, and no figure for a constructed multi-window recording is written.

and, in its second sample, a real GPU-holding tenant reading 15.05 % CPU, so
its kernels were selected under processor contention, which nothing in this
record measures. Its timed line, run id `run-1797143756-4623`:

## Deviations

- The quiet-window predicate is the ruled replacement for the original
  `gpu_busy_percent ≤ 5` gate: that counter is held at 100 by any resident HIP
  context on this box (measured: a candidate container idle at 0.55 % CPU held
  it at 100 % until the process exited), so it is recorded and the gate is on
  co-tenant CPU plus serialization.
- The instrumented breakdown brackets every observer boundary with a
  `client.sync()`, so its stamps are GPU durations and the sync overhead it
  adds is inside the instrumented total, which is reported beside the
  application stages. The uninstrumented min/median carry the RTF.
- The "stem" stage includes the transpose and the positional-embedding add, and
  the block loop begins at block 0, so the three stages tile the forward with
  no gap; the encoder's own layer observer counts the stem output as index 0.
- Batch 1 and batch 16 run in different cgroup sizes (12 GiB and 36 GiB); the
  batch-16 figure is therefore comparable within itself, and the batch-1
  candidate/baseline ratio is the same-cgroup, same-session comparison.
- Only batch 1 was pre-tuned: the pre-tune budget was spent on batch 1's
  attention autotune, so batch 16's shapes were never warmed and the
  autotune-on batch-16 comparison does not exist.
- The recorded pre-tune attempts did not enforce a separate 10 GiB RSS abort;
  their measured peak RSS stayed below 10 GiB. The current pre-tune tool enforces
  that watchdog.
- A second fresh-container cache-stability run was not performed; the stability
  result rests on one run.
- The pre-tune window was not perfectly quiet: 8 of 303 samples of the second
  attempt recorded a live GPU-holding co-tenant above the 10 % CPU predicate.
  No bench or build of ours ran beside it, and no attention tune committed a
  winner.
- The runner and the autotune probe are Python scripts under
  `crates/colcheia-whisper/scripts/`; they are development tooling, not part
  of the crate's shipped dependency set.

---


### Deviations (decoder line)

- The conformance loop's 117.8 ms/step and the protocol's 12.737 ms/step are
  the same quantity, 9.2× apart; the profile and the first-contact compilation
  are named above, and the unmeasured residue is the dev-profile binary's warm
  figure, the 52.285 s run's device clock, and the cause of the residual
  harness-versus-conform warm gap.
- Spec §8.1 names the baseline call as `model.generate(features, max_length=448,
  beam_size=1, return_scores=False)`; `prompts` is a required argument at the
  pin and is filled here with the tokenizer's `sot_sequence` plus
  `no_timestamps` — the same forced prefix the candidate decodes from.
- The per-launch count is measured through the runtime's execution observer,
  not through `CUBECL_DEBUG_LOG`: the debug log sets the compilation and
  autotune log levels only, and neither runs in this autotune-off build.
- The candidate's encoder time (0.342473 s median) is a same-session
  re-measure, 1.048× the encoder line's recorded 0.326819 s.
- The candidate's first rep (6.726 s) is the slowest of the five; the median is
  unaffected and min and median agree.
- The probe ran with its host-availability floor set to 12 GiB: the box's
  steady state held the resident model server's tens of GiB of GTT and left
  `MemAvailable` below the probe's 40 GiB default. The run stays bounded by the
  documented 12 GiB cgroup and the probe's own 3 GiB RSS / 6 GiB GTT-delta
  budgets.

### Deviations (direct-launch attention)

- The encoder-line batch-1 per-call watchdog peak reads 0 because the batch-1
  forward (~0.19 s) is shorter than the watchdog's 1 s sample interval; the
  batch-1 peak above is the single guarded forward's, matching how the
  fallback's record took it.
- The per-launch count is measured through the runtime's execution observer,
  not through `CUBECL_DEBUG_LOG`: the debug log sets the compilation and
  autotune log levels only, and neither runs in this autotune-off build.

### Deviations (fused LayerNorm record)

- The upload count comes from a separate trace run, not from inside the
  timed session: the tracer wraps the binary, so it cannot share the
  interleaved session. The profile took its trace the same way; the timed
  figures are the timed session's, the structure figures are the trace's.
- The traced decodes ran 3.000/3.021 ms a step against the untraced
  2.795 ms; tracer overhead, not a warm-condition difference.
- The launch count is measured through the runtime's execution observer,
  not through `CUBECL_DEBUG_LOG`: the debug log sets the compilation and
  autotune log levels only, and neither runs in this autotune-off build.
- The baseline arm's first and third decoder-line reps (1.070520 s,
  1.079149 s against 0.946024–0.993046 s) are its slowest; the candidate's
  reps are stable (1.411127–1.436785 s) and min and median agree on the
  verdict.

### Deviations (voice-fixture record)

- The human clip's run began without the 60-second quiet-window re-check; the
  in-run snapshots are the quiet evidence, and every one reads true.
- The baseline's decoder figures are estimates by subtraction, named as such;
  only the engine's decoder and both arms' end-to-end are measured.

A later review session reproduced the human clip's decoder line and its
conformance from its own build of the same engine commit, with the identity,
the text agreement and the stop reasons unchanged; its candidate total median
0.418756 s and baseline end-to-end median 0.506703 s sit beside the figures
above and replace none of them.

### Deviations (long-form line)

- The baseline arm's waveform read passed the runner's `(1, N)` `.npy` path to
  faster-whisper's `transcribe`, which decodes a path through an audio
  demuxer and refused the raw array file at the first warm-up; the arm now
  loads the samples and hands them to the call (commit `e0e703a`), with the
  host stand-in refusing a path. The refusal is recorded in the evidence as
  the first session's raw record.
- The runner now names the memory watchdog's reason when it stops a call
  (commit `25e2920`); the first synthesized-passage attempt predates it.
- The first synthesized-passage session stopped in its second repetition and
  the fixture was run once more as a new session; the record's figures come
  from one whole session per fixture.
- The memory watcher inside the bracket is the `docker stats` fallback (the
  host PID is not visible in the sandbox), so these absolute factors are
  comparable only with figures taken under the same watcher.
- The baseline image is pinned by tag in the runner's setup record; the tag
  resolves to the digest named above, read before the sessions.

### Deviations (long-form breakdown)

- The memory watcher inside every timed bracket was the `docker stats`
  fallback at a 1.0 s interval, because the containers' host PIDs do not
  resolve in the worker sandbox; these absolute factors are comparable only
  with figures taken under the same watcher.
- Three earlier attempts are named above and none of their figures is used:
  two ran an amended runner (`run-1797128600-9765`, `run-1797128060-52910`)
  and one ended in a GPU fault (`run-1797138469-9789`).
- The human clip and the passage carry no committed waveform, so only the
  window cut's waveform is asserted byte for byte.
- All three pre-tunes ran outside the quiet predicate (`quiet: false`, agent
  sandboxes above 10 % CPU); the human clip's record additionally shows
  processor contention up to 202.68 % CPU, and the difference in kernel
  selection is not measured.
- The pre-tune cache sizes are `du -sb` totals; the passage's record states
  that one root-owned unreadable subdirectory is omitted from both of its
  readings.
- The human clip's pre-tune ran the earlier autotune-on binary
  (`b31112efc589c9a16bf0a8ae5d6f3e6483a7a2b02e2f4a228115559d009ce473`),
  before the parser fix was built into the timed binary
  (`c1835ac3daadfd98325002f8c456ac5c62570138a662a05ee75b69fc912aab04`); the
  parser fix changes only the harness's stage-span reader, not the library's
  timed kernels.
- The autotune-on window session's first prelaunch idle check read
  `gpu_busy_percent` 0 then 82 five seconds apart; it was waited out, and the
  next pair read 1 then 0 before launch.
- The autotune-on line is timed, never judged for numerics: no token identity
  is claimed, and the segment-text hashes agree between arms only for the
  human clip.
- The `kokoro-pride-and-prejudice` instrumented total read 0.48 % below its
  uninstrumented median, inside that session's noise, so the instrument's
  pass is not longer there.
- The engine commit named is the build commit; the sessions' base differs only
  in `AGENTS.md` and `openspec/config.yaml`, documents only.

### Deviations (detector fix)

- The watcher inside every timed bracket was the `docker stats` fallback at a
  1.0 s interval, because neither service container's host PID resolves where
  the runner ran; these absolute factors are comparable only with figures taken
  under the same watcher, and the base and fixed sessions share it.
- The human clip's base candidate second repetition (2.916838706 s) is a
  single-repetition outlier, kept in the table; the minimum and median are used.
- The window cut's base session waited before its first device container: the
  first floor reading had a GPU-device-holding co-tenant at 15.84 % CPU, and
  the session started after a recheck read a 0.96 % maximum across the gating
  tenants. One recheck attempt used a wrong `docker stats` template and erred;
  it is marked void in the floor record, and the corrected recheck is the
  reading used.
- The conformance guard's first long-form attempt, on
  `librispeech-scarlet-letter`, was stopped before its summary was written:
  `MEMORY WATCHDOG ABORT: GTT delta 10779578368 exceeded the 6442450944-byte
  instant limit or peak GTT delta 10779578368 exceeded the 6442450944-byte
  probe limit`. The attempt began with the resident embedding model unloaded by
  the guard's own pre-run step. The device's GTT use was 179,490,816 B at
  start and 8,856,612,544 B at end, while the run's own peak process-tree RSS
  was 1,810,481,152 B. The watchdog's GTT reading is system-wide, not a
  per-process allocation. The re-run used the landed watchdog, which aborts
  only when system memory use exceeds 90 percent, with the model resident at
  phase start (10,665,144,320 B GTT); its completed runs' peak GTT deltas were
  about 2.07 GB. Every comparison cited is from the completed run. One
  fixed-build long-form guard run was repeated after its pre-check's first
  `gpu_busy_percent` read was 46; the repeated run's ids are byte-identical to
  the kept first run's.
- No timing session was repeated and no stop or device fault occurred in the
  timing sessions; none of the six printed a stop reason line.

### Deviations (tokenizer fix)

- The watcher inside every timed bracket was the `docker stats` fallback at a
  1.0 s interval, because neither service container's host PID resolves where
  the runner ran; these absolute factors are comparable only with figures taken
  under the same watcher, and the base and fixed sessions of every fixture share
  it.
- `gpu_busy_percent` read 100 in every in-session snapshot except one of the
  passage's fixed session at 96; recorded, never gated. The prelaunch idle pairs
  were 0/0 in every session.
- The human clip's first attempt stopped in a GPU hang during its warm-up: the
  candidate container exited 139 after 1231.8 s, and the runner's reason line,
  verbatim, is `measurement stopped: colcheia-rtf-candidate-9633 exited with
  code 139 after 1231.8s during the warmup operation; stderr tail (last 1
  lines): ['HW Exception by GPU node-1 (Agent handle: 0x7cd624082370) reason :GPU
  Hang']`. No warm-up reply was ever received, so the attempt produced no timed
  repetition, no snapshot row and no breakdown pass. Its first launch also did
  not reach a container: the runner was invoked from the wrong directory and
  exited 2 before any device work started. The ring timeout named the local
  model server's process, not the session's own containers; the driver reset
  itself and reported the device wedged. No recovery action was attempted from
  the run — no reset, unbind, bind or driver reload — and the evidence taken was
  read-only. After an investigation the device was reset and the fixture's two
  sessions ran again from the start: the pair above.
- The passage's first attempt is not used. Its base session completed (5/5 timed
  repetitions, clean window) but the device was reset again after it, and a
  comparison's baseline belongs to the same session as its candidate; its fixed
  session then stopped in a GPU hang during the measure operation, the candidate
  container exiting 139 after 72.0 s with ten warm-ups and two timed repetitions
  per arm returned, and the runner's reason line, verbatim, is `measurement
  stopped: colcheia-rtf-candidate-33174 exited with code 139 after 72.0s during
  the measure operation; stderr tail (last 1 lines): ['HW Exception by GPU
  node-1 (Agent handle: 0x779d18082370) reason :GPU Hang']`. Both service
  containers' logs carry the same exception at the same instant, and the driver
  reset itself again. No recovery action was attempted from the run. After the
  investigation and the reset the fixture's whole card ran again from the start:
  the pair above is attempt 2's, and the stopped attempt's partial rows, its raw
  records and its fault records are kept beside the sessions'.
- The passage's fixed session first watcher read named the invoking shell's pid;
  the corrected read names the runner's pid (42655) and is the one recorded; the
  first read's `no such object` lines are kept in the same file.
- The guard's first base passage launch read `gpu_busy_percent` 97 then 7 with a
  live tenant above 10 % CPU, and its first base window launch read 13 then 0;
  both runs completed successfully but did not satisfy the two-consecutive-idle
  launch predicate. Their outputs are kept, and each was repeated only when the
  gating tenants were below 10 % CPU and the idle reads were 0/0; the repeats
  are the ones compared.
- Session drift, per fixture, is visible in both arms' medians: the human clip
  +1.76 % candidate and +0.02 % standard, the passage +3.75 % and +1.17 %, the
  window cut −3.11 % and −4.20 %. No condition changed between a pair's two
  sessions, and each pair's ratio is read beside that drift.
- No timing session was repeated beyond the whole-card re-runs the two faults
  forced, none of the six completed sessions printed a stop reason line, and no
  device fault occurred in them.

### Deviations (long-form re-measure)

- One session per fixture rather than one session for the whole re-measure:
  the tokenizer stage's fixed sessions already measured the final engine, both
  fix stages in it, each against a standard measured in the same session, so a
  further device session would measure the same engine on the same fixtures
  again and adds nothing. The human clip's fixed session ran at
  23:38:33Z–23:39:58Z on 2026-12-13 UTC and the passage's and window cut's at
  02:08:31Z–02:10:10Z and 02:25:31Z–02:26:47Z on 2026-12-14 UTC.
- Within each fixture the candidate and the standard ran interleaved in one
  session, while the stage's base build ran in its own preceding session (the
  stated alternative to a three-arm session). Session drift between the base
  and fixed sessions' medians, computed from the two sessions' figures: human
  clip (+1.76 % candidate, +0.02 % standard), passage (+3.75 % candidate,
  +1.17 % standard) and window cut (−3.11 % candidate, −4.20 % standard).
- The watcher inside every timed bracket was the `docker stats` fallback at a
  1.0 s interval, because neither service container's host PID resolves where
  the runner ran; these absolute factors are comparable only with figures
  taken under the same watcher.
- The human clip's first attempt and the passage's first attempt stopped on
  device faults (GPU hangs) and are not sources here; the passage's figures
  are attempt 2's (`run-1797214067-42655`). On this device the GPU firmware
  scheduler stops answering mid-call under this workload at a low, bursty rate
  whatever the build (five reproductions on 2026-12-14, the base build
  included); no recovery action was attempted from any run, and no completed
  session of this re-measure printed a stop reason line or was repeated.

## Window line with direct-launch attention: results

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, direct-launch attention | 0.178863 | 0.193455 | 0.006449 | 0.178863, 0.193455, 0.196272, 0.194593, 0.185631 |
| CTranslate2 4.8.2, float16 | 0.214973 | 0.219739 | 0.007325 | 0.214973, 0.219219, 0.222233, 0.222158, 0.219739 |

| Arm | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, direct-launch attention | 3.435734 | 3.511140 | 0.117038 | 3.511140, 3.544787, 3.521885, 3.493665, 3.435734 |
| CTranslate2 4.8.2, float16 | not measured | not measured | not measured | — |

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total |
|---|---:|---:|---:|
| full forward (sync overhead included) | 0.199654 | 0.200767 | 100.00 % |
| stem + positional embedding | 0.012670 | 0.013391 | 6.67 % |
| block loop (32 blocks) | 0.185585 | 0.186714 | 93.00 % |
| final layer norm | 0.000299 | 0.000338 | 0.17 % |
| block 0 attention | 0.003840 | 0.003939 | 68.0 % of the sampled block |
| block 0 MLP | 0.001819 | 0.001850 | 32.0 % of the sampled block |

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total |
|---|---:|---:|---:|
| full forward (sync overhead included) | 3.367059 | 3.375845 | 100.00 % |
| stem + positional embedding | 0.232329 | 0.237317 | 7.03 % |
| block loop (32 blocks) | 3.120921 | 3.127049 | 92.63 % |
| final layer norm | 0.008806 | 0.008853 | 0.26 % |
| block 0 attention | 0.061666 | 0.062185 | 64.5 % of the sampled block |
| block 0 MLP | 0.033733 | 0.034153 | 35.5 % of the sampled block |

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder + greedy decoder, autotune off, F16, direct-launch attention | 2.025579 | 2.066444 | 0.068881 | 2.169523, 2.029550, 2.025579, 2.066444, 2.145778 |
| CTranslate2 4.8.2, greedy (`beam_size=1`), float16 | 0.754466 | 0.944998 | 0.031500 | 0.812420, 0.944998, 0.949645, 0.754466, 0.962064 |

| Quantity | Value |
|---|---|
| Encoder median | 0.191757 s (min 0.182638) |
| Decoder median (444 generated tokens) | 1.874240 s (min 1.833821) |
| Per-step mean (decoder median / 444) | 4.221 ms |
| Tokens per second (444 / decoder median) | 236.90 |
| End-to-end median | 2.066444 s |
| RTF, end to end (median / 30) | 0.068881 |


## Window encoder and decoder line: results

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, fused-LayerNorm build | 0.184756 | 0.187274 | 0.006242 | 0.190644, 0.185524, 0.187274, 0.192242, 0.184756 |
| CTranslate2 4.8.2, float16 | 0.220894 | 0.221661 | 0.007389 | 0.223671, 0.220894, 0.221661, 0.222136, 0.221456 |

| Arm | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, fused-LayerNorm build | 3.388640 | 3.496121 | 0.116537 | 3.507718, 3.454750, 3.498753, 3.388640, 3.496121 |
| CTranslate2 4.8.2, float16 | not measured | not measured | not measured | — |

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder + greedy decoder, autotune off, F16, fused LayerNorm | 1.411127 | 1.428066 | 0.047602 | 1.434193, 1.436785, 1.411127, 1.428066, 1.422978 |
| CTranslate2 4.8.2, greedy (`beam_size=1`), float16 | 0.946024 | 0.993046 | 0.033102 | 1.070520, 0.993046, 1.079149, 0.992043, 0.946024 |

| Quantity | Value |
|---|---|
| Encoder median | 0.187208 s (min 0.176673) |
| Decoder median (444 generated tokens) | 1.240857 s (min 1.234453) |
| Per-step mean (decoder median / 444) | 2.795 ms |
| Tokens per second (444 / decoder median) | 357.82 |
| End-to-end median | 1.428066 s |
| RTF, end to end (median / 30) | 0.047602 |


## Decoder line on the voice fixtures: results

| Arm | total median (s) | total min (s) | encoder median (s) | decoder median (s) | RTF median |
|---|---|---|---|---|---|
| candidate | 0.428367 | 0.419013 | 0.184910 | 0.243464 | 0.014279 |
| baseline (end-to-end, measured) | 0.510763 | 0.509010 | — | — | 0.017025 |

| Arm | total median (s) | total min (s) | encoder median (s) | decoder median (s) | RTF median |
|---|---|---|---|---|---|
| candidate | 0.418926 | 0.410878 | 0.188373 | 0.230794 | 0.013964 |
| baseline (end-to-end, measured) | 0.497329 | 0.490708 | — | — | 0.016578 |


## Long-form line with the autotuner on: results

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.863622866, 0.891647340, 0.929427542, 0.881856962, 0.886504994 | 0.863622866 | 0.886504994 | 0.034753 | 0.035674 |
| baseline | 0.610667033, 0.626207082, 0.617206693, 0.609541855, 0.621487567 | 0.609541855 | 0.617206693 | 0.024529 | 0.024837 |

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.850501237, 0.858805852, 0.871943662, 0.819118840, 0.847674805 | 0.819118840 | 0.850501237 | 0.038024 | 0.039480 |
| baseline | 0.690563598, 0.703864965, 0.706559040, 0.698810793, 0.683137890 | 0.683137890 | 0.698810793 | 0.031711 | 0.032439 |

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.391249714, 0.387764855, 0.388153987, 0.387621056, 0.408323737 | 0.387621056 | 0.388153987 | 0.064604 | 0.064692 |
| baseline | 0.376965139, 0.355911186, 0.377019462, 0.358773933, 0.359627596 | 0.355911186 | 0.359627596 | 0.059319 | 0.059938 |

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.830842841, 0.799612575, 0.817553333, 0.817875543, 1.357174535 | 0.799612575 | 0.817875543 | 0.032178 | 0.032912 |
| baseline | 0.604307453, 0.602563878, 5.129673853, 0.606457388, 0.607660064 | 0.602563878 | 0.606457388 | 0.024248 | 0.024405 |

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.738108698, 0.757849791, 0.758777996, 0.743958929, 0.780066032 | 0.738108698 | 0.757849791 | 0.034263 | 0.035180 |
| baseline | 0.662091780, 0.670424599, 0.657858160, 0.661013552, 0.678112481 | 0.657858160 | 0.662091780 | 0.030538 | 0.030734 |

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.359041755, 0.352913210, 0.353546758, 0.352943075, 0.354584263 | 0.352913210 | 0.353546758 | 0.058819 | 0.058924 |
| baseline | 0.370665004, 0.352774972, 0.360996423, 0.354631252, 0.351141203 | 0.351141203 | 0.354631252 | 0.058524 | 0.059105 |


## Whole-recording detector upload: base-vs-fixed results

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797188329-7858` (base) | candidate | 0.845282270, 2.916838706, 0.823877783, 0.828208643, 0.896066213 | 0.823877783 | 0.845282270 | 0.033154 | 0.034015 |
| `run-1797188329-7858` (base) | baseline | 0.614696576, 0.605749058, 0.600993311, 0.608558231, 0.695580321 | 0.600993311 | 0.608558231 | 0.024185 | 0.024489 |
| `run-1797188600-44200` (fixed) | candidate | 0.913911568, 0.912136157, 0.910070974, 0.892028942, 0.903227865 | 0.892028942 | 0.910070974 | 0.035897 | 0.036623 |
| `run-1797188600-44200` (fixed) | baseline | 0.606352407, 0.605248232, 0.595107398, 0.603081401, 0.600035248 | 0.595107398 | 0.603081401 | 0.023948 | 0.024269 |

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.388991598 | 1.509035053 | ×1.086425 (+8.64 %) |
| ratio by minima | 1.370860154 | 1.498937746 | ×1.093429 (+9.34 %) |
| `detector` median (s), share | 0.385681663, 0.468785 | 0.472479682, 0.507860 | ×1.225051 (+22.51 %) |
| `detector` minimum (s) | 0.381324130 | 0.468248503 | ×1.227954 (+22.80 %) |
| instrumented total median (s) | 0.822726517 | 0.930334667 | ×1.130795 (+13.08 %) |
| candidate median (s) | 0.845282270 | 0.910070974 | ×1.076647 (+7.66 %) |
| baseline median (s) | 0.608558231 | 0.603081401 | ×0.991000 (−0.90 %) |

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797189394-12941` (base) | candidate | 0.776222748, 0.780324173, 0.773835179, 0.823196783, 0.765005602 | 0.765005602 | 0.776222748 | 0.035512 | 0.036032 |
| `run-1797189394-12941` (base) | baseline | 0.664825343, 0.659802546, 0.667803022, 0.663987634, 0.668891201 | 0.659802546 | 0.664825343 | 0.030628 | 0.030861 |
| `run-1797189664-48062` (fixed) | candidate | 0.811897555, 0.834491401, 0.835572451, 0.814741696, 0.823948018 | 0.811897555 | 0.823948018 | 0.037689 | 0.038248 |
| `run-1797189664-48062` (fixed) | baseline | 0.666024848, 0.658407867, 0.668126759, 0.665367833, 0.672212223 | 0.658407867 | 0.666024848 | 0.030563 | 0.030917 |

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.167558903 | 1.237113030 | ×1.059572 (+5.96 %) |
| ratio by minima | 1.159446272 | 1.233122500 | ×1.063544 (+6.35 %) |
| `detector` median (s), share | 0.340003458, 0.436238 | 0.376661512, 0.457878 | ×1.107817 (+10.78 %) |
| `detector` minimum (s) | 0.338491211 | 0.369723759 | ×1.092270 (+9.23 %) |
| instrumented total median (s) | 0.779398449 | 0.822623975 | ×1.055460 (+5.55 %) |
| candidate median (s) | 0.776222748 | 0.823948018 | ×1.061484 (+6.15 %) |
| baseline median (s) | 0.664825343 | 0.666024848 | ×1.001804 (+0.18 %) |

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797190376-18031` (base) | candidate | 0.372284444, 0.387830068, 0.390930328, 0.384440242, 0.374248514 | 0.372284444 | 0.384440242 | 0.062047 | 0.064073 |
| `run-1797190376-18031` (base) | baseline | 0.380583240, 0.359018853, 0.385201348, 0.357800276, 0.364373797 | 0.357800276 | 0.364373797 | 0.059633 | 0.060729 |
| `run-1797190844-74592` (fixed) | candidate | 0.366236436, 0.354045498, 0.371291381, 0.375248742, 0.354645363 | 0.354045498 | 0.366236436 | 0.059008 | 0.061039 |
| `run-1797190844-74592` (fixed) | baseline | 0.346510740, 0.359110721, 0.376339660, 0.352069240, 0.354473225 | 0.346510740 | 0.354473225 | 0.057752 | 0.059079 |

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.055071043 | 1.033185048 | ×0.979256 (−2.07 %) |
| ratio by minima | 1.040481154 | 1.021744659 | ×0.981992 (−1.80 %) |
| `detector` median (s), share | 0.108237462, 0.277975 | 0.094353429, 0.255791 | ×0.871726 (−12.83 %) |
| `detector` minimum (s) | 0.102830544 | 0.086972803 | ×0.845788 (−15.42 %) |
| instrumented total median (s) | 0.389378958 | 0.368868633 | ×0.947326 (−5.27 %) |
| candidate median (s) | 0.384440242 | 0.366236436 | ×0.952649 (−4.74 %) |
| baseline median (s) | 0.364373797 | 0.354473225 | ×0.972829 (−2.72 %) |

| fixture | the amendment's bound (arithmetic on the pre-fix record) | fixed build's ratio by medians / minima | measured less the bound |
|---|---|---|---|
| human clip | (0.886504994 − 0.434606) / 0.617206693 = 0.732168 | 1.509035053 / 1.498937746 | +0.776867 |
| synthesized passage | (0.850501237 − 0.381433) / 0.698810793 = 0.671238 | 1.237113030 / 1.233122500 | +0.565875 |
| six-second window cut | (0.388153987 − 0.108359) / 0.359627596 = 0.778013 | 1.033185048 / 1.021744659 | +0.255172 |


## Once-per-process tokenizer: base-vs-fixed results

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797204782-7535` (base) | candidate | 0.889016066, 0.917948911, 0.919692682, 0.954792042, 0.960877519 | 0.889016066 | 0.919692682 | 0.035775 | 0.037010 |
| `run-1797204782-7535` (base) | baseline | 0.605597889, 0.614189651, 0.619132048, 0.610965716, 0.615175129 | 0.605597889 | 0.614189651 | 0.024370 | 0.024716 |
| `run-1797205046-44212` (fixed) | candidate | 0.910977958, 0.923498530, 0.935916590, 0.944318223, 0.946068541 | 0.910977958 | 0.935916590 | 0.036659 | 0.037663 |
| `run-1797205046-44212` (fixed) | baseline | 0.623005045, 0.604854205, 0.644360845, 0.614308993, 0.609410258 | 0.604854205 | 0.614308993 | 0.024340 | 0.024721 |

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.497408301 | 1.523527412 | +0.026119110 (+1.74 %) |
| ratio by minima | 1.467997300 | 1.506111639 | +0.038114339 (+2.60 %) |
| `call_setup` median (s), share | 0.018248711, 0.019363 (1.94 %) | 0.000009287, 0.000009731 (0.0010 %) | −0.018239424 s |
| `call_setup` minimum (s) | 0.017458198 | 0.000008756 | −0.017449442 |
| instrumented total median (s) | 0.942470193 | 0.954405865 | +0.011935672 |
| candidate median (s) | 0.919692682 | 0.935916590 | +0.016223908 (+1.76 %) |
| baseline median (s) | 0.614189651 | 0.614308993 | +0.000119342 (+0.02 %) |

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797213838-6859` (base) | candidate | 0.842875579, 0.840935580, 0.817794735, 0.813560202, 0.826838901 | 0.813560202 | 0.826838901 | 0.037766 | 0.038382 |
| `run-1797213838-6859` (base) | baseline | 0.750003235, 0.662853207, 0.663168530, 0.674630249, 0.662635547 | 0.662635547 | 0.663168530 | 0.030760 | 0.030784 |
| `run-1797214067-42655` (fixed) | candidate | 0.805809103, 0.867069945, 0.857882749, 0.877034804, 0.813788475 | 0.805809103 | 0.857882749 | 0.037406 | 0.039823 |
| `run-1797214067-42655` (fixed) | baseline | 0.690327757, 0.664867690, 0.667584742, 0.689116271, 0.670947751 | 0.664867690 | 0.670947751 | 0.030863 | 0.031146 |

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.246800570 | 1.278613346 | +0.031812776 (+2.55 %) |
| ratio by minima | 1.227764200 | 1.211984151 | −0.015780048 (−1.29 %) |
| `call_setup` median (s), share | 0.016510267, 0.020146 (2.01 %) | 0.000008977, 0.000010431 (0.0010 %) | −0.016501290 s |
| `call_setup` minimum (s) | 0.014571956 | 0.000008556 | −0.014563400 |
| instrumented total median (s) | 0.819517317 | 0.860614413 | +0.041097096 |
| candidate median (s) | 0.826838901 | 0.857882749 | +0.031043848 (+3.75 %) |
| baseline median (s) | 0.663168530 | 0.670947751 | +0.007779221 (+1.17 %) |

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797214879-9117` (base) | candidate | 0.384085514, 0.356025763, 0.367246738, 0.361545318, 0.362828863 | 0.356025763 | 0.362828863 | 0.059338 | 0.060471 |
| `run-1797214879-9117` (base) | baseline | 0.368357716, 0.367721294, 0.356201344, 0.388739424, 0.377211188 | 0.356201344 | 0.368357716 | 0.059367 | 0.061393 |
| `run-1797215106-37793` (fixed) | candidate | 0.351526773, 0.335406093, 0.352355148, 0.345080477, 0.353291496 | 0.335406093 | 0.351526773 | 0.055901 | 0.058588 |
| `run-1797215106-37793` (fixed) | baseline | 0.352479623, 0.352894376, 0.353066031, 0.351656448, 0.362221584 | 0.351656448 | 0.352894376 | 0.058609 | 0.058816 |

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 0.984990533 | 0.996124611 | +0.011134078 (+1.13 %) |
| ratio by minima | 0.999507074 | 0.953789117 | −0.045717957 (−4.57 %) |
| `call_setup` median (s), share | 0.019052748, 0.052770 (5.28 %) | 0.000008466, 0.000024381 (0.0024 %) | −0.019044282 s |
| `call_setup` minimum (s) | 0.016982959 | 0.000008045 | −0.016974914 |
| instrumented total median (s) | 0.361052818 | 0.347240417 | −0.013812401 |
| candidate median (s) | 0.362828863 | 0.351526773 | −0.011302090 (−3.11 %) |
| baseline median (s) | 0.368357716 | 0.352894376 | −0.015463340 (−4.20 %) |

| fixture | the amendment's bound (arithmetic on the pre-fix record) | fixed build's ratio by medians / minima | measured less the bound (medians / minima) |
|---|---|---|---|
| human clip | (0.886504994 − 0.024404) / 0.617206693 = 1.396778 | 1.523527412 / 1.506111639 | +0.126749 / +0.109333 |
| synthesized passage | (0.850501237 − 0.019247) / 0.698810793 = 1.189527 | 1.278613346 / 1.211984151 | +0.089086 / +0.022457 |
| six-second window cut | (0.388153987 − 0.020320) / 0.359627596 = 1.022819 | 0.996124611 / 0.953789117 | −0.026695 / −0.069030 |


## Long-form line on the voice fixtures: results

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---:|---:|---:|
| candidate | 0.910977958, 0.923498530, 0.935916590, 0.944318223, 0.946068541 | 0.910977958 | 0.935916590 | 0.036659 | 0.037663 |
| baseline | 0.623005045, 0.604854205, 0.644360845, 0.614308993, 0.609410258 | 0.604854205 | 0.614308993 | 0.024340 | 0.024721 |

| stage | min (s) | median (s) | share of instrumented total |
|---|---:|---:|---:|
| `detector` | 0.475447351 | 0.508000643 | 0.532269 |
| `decode` (loop total) | 0.265530002 | 0.270614030 | 0.283542 |
| `decode_step_device` (inside `decode`) | 0.236502977 | 0.240890454 | 0.252398 |
| `encoder` | 0.161980632 | 0.164178418 | 0.172022 |
| `decode_step_host` (inside `decode`) | 0.022071244 | 0.022633139 | 0.023714 |
| `frontend` | 0.009075150 | 0.009369494 | 0.009817 |
| `decode_prefix` (inside `decode`) | 0.005102398 | 0.005607600 | 0.005875 |
| `decode_cache` (inside `decode`) | 0.000147568 | 0.000298402 | 0.000313 |
| `window_audio` | 0.000207802 | 0.000232037 | 0.000243 |
| `segments` | 0.000058240 | 0.000058450 | 0.000061 |
| `silence_map` | 0.000011431 | 0.000012393 | 0.000013 |
| `windowing` | 0.000010370 | 0.000011411 | 0.000012 |
| `call_setup` | 0.000008756 | 0.000009287 | 0.000010 |

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---:|---:|---:|
| candidate | 0.805809103, 0.867069945, 0.857882749, 0.877034804, 0.813788475 | 0.805809103 | 0.857882749 | 0.037406 | 0.039823 |
| baseline | 0.690327757, 0.664867690, 0.667584742, 0.689116271, 0.670947751 | 0.664867690 | 0.670947751 | 0.030863 | 0.031146 |

| stage | min (s) | median (s) | share of instrumented total |
|---|---:|---:|---:|
| `detector` | 0.392808380 | 0.407756445 | 0.473797 |
| `decode` (loop total) | 0.271750242 | 0.273057671 | 0.317282 |
| `decode_step_device` (inside `decode`) | 0.239597188 | 0.241317706 | 0.280402 |
| `encoder` | 0.167289144 | 0.170714033 | 0.198363 |
| `decode_step_host` (inside `decode`) | 0.022477645 | 0.024342959 | 0.028286 |
| `frontend` | 0.009187164 | 0.009327188 | 0.010838 |
| `decode_prefix` (inside `decode`) | 0.005664640 | 0.006052293 | 0.007033 |
| `decode_cache` (inside `decode`) | 0.000281903 | 0.000312551 | 0.000363 |
| `window_audio` | 0.000198535 | 0.000209796 | 0.000244 |
| `segments` | 0.000053301 | 0.000054593 | 0.000063 |
| `silence_map` | 0.000011391 | 0.000011582 | 0.000013 |
| `windowing` | 0.000009828 | 0.000010500 | 0.000012 |
| `call_setup` | 0.000008556 | 0.000008977 | 0.000010 |

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---:|---:|---:|
| candidate | 0.351526773, 0.335406093, 0.352355148, 0.345080477, 0.353291496 | 0.335406093 | 0.351526773 | 0.055901 | 0.058588 |
| baseline | 0.352479623, 0.352894376, 0.353066031, 0.351656448, 0.362221584 | 0.351656448 | 0.352894376 | 0.058609 | 0.058816 |

| stage | min (s) | median (s) | share of instrumented total |
|---|---:|---:|---:|
| `encoder` | 0.164891857 | 0.165777219 | 0.477413 |
| `detector` | 0.088933843 | 0.090064559 | 0.259372 |
| `decode` (loop total) | 0.078077487 | 0.079335112 | 0.228473 |
| `decode_step_device` (inside `decode`) | 0.064702512 | 0.065875509 | 0.189712 |
| `frontend` | 0.009024566 | 0.009156876 | 0.026370 |
| `decode_step_host` (inside `decode`) | 0.006302010 | 0.006512680 | 0.018756 |
| `decode_prefix` (inside `decode`) | 0.005314188 | 0.005837766 | 0.016812 |
| `decode_cache` (inside `decode`) | 0.000196912 | 0.000317971 | 0.000916 |
| `window_audio` | 0.000092995 | 0.000095280 | 0.000274 |
| `segments` | 0.000020078 | 0.000021631 | 0.000062 |
| `silence_map` | 0.000011652 | 0.000012854 | 0.000037 |
| `windowing` | 0.000008776 | 0.000009037 | 0.000026 |
| `call_setup` | 0.000008045 | 0.000008466 | 0.000024 |


## Detector cost profile (2026-12-15)

Attribution of the Silero detector's cost on the three committed voice
fixtures, measured on the local Strix Halo (`gfx1151`) under the session
conditions below. Every figure in this section is read from the committed
JSON summaries under `detector-profile-2026-12-15/`
(`crates/colcheia-whisper/results/detector-profile-2026-12-15/session.json` and one `<fixture>.json` per fixture).

### Identity and method

- **Engine commit:** `98abfdf4755ffda29ffaa2ed4460bf4b8f43c83c` (2026-12-15, `Merge the detector-cost-profiling change: profile the Silero port's per-frame cost on the device with rocprofv3 and the port's own sub-stage timers, attribute it under a rule written before the data, the lever decided from the profile`).
- **Detector weights:** `silero_vad_v6.onnx` (the baseline asset, F32 compute), sha256 `4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`.
- **Image:** `ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697` (resolved from `ghcr.io/beecave-homelab/insanely-fast-whisper-rocm:main`; also pinned as `IMAGE_DIGEST` in `scripts/make_golden.py` and in `results/conformance.md`), ROCm userspace `hipconfig --version` `7.13.99004-3309c6114a`.
- **Build:** release, `--no-default-features` (autotune off); device default float dtype locked to F16 before any tensor exists, as the engine's long-form loader does; every detector parameter and activation stays F32.
- **Harness (spike code, never committed):** a detector-only binary outside the repository. It loads the weights through `colcheia-voice-activity`'s public loader, builds a stage-split twin from the loaded network's own parameters by module path, and proves on every pass that its probabilities are bit-for-bit identical to `VoiceActivityDetector::score_recording`. Each stage is bracketed by `std::time::Instant` around a CubeCL `client.sync()` barrier, with ROCTx ranges marking the four stages for the traced pass. The throwaway harness and the reduction script live with this session's host-side evidence and are never committed.
- **Two builds, never mixed:** absolute timings come from the untraced run (one warm-up pass, then seven interleaved timed passes per fixture, warm-up excluded). Structure — kernel counts, names, durations, HIP API calls and copy bytes — comes from one warm-up plus one traced pass per fixture under `rocprofv3` 1.3.0 (`--hip-trace --kernel-trace --marker-trace --memory-copy-trace --stats`). A traced pass carries tracer overhead and never mixes with untraced figures.
- **GPU-busy fraction:** sum of GPU kernel durations in the traced `score_recording` pass divided by that pass's ROCTx span; the table also gives the same kernel-time sum divided by the untimed `score_recording` median, which removes the profiler's queue-backpressure inflation.
- **Flamegraph:** not run: the host lacks the kernel-matched perf (host kernel `7.3.0-1007-oem`; the host's `linux-tools` only carries `7.0.0-48-generic`).
- **Retained source:** the raw traces and the throwaway harness directory were deleted after the session; the committed JSON summaries under `detector-profile-2026-12-15/` are the retained source of every figure in this section.
- **Precision rule:** raw nanosecond/millisecond/byte figures are kept in the JSON summaries; every figure here is rounded once from the raw value — three decimals for durations (ms) and kernel times, two decimals for percentages and microsecond launch durations — and no figure is a timing gate.

### Quiet window and co-tenant state

- **Pre-session quiet window (2026-12-15T02:30:58.367880Z):** `MemAvailable` 97.21 GiB (floor 40 GiB); `gpu_busy_percent` read 0 and 0 five seconds apart; no other build or measurement container running.
- the local model server's container-orchestration sidecar: 0.02 % CPU before the session (gate: <= 10 %).
- the speech server's container: 0.09 % CPU before the session (gate: <= 10 %).
- the local model server's container: 0.64 % CPU before the session (gate: <= 10 %).
- the image-generation container: 0.48 % CPU before the session (gate: <= 10 %).
- the whisper server's container: 0.12 % CPU before the session (gate: <= 10 %).
- `gpu_busy_percent` reads 100 while any ROCm context is resident on this APU; it is recorded in every snapshot and never gated on. Per-run snapshots (before and after each container) are in the JSON summaries.

### Attribution table

| fixture | frames | kernels | launches per frame | mean launch (us) | p50 launch (us) | GPU-busy fraction | HIP launches | HIP memcopies | bytes copied per frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| librispeech-scarlet-letter | 777 | 52838 | 68.00 | 2.01 | 1.12 | 0.130 | 52059 | 780 | 2312.66 |
| kokoro-pride-and-prejudice | 674 | 45834 | 68.00 | 1.98 | 1.11 | 0.115 | 45158 | 677 | 2312.76 |
| librispeech-scarlet-letter-window | 188 | 12786 | 68.01 | 1.94 | 1.09 | 0.112 | 12596 | 191 | 2314.72 |

Each row's kernel count is the GPU dispatch count of the traced `score_recording` pass; on every fixture it equals the traced stage-split pass's count and the sum of its four stage counts exactly. `GPU-busy fraction` divides the traced pass's GPU kernel-time sum by its traced ROCTx span; dividing the same kernel-time sum by the untimed `score_recording` median (removing tracer overhead) gives: librispeech-scarlet-letter 0.313, kokoro-pride-and-prejudice 0.326, librispeech-scarlet-letter-window 0.377. `HIP launches` counts `hipModuleLaunchKernel` / `hipLaunchKernel` API calls; the remaining dispatches are the driver's internal copy kernels (`__amd_rocclr_copyBuffer`) backing small host-to-device uploads.

### Untimed end-to-end and sub-stage timings

The untimed sub-stage passes insert a CubeCL `client.sync()` stream barrier at each of the three internal stage boundaries (after feature extraction, after the convolutional stack and after the recurrence) plus one before the head's readback, so each stage's wall time includes draining the device queue at its boundary. `score_recording` runs without those internal barriers, letting the host enqueue later stages while the device still executes earlier ones; the four stage medians therefore sum to slightly more than the uninstrumented `score_recording` median on the longer recordings, and both are reported.

#### librispeech-scarlet-letter (human clip, 777 frames, 7 timed passes + 1 warm-up)

- Untimed `score_recording`: min 335.072 ms, median 338.717 ms (0.436 ms/frame).
- Untimed stage-split total: min 349.825 ms, median 352.393 ms (median of per-pass stage sums 352.243 ms; sum of stage medians 352.378 ms; the staged total brackets each stage with a `client.sync()` barrier, so the barrier cost is included in each stage).
- Traced `score_recording` span (structure only): 812.508 ms; kernel-time sum 105.942 ms.
- Memory (untimed run): host watchdog (achieved sample_interval_seconds 1.438 s in results/detector-profile-2026-12-15/librispeech-scarlet-letter.json, qualifying the untimed peaks) peak container RSS 189.60 MiB, peak host memory used 13.32 %; in-container probe (0.25 s interval) peak process-tree RSS 341.21 MiB, peak GTT delta 162.59 MiB. Traced run (host watchdog achieved sample_interval_seconds 0.01 s in the same summary, qualifying the traced peaks; probe 0.25 s): peak container RSS 531.90 MiB / probe RSS 685.71 MiB.

| stage | min (ms) | median (ms) | share of staged median | kernels in traced stage pass | kernel time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| feature extraction | 66.022 | 67.200 | 19.07 % | 10878 | 24.411 |
| convolutional stack | 90.545 | 92.390 | 26.22 % | 13209 | 38.833 |
| recurrence | 136.928 | 137.471 | 39.01 % | 23311 | 30.332 |
| head | 54.271 | 55.317 | 15.70 % | 5440 | 8.184 |

Distinct kernel names (librispeech-scarlet-letter, 37 distinct): `__amd_rocclr_copyBuffer`, `copy_kernel_pack_t_f32_n_2_72026a34`, `copy_kernel_pack_t_f32_n_4_9c4e3d5b`, `copy_kernel_t_f32_n_1_a6f6c19c`, `copy_kernel_t_f32_n_1_c464e847`, `cube_staged_reduce_kernel_in_f32_acc_f32_out_f32_idx_f32_n_1_k_1_ad38b069`, `direct_conv2d_kernel_e_f32_nin_1_nout_1_573efd11`, `direct_conv2d_kernel_e_f32_nin_1_nout_2_1490a94e`, `direct_conv2d_kernel_e_f32_nin_1_nout_4_3a4fa75c`, `direct_conv2d_kernel_e_f32_nin_4_nout_4_318b7f9f`, `flip_kernel_e_f32_bool_u8_06261284`, `full_kernel_c_f32_n_4_cab93e66`, `kernel_binop_c_f32_n_4_08d83ff4`, `kernel_binop_c_f32_n_4_11303dc5`, `kernel_binop_c_f32_n_4_28707a0a`, `kernel_binop_c_f32_n_4_fe1d7e99`, `kernel_scalar_cmp_t_f32_bool_u8_n_1_2c9b281b`, `kernel_scalar_cmp_t_f32_bool_u8_n_1_7266deb3`, `kernel_scalar_cmp_t_f32_bool_u8_n_4_464a85ba`, `kernel_scalar_cmp_t_f32_bool_u8_n_4_a632eccd`, `mask_fill_kernel_t_f32_b_u8_n_1_050d7e41`, `mask_fill_kernel_t_f32_b_u8_n_1_6b9fcda1`, `mask_fill_kernel_t_f32_b_u8_n_4_10b2059e`, `mask_fill_kernel_t_f32_b_u8_n_4_7ffab2ad`, `mask_fill_kernel_t_f32_b_u8_n_4_a1ea536a`, `plane_shuffle_matmul_kernel_ea_f32_e_f32_vo_4_5fc744d1`, `slice_assign_kernel_e_f32_n_1_882fafb3`, `slice_assign_kernel_e_f32_n_4_4cab9544`, `slice_assign_kernel_e_f32_n_4_ad953d51`, `slice_assign_kernel_e_f32_n_4_d635fa32`, `slice_kernel_e_f32_4dc45abe`, `slice_kernel_e_f32_eb07e7ff`, `unary_float_f_f32_n_1_14203e43`, `unary_float_f_f32_n_4_1495d606`, `unary_float_f_f32_n_4_65417d5e`, `unary_float_f_f32_n_4_a687180b`, `unary_float_f_f32_n_4_d2ae0688`.

The ten largest kernels by total time (librispeech-scarlet-letter, traced `score_recording` pass):

| # | kernel name | count | total (us) | mean (us) | share of kernel time |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `direct_conv2d_kernel_e_f32_nin_1_nout_2_1490a94e` | 777 | 15054.224 | 19.375 | 14.21 % |
| 2 | `direct_conv2d_kernel_e_f32_nin_1_nout_4_3a4fa75c` | 777 | 14234.502 | 18.320 | 13.44 % |
| 3 | `kernel_binop_c_f32_n_4_08d83ff4` | 10101 | 12191.360 | 1.207 | 11.51 % |
| 4 | `plane_shuffle_matmul_kernel_ea_f32_e_f32_vo_4_5fc744d1` | 6216 | 10709.782 | 1.723 | 10.11 % |
| 5 | `direct_conv2d_kernel_e_f32_nin_4_nout_4_318b7f9f` | 2331 | 9828.109 | 4.216 | 9.28 % |
| 6 | `copy_kernel_pack_t_f32_n_4_9c4e3d5b` | 1554 | 3296.080 | 2.121 | 3.11 % |
| 7 | `copy_kernel_t_f32_n_1_c464e847` | 1554 | 3067.199 | 1.974 | 2.90 % |
| 8 | `copy_kernel_t_f32_n_1_a6f6c19c` | 1554 | 2967.301 | 1.909 | 2.80 % |
| 9 | `kernel_binop_c_f32_n_4_fe1d7e99` | 2331 | 2857.032 | 1.226 | 2.70 % |
| 10 | `unary_float_f_f32_n_4_65417d5e` | 2331 | 2484.177 | 1.066 | 2.34 % |

Copy log (librispeech-scarlet-letter): 780 HIP copy calls moving 1796936 bytes total (1793828 B host-to-device in 779 calls — one 1,790,208 B waveform upload, one 512 B zero-state upload and 777 4 B scalar uploads — plus 3108 B device-to-host in 1 call).

#### kokoro-pride-and-prejudice (synthesized passage, 674 frames, 7 timed passes + 1 warm-up)

- Untimed `score_recording`: min 273.182 ms, median 278.083 ms (0.413 ms/frame).
- Untimed stage-split total: min 286.764 ms, median 288.387 ms (median of per-pass stage sums 288.254 ms; sum of stage medians 288.025 ms; the staged total brackets each stage with a `client.sync()` barrier, so the barrier cost is included in each stage).
- Traced `score_recording` span (structure only): 785.715 ms; kernel-time sum 90.740 ms.
- Memory (untimed run): host watchdog (achieved sample_interval_seconds 0.747 s in results/detector-profile-2026-12-15/kokoro-pride-and-prejudice.json, qualifying the untimed peaks) peak container RSS 189.30 MiB, peak host memory used 13.12 %; in-container probe (0.25 s interval) peak process-tree RSS 340.81 MiB, peak GTT delta 160.59 MiB. Traced run (host watchdog achieved sample_interval_seconds 0.01 s in the same summary, qualifying the traced peaks; probe 0.25 s): peak container RSS 485.60 MiB / probe RSS 657.09 MiB.

| stage | min (ms) | median (ms) | share of staged median | kernels in traced stage pass | kernel time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| feature extraction | 52.591 | 52.947 | 18.36 % | 9436 | 21.230 |
| convolutional stack | 72.947 | 73.171 | 25.37 % | 11458 | 33.576 |
| recurrence | 116.304 | 117.128 | 40.61 % | 20221 | 25.927 |
| head | 43.929 | 44.779 | 15.53 % | 4719 | 6.588 |

Distinct kernel names (kokoro-pride-and-prejudice, 37 distinct): `__amd_rocclr_copyBuffer`, `copy_kernel_pack_t_f32_n_2_72026a34`, `copy_kernel_pack_t_f32_n_4_9c4e3d5b`, `copy_kernel_t_f32_n_1_a6f6c19c`, `copy_kernel_t_f32_n_1_c464e847`, `cube_staged_reduce_kernel_in_f32_acc_f32_out_f32_idx_f32_n_1_k_1_ad38b069`, `direct_conv2d_kernel_e_f32_nin_1_nout_1_573efd11`, `direct_conv2d_kernel_e_f32_nin_1_nout_2_1490a94e`, `direct_conv2d_kernel_e_f32_nin_1_nout_4_3a4fa75c`, `direct_conv2d_kernel_e_f32_nin_4_nout_4_318b7f9f`, `flip_kernel_e_f32_bool_u8_06261284`, `full_kernel_c_f32_n_4_cab93e66`, `kernel_binop_c_f32_n_4_08d83ff4`, `kernel_binop_c_f32_n_4_11303dc5`, `kernel_binop_c_f32_n_4_28707a0a`, `kernel_binop_c_f32_n_4_fe1d7e99`, `kernel_scalar_cmp_t_f32_bool_u8_n_1_2c9b281b`, `kernel_scalar_cmp_t_f32_bool_u8_n_1_7266deb3`, `kernel_scalar_cmp_t_f32_bool_u8_n_4_464a85ba`, `kernel_scalar_cmp_t_f32_bool_u8_n_4_a632eccd`, `mask_fill_kernel_t_f32_b_u8_n_1_050d7e41`, `mask_fill_kernel_t_f32_b_u8_n_1_6b9fcda1`, `mask_fill_kernel_t_f32_b_u8_n_4_10b2059e`, `mask_fill_kernel_t_f32_b_u8_n_4_7ffab2ad`, `mask_fill_kernel_t_f32_b_u8_n_4_a1ea536a`, `plane_shuffle_matmul_kernel_ea_f32_e_f32_vo_4_5fc744d1`, `slice_assign_kernel_e_f32_n_1_882fafb3`, `slice_assign_kernel_e_f32_n_4_4cab9544`, `slice_assign_kernel_e_f32_n_4_ad953d51`, `slice_assign_kernel_e_f32_n_4_d635fa32`, `slice_kernel_e_f32_4dc45abe`, `slice_kernel_e_f32_eb07e7ff`, `unary_float_f_f32_n_1_14203e43`, `unary_float_f_f32_n_4_1495d606`, `unary_float_f_f32_n_4_65417d5e`, `unary_float_f_f32_n_4_a687180b`, `unary_float_f_f32_n_4_d2ae0688`.

The ten largest kernels by total time (kokoro-pride-and-prejudice, traced `score_recording` pass):

| # | kernel name | count | total (us) | mean (us) | share of kernel time |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `direct_conv2d_kernel_e_f32_nin_1_nout_2_1490a94e` | 674 | 13008.520 | 19.300 | 14.34 % |
| 2 | `direct_conv2d_kernel_e_f32_nin_1_nout_4_3a4fa75c` | 674 | 12340.499 | 18.309 | 13.60 % |
| 3 | `kernel_binop_c_f32_n_4_08d83ff4` | 8762 | 10297.028 | 1.175 | 11.35 % |
| 4 | `plane_shuffle_matmul_kernel_ea_f32_e_f32_vo_4_5fc744d1` | 5392 | 9051.127 | 1.679 | 9.97 % |
| 5 | `direct_conv2d_kernel_e_f32_nin_4_nout_4_318b7f9f` | 2022 | 8538.149 | 4.223 | 9.41 % |
| 6 | `copy_kernel_pack_t_f32_n_4_9c4e3d5b` | 1348 | 2828.687 | 2.098 | 3.12 % |
| 7 | `copy_kernel_t_f32_n_1_c464e847` | 1348 | 2595.772 | 1.926 | 2.86 % |
| 8 | `copy_kernel_t_f32_n_1_a6f6c19c` | 1348 | 2519.209 | 1.869 | 2.78 % |
| 9 | `kernel_binop_c_f32_n_4_fe1d7e99` | 2022 | 2373.258 | 1.174 | 2.62 % |
| 10 | `unary_float_f_f32_n_4_65417d5e` | 2022 | 2150.183 | 1.063 | 2.37 % |

Copy log (kokoro-pride-and-prejudice): 677 HIP copy calls moving 1558800 bytes total (1556104 B host-to-device in 676 calls — one 1,552,896 B waveform upload, one 512 B zero-state upload and 674 4 B scalar uploads — plus 2696 B device-to-host in 1 call).

#### librispeech-scarlet-letter-window (six-second window cut, 188 frames, 7 timed passes + 1 warm-up)

- Untimed `score_recording`: min 64.159 ms, median 65.882 ms (0.350 ms/frame).
- Untimed stage-split total: min 60.975 ms, median 61.978 ms (median of per-pass stage sums 61.936 ms; sum of stage medians 61.750 ms; the staged total brackets each stage with a `client.sync()` barrier, so the barrier cost is included in each stage).
- Traced `score_recording` span (structure only): 222.361 ms; kernel-time sum 24.811 ms.
- Memory (untimed run): host watchdog (achieved sample_interval_seconds 0.183 s in results/detector-profile-2026-12-15/librispeech-scarlet-letter-window.json, qualifying the untimed peaks) peak container RSS 185.20 MiB, peak host memory used 13.28 %; in-container probe (0.25 s interval) peak process-tree RSS 335.47 MiB, peak GTT delta 160.59 MiB. Traced run (host watchdog achieved sample_interval_seconds 0.01 s in the same summary, qualifying the traced peaks; probe 0.25 s): peak container RSS 286.70 MiB / probe RSS 466.15 MiB.

| stage | min (ms) | median (ms) | share of staged median | kernels in traced stage pass | kernel time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| feature extraction | 9.692 | 9.888 | 15.95 % | 2632 | 5.940 |
| convolutional stack | 12.724 | 12.943 | 20.88 % | 3196 | 9.868 |
| recurrence | 32.246 | 32.530 | 52.49 % | 5641 | 7.286 |
| head | 6.173 | 6.390 | 10.31 % | 1317 | 1.861 |

Distinct kernel names (librispeech-scarlet-letter-window, 37 distinct): `__amd_rocclr_copyBuffer`, `copy_kernel_pack_t_f32_n_2_72026a34`, `copy_kernel_pack_t_f32_n_4_9c4e3d5b`, `copy_kernel_t_f32_n_1_a6f6c19c`, `copy_kernel_t_f32_n_1_c464e847`, `cube_staged_reduce_kernel_in_f32_acc_f32_out_f32_idx_f32_n_1_k_1_ad38b069`, `direct_conv2d_kernel_e_f32_nin_1_nout_1_573efd11`, `direct_conv2d_kernel_e_f32_nin_1_nout_2_1490a94e`, `direct_conv2d_kernel_e_f32_nin_1_nout_4_3a4fa75c`, `direct_conv2d_kernel_e_f32_nin_4_nout_4_318b7f9f`, `flip_kernel_e_f32_bool_u8_06261284`, `full_kernel_c_f32_n_4_cab93e66`, `kernel_binop_c_f32_n_4_08d83ff4`, `kernel_binop_c_f32_n_4_11303dc5`, `kernel_binop_c_f32_n_4_28707a0a`, `kernel_binop_c_f32_n_4_fe1d7e99`, `kernel_scalar_cmp_t_f32_bool_u8_n_1_2c9b281b`, `kernel_scalar_cmp_t_f32_bool_u8_n_1_7266deb3`, `kernel_scalar_cmp_t_f32_bool_u8_n_4_464a85ba`, `kernel_scalar_cmp_t_f32_bool_u8_n_4_a632eccd`, `mask_fill_kernel_t_f32_b_u8_n_1_050d7e41`, `mask_fill_kernel_t_f32_b_u8_n_1_6b9fcda1`, `mask_fill_kernel_t_f32_b_u8_n_4_10b2059e`, `mask_fill_kernel_t_f32_b_u8_n_4_7ffab2ad`, `mask_fill_kernel_t_f32_b_u8_n_4_a1ea536a`, `plane_shuffle_matmul_kernel_ea_f32_e_f32_vo_4_5fc744d1`, `slice_assign_kernel_e_f32_n_1_882fafb3`, `slice_assign_kernel_e_f32_n_4_4cab9544`, `slice_assign_kernel_e_f32_n_4_ad953d51`, `slice_assign_kernel_e_f32_n_4_d635fa32`, `slice_kernel_e_f32_4dc45abe`, `slice_kernel_e_f32_eb07e7ff`, `unary_float_f_f32_n_1_14203e43`, `unary_float_f_f32_n_4_1495d606`, `unary_float_f_f32_n_4_65417d5e`, `unary_float_f_f32_n_4_a687180b`, `unary_float_f_f32_n_4_d2ae0688`.

The ten largest kernels by total time (librispeech-scarlet-letter-window, traced `score_recording` pass):

| # | kernel name | count | total (us) | mean (us) | share of kernel time |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `direct_conv2d_kernel_e_f32_nin_1_nout_2_1490a94e` | 188 | 3640.626 | 19.365 | 14.67 % |
| 2 | `direct_conv2d_kernel_e_f32_nin_1_nout_4_3a4fa75c` | 188 | 3375.160 | 17.953 | 13.60 % |
| 3 | `kernel_binop_c_f32_n_4_08d83ff4` | 2444 | 2894.152 | 1.184 | 11.66 % |
| 4 | `plane_shuffle_matmul_kernel_ea_f32_e_f32_vo_4_5fc744d1` | 1504 | 2510.413 | 1.669 | 10.12 % |
| 5 | `direct_conv2d_kernel_e_f32_nin_4_nout_4_318b7f9f` | 564 | 2387.531 | 4.233 | 9.62 % |
| 6 | `copy_kernel_pack_t_f32_n_4_9c4e3d5b` | 376 | 776.184 | 2.064 | 3.13 % |
| 7 | `kernel_binop_c_f32_n_4_fe1d7e99` | 564 | 654.086 | 1.160 | 2.64 % |
| 8 | `copy_kernel_t_f32_n_1_a6f6c19c` | 376 | 646.115 | 1.718 | 2.60 % |
| 9 | `copy_kernel_t_f32_n_1_c464e847` | 376 | 644.508 | 1.714 | 2.60 % |
| 10 | `unary_float_f_f32_n_4_65417d5e` | 564 | 634.505 | 1.125 | 2.56 % |

Copy log (librispeech-scarlet-letter-window): 191 HIP copy calls moving 435168 bytes total (434416 B host-to-device in 190 calls — one 433,152 B waveform upload, one 512 B zero-state upload and 188 4 B scalar uploads — plus 752 B device-to-host in 1 call).

### Attribution and lever options

Verdict: dispatch-bound on all three fixtures (design section 4's rule, using the untimed pass's GPU-busy fraction `gpu_busy_fraction_of_untraced_e2e_median` from each fixture's committed summary; the traced-span fraction `gpu_busy_fraction` is lower still and selects the same branch). `librispeech-scarlet-letter` (777 frames): 68.002574 kernels launched per frame (52,838 kernels) and untimed GPU-busy fraction 0.312775 (traced 0.130389). `kokoro-pride-and-prejudice` (674 frames): 68.002967 kernels launched per frame (45,834 kernels) and untimed GPU-busy fraction 0.326306 (traced 0.115488). `librispeech-scarlet-letter-window` (188 frames): 68.010638 kernels launched per frame (12,786 kernels) and untimed GPU-busy fraction 0.376596 (traced 0.111580). All three exceed 4 launches/frame and sit below 0.5 GPU-busy, so `dispatch-bound` holds. `compute-bound` does not fire: the GPU-busy fraction is below 0.5 on every fixture, and the three largest kernels (`direct_conv2d` twice and `kernel_binop`) hold only 39.15 % / 39.28 % / 39.94 % of kernel time, also below 0.5. `copy-bound` does not fire: per-frame copied bytes are 2,312.66 / 2,312.76 / 2,314.72 B/frame (one batched waveform upload, one 512 B zero-state upload, one 4 B scalar upload per frame, one batched readback), flat rather than growing with recording length. Mixed picture: the recurrence launches 30.00 kernels/frame (23,311 / 20,221 / 5,641) and holds 39.01 % / 40.61 % / 52.49 % of untimed stage wall time on 28.63 % / 28.57 % / 29.37 % of GPU kernel time, and the convolutional stack launches 17.00 kernels/frame (13,209 / 11,458 / 3,196) with `copy_kernel*` layout variants among its five largest kernels, so the dispatch cost sits in both the recurrent step and the convolutional stack's layout chain.

Cost model (fitted across the three fixtures from `untraced.e2e_ms.median` `W_f`, `traced.e2e_pass.kernel_time_sum_ms` `G_f` and `traced.e2e_pass.kernel_count` `L_f` in each `<fixture>.json`): untimed wall per fixture `W_f = G_f + L_f × c + r_f`, where `c` is the per-launch host cost and `r_f` is the residual. Ordinary least squares of `W_f - G_f` on `L_f` with an intercept gives `c = 4.673404 µs/launch` (`0.004673404 ms/launch`; a zero-intercept fit gives `c = 4.234728 µs/launch`, shifting every expected wall by under 10 ms and changing no option's ranking) and shared intercept `R = -19.900 ms`. The per-fixture residuals `r_f = W_f - G_f - L_f × c` are `-14.158 ms` on the human clip (`338.717054 - 105.942073 - 52,838 × 0.004673404 = 232.774981 - 246.933344`), `-26.858 ms` on the synthesized passage (`278.083102 - 90.740259 - 45,834 × 0.004673404 = 187.342843 - 214.200819`) and `-18.683 ms` on the window cut (`65.882129 - 24.810949 - 12,786 × 0.004673404 = 41.071180 - 59.754149`); they are negative because `G_f` sums kernel durations on the traced pass while untimed host submission overlaps device execution, so `G_f + L_f × c` slightly overshoots the untimed wall. Each option changes only launches and GPU-busy time, holding `r_f` fixed: `W'_f = W_f - ΔL_f × c - ΔG_f`, and untimed staged total `S'_f = S_f - ΔL_f × c - ΔG_f` from `untraced.staged_total_ms.median` `S_f` (`352.393396 / 288.387066 / 61.977982 ms`). For the human clip's long-form ratio, the same-session `### Long-form re-measure (2026-12-14)` recorded uninstrumented candidate median `T = 0.935916590 s` and CTranslate2 baseline median `B = 0.614308993 s` over 24.85 s of audio (baseline RTF 0.024721, candidate RTF 0.037663, candidate/baseline 1.5235×); each option projects `T' = T - (W - W'_human)` (holding non-detector long-form time at `0.935916590 - 0.338717054 = 0.597200 s`) and reports candidate/baseline `T' / B` (parity is 1.0×, below 1.0× beats the baseline) and candidate RTF `T' / 24.85 s`. Every expected figure below is derived from `librispeech-scarlet-letter.json`, `kokoro-pride-and-prejudice.json` and `librispeech-scarlet-letter-window.json` in `crates/colcheia-whisper/results/detector-profile-2026-12-15/`.

- Lever option: Fused recurrent cell — expected untimed detector wall 233.407 ms (human clip), 186.732 ms (synthesized passage), 40.398 ms (window cut); human-clip long-form ratio 1.3521× baseline (RTF 0.033425)
- Lever option: Cheaper recurrence (3-gate GRU) — expected untimed detector wall 331.134 ms (human clip), 271.601 ms (synthesized passage), 64.061 ms (window cut); human-clip long-form ratio 1.5112× baseline (RTF 0.037357)
- Lever option: Removing the per-frame copy — expected untimed detector wall 335.086 ms (human clip), 274.933 ms (synthesized passage), 65.004 ms (window cut); human-clip long-form ratio 1.5176× baseline (RTF 0.037517)
- Lever option: Fused recurrent cell + cheaper recurrence — expected untimed detector wall 225.824 ms (human clip), 180.250 ms (synthesized passage), 38.577 ms (window cut); human-clip long-form ratio 1.3398× baseline (RTF 0.033120)
- Lever option: Batched convolutional stack and head — expected untimed detector wall 251.675 ms (human clip), 202.594 ms (synthesized passage), 44.903 ms (window cut); human-clip long-form ratio 1.3818× baseline (RTF 0.034160)
- Lever option: Fused recurrent cell + batched convolutional stack and head — expected untimed detector wall 146.364 ms (human clip), 111.243 ms (synthesized passage), 19.419 ms (window cut); human-clip long-form ratio 1.2104× baseline (RTF 0.029922)

Lever decision (2026-12-15): fewer, fused launches per step — the fused recurrent cell, with the batched convolutional stack and head over the whole recording taken beyond the stock levers on its go of 2026-12-15; expected untimed detector wall 146.364 ms (human clip), 111.243 ms (synthesized passage), 19.419 ms (window cut); human-clip long-form ratio 1.2104× baseline (RTF 0.029922). Declined: removing the per-frame copy — the batched stack removes the per-frame copy by construction; the cheaper recurrence — a 3-gate GRU changes the model and its outputs.

Measured (2026-12-16): librispeech-scarlet-letter — 777 frames over 24.850 s of audio, the baseline ONNX on rocm(0): 2,435 kernel dispatches in one traced pass, 3.134 per frame; the fused recurrent cell `lstm_step_f32_51ed5990` launches 777 times — exactly one per layer per frame — and the 36 frame-independent dispatches are the same at 777, 674 and 188 frames, the total following 3 × frames + 104; the pass pays 843 device-to-device copies (one per frame plus 66) and 779 state writes; detector median 22.974 ms, min 22.902 ms (one warm-up and five timed passes, one host clock around `score_recording`; 36.026, 22.974, 22.902, 22.946 and 32.017 ms); the whole session's peak process-tree RSS 16.30 GB at the watchdog's 0.253 s achieved interval (1,146 samples over 289.697 s), peak GTT delta 182.9 MB; co-tenants at or below 0.60 % CPU (the LLM server, its orchestration sidecar, the image-generation server, the transcription server, the whisper server), `gpu_busy_percent` 0 before and after, GTT 12.79 GB unchanged and VRAM 338.4 MB before and 345.9 MB after; the human clip's long-form ratio 0.754 against the record's baseline 0.614308993 s — candidate median 0.463373669 s beside its own baseline arm's 0.609293041 s in the same session, the detector's stage in that pass 44.851 ms against the profile's 338.717 ms; the long-form arm started 2026-12-16T23:55:51Z and its summary was written at 2026-12-17T00:01:27Z.
Measured (2026-12-16): kokoro-pride-and-prejudice — 674 frames over 21.542 s of audio, the baseline ONNX on rocm(0): 2,126 kernel dispatches in one traced pass, 3.154 per frame; the fused recurrent cell `lstm_step_f32_51ed5990` launches 674 times — exactly one per layer per frame — and the 36 frame-independent dispatches are the same at 777, 674 and 188 frames, the total following 3 × frames + 104; the pass pays 740 device-to-device copies (one per frame plus 66) and 676 state writes; detector median 19.897 ms, min 19.874 ms (one warm-up and five timed passes, one host clock around `score_recording`; 20.050, 19.897, 19.874, 19.880 and 26.264 ms); the whole session's peak process-tree RSS 16.30 GB at the watchdog's 0.253 s achieved interval (1,146 samples over 289.697 s), peak GTT delta 182.9 MB; co-tenants at or below 0.60 % CPU (the LLM server, its orchestration sidecar, the image-generation server, the transcription server, the whisper server), `gpu_busy_percent` 0 before and after, GTT 12.79 GB unchanged and VRAM 338.4 MB before and 345.9 MB after.
Measured (2026-12-16): librispeech-scarlet-letter-window — 188 frames over 6.000 s of audio, the baseline ONNX on rocm(0): 668 kernel dispatches in one traced pass, 3.553 per frame; the fused recurrent cell `lstm_step_f32_51ed5990` launches 188 times — exactly one per layer per frame — and the 36 frame-independent dispatches are the same at 777, 674 and 188 frames, the total following 3 × frames + 104; the pass pays 254 device-to-device copies (one per frame plus 66) and 190 state writes; detector median 5.879 ms, min 5.621 ms (one warm-up and five timed passes, one host clock around `score_recording`; 6.090, 5.621, 5.660, 5.879 and 6.462 ms); the whole session's peak process-tree RSS 16.30 GB at the watchdog's 0.253 s achieved interval (1,146 samples over 289.697 s), peak GTT delta 182.9 MB; co-tenants at or below 0.60 % CPU (the LLM server, its orchestration sidecar, the image-generation server, the transcription server, the whisper server), `gpu_busy_percent` 0 before and after, GTT 12.79 GB unchanged and VRAM 338.4 MB before and 345.9 MB after.

Identity and method (2026-12-16 re-measure). Engine commit:
5f7d938ebb8abef3f195e6b377bc65da6b58d865 (2026-12-16, "Merge the
accelerator feature's runtime-free name: accel enables no runtime, the
engine's build carries it, the device tests declare the runtime they run
on"), the main tip the session built from. Build:
`cargo build --release --offline --no-default-features --bin whisper-rtf`
(autotune off). Harness: a scratch binary outside the repository that
loads the detector once and calls the unmodified `score_recording` on
each pass; its timing mode runs one warm-up and five measured passes
with a single host clock around the call, its trace mode one pass under
rocprofv3; deleted after the session. The harness's own build line and
binary digest are not recorded in the committed summaries. The session
ran in the same pinned image as the section's preamble, on the same
device and driver; its userspace: rocprofv3 1.3.0 (ROCm 7.13.0, build
7.13.26183-83e9908b71), hipconfig emitting no version line in this image.

These figures are the cost model's projections, not measurements: both levers' device duration is not measured (`ΔG = 0`). The window-cut projection (19.419 ms) falls below that fixture's GPU-busy floor (24.811 ms) because the model's shared intercept is an average across the three fixtures; the human-clip and synthesized-passage projections stay above their floors. The device re-measure after the build replaces the projections with measured figures.

#### Fused recurrent cell (fewer launches per step)

The recurrence issues `30.001287 / 30.001484 / 30.005319` kernels per frame (`23,311 / 20,221 / 5,641`). Fusing the four-gate LSTM step (gate projections, sigmoid/tanh and cell update) into one kernel per frame leaves `777 / 674 / 188` launches, removing `ΔL = L_rec - frames` = `22,534 / 19,547 / 5,453` launches. The fused cell's GPU-busy time is `not measured` (no fused-cell kernel exists in the summaries); the number rests on holding the recurrence's GPU-busy time unchanged (`ΔG = 0`, i.e. `G_rec` = `30.332115 / 25.926973 / 7.286106 ms`), so any register or shared-memory saving is uncounted upside.

| fixture | ΔL (launches) | ΔL × c (ms) | ΔG (ms) | untimed wall W → W' (ms) | untimed staged S → S' (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `librispeech-scarlet-letter` | 22,534 | 105.310 | 0.000 | 338.717 → 233.407 | 352.393 → 247.083 |
| `kokoro-pride-and-prejudice` | 19,547 | 91.351 | 0.000 | 278.083 → 186.732 | 288.387 → 197.036 |
| `librispeech-scarlet-letter-window` | 5,453 | 25.484 | 0.000 | 65.882 → 40.398 | 61.978 → 36.494 |

Human clip long-form: `T' = 0.935916590 - 0.105310 = 0.830606 s`; ratio `0.830606 / 0.614308993 = 1.3521×` baseline; RTF `0.830606 / 24.85 = 0.033425`.

#### Cheaper recurrence (3-gate GRU in place of the 4-gate LSTM)

The committed LSTM computes four gates per step (`recurrent.rs`); a same-width gated recurrent unit computes three (reset, update, candidate). A GRU's per-frame launch count and GPU-busy kernel time are `not measured` (the summaries profile only the LSTM). The number rests on scaling the recurrence's GPU-busy time by the gate ratio `3/4` (`ΔG = 0.25 × G_rec` = `7.583 / 6.482 / 1.822 ms`) while conservatively holding launches at `30.00/frame` (`ΔL = 0`); if the GRU's untraced op graph also dropped a quarter of its launches, that would remove a further `7.5 × frames` launches (`27.234 / 23.624 / 6.589 ms` at `c`), which is not counted here. This changes the cell's weights and requires re-validation against the golden probabilities; it is a model change, not a bit-exact kernel rewrite.

| fixture | ΔL (launches) | ΔL × c (ms) | ΔG = 0.25 × G_rec (ms) | untimed wall W → W' (ms) | untimed staged S → S' (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `librispeech-scarlet-letter` | 0 | 0.000 | 7.583 | 338.717 → 331.134 | 352.393 → 344.810 |
| `kokoro-pride-and-prejudice` | 0 | 0.000 | 6.482 | 278.083 → 271.601 | 288.387 → 281.905 |
| `librispeech-scarlet-letter-window` | 0 | 0.000 | 1.822 | 65.882 → 64.061 | 61.978 → 60.156 |

Human clip long-form: `T' = 0.935916590 - 0.007583 = 0.928334 s`; ratio `0.928334 / 0.614308993 = 1.5112×` baseline; RTF `0.928334 / 24.85 = 0.037357`.

#### Removing the per-frame copy

The copy logs show exactly one host-to-device copy per frame — a 4 B scalar upload (`hipMemcpyHtoDAsync`, `777 / 674 / 188` calls moving `3,108 / 2,696 / 752 B`), on top of the one-time waveform upload (`1,790,208 / 1,552,896 / 433,152 B`), the one-time 512 B zero-state upload and the one-time readback (`3,108 / 2,696 / 752 B`). Removing the per-frame scalar upload eliminates `ΔL = frames` = `777 / 674 / 188` copy calls and `4 × frames` B of host-to-device traffic per recording (`0 B/frame` of scalar upload). Per-copy host submission time and the 4 B copies' GPU DMA time are `not measured` separately from `c` and `G`; the number rests on charging one fitted per-launch host cost per removed `hipMemcpyHtoDAsync` (`ΔL × c`, an upper bound on host saving because an async 4 B copy submission is no dearer than a kernel launch) and `ΔG = 0`.

| fixture | ΔL (copy calls) | bytes stopped moving (B) | ΔL × c (ms) | ΔG (ms) | untimed wall W → W' (ms) | untimed staged S → S' (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `librispeech-scarlet-letter` | 777 | 3,108 | 3.631 | 0.000 | 338.717 → 335.086 | 352.393 → 348.762 |
| `kokoro-pride-and-prejudice` | 674 | 2,696 | 3.150 | 0.000 | 278.083 → 274.933 | 288.387 → 285.237 |
| `librispeech-scarlet-letter-window` | 188 | 752 | 0.879 | 0.000 | 65.882 → 65.004 | 61.978 → 61.099 |

Human clip long-form: `T' = 0.935916590 - 0.003631 = 0.932285 s`; ratio `0.932285 / 0.614308993 = 1.5176×` baseline; RTF `0.932285 / 24.85 = 0.037517`.

#### Fused recurrent cell + cheaper recurrence

Combines the fused cell's launch reduction (`ΔL = L_rec - frames` = `22,534 / 19,547 / 5,453`) with the GRU's GPU-busy reduction (`ΔG = 0.25 × G_rec` = `7.583 / 6.482 / 1.822 ms`). Both component inputs carry the `not measured` caveats above (fused-cell GPU time and GRU timings), and the estimate rests on the same unchanged-residual model and the same 3/4 gate scaling with `ΔL` taken once from the LSTM's launch count.

| fixture | ΔL (launches) | ΔL × c (ms) | ΔG = 0.25 × G_rec (ms) | total saved (ms) | untimed wall W → W' (ms) | untimed staged S → S' (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `librispeech-scarlet-letter` | 22,534 | 105.310 | 7.583 | 112.894 | 338.717 → 225.824 | 352.393 → 239.500 |
| `kokoro-pride-and-prejudice` | 19,547 | 91.351 | 6.482 | 97.833 | 278.083 → 180.250 | 288.387 → 190.554 |
| `librispeech-scarlet-letter-window` | 5,453 | 25.484 | 1.822 | 27.306 | 65.882 → 38.577 | 61.978 → 34.672 |

Human clip long-form: `T' = 0.935916590 - 0.112894 = 0.823023 s`; ratio `0.823023 / 0.614308993 = 1.3398×` baseline; RTF `0.823023 / 24.85 = 0.033120`. Even with the recurrence fused and narrowed, the convolutional stack's 17.00 launches/frame (13,209 / 11,458 / 3,196 launches, holding 26.22 % / 25.37 % / 20.88 % of untimed stage wall time) become the largest remaining per-frame launch source; the summaries' per-stage kernel lists name only the top five kernels per stage, so the convolutional stack's exact non-convolution launch count is `not measured`.

#### Batched convolutional stack and head

Whether the recurrence is left as-is (`30.00` kernels/frame) or fused into one per-frame kernel (`1.00` kernel/frame), the convolutional stack (`17.00` kernels/frame, `13,209 / 11,458 / 3,196` launches) and the head (`7.00` kernels/frame, `5,440 / 4,719 / 1,317` launches) remain the largest per-frame launch source: together `24.00` kernels/frame (`18,649 / 16,177 / 4,513` launches, `39,339` across the three fixtures), holding `147.707 / 117.950 / 19.333 ms` of untimed stage wall time (`41.92 % / 40.90 % / 31.19 %`). Batching both over the whole recording replaces the per-frame launches with `24` one-time launches per fixture (`24 × F + 1 → 24`), so `ΔL = [18,625, 16,153, 4,489]` (`23.97 / 23.97 / 23.88` fewer launches/frame). The head's `8 B/frame` probability/flag transfer (`6,216 / 5,392 / 1,504 B`) moves in one whole-recording transfer instead of `777 / 674 / 188` per-frame transfers, so net copied bytes do not change (`ΔB = 0`). With `ΔG = 0` (`not measured`: whole-recording convolution and head kernels still perform the same arithmetic, and their device duration is unmeasured until built) and `c = 4.673404 µs/launch`, `W' = W − ΔL × c` and `S' = S − ΔL × c` give:

| fixture | ΔL (launches) | ΔL × c (ms) | ΔG (ms) | untimed wall W → W' (ms) | untimed staged S → S' (ms) |
|---|---|---|---|---|---|
| human clip | −18,625 | −87.042 | `0` (`not measured`) | 338.717 → 251.675 | 352.393 → 265.351 |
| passage | −16,153 | −75.490 | `0` (`not measured`) | 278.083 → 202.594 | 288.387 → 212.898 |
| window cut | −4,489 | −20.979 | `0` (`not measured`) | 65.882 → 44.903 | 61.978 → 40.999 |

Human clip long-form: `T' = 0.935916590 - 0.087042 = 0.848874 s`; ratio `0.848874 / 0.614308993 = 1.3818×` baseline; RTF `0.848874 / 24.85 = 0.034160`. On the window cut, the projected `44.903 ms` stays above that fixture's traced GPU-busy floor (`G = 24.811 ms`, exact `24.810949 ms`).

#### Fused recurrent cell + batched convolutional stack and head

Combines the fused recurrent cell (`ΔL_rec = L_rec − F = [22,534, 19,547, 5,453]`, leaving `1.00` recurrence kernel/frame) with batched whole-recording convolutional stack and head (`ΔL_conv+head = (L_conv + L_head) − 24 = [18,625, 16,153, 4,489]`, leaving `24` one-time launches per fixture). Total `ΔL = [41,159, 35,700, 9,942]` (`52.97 / 52.97 / 52.88` fewer launches/frame), leaving `15.03 / 15.04 / 15.13` kernels/frame (`11,679 / 10,134 / 2,844` launches: `14.00/frame` frontend, norm and output kernels, `1.00/frame` fused recurrence, and `24` one-time convolutional-stack and head launches per fixture), with `ΔB = 0` net copied bytes. With `ΔG = 0` (`not measured`: neither the fused recurrent cell's nor the batched convolution/head kernels' device duration is measured) and `c = 4.673404 µs/launch`, `W' = W − ΔL × c` and `S' = S − ΔL × c` give:

| fixture | ΔL (launches) | ΔL × c (ms) | ΔG (ms) | untimed wall W → W' (ms) | untimed staged S → S' (ms) |
|---|---|---|---|---|---|
| human clip | −41,159 | −192.353 | `0` (`not measured`) | 338.717 → 146.364 | 352.393 → 160.041 |
| passage | −35,700 | −166.841 | `0` (`not measured`) | 278.083 → 111.243 | 288.387 → 121.547 |
| window cut | −9,942 | −46.463 | `0` (`not measured`) | 65.882 → 19.419 | 61.978 → 15.515 |

Human clip long-form: `T' = 0.935916590 - 0.192353 = 0.743564 s`; ratio `0.743564 / 0.614308993 = 1.2104×` baseline; RTF `0.743564 / 24.85 = 0.029922`. On the window cut, the raw projection `19.419 ms` falls below that fixture's traced GPU-busy floor (`G = 24.811 ms`, exact `24.810949 ms`): the shared-intercept fit (`r = −18.683 ms`) credits removed host launches linearly even as `W'` approaches `G`, so `24.811 ms` is the GPU-busy floor bound on the window cut unless GPU-busy work itself shrinks (`ΔG < 0`, unmeasured) or host time overlaps device execution.

### Fixture conditions and summary files

Only the six-second window cut ships a committed `waveform_f32.npy`; the human clip and the synthesized passage were decoded from their committed audio (`1221-135767-0000.flac` and `speech.wav`) at 16 kHz through `faster_whisper.audio.decode_audio`, byte-identical to the measurement runner's decode. The synthesized passage's decoded waveform digest (`75759610cc1db2508dd577d47db1eb7536b0a72705d4643238e30c0c8f67dca7`) matches the three session records in `rtf.md` and `waveform_sha256` in `kokoro-pride-and-prejudice.json`.

| fixture | frames | samples | waveform sha256 | summary JSON |
| --- | ---: | ---: | --- | --- |
| `librispeech-scarlet-letter` | 777 | 397600 | `9fafbf7b5b19e4b4b1737db6f1cfa39b7bc1499c9bf150b330a0f988c082fd39` | `crates/colcheia-whisper/results/detector-profile-2026-12-15/librispeech-scarlet-letter.json` |
| `kokoro-pride-and-prejudice` | 674 | 344677 | `75759610cc1db2508dd577d47db1eb7536b0a72705d4643238e30c0c8f67dca7` | `crates/colcheia-whisper/results/detector-profile-2026-12-15/kokoro-pride-and-prejudice.json` |
| `librispeech-scarlet-letter-window` | 188 | 96000 | `5b03945edc7711d1630c2443d359578022d4e2e95a85af32ccef5d8eb0118592` | `crates/colcheia-whisper/results/detector-profile-2026-12-15/librispeech-scarlet-letter-window.json` |

Session summary: `crates/colcheia-whisper/results/detector-profile-2026-12-15/session.json` (identity, quiet-window pair, co-tenant roles, watchdog peaks and intervals, and the attribution table).

Flamegraph (2026-12-16): not run — the host's `perf` opens no event at all (`kernel.perf_event_paranoid` is 4 and a container's PERFMON capability does not lift it; `perf record -g` prints "Failure to open any events for recording" before the detector starts, and `perf stat -e task-clock` fails the same way), and the host's perf 7.0.14 does not match the 7.3.0-1007-oem kernel, so no host-side stack samples exist to attribute.
