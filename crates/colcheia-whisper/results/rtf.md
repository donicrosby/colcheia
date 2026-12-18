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

## RTF, batch 1

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16 | 0.614467 | 0.622206 | 0.020740 | 0.614467, 0.645510, 0.624900, 0.614920, 0.622206 |
| CTranslate2 4.8.2, float16 | 0.217995 | 0.219122 | 0.007304 | 0.217995, 0.218594, 0.221511, 0.219870, 0.219122 |

Ratio candidate / baseline, medians: **2.840×**; by minima: 2.819×. Decision
rule §7.3 — below 2× is "worth building", above is ASSESS → **ASSESS**.

## RTF, batch 16

| Arm | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16 | 9.355627 | 9.368637 | 0.312288 | 9.421838, 9.393895, 9.355627, 9.356709, 9.368637 |
| CTranslate2 4.8.2, float16 | not measured | not measured | not measured | — |

Per window, batch 16 costs 0.585540 s against batch 1's 0.622206 s — 0.941×,
a 5.9 % batching gain. Batch 16 for the baseline is not measured because
`WhisperModel.encode` accepts one unbatched `(128, 3000)` mel and adds batch
size 1 itself; no batch-16 entry point is invoked.

## Stem as unfold + GEMM (autotune off)

The stem now runs each convolution as an F32 unfold plus one matmul (spec
§4.2) in place of Burn's stock `conv1d`. Same protocol, same binary flags and
the same session discipline as the tables above: one interleaved session,
ten-call warm-up per arm, five timed repetitions with `client.sync()` before
and after every forward, the CTranslate2 baseline re-measured in the same
session and interleaved, and a co-tenant snapshot on every rep.

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, stem as unfold + GEMM | 0.321252 | 0.326819 | 0.010894 | 0.326819, 0.321252, 0.330165, 0.326650, 0.339177 |
| CTranslate2 4.8.2, float16 | 0.220058 | 0.224673 | 0.007489 | 0.222989, 0.224673, 0.220058, 0.229845, 0.228603 |

Ratio candidate / baseline in this session, medians: **1.455×**; by minima:
1.460×. Decision rule §7.3 — below 2× is "worth building", above is ASSESS →
**worth building**. Against the previous record's 2.840× this is 0.512× the
ratio; against the previous record's own candidate median (0.622206 s) the
new median is 0.525×.

Batch 16:

| Arm | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, stem as unfold + GEMM | 5.780469 | 5.813290 | 0.193776 | 5.986649, 5.806873, 5.813290, 5.780469, 5.842234 |
| CTranslate2 4.8.2, float16 | not measured | not measured | not measured | — |

Against the previous record's batch-16 candidate median (9.368637 s) the new
median is 0.620×. Per window, batch 16 costs 0.363331 s against batch 1's
0.326819 s — 1.112×, an 11.2 % batching penalty; the batching gain the stock
stem showed (0.941×) does not survive the stem's removal from the window.

### Breakdown

Instrumented run, `client.sync()` at every observer boundary, five
repetitions after ten instrumented warm-ups; the uninstrumented min/median
above are the RTF numbers.

Batch 1 — instrumented total 0.348891 s median (uninstrumented median
0.326819 s, so the sync overhead is 6.8 %):

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total | Share of the 30 s window |
|---|---:|---:|---:|---:|
| full forward (sync overhead included) | 0.342652 | 0.348891 | 100.00 % | 1.163 % |
| stem + positional embedding | 0.011070 | 0.011649 | 3.34 % | 0.039 % |
| block loop (32 blocks) | 0.330614 | 0.336018 | 96.31 % | 1.120 % |
| final layer norm | 0.000357 | 0.000380 | 0.11 % | 0.001 % |
| block 0 attention | 0.008695 | 0.008992 | 81.4 % of the sampled block | — |
| block 0 MLP | 0.002040 | 0.002052 | 18.6 % of the sampled block | — |

Batch 16 — instrumented total 7.427062 s median (uninstrumented median
5.813290 s, 27.8 %; the instrumented batch-16 spread is wide — 5.819770 s to
10.814936 s — so the instrumented total is reported for the shares only):

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total | Share of the 30 s window |
|---|---:|---:|---:|---:|
| full forward (sync overhead included) | 5.819770 | 7.427062 | 100.00 % | 24.76 % |
| stem + positional embedding | 0.285876 | 0.293782 | 3.96 % | 0.979 % |
| block loop (32 blocks) | 5.508982 | 7.124782 | 95.93 % | 23.75 % |
| final layer norm | 0.009845 | 0.010186 | 0.14 % | 0.034 % |
| block 0 attention | 0.135721 | 0.156239 | 80.4 % of the sampled block | — |
| block 0 MLP | 0.036426 | 0.038201 | 19.6 % of the sampled block | — |

Reading: the stem's share collapses. The stock-`conv1d` stem measured
0.305493 s median at batch 1 (48.80 % of the forward) and 4.389749 s at
batch 16 (46.83 %); the unfold + GEMM stem measures 0.011649 s (3.34 %) and
0.293782 s (3.96 %). The block loop is now essentially the whole forward. The
stem stage is also at the spike's own isolated figure: 0.011649 s against the
spike's 11.716 ms for the two stem cells (spec §7.4's stem reversal line is
300 ms, 1.0 % of the 30 s window; the stem is now 0.039 % and 0.979 % of it,
so the reversal condition that reopened the vendor-route evaluation is no
longer crossed at batch 1 and is at the line at batch 16). Every attention
figure in this breakdown is the composed fallback's: with the autotune
feature off the default `AttentionStrategy` is `Fallback`, which
materializes the scores, not the fused tile-DSL routine
(`openspec/specs/whisper-encoder/spec.md`, build attribution, 2026-12-04).

### Projection check

The spike projected the whole encoder at 359.780 ms = 1.642× the baseline on
arithmetic alone (its isolated stem medians added to the engine record's
batch-1 breakdown). The measured batch-1 median is **0.326819 s**, 32.96 ms
below the projection (0.909×). The difference is the stock stem figure the
arithmetic used: the spike's isolated stock-`conv1d` stem measured
274.143 ms, while the engine's own breakdown recorded 305.493 ms. Substituting
the engine's own stage (0.622206 − 0.305493 + 0.011716 = 0.328429 s) leaves
the projection within 1.6 ms of the measured median. The projection is
arithmetic, not a re-measurement, and the measurement is the record.

### Peaks

The unfold materializes a `(batch, 3 · channels, output_length)` F32 tensor
per cell before the matmul — for conv2 at batch 16 that is
16 × 3840 × 1500 × 4 B ≈ 369 MB — so the footprint is measured, not assumed.

- Batch 1, a single documented guarded forward (`whisper-rtf serve`, one
  warm-up, one measure) under the 12 GiB cgroup: peak process-tree RSS
  **1.646 GB**, peak GTT delta **1.804 GB** (one probe run recording both
  peaks and its return code 0; the raw probe record is not published).
- Batch 16 under the runner's own 36 GiB cgroup and 34 GiB RSS / 32 GiB
  GTT-delta budgets: the integrated runner completed all five reps with no
  watchdog abort; its per-rep RSS peak was 0.467 GB. A separate single
  batch-16 forward under the crate README's documented 6 GiB GTT-delta
  watchdog **refused**: the probe aborted at a GTT delta of 6.875 GB, and a
  retry with the limit raised to 18 GB aborted again at 18.758 GB (two probe
  runs, each recording its abort point; the raw records are not published).
  The batch-16 exact peak GTT
  delta is therefore **not measured** — it sits above the 18 GB abort point
  and below the 32 GiB budget under which the integrated run completed — and
  no co-tenant reading for the retry's window is recorded, so the delta is
  not cleanly attributable.

### Co-tenant snapshots per rep

Every timed rep of the session carried the bench-rule snapshot; the raw
per-rep JSONL — ten reps, each recording the GPU-holding containers'
`docker stats`, the amdgpu sysfs counters, the active clock level and the
host memory and load figures — is not published. The ranges across
the five batch-1 and five batch-16 reps:

| Field | Batch 1 (5 reps) | Batch 16 (5 reps) |
|---|---|---|
| `docker stats --no-stream`, GPU holders | comfyui 0.48–0.58 %, insanely-fast-whisper-rocm 0.07–0.15 %, lemonade 0.01–5.60 %, lemonade-server 0.16–5.23 %, speakeasy 0.07–4.94 % | comfyui 0.44–0.53 %, insanely-fast-whisper-rocm 0.07–0.14 %, lemonade 0.01–5.69 %, lemonade-server 0.19–0.52 %, speakeasy 0.05–8.08 % |
| co-tenant CPU violations (> 10 %) | none | none |
| `gpu_busy_percent` (recorded, not gated) | 100 | 100 |
| `pp_dpm_sclk` active level | 2725–2893 MHz | 2885–2897 MHz |
| `mem_info_gtt_used` | 23 884 107 776 – 52 501 291 008 bytes | 55 487 037 440 bytes |
| `mem_info_vram_used` | 328 441 856 – 499 458 048 bytes | 502 091 776 bytes |
| host `MemAvailable` | 62.8–92.4 GB | 61.7–61.9 GB |
| host load average (1 min) | 4.47–5.49 | 7.30–8.12 |

The batch-1 GTT counter steps from 23 884 107 776 to 52 501 291 008 bytes
between reps 4 and 5 with no bench of ours in between (the runner's own arms
are excluded from the attribution): a co-tenant grew GTT during the session,
which is why the batch-1 snapshots carry a range and why the runner's own
per-rep GTT-delta watchdog read zero against its per-call baseline. The
batch-16 snapshots sit at a single value across all five reps.

## Decoder line (greedy, autotune off)

End-to-end timing for the conformant Burn encoder plus the production greedy
decode loop (`WhisperEncoder` + `greedy_decode`, F16, autotune off) against
CTranslate2 greedy transcription of the same mel, in a throwaway container.
One session, interleaved arms, five timed repetitions after a ten-call
warm-up, `client.sync()` before and after the encoder forward and around the
decode loop.

- Candidate: `whisper-rtf decode` from the pinned ROCm image
  (`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c38750…b3f697`,
  the engine on HIP 7.13.99004, the toolkit on its loader path; the image's
  torch 2.10.0+rocm7.13.0a20260513 runs on HIP 7.13.26183, a build the
  engine does not load), built `--no-default-features`. The encoder forward
  is the same window as the encoder line; the decoder is the production
  `greedy_decode` loop over the fixture's 444 generated tokens (a run to the
  448-position length cap — the fixture emits no end-of-text token, so this is
  the worst case for a 30-second window, not a typical one). The KV cache is
  allocated at batch 1 (spec §9.1).
- Baseline: CTranslate2 4.8.2 `Whisper.generate` with `beam_size=1` (greedy
  search) through the speakeasy image
  (`ghcr.io/donicrosby/speakeasy:rocm`, CTranslate2 4.8.2, faster-whisper
  1.2.1, torch 2.14.0+rocm10.1.0, HIP 7.16.26385), on the same
  `(1, 128, 3000)` mel, primed with the same forced prefix
  `[50258, 50259, 50360, 50364]` (the tokenizer's `sot_sequence` plus
  `no_timestamps`), `max_length=448`. Wall clock between
  `torch.cuda.synchronize()` brackets around the whole encode + decode call.
  VERIFIED — `beam_size=1` is greedy (the installed CTranslate2 4.8.2
  `Whisper.generate` pybind docstring: "beam_size: Beam size (1 for greedy
  search)"), and `prompts` is a required argument of the installed signature.
- Both arms consume the same committed mel (`golden/mel_input_f16.npy`).
- Arms interleave candidate, baseline, candidate, baseline …; every ratio is
  against the baseline measured in the same session on the same GPU.
- Quiet window: no GPU-device-holding container other than the arm's own above
  10 % CPU, and no other bench or build. Every rep passed it
  (`co_tenant_cpu_violations` empty); the clock read 2866–2900 MHz across the
  reps.

### RTF, batch 1 (encoder + greedy decoder)

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder + greedy decoder, autotune off, F16 | 5.822075 | 5.993635 | 0.199788 | 6.726099, 6.430426, 5.993635, 5.822075, 5.827483 |
| CTranslate2 4.8.2, greedy (`beam_size=1`), float16 | 1.101261 | 1.136068 | 0.037869 | 1.146911, 1.102800, 1.210176, 1.136068, 1.101261 |

Ratio candidate / baseline, medians: **5.276×**; by minima: 5.287×. Decision
rule §8.3 — below 2× is "worth building", at or above is ASSESS → **ASSESS**.
The first candidate rep (6.726 s against 5.822–5.994 s) is the slowest of the
five; min and median agree on the ratio.

### Breakdown

The candidate's encoder and decoder are timed apart in the same rep; the
baseline's `generate` measures encode + decode as one call.

| Quantity | Value |
|---|---|
| Encoder median | 0.342473 s (min 0.336733) |
| Decoder median (444 generated tokens) | 5.655289 s (min 5.455924) |
| Per-step mean (decoder median / 444) | 12.737 ms |
| Tokens per second (444 / decoder median) | 78.51 |
| End-to-end median | 5.993635 s |
| RTF, end to end (median / 30) | 0.199788 |

The decoder is the whole window: 94.4 % of the end-to-end median; the encoder
is 5.7 %. The encoder re-measure is 0.342473 s median against the encoder
line's recorded 0.326819 s (1.048×) — the same build and binary, measured in
the same session.

### Launch accounting (measured, not estimated)

One production decode was run with the runtime's execution observer installed
(`burn::cubecl::logging`, `ExecutionKind::Kernel`), outside the timed reps and
after the warm-up. The runtime's `CUBECL_DEBUG_LOG` does **not** record
per-launch dispatches — it sets the compilation and autotune log levels only
(`crates/cubecl-runtime/src/config/env.rs` at the pin: `with_debug_log` calls
`with_debug_levels(DebugLevels::DEBUG)`), and neither runs in an autotune-off
build — so the count comes from the observer.

447 forwards (the 3 prefix-prefill forwards plus 444 generated) issued
**169 877** kernel dispatches → **380.0 per forward**, i.e. per step. The
protocol's decoder median (5.655289 s for 444 steps) is 12.737 ms per step →
**33.5 µs per launch** — arithmetic over the un-timed logging run, not a timed
figure.

By op family over the run: elemwise binary 54 538; cast 23 244; matmul 21 908
(`CubeStagedMatmulKernel` 7 160 + `PlaneShuffleMatmulKernel` 14 748); reduce
18 774; elemwise-scalar 14 751; unary-float 11 175; comparison 8 940;
mask-fill 8 940; slice-assign 3 576; copy 3 576; select 447; fill 8.

Spec §8.2 estimated ~20 launches per step per layer (4 layers → ~80 per step).
The measured 380 per step is 4.75× that estimate: the estimate counted 2
attention calls and 4 LayerNorms per layer, but the attention op is burn's
composed fallback (a matmul, a scalar multiply, the seven-kernel softmax, a
matmul over two attention calls per layer) and each LayerNorm is nine composed
kernels, so the per-step launch count is what the composed graph issues, not
the op count. The step is launch-bound at 380 launches of 33.5 µs each.
VERIFIED — the fallback is the autotune-off default at burn `b4c723732`
(`crates/burn-cubecl/src/kernel/attention/base.rs:22-30`,
`crates/burn-cubecl/src/ops/module.rs:491-510`), its decomposition is in
`crates/burn-backend/src/backend/ops/modules/attention.rs`, and LayerNorm is
`layer_norm` at `crates/burn-backend/src/backend/ops/modules/base.rs:1168`.

### The step against the conformance record

`results/conformance.md` records the same production loop at 117.8 ms per step
(52.285 s for 444 steps, a single un-timed run). The protocol's timed reps
measure 12.737 ms per step — the same quantity, 9.2× apart. The loop is
unchanged between the two, and the difference is attributed to named, measured
conditions plus a stated residue:

- **The two figures were built by different profiles.** The conformance
  record's sub-tests run the `whisper-conform` binary built without
  `--release` and mounted from `target/debug` (the crate README, "The
  full-length conformance run"); the RTF harness is built and mounted
  `--release` (the README, "Encoder-line RTF"). Neither the workspace nor the
  crate declares a `[profile]` override, so the recorded 117.8 ms/step is an
  unoptimized-binary figure and the 12.737 ms/step is an optimized one.
- **First contact with a compilation cache is a large, measured term.** A
  release `whisper-conform decoder-greedy` first run against a fresh
  compilation cache measured 11.226 s of decode wall (25.284 ms/step, 444/444
  pass); the same binary, same invocation, against the cache it had just
  written, measured 3.318 s (7.472 ms/step, 444/444 pass). The cold run grew
  the cache from 0 bytes / 0 files to 2 092 904 bytes / 3 files; the warm
  run left it byte-identical at 2 092 904 bytes / 3 files — two runs, each
  recording its decode wall, its 444/444 token identity and the cache's byte
  and file counts before and after; the raw outputs and cache JSON are not
  published. The first
  run compiles the kernels the decode reaches inside its own wall time. The
  conformance record's own cache log — 116,500 lines captured with the run,
  not published — records
  123 kernel compilations across the decoder runs, and the decoder sub-tests
  ran within minutes of each other (raw run ids 31–112 s apart), so the 52.285 s
  run saw a partially populated cache; the record does not state that run's cache
  state. The two warm figures come from different conditions: the protocol's
  12.737 ms/step is the RTF harness's decode arm — five timed reps whose
  integrated runner polls the candidate's cgroup memory with `docker stats`
  inside every timed rep — while this pair's 7.472 ms/step is a fresh-process
  figure, the standalone release `whisper-conform` binary under the external
  `/proc`-and-sysfs probe, a single run. The gap is measured: on 2026-12-05,
  in one session and one build, both figures reproduced within 10 % — the
  timing runner's decode arm 12.534 and 12.877 ms a step against its record's
  12.737, the standalone binary 8.099 and 7.927 against its record's 7.472,
  the two ranges disjoint. The in-window `docker stats` polling moves the
  step by at most 0.08 ms and is not the cause; no practice tried — a step
  sync, a host non-finite count, the poll at the engine runner's cadence and
  at twice it, the execution observer, all of them together — moves the step
  by more than 0.14 ms. The remainder, 4.4-4.6 ms a step, is a reproducible
  difference between a fresh standalone process and the same loop in a
  long-lived process, not explained.
- The step syncs once per step and is launch-bound, so its wall follows the
  device's per-kernel time. The reps here ran at 2866–2900 MHz; the
  conformance record does not carry its run's device clock.

What remains unmeasured is the dev-profile binary's warm figure for this
sub-test (no warm dev run exists), the 52.285 s run's device clock, and why
the same loop runs 4.4-4.6 ms a step faster in a fresh process than in a
long-lived one (open in the 2026-12-05 attribution record: the process
lifetime, the standalone's timing definition, the container's cgroup and the
missing external memory probe are named as open, not measured). The design
estimate (spec §8.2: ~10 ms/step) matches the protocol figure (12.737
ms/step); the single un-timed run is the outlier.

### Peaks

- Process-tree RSS peak **1.084 GiB (1.164 GB)**, GTT-delta peak
  **1.930 GiB (2.072 GB)**, under the documented 12 GiB cgroup with the
  probe's default 3 GiB RSS / 6 GiB GTT-delta budgets (one probe run
  recording both peaks and its return code 0; the raw probe record is not
  published). The decoder's own
  footprint (spec §9.1: ~343.8 MB parameters plus the batch-1 cache) sits
  inside the whole-model figure; the cache is allocated at batch 1.
- The integrated runner's per-rep watchdog read the candidate's cgroup memory
  (`docker stats`) at a 0.47 GiB (0.51 GB) peak and a GTT delta of 0 against its per-call
  baseline — the model loads at service start, before the timed calls, so the
  per-call GTT delta is zero and the whole-run probe above is the figure.

### Co-tenant snapshots per rep

Every timed rep carried the bench-rule snapshot; the ranges across the five
candidate and five baseline reps:

| Field | Range |
|---|---|
| `docker stats --no-stream`, GPU holders | comfyui 0.45–0.67 %, insanely-fast-whisper-rocm 0.08–0.18 %, lemonade 0.01–5.69 %, lemonade-server 0.17–1.89 %, speakeasy 0.06–0.18 % |
| co-tenant CPU violations (> 10 %) | none |
| `gpu_busy_percent` (recorded, not gated) | 99–100 |
| `pp_dpm_sclk` active level | 2866–2900 MHz |
| `mem_info_gtt_used` | 82 726 907 904 bytes (constant) |
| `mem_info_vram_used` | 533 168 128–533 172 224 bytes |
| host `MemAvailable` | 16.2–17.2 GB |
| host load average (1 min) | 6.38–7.79 |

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

## Autotune on, warm cache

The autotuner is a default feature of the crate (`autotune = ["burn/autotune"]`).
The tuned number this section would carry — the candidate's time with the
autotuner on and a warm kernel cache, with the ratio against the autotune-off
candidate's median above — **was not produced**. The pre-tune that fills that
cache did not complete: attempt 1 stopped after 1100.3 s (~18.3 minutes)
while its first attention candidate was compiling, and attempt 2 ran to its
5400 s (90-minute) wall cap with the attention autotune still compiling.
Both were batch 1 under the 12 GiB cgroup and 6 GiB GTT-delta watchdog; their
measured RSS peaks stayed below 10 GiB. The cost and evidence are in
[Pre-tune](#pre-tune-autotune-on); the table cannot be
shown beside the autotune-off one and no ratio between the two candidate
numbers exists.

What the attempts did measure is the shape of the cost. Every operator the
encoder reaches before the attention op is tuned and committed — two `conv1d`,
the matmul family, the final LayerNorm reduction: 6 tunes in the store — and the
attention autotune is the binding cost, at roughly 2–16 minutes of in-process
compilation per candidate kernel on this device. [Cache stability](#cache-stability)
shows the committed tune entries as hits in one fresh-container run.

## Breakdown

Instrumented run: `client.sync()` at every observer boundary, five repetitions
after ten instrumented warm-ups. Every figure below is that run; the
uninstrumented min/median above are the RTF numbers. The instrumented total is
reported beside the application stages so the sync overhead is visible.

Batch 1 — instrumented total 0.625925 s median (uninstrumented median
0.622206 s, so the sync overhead is 0.6 %):

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total | Share of the 30 s window |
|---|---:|---:|---:|---:|
| full forward (sync overhead included) | 0.625728 | 0.625925 | 100.00 % | 2.086 % |
| stem + positional embedding | 0.304234 | 0.305493 | 48.80 % | 1.018 % |
| block loop (32 blocks) | 0.319151 | 0.319931 | 51.11 % | 1.066 % |
| final layer norm | 0.000331 | 0.000359 | 0.06 % | 0.001 % |
| block 0 attention | 0.008525 | 0.008801 | 82.0 % of the sampled block | — |
| block 0 MLP | 0.001908 | 0.001934 | 18.0 % of the sampled block | — |

Batch 16 — instrumented total 9.374683 s median (uninstrumented median
9.368637 s, 0.06 %):

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total | Share of the 30 s window |
|---|---:|---:|---:|---:|
| full forward (sync overhead included) | 9.368479 | 9.374683 | 100.00 % | 31.25 % |
| stem + positional embedding | 4.377153 | 4.389749 | 46.83 % | 14.63 % |
| block loop (32 blocks) | 4.973013 | 4.988264 | 53.21 % | 16.63 % |
| final layer norm | 0.008712 | 0.008856 | 0.09 % | 0.030 % |
| block 0 attention | 0.122054 | 0.122374 | 78.3 % of the sampled block | — |
| block 0 MLP | 0.033765 | 0.033943 | 21.7 % of the sampled block | — |

Per-block spread is small: the 32 block medians at batch 1 run from 0.009954 s
to 0.010063 s and at batch 16 from 0.155279 s to 0.156026 s; the slowest block
by median is block 3 at batch 1 and block 0 at batch 16. The sum of the 32
block medians matches the loop total at both batches (0.3200 s against
0.3199 s at batch 1), so the loop contains no measurable sync overhead of its
own — the barrier cost sits at the boundaries the observer adds.

Reading: the window is two roughly equal halves. The stem — two F32-arithmetic
`conv1d` layers and the positional-embedding add — is 48.8 % of the batch-1
forward and 46.8 % of the batch-16 forward. The 32 pre-LN blocks are the other
half, and inside a block the attention branch (QKV projection, the attention
op, the output projection) is about four fifths of the block. The final
LayerNorm is noise at both batches. Every attention figure in this breakdown
is the composed fallback's — the autotune-off build's default strategy, which
materializes the scores, not the fused tile-DSL routine
(`openspec/specs/whisper-encoder/spec.md`, 2026-12-04).

Spec §7.4's stem reversal line is 300 ms (1.0 % of 30 s) at batch 1 or 16: the
stem measures 0.305 s at batch 1 and 4.390 s at batch 16, so the line is
crossed at batch 1 by 1.8 % and at batch 16 by a factor of 14.6.

## Co-tenant snapshots per rep

Every timed rep carried the bench-rule snapshot. Values are identical to
recording precision across the five batch-1 reps of both arms and the five
batch-16 reps, so one representative line per batch is given; each rep's own
snapshot record (the raw JSONL) is not published.

| Field | Batch 1 (each rep) | Batch 16 (each rep) |
|---|---|---|
| `docker stats --no-stream`, GPU holders | comfyui 0.43–0.50 % / 1.887 GiB, insanely-fast-whisper-rocm 0.11–0.16 % / 6.572 GiB, lemonade-server 0.01–0.64 % / 175 MiB, speakeasy 0.06–0.16 % / 398 MiB | same containers, same bands |
| co-tenant CPU violations (> 10 %) | none | none |
| `gpu_busy_percent` (recorded, not gated) | 100 | 100 |
| `pp_dpm_sclk` / `freq1_input` | 2882–2900 MHz / 2.88–2.90 GHz | 2884–2897 MHz / 2.88–2.90 GHz |
| `mem_info_gtt_used` | 13 262 794 752 bytes | 9 373 519 872 bytes |
| `mem_info_vram_used` | 259 203 072 bytes | 255 463 424 bytes |
| attributed GTT (DRM fdinfo) | comfyui 3.73 GB, speakeasy 3.50 GB, insanely-fast-whisper-rocm 2.14 GB | same containers |
| resident LLM (`lemonade-server`) GTT | not resolved by the snapshot (its process namespace exposes no DRM fdinfo allocation) | same |
| host `MemAvailable` | 101.2–101.5 GB | 100.9–101.0 GB |
| host load average (1 min) | 3.36–3.86 | 3.4–3.9 |

The aggregate GTT counter includes both arms' own HIP contexts (the arm
containers are excluded from the per-container attribution): roughly 3.9 GB of
the batch-1 aggregate is not attributed to any co-tenant. The batch-16
snapshots were taken after the baseline arm's container closed, so the
aggregate drops from 13 262 794 752 to 9 373 519 872 bytes (−3.89 GB): the
difference reflects the released baseline context plus the candidate's batch-16
activation and cache growth, which pushes the counter back up.

## Dtype of the comparison

Both arms run the checkpoint's own F16 weights and `float16` compute. The
candidate is the autotune-off build, which is the path every conformance
number was taken on. A bf16 comparison arm is named in the design spec
(§3, M1.4) but is **not measured** here.

## Pre-tune (autotune on)

The autotuner keys on shapes, so a batch-1 cache does not serve batch 16 and
the cache is warmed once per shape before a measurement run. `scripts/pretune.py`
drives the harness's warm-up path at each batch under the documented
invocation, the persistent CubeCL cache mounted, with the tuner log on. The
knob is `CUBECL_DEBUG_LOG=<path>` at the pin
(`1f933c32852973c052e2eac3ae08eb62235aa725`): `cubecl-runtime`'s
`src/config/env.rs` reads it at `:14`, routes the debug sink to that file for a
value that is not `stdout`/`stderr`/`1`/`true`/`0`/`false` (`:128-140`), and
`DebugLevels::DEBUG` sets the compilation and autotune log levels to `Full`
(`:195-200`), so the tuner records every candidate step. All sessions ran under
the 12 GiB cgroup with no swap. Peak RSS is the container's cgroup memory from
`docker stats`, and the GTT delta is the amdgpu sysfs counter. The current
pre-tune tool enforces 10 GiB RSS and 6 GiB GTT-delta limits; the earlier
recorded attempts did not enforce the separate RSS abort.

| Session | Cache at start (bytes) | Cap (s) | Elapsed (s) | Kernels compiled | Cache after (bytes) | Peak RSS (GB) | GTT delta (GB) | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Attempt 1, batch 1 | 0 | — | 1100.3 | 79 | 3 213 564 | 5.71 | 1.89 | stopped while the first attention candidate compiled |
| Attempt 2, batch 1 | 3 213 564 | 5400 | 5401.6 | 37 | 9 378 668 | 5.87 | 1.84 | wall cap fired, attention autotune still compiling |
| Warm-cache check, batch 1 | 9 378 668 | 180 | 180.9 | 0 | 9 378 668 | — | — | cap fired, no compilation (see below) |

An earlier characterization, under a 600 s cap, had already reached the same
point: a cold session was compile-bound and stopped after 420 s on a
`burn_cubecl::ops::numeric::fill_device_dtype::FullKernel` compilation, and a
warm session's cap fired at 608 s with the log holding 5 lines and the last
tuner activity a lookup of `AttentionKey` reported as a `Miss`. The later
bounded attempts extended that evidence: attempt 1 stopped after 1100.3 s
(~18.3 minutes) while its first attention candidate compiled; attempt 2 ran to
its 5400 s (90-minute) wall cap with the attention autotune still compiling.
The executed evidence is one ~18.3-minute stop and one full 90-minute
non-completion, not two 90-minute attempts.

The binding cost is that compilation. In attempt 1 the first attention
candidate — `cubek_attention::kernels::routines::cube::staged::kernel::CubeStagedAttentionKernel`,
cube dim `(32, 2, 1)` — held the process for about 16.5 minutes of in-process
userspace work (one core at 100 %, the GPU clock pinned at 2900 MHz) with no
log flush, then wrote a 182 442-line IR dump; its `[START_KERNEL_COMPILATION]`
and `[END_KERNEL_COMPILATION]` markers landed together, which is why the
session reads as silent in between. Attempt 2 compiled 37 further attention
candidates in its 90 minutes — roughly 2.4 minutes each once the store had
warmed — and the tune still had not reached a decision when the cap fired. The
attention autotune did not complete in that full 90-minute attempt; the other
attempt stopped after ~18.3 minutes while its first candidate compiled. The
autotune-on RTF therefore could not be measured through this pre-tune; these
are the observed execution bounds, not two 90-minute attempts.

Attempt 2's window was not perfectly quiet: 8 of 303 samples recorded a live
GPU-holding co-tenant above the 10 % CPU predicate (`speakeasy` in 7,
`lemonade-server` in 1, each a brief 14–15 %), and no bench or build of ours ran
beside it. It does not change the finding — no attention tune committed a
winner — but the tuner selects on timing, so the pre-tune's per-candidate
numbers are not a selection of record.

## Cache stability

A tune is stored under a table and an entry. `TuneTableName` names the table
`autotune/<version>/layout-v2/<hardware>/<tuner>` (`cubecl-runtime`'s
`src/tune/cache/table.rs:93-115` at the pin, the hardware segment the device's
`HardwareIdentity`), and the entry is `TuneEntry { key, checksum }`, the
checksum that of the candidate list the key was tuned under (`table.rs:27-33`).
Both are functions of the running binary and the device, so a second process
with the same binary reuses every committed tune.

A fresh container against the warmed cache wrote five lines in total and no
kernel compilation, and left the cache directory unchanged in size at
9 378 668 bytes before and after:

```text
look up key=ConvAutotuneKey { kernel_size: [3], stride: [1], padding: [(1, 1)], dilation: [1], groups: 1, in_channels: 128, out_channels: 2048, shape: [4096], batch_size: 1, has_bias: true, dtype: F32, lhs_shape_align: 0, lhs_stride_align: 0, rhs_shape_align: 0, rhs_stride_align: 0 }, checksum=11a67f968cd835c2bd1a6ee20e561d72: Hit { winner_index: 8 }
look up key=ConvAutotuneKey { kernel_size: [3], stride: [2], padding: [(1, 1)], dilation: [1], groups: 1, in_channels: 2048, out_channels: 2048, shape: [4096], batch_size: 1, has_bias: true, dtype: F32, lhs_shape_align: 4, lhs_stride_align: 10, rhs_shape_align: 0, rhs_stride_align: 0 }, checksum=11a67f968cd835c2bd1a6ee20e561d72: Hit { winner_index: 8 }
look up key=ReduceKey - Elements: ReduceElements { input: Float(F32), accumulator: Float(F32), out: Float(F32) }, Indices: None, Operation: Mean, LinesAlong: Dimension(1), InputLaneCount: 64, OutLaneCount: 4, RowValueCount: 4096, RowCount: 4096, Scratch: true, checksum=4c19aaeb50fe47b3d093a83bbc0ebc68: Hit { winner_index: 3 }
look up key=MatmulTuneKey - Elem: Float(F16), K: 1280, N: 1280, M: 2048, Batches: 1, Lhs: OperandKey { kind: Float, layout: K, batching: Shared }, Rhs: OperandKey { kind: Float, layout: N, batching: Shared }, checksum=1bb17e45df2f0040033dd2b982a4539: Hit { winner_index: 0 }
look up key=AttentionKey - Elements: AttentionKeyElements { query: Float(F16), key: Float(F16), value: Float(F16) }, Heads: 20, KvHeads: 20, HeadDim: 64, Queries: 2048, Keys: 2048, Batch: 1, Visibility: Attended, Scale: Standard(0.125), PageSize: None, Masked: false, PackedQueries: false, checksum=b194a1d5e96832d4014a343080c3791e: Miss
```

In this fresh-container run, every committed tune was a `Hit` with the
checksum it was stored under; no candidate selection ran and nothing compiled.

The `AttentionKey` `Miss` is expected, not evidence of changed cache contents.
Its key and checksum match the earlier sessions, and its components are — F16
query, key and value; 20 query heads over 20 key heads (no GQA);
head dim 64; queries and keys 2048, the power-of-two bucket at or above the
call's 1500 positions (`AttentionKey::positions_bucket`, `cubek-attention`'s
`src/kernels/key.rs:113-115`; the struct at `:72-108`); batch 1; visibility
`Attended`; scale `Standard(0.125)`; no page size; `Masked: false`;
`PackedQueries: false`. The entry is absent because no attention tune has
reached a decision. The bounded pre-tune attempts ended while candidates were
compiling; in the separate warm-cache check, attention remained a miss and no
candidate compiled before its cap.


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

## Direct-launch attention (2026-12-05)

The change `openspec/changes/attention-direct-launch/` moved both attention
call sites off burn's composed fallback onto cubek's fused tile routine,
launched through the selection's rule plan with a counted decline path. This
section is the engine's own re-measurement of that construction under the
protocol the rest of this record uses: the release-built `whisper-rtf`
(`--no-default-features`, the autotune-off build every figure here is taken
on), ten warm-ups and five timed repetitions per arm interleaved with the
same-session CTranslate2 baseline, the quiet window awaited behind the bounded
wait, a co-tenant snapshot before every repetition, the memory watchdogs as
the crate README documents, each device run alone on the GPU. The candidate
image is the pinned ROCm image (`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c38750…b3f697`,
HIP 7.13.99004 on the engine's loader path; the image's torch runs on HIP 7.13.26183,
a build the engine does not load); the baseline is CTranslate2 4.8.2 (faster-whisper 1.2.1,
torch 2.14.0+rocm10.1.0, HIP 7.16.26385) on the faster-whisper-large-v3-turbo
snapshot, the models volume read-only. Every summary names its build
`Burn autotune-off` and its attention path `direct-launch`, and every timed
repetition's recorded decline count is **zero** — the routine's figures below
come only from zero-decline repetitions, and there were no excluded
repetitions.

### Encoder line, batch 1

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, direct-launch attention | 0.178863 | 0.193455 | 0.006449 | 0.178863, 0.193455, 0.196272, 0.194593, 0.185631 |
| CTranslate2 4.8.2, float16 | 0.214973 | 0.219739 | 0.007325 | 0.214973, 0.219219, 0.222233, 0.222158, 0.219739 |

Ratio candidate / baseline in this session, medians: **0.880×**; by minima:
0.832×. Decision rule — below 2× is "worth building", at or above is ASSESS →
**worth building**. Beside the fallback build's record: the fallback's encoder
window was 0.326819 s median (ratio 1.455×); the direct launch's is
**0.193455 s** (ratio 0.880×) — the window fell 41 %, and the encoder now runs
faster than the baseline in the same session.

### Encoder line, batch 16

| Arm | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, direct-launch attention | 3.435734 | 3.511140 | 0.117038 | 3.511140, 3.544787, 3.521885, 3.493665, 3.435734 |
| CTranslate2 4.8.2, float16 | not measured | not measured | not measured | — |

Batch 16 for the baseline is not measured because `WhisperModel.encode`
accepts one unbatched `(128, 3000)` mel and adds batch size 1 itself. Per
window, batch 16 costs 0.219446 s against batch 1's 0.193455 s — 1.134×, a
13.4 % batching penalty (the fallback's was 1.112×).

### Breakdown (encoder, instrumented)

Instrumented run, `client.sync()` at every observer boundary, five repetitions
after ten instrumented warm-ups; the uninstrumented min/median above are the
RTF figures. Batch 1 — instrumented total 0.200767 s median (uninstrumented
median 0.193455 s, so the sync overhead is 3.8 %):

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total |
|---|---:|---:|---:|
| full forward (sync overhead included) | 0.199654 | 0.200767 | 100.00 % |
| stem + positional embedding | 0.012670 | 0.013391 | 6.67 % |
| block loop (32 blocks) | 0.185585 | 0.186714 | 93.00 % |
| final layer norm | 0.000299 | 0.000338 | 0.17 % |
| block 0 attention | 0.003840 | 0.003939 | 68.0 % of the sampled block |
| block 0 MLP | 0.001819 | 0.001850 | 32.0 % of the sampled block |

Batch 16 — instrumented total 3.375845 s median:

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total |
|---|---:|---:|---:|
| full forward (sync overhead included) | 3.367059 | 3.375845 | 100.00 % |
| stem + positional embedding | 0.232329 | 0.237317 | 7.03 % |
| block loop (32 blocks) | 3.120921 | 3.127049 | 92.63 % |
| final layer norm | 0.008806 | 0.008853 | 0.26 % |
| block 0 attention | 0.061666 | 0.062185 | 64.5 % of the sampled block |
| block 0 MLP | 0.033733 | 0.034153 | 35.5 % of the sampled block |

The attention share of the sampled block fell from the fallback's 81.4 % to
68.0 % at batch 1: the fused routine is one launch where the fallback
materialized the scores, and the block's remaining cost is the projections and
the MLP.

### Decoder line, batch 1 (encoder + greedy decoder)

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder + greedy decoder, autotune off, F16, direct-launch attention | 2.025579 | 2.066444 | 0.068881 | 2.169523, 2.029550, 2.025579, 2.066444, 2.145778 |
| CTranslate2 4.8.2, greedy (`beam_size=1`), float16 | 0.754466 | 0.944998 | 0.031500 | 0.812420, 0.944998, 0.949645, 0.754466, 0.962064 |

Ratio candidate / baseline, medians: **2.187×**; by minima: 2.685×. Decision
rule — below 2× is "worth building", at or above is ASSESS → **ASSESS**.

The candidate's encoder and decoder are timed apart in the same rep:

| Quantity | Value |
|---|---|
| Encoder median | 0.191757 s (min 0.182638) |
| Decoder median (444 generated tokens) | 1.874240 s (min 1.833821) |
| Per-step mean (decoder median / 444) | 4.221 ms |
| Tokens per second (444 / decoder median) | 236.90 |
| End-to-end median | 2.066444 s |
| RTF, end to end (median / 30) | 0.068881 |

**The line's verdict, stated as measured: the decoder line does not clear
twice the baseline.** The candidate's end-to-end median 2.066444 s stands
against 2 × the same-session baseline median = 1.889997 s; the ratio is
2.187× by medians (2.685× by minima), at or above the 2× line, so the decision
rule reads ASSESS. Beside the fallback build's record — the 444-token decode
was 5.655289 s at 12.737 ms a step and the line was 5.276× — the direct launch
moved the decode to **1.874240 s** at **4.221 ms** a step and the line to
**2.187×**: a 2.41× improvement of the line (3.02× on the step time) that
still leaves the line above the gate. The encoder re-measure inside the
decode line (0.191757 s median) is
0.991× the encoder line's 0.193455 s — the same build and binary in the same
session. Closing the line is the decoder-side lever's work, not this change's.

### Launch accounting with the direct launch

One production decode was run with the runtime's execution observer installed
(`burn::cubecl::logging`, `ExecutionKind::Kernel`), after the warm-up and
outside the timed reps, on the release build. 447 forwards (the 3
prefix-prefill forwards plus 444 generated) issued **128 753** kernel
dispatches → **288.0 per forward**, i.e. per step. The fallback build's record
is **169 877** dispatches and **380.0** per forward: the fused routine removed
92 launches per step. The protocol's decoder median (1.874240 s for 444 steps)
is 4.221 ms per step → **14.7 µs per launch** — arithmetic over the un-timed
logging run, not a timed figure. The decline count read after every timed
repetition was zero.

By op family over the run: elemwise binary 47 386; cast 23 244; matmul 14 756;
reduce 11 622; elemwise-scalar 9 387; unary-float 7 599; slice-assign 3 576;
copy 3 576; mask-fill 3 576; attention 3 576 (the fused routine,
`HypercubeAttentionArrivalKernel`, 8 calls per forward — 4 layers × self- and
cross-attention); select 447; fill 8. The composed fallback's comparison
(8 940) family, both of its attention matmuls per call and its seven-kernel
softmax are gone from the count, and its mask-fill family is reduced from
8 940 to the 3 576 above; the routine's 8 launches per forward replaced them.

### Peaks

- Decoder line, whole run under the external probe (the documented 12 GiB
  cgroup with the probe's 3 GiB RSS / 6 GiB GTT-delta budgets): process-tree
  RSS peak **1.514 GB (1.410 GiB)**, GTT-delta peak **2.071 GB (1.929 GiB)**,
  return code 0 (one probe run recording both peaks; the raw probe record is
  not published). The fallback build's record is 1.164 GB RSS / 2.072 GB GTT
  delta; the direct launch's RSS is higher (the cubek attention routines are
  loaded), its GTT delta the same.
- Encoder line, batch 1, a single documented guarded forward (`whisper-rtf
  serve`, one warm-up, one measure) under the 12 GiB cgroup: RSS peak
  **1.256 GB (1.170 GiB)**, GTT-delta peak **1.615 GB (1.504 GiB)**, return
  code 0 (one probe run; the raw record is not published).
- Encoder line, batch 16 under the runner's 36 GiB cgroup and 34 GiB RSS /
  32 GiB GTT-delta budgets: all five reps completed with no watchdog abort;
  the per-call RSS peak was 1.713 GB. The per-call GTT delta read 0 against
  its per-call baseline (the model loads at service start, before the timed
  calls), so the batch-16 exact peak GTT delta is **not measured** — the same
  bound the fallback's record carries.

### Co-tenant snapshots per rep

Every timed rep of both sessions carried the bench-rule snapshot;
`co_tenant_cpu_violations` is empty throughout. The raw per-rep JSONL is not
published.

| Field | Encoder line (10 reps) | Decoder line (10 reps) |
|---|---|---|
| `docker stats --no-stream`, GPU holders | comfyui 0.44–0.61 %, insanely-fast-whisper-rocm 0.06–0.16 %, lemonade 0.01–5.74 %, lemonade-server 0.02–0.20 %, speakeasy 0.05–0.14 % | comfyui 0.44–0.57 %, insanely-fast-whisper-rocm 0.10–0.16 %, lemonade 0.01–5.14 %, lemonade-server 0.01–0.16 %, speakeasy 0.06–0.12 % |
| co-tenant CPU violations (> 10 %) | none | none |
| `gpu_busy_percent` (recorded, not gated) | 100 | 100 |
| `pp_dpm_sclk` active level | 2716–2900 MHz | 2894–2899 MHz |
| `mem_info_gtt_used` | 13 074 075 648 – 23 777 382 400 bytes | 13 667 491 840 bytes (constant) |
| `mem_info_vram_used` | 259 235 840 – 427 634 688 bytes | 259 424 256 bytes |
| host `MemAvailable` | 91.1–101.5 GB | 101.1–101.5 GB |
| host load average (1 min) | 3.31–3.64 | 3.18–3.53 |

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

### Deviations (direct-launch attention)

- The encoder-line batch-1 per-call watchdog peak reads 0 because the batch-1
  forward (~0.19 s) is shorter than the watchdog's 1 s sample interval; the
  batch-1 peak above is the single guarded forward's, matching how the
  fallback's record took it.
- The per-launch count is measured through the runtime's execution observer,
  not through `CUBECL_DEBUG_LOG`: the debug log sets the compilation and
  autotune log levels only, and neither runs in this autotune-off build.

## Decoder line with the fused LayerNorm (2026-12-08)

The change `openspec/changes/decoder-step-fewer-launches/` runs each of the
decoder's thirteen LayerNorms as one engine kernel launch
(`crates/colcheia-whisper/src/layernorm_direct.rs`) with a counted decline,
and hoists the direct attention's counts tensors out of the per-step loop.
This section is the change's record: the decoder line and the encoder line
re-measured under the protocol the rest of this document uses — the
release-built `whisper-rtf` (`--no-default-features`, the autotune-off build
every figure here is taken on) at engine commit
`bddb4950425d25cb5037053a65232bfad8acd233` (release `whisper-rtf` SHA-256
`77a33b069c5c4c542119d9dd304a59ab07d002bbc4a1fa48788836b49e93c0ad`), ten
warm-ups and five timed repetitions per arm interleaved with the
same-session CTranslate2 baseline, the quiet window awaited behind the
bounded wait, a co-tenant snapshot before every repetition, the memory
watchdogs as the crate README documents, each device run alone on the GPU.
The candidate image is the pinned ROCm image
(`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c38750…b3f697`,
HIP 7.13.99004 on the engine's loader path; the image's torch runs on HIP 7.13.26183,
a build the engine does not load); the baseline is CTranslate2 4.8.2 (faster-whisper 1.2.1,
torch 2.14.0+rocm10.1.0, HIP 7.16.26385) on the faster-whisper-large-v3-turbo
snapshot, the models volume read-only. Every summary names its build
`Burn autotune-off`, its attention path `direct-launch` and its LayerNorm
path `fused-layernorm`, and every timed repetition's recorded attention and
LayerNorm decline counts are **zero** — the figures below come only from
zero-decline repetitions, and there were no excluded repetitions.

### Encoder line, batch 1

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, fused-LayerNorm build | 0.184756 | 0.187274 | 0.006242 | 0.190644, 0.185524, 0.187274, 0.192242, 0.184756 |
| CTranslate2 4.8.2, float16 | 0.220894 | 0.221661 | 0.007389 | 0.223671, 0.220894, 0.221661, 0.222136, 0.221456 |

Ratio candidate / baseline in this session, medians: **0.845×**; by minima:
**0.836×**. Decision rule — below 2× is "worth building", at or above is ASSESS →
**worth building**. Beside the direct-launch record's encoder window
(0.193455 s median, ratio 0.880×) the encoder is unchanged within the
session's spread (0.968× the median) — this change is decoder-side, and the
encoder's LayerNorms stay burn's composed modules.

### Encoder line, batch 16

| Arm | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, fused-LayerNorm build | 3.388640 | 3.496121 | 0.116537 | 3.507718, 3.454750, 3.498753, 3.388640, 3.496121 |
| CTranslate2 4.8.2, float16 | not measured | not measured | not measured | — |

Batch 16 for the baseline is not measured because `WhisperModel.encode`
accepts one unbatched `(128, 3000)` mel. Beside the direct-launch record's
batch-16 median (3.511140 s) the new median is 0.996×.

### Decoder line, batch 1 (encoder + greedy decoder)

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder + greedy decoder, autotune off, F16, fused LayerNorm | 1.411127 | 1.428066 | 0.047602 | 1.434193, 1.436785, 1.411127, 1.428066, 1.422978 |
| CTranslate2 4.8.2, greedy (`beam_size=1`), float16 | 0.946024 | 0.993046 | 0.033102 | 1.070520, 0.993046, 1.079149, 0.992043, 0.946024 |

Ratio candidate / baseline, medians: **1.438×**; by minima: 1.492×. Decision
rule — below 2× is "worth building", at or above is ASSESS → **worth
building**.

**The line's verdict, stated as measured: the decoder line clears twice its
baseline.** The candidate's end-to-end median 1.428066 s stands against
2 × the same-session baseline median = 1.986092 s; the ratio is 1.438× by
medians (1.492× by minima), below the 2× line, so the decision rule reads
"worth building" — where the direct-launch attention record measured 2.187×
(ASSESS) and the composed fallback's 5.276× (ASSESS). Beside the
direct-launch record — the 444-token decode was 1.874240 s at 4.221 ms a
step and the line 2.187× — the fused LayerNorm moves the decode to
**1.240857 s** at **2.795 ms** a step (min 1.234453 s, 2.780 ms a step) and
the line to **1.438×**: a 1.51× improvement of the decode (1.51× on the
step time) and a 0.66× ratio that closes the line.

The candidate's encoder and decoder are timed apart in the same rep:

| Quantity | Value |
|---|---|
| Encoder median | 0.187208 s (min 0.176673) |
| Decoder median (444 generated tokens) | 1.240857 s (min 1.234453) |
| Per-step mean (decoder median / 444) | 2.795 ms |
| Tokens per second (444 / decoder median) | 357.82 |
| End-to-end median | 1.428066 s |
| RTF, end to end (median / 30) | 0.047602 |

The decoder is 86.9 % of the end-to-end median; the encoder re-measure
inside the decode line (0.187208 s median) is 0.9996× the encoder line's
0.187274 s — the same build and binary in the same session.

The two arms did not decode the same number of tokens: the raw session
records, generated tokens, arm by arm, the candidate generating 444 in
every repetition — the run to the length cap the table above states —
and the baseline's greedy run ending early, 221 tokens in its first
repetition and 224 in each of the other four. The per-step arithmetic,
both ways, labelled arithmetic: the engine's 2.795 ms a step is its
median decode (1.240857 s) over its 444 generated tokens; the baseline's
decode is never timed apart — its arm's record carries one wall clock
for the call, a single bracket around encode and greedy decode, beside
its generated count — so its per-step figure is an estimate, each
repetition's `generate` wall clock less the baseline's encoder-line
figure of the same repetition, over the repetition's own generated
count: 3.83, 3.45, 3.83, 3.44 and 3.23 ms a step across the five
repetitions (3.23–3.83 ms a step). The line is therefore two
transcriptions of the same audio, not the same decode, and the per-step
comparison in this section is arithmetic on an estimate on the baseline
side — on that side the timed figure is the end-to-end line alone.

### Launch accounting with the fused LayerNorm

One production decode was run with the runtime's execution observer
installed (`burn::cubecl::logging`, `ExecutionKind::Kernel`), after the
warm-up and outside the timed reps, on the release build. 447 forwards (the
3 prefix-prefill forwards plus 444 generated) issued **59 021** kernel
dispatches → **132.0 per forward**, i.e. per step. Beside the landed counts:
**288.0** per forward with the direct launch alone, **380.0** on the composed
fallback. The protocol's decoder median (1.240857 s for 444 steps) is
2.795 ms per step → **21.2 µs per launch** — arithmetic over the un-timed
logging run, not a timed figure.

By kernel over the run: elemwise binary Add 18 331; matmul 14 748 +
8 (`PlaneShuffleMatmulKernel` + `CubeStagedMatmulKernel`); the engine's
`LayernormKernel` **5 811 = 13 × 447** — one launch per LayerNorm per
forward, every forward; elemwise-scalar 3 576; slice-assign 3 576; identity
copy 3 576; zeros-fill 3 576; the fused attention routine 3 576 (8 calls per
forward — 4 layers × self- and cross-attention); unary-float 1 788; select
447; fill 8. The composed LayerNorm's families are gone from the count — no
cast kernels and no reduce kernels remain in the step (the fallback's 23 244
casts and 18 774 reductions a run, and the direct-launch record's 23 244
casts, measured the composed norms).

The per-step upload count comes from a trace of the same build (below),
because the execution observer counts launches only: **2 host-to-device
uploads a generated step**, beside the landed **35**.

### The per-step upload count from a trace

The trace the profile's method takes — `rocprofv3` with the HIP API, kernel
dispatch and memory-copy traces, a time-windowed collection over two timed
decodes of the same release binary under the crate's process-tree probe, no
baseline arm — holds 888 generated-token steps. Per step, from the trace:
**132 kernel launches** (reconciling the observer's 132.0 per forward; the
trace's kernel rows include the 2 `__amd_rocclr_copyBuffer` copies, so a
step is 134 GPU work items), **13 `layernorm_kernel` launches and 8
`hypercube_attention_arrival` launches**, and **2 `hipMemcpyHtoDAsync`
uploads a step** (median; the two copies in a step sit at the attention
section — the self-attention counts at the new cache length and the token
input — and one `hipMemcpyDtoHAsync` readback a step is the token id). The
step's LayerNorm host-to-device copies are **zero**: all thirteen fused
launches a step hit the launch-info cache, so the zero-copy clause of the
cut holds as built — the composed reduction's 26 per-step metadata uploads
and the per-call attention-counts uploads (8 a step) are gone, the hoist
leaving the one self-counts upload a step and the cross counts once a
decode. The design's launch-info finding recorded that a residual copy a
launch was possible; the trace decides it: none for the LayerNorms. The
trace's own two timed decodes ran 3.000 and 3.021 ms a step — 7-8 % above
the untraced 2.795 ms, tracer overhead as the profile measured (14-21 % at
its own build; the untraced figure is the record's).

### Peaks

- Decoder line, the runner's own per-rep watchdogs: the candidate arm's
  per-rep RSS peak read 0.422 GB and its GTT delta 0 against its per-call
  baseline (the model loads at service start, before the timed calls); the
  baseline arm's reads reached 2.2 GB in its reps (its own container's
  memory, watchdog-bounded like the candidate's). No watchdog abort occurred
  in either arm of either line; no excluded repetitions.
- The trace run (candidate alone under the probe, the documented 12 GiB
  cgroup): process-tree RSS peak **1.494 GB**, GTT-delta peak **2.100 GB (1.956 GiB)**,
  return code 0 (the probe's record; the raw JSONL is not published).
- A whole-run probe figure for the timed session itself was not taken: the
  protocol's in-run guard is the runner's per-rep watchdog above.

### Co-tenant snapshots per rep

Every timed rep of both lines carried the bench-rule snapshot;
`co_tenant_cpu_violations` is empty throughout. The ranges across the ten
decoder-line reps:

| Field | Range |
|---|---|
| `docker stats --no-stream`, GPU holders (co-tenants) | comfyui 0.42–0.55 %, insanely-fast-whisper-rocm 0.09–0.16 %, lemonade 0.00–5.79 %, lemonade-server 0.13–0.97 %, speakeasy 0.07–0.14 % |
| co-tenant CPU violations (> 10 %) | none |
| `gpu_busy_percent` (recorded, not gated) | 100 |
| `pp_dpm_sclk` active level | 2889–2900 MHz |
| `mem_info_gtt_used` | 20 643 131 392 bytes (constant) |
| `mem_info_vram_used` | 333 864 960 bytes (constant) |
| host `MemAvailable` | 91.8–92.2 GB |
| host load average (1 min) | 2.08–2.43 |

The encoder line's reps ran in the same band (GTT 20 049 768 448–20 271
468 544 bytes, VRAM 331 816 960–337 330 176 bytes, clock 2874–2900 MHz,
`MemAvailable` 92.3–94.7 GB, load 1.09–2.00). One host sandbox holding no
GPU device sampled 0–10 % CPU across the snapshots; it holds no GPU node,
so the quiet predicate is unaffected.

### The step's warm conditions

The 2.795 ms step is the harness-arm figure: five timed reps of the release
build after ten warm-up decodes per arm, the integrated runner polling the
candidate's cgroup memory through `docker stats` inside every timed rep, the
persistent CubeCL kernel cache mounted across the session (the fused kernel
identities compiled in these runs' warm-ups; no cold/warm pair was run), the
clock at 2889–2900 MHz across the reps.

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

## Decoder line on the voice fixtures (2026-12-09)

The decoder line of the decode-identity change, run on the two committed
voice fixtures under the measurement spec: ten warm-up decodes per arm, five
interleaved timed repetitions, the quiet window, the co-tenant snapshots, the
per-repetition watchdogs, the decline counts and the launch accounting. One
run per fixture, batch 1, autotune off, the engine at commit
`1493af744776e4e5a9128d3e5d83a889dac82dcf` (the fused LayerNorm, the
direct-launch attention), the release `whisper-rtf` binary
(sha256 `4452918cf77173281dd6eabf05a84f657f8e0ed90374957907132e5e140a830a`)
in the candidate image (HIP 7.13.99004 on the engine's loader path; the
image's torch runs on HIP 7.13.26183, a build the engine does not load);
the baseline is CTranslate2 4.8.2
(faster-whisper 1.2.1, torch 2.14.0+rocm10.1.0, HIP 7.16.26385) in the
speakeasy image. The checkpoint is the turbo snapshot
`0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`, sha256
`542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1`.
Both arms read the fixture mel through `WHISPER_GOLDEN_INPUT`; the baseline's
ready record carries its forced prompt `[50258, 50259, 50360, 50364]`, its
applied suppression (the reference's every-step list, 88 tokens, sha256
`f726fbe0a6dca45caa2028ac3584464684710a51040e1d1da176271c22184a6c`; the
begin list, 2 tokens, sha256
`5361010e57b1f08ec8360f097ea3063cf72e41f048203f694631e36bdd569a98`), its
`max_length` 448, its effective generated bound 224, `beam_size` 1 and
`suppress_blank=True`. The baseline cannot express per-token suppression
sequences; what the library cannot express is stated, never bridged. The
effective generated bound 224 is the library's own halving of `max_length`,
`decoding_options.max_length = std::min(total_max_length / 2, total_max_length
- start_step)` (CTranslate2 v4.8.2 `src/models/whisper.cc`:303, read at the
tag): with the four-token prompt `start_step` is 3, so the bound is
`min(224, 445) = 224`, beside the engine's 444 generated under the same
`max_length` on the synthetic window. `Whisper.generate` at CTranslate2 4.8.2
(faster-whisper 1.2.1) exposes `suppress_tokens` and `suppress_blank` and no
`suppress_sequences`; the first-step list is the converted model's
`suppress_ids_begin`, applied inside the library through `suppress_blank`
(`whisper.cc`:320–323); the reference applies only per-token suppression, so
nothing the engine expresses is missing from the call — VERIFIED, the
signature read at faster-whisper 1.2.1 and `whisper.cc`:311–323 at the tag.

Both figures below are the engine's, measured. The baseline's end-to-end is
measured; its decoder time is not measured on its own — a baseline per-token
figure below is the baseline's end-to-end total less the engine's encoder
time of the same repetition, the median taken over the five, a subtraction
named as such.

### librispeech-scarlet-letter

The human fixture (LibriSpeech clip `1221-135767-0000`, 24.85 s, the
provenance's voice section). Five interleaved timed repetitions per arm; run
id `run-1796830447-33821`.

**Times.**

| Arm | total median (s) | total min (s) | encoder median (s) | decoder median (s) | RTF median |
|---|---|---|---|---|---|
| candidate | 0.428367 | 0.419013 | 0.184910 | 0.243464 | 0.014279 |
| baseline (end-to-end, measured) | 0.510763 | 0.509010 | — | — | 0.017025 |

The candidate's decoder is 2.9333 ms a token (median over the five
repetitions), 340.91 tokens/s. The baseline's estimated decoder, the
subtraction named above, is 3.9738 ms a token (median), 251.65 tokens/s.
The ratio of candidate total to baseline end-to-end total is 0.8387 at the
median and 0.8232 at the minima (the candidate is faster). The candidate
generated 83 tokens every repetition, stop `eos`, last token id 50257. The
candidate's encoder median is 0.9874× the encoder line's recorded 0.187274 s,
the standing comparison the earlier decoder-line tables carry. The table's
RTF median divides the total median by the 30-second window, RTF = median /
30, as the earlier decoder-line tables annotate it.

**Token identity.** The two implementations agree token for token on this
clip. Every one of the five repetitions is identical between the arms, with
`first_difference` null and an identical leading count of 82. The engine's
`token_ids` carry the trailing end token (50257), which the baseline's
returned sequence excludes; token identity is stated on the transcription
ids, the engine's with that last id removed, and the baseline equals the
engine with the end token stripped. The untimed first-difference
diagnostic did not run: the arms showed no first difference, so there was
nothing to localise. The baseline's exclusion of the trailing end token from
its returned sequence is VERIFIED — CTranslate2 v4.8.2
`src/models/whisper.cc`:309, `include_eos_in_hypotheses = false`, read at the
tag. The engine's recorded ids, the trailing end token included, equal the
fixture's committed `decoder_greedy_fp32.npy` id for id (83 ids), and the
transcription ids equal the array with its trailing end token removed (82
ids).

**Text agreement.** Under the shared word-level normalization each arm's
decoded text covers 72 of 72 transcript words, 71 exact with 1 substitution,
0 uncovered, 0 insertions; the closing words match. Both arms read "he" where
the fixture transcript reads "she" — a word-level description, not a score.
Each arm's decode is 72 words, every decoded word covered, none inserted, and
the fixture stands accepted complete — `transcript_words` 72, `decode_words`
72, `covered_words` 72, `uncovered_words` 0, `substitutions` 1,
`exact_matches` 71, `closing_matches` true, `accepted` true (the provenance's
voice section; the conformance voice section carries the same figures per
fixture). Under the token identity above, each arm's decoded text is the
committed transcript `golden/voice/librispeech-scarlet-letter/transcript.txt`
verbatim, modulo the one named word.

**Launch accounting.** Measured through the runtime's execution observer
(outside the timed repetitions): 86 forwards (3 prefix + 83 generated),
11 369 total kernel launches. The total is 132.2 kernel launches per forward
(11 369 over 86). The per-repetition watchdogs read zero peaks;
the decline counts are zero throughout.

### kokoro-pride-and-prejudice

The synthesized fixture (the Kokoro `af_heart` voice at speed 1.0 reading the
Pride and Prejudice sentence, the provenance's voice section). Five
interleaved timed repetitions per arm. Run id `run-1796830651-62396`.

**Times.**

| Arm | total median (s) | total min (s) | encoder median (s) | decoder median (s) | RTF median |
|---|---|---|---|---|---|
| candidate | 0.418926 | 0.410878 | 0.188373 | 0.230794 | 0.013964 |
| baseline (end-to-end, measured) | 0.497329 | 0.490708 | — | — | 0.016578 |

The candidate's decoder is 2.9589 ms a token (median), 337.96 tokens/s. The
baseline's estimated decoder, the subtraction named above, is 4.0336 ms a
token (median), 247.92 tokens/s. The ratio of candidate total to baseline
end-to-end total is 0.8424 at the median and 0.8373 at the minima. The
candidate generated 78 tokens every repetition, stop `eos`, last token id
50257. The candidate's encoder median is 1.0059× the encoder line's recorded
0.187274 s. The table's RTF median divides the total median by the 30-second
window, RTF = median / 30, as the earlier decoder-line tables annotate it.

**Token identity.** The two implementations agree token for token on this
passage. Every one of the five repetitions is identical between the arms,
with `first_difference` null and an identical leading count of 77. The
engine's `token_ids` carry the trailing end token (50257), which the
baseline's returned sequence excludes; token identity is stated on the
transcription ids, the engine's with that last id removed, and the baseline
equals the engine with the end token stripped. The untimed
first-difference diagnostic did not run: the arms showed no first difference.
The baseline's exclusion of the trailing end token from its returned sequence
is VERIFIED — CTranslate2 v4.8.2 `src/models/whisper.cc`:309,
`include_eos_in_hypotheses = false`, read at the tag. The engine's recorded
ids, the trailing end token included, equal the fixture's committed
`decoder_greedy_fp32.npy` id for id (78 ids), and the transcription ids equal
the array with its trailing end token removed (77 ids).

**Text agreement.** Under the shared word-level normalization each arm's
decoded text covers 71 of 71 transcript words, 70 exact with 1 substitution,
0 uncovered, 0 insertions; the closing words match. Both arms spell
"neighborhood" where the fixture transcript spells "neighbourhood" and drop
the comma after "fortune" — word-level descriptions, not a score. Each arm's
decode is 71 words, every decoded word covered, none inserted, and the
fixture stands accepted complete — `transcript_words` 71, `decode_words` 71,
`covered_words` 71, `uncovered_words` 0, `substitutions` 1, `exact_matches`
70, `closing_matches` true, `accepted` true (the provenance's voice section;
the conformance voice section carries the same figures per fixture). Under
the token identity above, each arm's decoded text is the committed transcript
`golden/voice/kokoro-pride-and-prejudice/transcript.txt` verbatim, modulo the
two named differences.

**Launch accounting.** Measured through the runtime's execution observer:
81 forwards (3 prefix + 78 generated), 10 709 total kernel launches. The
total is 132.2 kernel launches per forward (10 709 over 81). The
per-repetition watchdogs read zero peaks; the decline counts are zero
throughout.

### The quiet window and the co-tenants

The pre-run reading before the human clip's run (15:34:05Z) shows one
device-holding container above the 10 % CPU line, and the run began without
the 60-second re-check the protocol prescribes; the record states this where
it speaks of the quiet window and does not say the window was awaited before
the first run. Every `snapshot` record inside both runs carries the quiet
predicate true. Across the timed repetitions the co-tenant CPU sat at or
below the line (comfyui, the live whisper container, lemonade, speakeasy all
quiet), `gpu_busy_percent` read 100 (recorded, never gated). Read from this
session's own 22 `snapshot` records: the clock held 2892–2900 MHz, box-wide
GTT used held constant at 20 571 512 832 bytes (20.6 GB), VRAM held at
370 647 040–372 375 552 bytes (0.35 GiB), and host `MemAvailable` held
95.6–96.8 GB (95 571 230 720 to 96 841 400 320 bytes). No live container was
stopped, restarted or reconfigured.

### Not measured (voice-fixture record)

- The baseline's encoder inside the decoder line, and the baseline's decoder
  time on its own — a baseline per-token figure above is the subtraction the
  record names, not a measurement of the baseline's decoder.
- The decoder line on the synthesized passage in a second session (one run
  per fixture, this session).
- The autotune-on decoder line (the pre-tune does not complete, as the record
  above states).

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

## Long-form line on the voice fixtures (2026-12-12)

The long-form line of the long-form-transcription change, run on the three
committed voice fixtures under the measurement spec: ten warm-up calls per
arm, five interleaved timed repetitions, the quiet-window predicate, the
co-tenant snapshots and the runner's memory watchdog. One session per
fixture, batch 1, autotune off; the engine at commit
`30a501286637874dfbf74321ec6a72c08576bcd7` (its Rust sources; the runner and
baseline scripts are the tip's `25e29202f150b93c721d574a68acbb2e76953f45`,
script-only changes over that commit), the release `whisper-rtf` binary
sha256 `73134b4c230cdd213e1955a532644adcdfdb8f77e5a884048406b3c7a40859c3`.
Candidate image
`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`,
its loader-path HIP `7.13.99004` (the image's torch runs on HIP
`7.13.26183`, a build the engine does not load); the baseline is CTranslate2
4.8.2 (faster-whisper 1.2.1, torch 2.14.0+rocm10.1.0, HIP `7.16.26385`) in
`ghcr.io/donicrosby/speakeasy:rocm@sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e`.
The two arms ran in different containers on one kernel driver and one GPU
(`gfx1151`). The checkpoint is the turbo snapshot
`0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`, `model.safetensors` sha256
`542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1`; the
candidate's detector weights are the baseline file
`silero_vad_v6.onnx`, sha256
`4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`. The
candidate's option set is the library's except the maximum-speech cut:
threshold 0.5, minimum silence 2000 ms, speech pad 400 ms, no minimum speech
length, window maximum thirty seconds, decode length the checkpoint's 448.
Each session's waveform is the fixture's committed audio decoded once by the
baseline image's own reader into a `(1, N)` little-endian f32 array, mounted
read-only to both arms and asserted by the candidate against the reference's
recorded input sha256 (human clip `385b7e86…c8b40c1`, synthesized passage
`3fbc1d5d…300f133`); the window fixture's committed `waveform_f32.npy`
matched byte for byte (payload sha256 `4973c701…487a40`).

Which memory watcher ran inside the timed bracket: the runner's `docker
stats` fallback — the container's host PID is not visible in the worker
sandbox's `/proc` (verified during a session: the inspected state PID does
not resolve here), so the watchdog read the container's cgroup memory once a
second. Every call here finished inside one sample interval, so each
repetition's `watchdog_peak` cells read zero; an absolute factor under the
fallback is compared only with figures taken under the same watcher. Each
service ran under a 12 GiB cgroup with no swap.

### librispeech-scarlet-letter

The human fixture (LibriSpeech clip `1221-135767-0000`, 24.85 s, 397 600
samples). Run id `run-1797042355-185852`.

**Times.**

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---:|---:|---:|---:|
| candidate | 0.813344064, 0.810328647, 0.808595935, 0.809279935, 0.802185719 | 0.802186 | 0.809280 | 0.032281 | 0.032567 |
| baseline | 0.600410614, 0.596485446, 0.603857299, 0.597332088, 0.596051095 | 0.596051 | 0.597332 | 0.023986 | 0.024038 |

The candidate generated 87 ids on every repetition (stop `eos`) in one
window; the baseline returned 2 segments on every repetition. Its reply
carries no token count: not measured, never estimated. The candidate's total
is 1.3548× the baseline's at the median and 1.3458× at the minima — above the
1.0 line, so the long-form path is 35.5 % slower than the standard on this
fixture by real-time factor; recorded as that number and as a finding for
performance work, never a failure of this record and never a reason to re-run.

**Segment texts.** Candidate sha256
`1db3065dc8bbc58e713d80187f35d285bf75624372c40728c24e52090886492f`, baseline
sha256 `1db3065dc8bbc58e713d80187f35d285bf75624372c40728c24e52090886492f` —
equal on this fixture:

- `(0.21, 11.27)` " hester prynne went one day to the mansion of governor
  bellingham with a pair of gloves which she had fringed and embroidered to
  his order and which were to be worn on some great occasion of state"
- `(11.27, 24.85)` " for though the chances of a popular election had caused
  this former ruler to descend a step or two from the highest rank he still
  held an honourable and influential place among the colonial magistracy"

The decoders differ — the engine's timestamped greedy loop against
CTranslate2's search — and no identity is claimed; here the texts happen to
agree exactly.

### kokoro-pride-and-prejudice

The synthesized fixture (21.54 s, 344 677 samples). Run id
`run-1797042933-238361`.

**Times.**

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---:|---:|---:|---:|
| candidate | 0.762565352, 0.766842510, 0.771890101, 0.755871667, 0.756839531 | 0.755872 | 0.762565 | 0.035088 | 0.035398 |
| baseline | 0.657243150, 0.659633753, 0.661363388, 0.656661388, 0.659510707 | 0.656661 | 0.659511 | 0.030482 | 0.030615 |

The candidate generated 87 ids on every repetition (stop `eos`) in one
window; the baseline returned 5 segments on every repetition, its token count
not measured. The candidate's total is 1.1563× the baseline's at the median
and 1.1511× at the minima — 15.6 % slower by real-time factor, recorded as
the number and a finding for performance work.

**Segment texts.** Candidate sha256
`119a7afe4129d4a0b0c183448bfbe9998a5feba79e61112c97935d7c73f8aeb1`, baseline
sha256 `ff66585a97770777b1e5e59265962ba0064e4587bca34767ab6c15d254ee7b1e`.

Candidate:

- `(0.0, 5.42)` " It is a truth universally acknowledged, that a single man
  in possession of a good fortune"
- `(5.42, 7.6)` " must be in want of a wife."
- `(7.6, 11.9)` " However little known the feelings or views of such a man
  may be on his first entering"
- `(11.9, 17.06)` " a neighborhood, this truth is so well fixed in the minds
  of the surrounding families that"
- `(17.06, 21.22)` " he is considered as the rightful property of some one or
  other of their daughters."

Baseline:

- `(0.0, 4.96)` " it is a truth universally acknowledged, that a single man
  in possession of a good fortune"
- `(4.96, 10.3)` " must be in want of a wife. However little known the
  feelings or views of such a man"
- `(10.3, 15.36)` " may be on his first entering a neighborhood, this truth
  is so well fixed in the minds of"
- `(15.36, 20.38)` " the surrounding families that he is considered as the
  rightful property of some one or other"
- `(20.38, 21.04)` " of their daughters."

The segment boundaries differ throughout — the engine's timestamp-token grid
against the library's own — and no identity is claimed.

### librispeech-scarlet-letter-window

The window cut (6.0 s, 96 000 samples). Run id `run-1797043077-263410`.

**Times.**

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---:|---:|---:|---:|
| candidate | 0.351073718, 0.354310142, 0.355199789, 0.357920146, 0.355809469 | 0.351074 | 0.355200 | 0.058512 | 0.059200 |
| baseline | 0.344034585, 0.347160590, 0.342936489, 0.343127432, 0.343210231 | 0.342936 | 0.343210 | 0.057156 | 0.057202 |

The candidate generated 25 ids on every repetition (stop `eos`) in one
window; the baseline returned 1 segment on every repetition, its token count
not measured. The candidate's total is 1.0349× the baseline's at the median
and 1.0237× at the minima — 3.5 % slower by real-time factor, the smallest of
the three and still above the line.

**Segment texts.** Candidate sha256
`4195703107a10d410f9ebeaffed446a93dcab5a405c584e0b60f5dbfb085863d`, baseline
sha256 `dac1c07c33044dbd2eddf679c11565eaf2402b6734ba37d250e7a1eb55daac25`.

- candidate `(0.0, 6.0)`: " and embroidered to his order, and which were to
  be worn on some great occasion of state, for the"
- baseline `(0.0, 4.9)`: " and embroidered to his order, and which were to be
  worn on some great occasion of state."

The engine's decode carries the next words ("for the") and the full window;
the baseline's stops earlier. No identity is claimed.

### The quiet window and the co-tenants

Every one of the thirty snapshots the runner took beside the repetitions
reads the quiet predicate true, with no co-tenant CPU violation. Read from
the sessions' own snapshots: the human session held box-wide GTT at
20 593 037 312 bytes (19.18 GiB) and VRAM at 368 353 280 bytes, the other two
at 18 454 355 968 bytes (17.19 GiB) and 353 185 792–353 193 984 bytes; host
`MemAvailable` ranged 91 351 109 632 to 93 187 190 784 bytes (85.08–86.79
GiB); the GPU clock held 2 894–2 900 MHz and the host load average
1.13–2.56; `gpu_busy_percent` read 100 in every snapshot (a resident HIP
context holds it there; recorded, never gated). No live container was
stopped, restarted or reconfigured.

The first attempt at the synthesized passage (run id
`run-1797042579-219365`) did not complete: its candidate service was stopped
by the runner's memory watchdog during the second measurement, the shipped
report naming only `exited with code 137 after 38.9s` because the watchdog's
reason was not printed on that path; that session's raw record is kept whole
with the evidence. The fixture was run once more as a new session — the
`run-1797042933-238361` above — after the runner was made to name the
watchdog's reason when it stops a call, and that session completed all five
repetitions.

**Peaks.** The watchdog's per-repetition peak cells read zero on every
session: with the `docker stats` fallback sampling once a second and every
timed call finishing in under a second, no sample landed inside a call, so a
process peak at finer granularity than one second is not measured here. No
completed session stepped its 12 GiB cgroup and none was aborted by the
watchdog.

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

## The first long-form attempt's stop (2026-12-12)

Corrects, by addition, the sentence in "Long-form line on the voice fixtures
(2026-12-12)" that says the first attempt's candidate service was stopped by
the runner's memory watchdog. The cause of the stop is not recorded. The
session log holds one line — the service's exit with code 137 during the
second measured call — and the runner then in use printed that same line for
any death inside a call: for the runner's own watchdog, armed at 10 GiB of
RSS and 6 GiB of GTT growth with its first sample one second into a call, and
for a kill from outside the runner alike. The watchdog was armed and is the
runner's own kill path inside a call, but its reason was not captured and no
reading of it survives — every watchdog cell of both sessions reads zero.
Nothing the section cites rests on the cause: its figures come from the
completed session. No figure changes and no earlier line is edited.

## The first long-form attempt's stop, the session log's second line (2026-12-13)

Corrects, by addition, the sentence in "The first long-form attempt's stop
(2026-12-12)" that says the session log holds one line. The log holds two.
The first is the service's exit with code 137 after 38.9 s, during the second
measured call of the measure operation, its stderr tail empty. The second is
the wrapper's own `rc=0` marker, printed after the service's line. The marker
is the wrapper's exit status, not the service's: it carries no cause, and what
stopped the service remains not recorded. Nothing the stop section cites rests
on the marker, and no figure changes and no earlier line is edited.

## Long-form breakdown on the voice fixtures (2026-12-13)

The instrumented breakdown of the long-form line, run on the three committed
voice fixtures under the measurement spec: ten warm-up calls per arm, five
interleaved timed repetitions against the standard's own chunked
transcription, the co-tenant snapshot before every repetition, the runner's
memory watchdog, and one instrumented breakdown pass per session. One session
per fixture per line; the autotune-off sessions ran from 05:47Z and the
autotune-on sessions from 06:35Z, all on 2026-12-13. These figures sit beside
the landed section's and replace none of them.

The engine is at commit `f0a3ad485d93264b8c7e8852bbee2c194906d3f8` (its Rust
sources; the sessions ran at the tip
`6a09f77bcfc0e1023c0f8bf93530e7841f906246`, whose diff over that commit is
`AGENTS.md` and `openspec/config.yaml` only). Two release `whisper-rtf`
binaries ran. The autotune-off binary is
`1e497b235e6d3ab1dee67b4b01549dd09df009abecd1b7200a4b8d897e5942fb`
(`burn-cubecl` features `fft, hip, persistence, std`, autotune absent — the
measured build), built with `cargo build --locked --release -p
colcheia-whisper --no-default-features --bin whisper-rtf`; the autotune-on
binary is
`c1835ac3daadfd98325002f8c456ac5c62570138a662a05ee75b69fc912aab04`
(`burn-cubecl` features `autotune, fft, hip, persistence, std`), built with
the same command without `--no-default-features`. The candidate image is
`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`,
its loader-path HIP `7.13.99004` (`7.13.99004-3309c6114a` as the engine's
userspace record reports it); the baseline is CTranslate2 4.8.2
(faster-whisper 1.2.1, torch 2.14.0+rocm10.1.0, HIP `7.16.26385`) in
`ghcr.io/donicrosby/speakeasy:rocm@sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e`.
The two arms ran in different containers on one kernel driver and one GPU
(`gfx1151`). The checkpoint is the turbo snapshot
`0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`; the candidate's detector weights
are the baseline file `silero_vad_v6.onnx`, sha256
`4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`. The
candidate's option set is the library's except the maximum-speech cut:
threshold 0.5, minimum silence 2000 ms, speech pad 400 ms, no minimum speech
length, window maximum thirty seconds, decode length unset. Each session's
waveform is the fixture's committed audio decoded once by the baseline image's
own reader; the window fixture's committed `waveform_f32.npy` matched byte for
byte (`5b03945e…`), while the human clip and the passage carry no committed
waveform, so no byte-for-byte assertion applies to them.

The autotune-off line is the measured build and the whole-line figures below
are its own; the autotune-on line is timed in its own sessions after each
fixture's bounded pre-tune and is reported under "The autotune-on line". Which
memory watcher ran inside the timed bracket: the runner's `docker stats`
fallback at a 1.0 s interval — neither service container's host PID resolves
in the worker sandbox — so every timed call finished inside one sample
interval and every `watchdog_peak` cell reads zero: not measured, never a
small peak. An absolute factor under the fallback is compared only with
figures taken under the same watcher. Each service ran under a 12 GiB cgroup
with no swap (`Memory=MemorySwap=12884901888` read back on the running
containers of every session).

### librispeech-scarlet-letter

The human fixture (LibriSpeech clip `1221-135767-0000`, 24.85 s, 397 600
samples). Run id `run-1797140855-7603`.

**Times.**

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.863622866, 0.891647340, 0.929427542, 0.881856962, 0.886504994 | 0.863622866 | 0.886504994 | 0.034753 | 0.035674 |
| baseline | 0.610667033, 0.626207082, 0.617206693, 0.609541855, 0.621487567 | 0.609541855 | 0.617206693 | 0.024529 | 0.024837 |

The candidate's total is 1.436318× the baseline's at the median and 1.416839×
at the minima — above the 1.0 line, so the long-form path is 43.6 % slower
than the standard on this fixture by real-time factor; recorded as that number
and as a finding for performance work, never a failure of this record and
never a reason to re-run. The candidate generated 87 ids on every repetition
(stop `eos`) in one window; the baseline returned 2 segments on every
repetition, its token count not measured. The arms' segment texts agree on
this fixture (sha256 `1db3065d…`).

**Breakdown (instrumented pass).** Instrumented total, marked `instrumented:
true`: min 0.889643267 s, median 0.902939111 s (repetitions 0.889643267,
0.898967772, 0.902939111, 0.924039300, 0.936212089), one window. The
uninstrumented candidate median was 0.886504994 s, so the instrumented total
ran 0.016434117 s (1.85 %) above it.

| stage | min (s) | median (s) | share of instrumented total |
|---|---:|---:|---:|
| `detector` | 0.426812 | 0.434606 | 0.4813 |
| `decode` (loop total) | 0.257894 | 0.260908 | 0.2890 |
| `decode_step_device` (inside `decode`) | 0.227274 | 0.228915 | 0.2535 |
| `decode_step_host` (inside `decode`) | 0.023363 | 0.024441 | 0.0271 |
| `decode_prefix` (inside `decode`) | 0.005220 | 0.006065 | 0.0067 |
| `decode_cache` (inside `decode`) | 0.000161 | 0.000304 | 0.0003 |
| `encoder` | 0.165290 | 0.166589 | 0.1845 |
| `call_setup` | 0.019197 | 0.024404 | 0.0270 |
| `frontend` | 0.009020 | 0.009143 | 0.0101 |
| `window_audio` | 0.000206 | 0.000223 | 0.0002 |
| `segments` | 0.000042 | 0.000061 | 0.0001 |
| `silence_map` | 0.000011 | 0.000012 | 0.0000 |
| `windowing` | 0.000010 | 0.000012 | 0.0000 |

The thirteen stages nest: `decode`'s four children sum to 0.2876 against its
own 0.2890, and the window-level stages plus `decode` sum to 0.9923 of the
instrumented total (every sum in this section is computed at full precision,
not from the displayed four-decimal shares), the remainder being the
composition's own glue between spans. The emitted shares therefore sum above
1 in the flat list; read the tree, not the flat list.

### kokoro-pride-and-prejudice

The synthesized fixture (21.54 s, 344 677 samples). Run id
`run-1797141072-36318`.

**Times.**

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.850501237, 0.858805852, 0.871943662, 0.819118840, 0.847674805 | 0.819118840 | 0.850501237 | 0.038024 | 0.039480 |
| baseline | 0.690563598, 0.703864965, 0.706559040, 0.698810793, 0.683137890 | 0.683137890 | 0.698810793 | 0.031711 | 0.032439 |

The candidate's total is 1.217069× the baseline's at the median and 1.199053×
at the minima — above the 1.0 line, so the long-form path is 21.7 % slower
than the standard on this fixture by real-time factor; recorded as that number
and as a finding for performance work, never a failure of this record and
never a reason to re-run. The candidate generated 87 ids on every repetition
(stop `eos`) in one window; the baseline returned 5 segments on every
repetition, its token count not measured. The arms' segment texts differ
(candidate `119a7afe…`, baseline `ff66585a…`); the arms share no decoder, so
no token identity is claimed between them.

**Breakdown (instrumented pass).** Instrumented total, marked `instrumented:
true`: min 0.813857030 s, median 0.846442324 s (repetitions 0.813857030,
0.844750134, 0.846442324, 0.869516802, 0.870322877), one window. The
uninstrumented candidate median was 0.850501237 s, so the instrumented total
read 0.004058913 s (0.48 %) below it — inside that session's uninstrumented
spread (0.819118840–0.871943662 s); the instrument's cost is not resolvable
under this fixture's noise.

| stage | min (s) | median (s) | share of instrumented total |
|---|---:|---:|---:|
| `detector` | 0.364592 | 0.381433 | 0.4506 |
| `decode` (loop total) | 0.257410 | 0.259241 | 0.3063 |
| `decode_step_device` (inside `decode`) | 0.227294 | 0.229411 | 0.2710 |
| `decode_step_host` (inside `decode`) | 0.022243 | 0.023480 | 0.0277 |
| `decode_prefix` (inside `decode`) | 0.005610 | 0.005907 | 0.0070 |
| `decode_cache` (inside `decode`) | 0.000298 | 0.000332 | 0.0004 |
| `encoder` | 0.163173 | 0.171233 | 0.2023 |
| `call_setup` | 0.014711 | 0.019247 | 0.0227 |
| `frontend` | 0.009036 | 0.009202 | 0.0109 |
| `window_audio` | 0.000190 | 0.000210 | 0.0002 |
| `segments` | 0.000038 | 0.000053 | 0.0001 |
| `silence_map` | 0.000011 | 0.000011 | 0.0000 |
| `windowing` | 0.000010 | 0.000011 | 0.0000 |

`decode`'s children sum to 0.3061 against its own 0.3063; the window-level
stages plus `decode` sum to 0.9931 of the instrumented total.

### librispeech-scarlet-letter-window

The window cut (6.0 s, 96 000 samples). Run id `run-1797141337-69293`. The
decoded waveform equals the committed `waveform_f32.npy`
(`5b03945edc7711d1630c2443d359578022d4e2e95a85af32ccef5d8eb0118592`).

**Times.**

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.391249714, 0.387764855, 0.388153987, 0.387621056, 0.408323737 | 0.387621056 | 0.388153987 | 0.064604 | 0.064692 |
| baseline | 0.376965139, 0.355911186, 0.377019462, 0.358773933, 0.359627596 | 0.355911186 | 0.359627596 | 0.059319 | 0.059938 |

The candidate's total is 1.079322× the baseline's at the median and 1.089095×
at the minima — above the 1.0 line, the smallest of the three and still above
it, so the long-form path is 7.9 % slower than the standard on this fixture by
real-time factor; recorded as that number and as a finding for performance
work, never a failure of this record and never a reason to re-run. The
candidate generated 25 ids on every repetition (stop `eos`) in one window; the
baseline returned 1 segment on every repetition, its token count not measured.
The arms' segment texts differ (candidate `41957031…`, baseline `dac1c07c…`).

**Breakdown (instrumented pass).** Instrumented total, marked `instrumented:
true`: min 0.382537340 s, median 0.390740530 s (repetitions 0.382537340,
0.386440730, 0.390740530, 0.393428131, 0.407167417), one window. The
uninstrumented candidate median was 0.388153987 s, so the instrumented total
ran 0.002586543 s (0.67 %) above it.

| stage | min (s) | median (s) | share of instrumented total |
|---|---:|---:|---:|
| `encoder` | 0.165991 | 0.170649 | 0.4367 |
| `detector` | 0.101926 | 0.108359 | 0.2773 |
| `decode` (loop total) | 0.079926 | 0.083009 | 0.2124 |
| `decode_step_device` (inside `decode`) | 0.065739 | 0.068456 | 0.1752 |
| `decode_step_host` (inside `decode`) | 0.006668 | 0.007043 | 0.0180 |
| `decode_prefix` (inside `decode`) | 0.005622 | 0.005996 | 0.0153 |
| `decode_cache` (inside `decode`) | 0.000308 | 0.000327 | 0.0008 |
| `call_setup` | 0.016246 | 0.020320 | 0.0520 |
| `frontend` | 0.008915 | 0.009089 | 0.0233 |
| `window_audio` | 0.000085 | 0.000088 | 0.0002 |
| `segments` | 0.000021 | 0.000023 | 0.0001 |
| `silence_map` | 0.000013 | 0.000013 | 0.0000 |
| `windowing` | 0.000009 | 0.000010 | 0.0000 |

`decode`'s children sum to 0.2094 against its own 0.2124; the window-level
stages plus `decode` sum to 1.0021 of the instrumented total (each stage's
median is its own, so the sum can sit slightly above 1).

### The per-window overhead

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

### The autotune-on line

All three pre-tunes completed, so all three fixtures are timed autotune on;
none is listed as not measured. Each pre-tune ran the same candidate image
digest as the measured sessions, and each record names its own outcome.

**librispeech-scarlet-letter.** Pre-tune outcome `completed`, exit 0, 88.0 s,
204 kernels compiled, cache 84 314 236 → 87 178 564 bytes, the tuner log
ending on `[END_KERNEL_COMPILATION]` (224 399 lines); peaks RSS 704 328 499 B
and GTT delta 4 705 316 864 B at the tool's 15 s sample interval. Its samples
read `quiet: false`: it ran beside agent sandboxes reading up to 202.68 % CPU
and, in its second sample, a real GPU-holding tenant reading 15.05 % CPU, so
its kernels were selected under processor contention, which nothing in this
record measures. Its timed line, run id `run-1797143756-4623`:

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.830842841, 0.799612575, 0.817553333, 0.817875543, 1.357174535 | 0.799612575 | 0.817875543 | 0.032178 | 0.032912 |
| baseline | 0.604307453, 0.602563878, 5.129673853, 0.606457388, 0.607660064 | 0.602563878 | 0.606457388 | 0.024248 | 0.024405 |

The candidate's total is 1.348612× the baseline's at the median and 1.327017×
at the minima in that session; beside it, this record's autotune-off ratio for
the same fixture is 1.436318× at the median and 1.416839× at the minima (run
`run-1797140855-7603`) — each its own session's figures. The session carries
two visible outliers — the standard's third repetition at 5.129673853 s and
the candidate's fifth at 1.357174535 s — kept in the record; the harness
reports min and median.

**kokoro-pride-and-prejudice.** Pre-tune outcome `completed`, exit 0, 55.3 s,
117 kernels compiled, cache 90 359 900 → 90 521 356 bytes, the tuner log
ending on `[END_KERNEL_COMPILATION]` (89 482 lines); peaks RSS 708 208 230 B
and GTT delta 2 073 710 592 B at the tool's 15 s sample interval. Its samples
read `quiet: false` as well: agent sandboxes held above 10 % CPU (the real
GPU-holding tenants at or below 0.84 % in the two samples; the prelaunch
snapshot read 1.36 %). Its timed line, run id `run-1797143991-39845`:

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.738108698, 0.757849791, 0.758777996, 0.743958929, 0.780066032 | 0.738108698 | 0.757849791 | 0.034263 | 0.035180 |
| baseline | 0.662091780, 0.670424599, 0.657858160, 0.661013552, 0.678112481 | 0.657858160 | 0.662091780 | 0.030538 | 0.030734 |

The candidate's total is 1.144630× the baseline's at the median and 1.121988×
at the minima in that session; beside it, this record's autotune-off ratio for
the same fixture is 1.217069× at the median and 1.199053× at the minima (run
`run-1797141072-36318`).

**librispeech-scarlet-letter-window.** Pre-tune outcome `completed`, exit 0,
14.4 s, 0 kernels compiled (every tuner lookup a cache Hit), cache
90 521 356 → 90 521 356 bytes, the tuner log ending on a
`MatmulTuneKey … Hit { winner_index: 0 }` line (22 lines; no
`[END_KERNEL_COMPILATION]` because nothing compiled); zero watchdog samples
landed in the 14.4 s session, so its peaks are not measured at the 15 s
sample interval. Its `gpu_at_start` and `gpu_at_end` snapshots read
`quiet: false` as well: agent sandboxes held above 10 % CPU (the real
GPU-holding tenants at or below 6.08 %). Its timed line, run id
`run-1797144200-66902`:

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.359041755, 0.352913210, 0.353546758, 0.352943075, 0.354584263 | 0.352913210 | 0.353546758 | 0.058819 | 0.058924 |
| baseline | 0.370665004, 0.352774972, 0.360996423, 0.354631252, 0.351141203 | 0.351141203 | 0.354631252 | 0.058524 | 0.059105 |

The candidate's total is 0.996942× the baseline's at the median and 1.005046×
at the minima in that session; beside it, this record's autotune-off ratio for
the same fixture is 1.079322× at the median and 1.089095× at the minima (run
`run-1797141337-69293`). The autotune-on line is timed, never judged for
numerics: the two arms do not share a decoder, and no token identity is
claimed; the segment-text hashes agree between arms only for the human clip.

### The quiet window and the co-tenants

All six counted sessions ran the runner as landed: each of their 66 snapshot
records carries `agent_sandbox_cpu` and no agent sandbox appears among the
co-tenant violations (every `co_tenant_cpu_violations` reads `{}`), the runner
was unchanged at the base the sessions ran, and no runner amendment was
applied — the amended quiet-window requirement names that behaviour as the
rule, not a departure. Every pre-session reading was at or over the 40 GiB
floor: 94.08, 101.56 and 92.00 GiB for the autotune-off sessions, and 94.37,
94.72 and 94.16 GiB for the autotune-on sessions.

The earlier attempts are not counted. Two of them, `run-1797128600-9765` and
`run-1797128060-52910`, ran a runner amended in the worktree instead — the
uncommitted diff leaves an agent sandbox out of the co-tenant predicate and
records it — a departure from the requirement's wording at the time, archived
as `runner-quiet-gate.diff` (sha256
`fcf92b7033f26b9c02c7e7643f05bd495850c2742e878bb66b8a4c0dc8f08482`) with
that attempt's evidence; `run-1797128060-52910` stopped during warm-up before
any timed repetition and holds no figure. A third, `run-1797138469-9789`,
completed five interleaved repetitions per arm on the human clip and ended in
a GPU fault in its breakdown pass (`HW Exception by GPU node-1 … reason :GPU
Hang`), so it has no breakdown record and none of its figures is used.

No real GPU-holding tenant crossed 10 % CPU in any of the 66 snapshots, so no
snapshot was refused and no gate waited. Agent sandboxes (the workers' own
command containers) ran at 12.65–211.35 % CPU, recorded under
`agent_sandbox_cpu` and never gating. `gpu_busy_percent` read 100 in every
snapshot (a resident ROCm context holds it there; recorded, never gated). Host
`MemAvailable` ranged 81.1–98.1 GiB across the delivered snapshots. The
embedding model was unloaded once through its own management tool before each
set of sessions and came back resident on its own; it held about 10 GiB of GTT
through the autotune-off passage and window sessions, and a resident model's
fdinfo allocation of 10 467 663 872–10 484 490 240 B appears in every
autotune-on snapshot — recorded, never gated. Nothing live was stopped,
restarted or reconfigured.

**Peaks.** The watchdog sampled at 1.0 s inside every timed bracket. In the
autotune-off sessions every peak cell reads zero and is not measured, because
every call finished inside one sampling interval. In the autotune-on human
session two cells are nonzero: the baseline's third repetition at RSS
2 058 363 076 B and GTT delta 3 457 024 B, and the candidate's fifth at RSS
317 403 955 B; every other autotune-on cell reads zero and is not measured. No
session was aborted by the watchdog and none stepped its 12 GiB cgroup.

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

### A note on the ready probe (2026-12-13)

The device sessions recorded before this stage span 2026-12-11 to 2026-12-12.
The baseline service script
(`crates/colcheia-whisper/scripts/rtf_baseline.py`) changed twice in that
span: `28193db` on 2026-12-11 (the chunked-transcription arm) and `e0e703a` on
2026-12-12 (the waveform's samples handed to the baseline). No archived
ready-probe output covers the changed script: the last archived probe before
them (2026-12-09) verified
`2b026427dff326611870308636a4e3bcc4e21d4ceb29318fc39330c2f2a2ce42`, and the
changed script's sha256 `c77a296b…` first appears in an archived probe in this
stage's own pre-tune. The sessions that ran the script — the long-form timing
sessions of 2026-12-12 — ran after both changes and reached its ready records
on the device: their `service_ready` records carry CTranslate2 4.8.2,
faster-whisper 1.2.1, torch 2.14.0+rocm10.1.0 and HIP 7.16.26385, so their
figures stand and none is changed. The archived check the measurement spec
requires before the first device run is missing for them and is written as
missing. This stage's sessions each name their own probe output: the human
clip's pre-tune ran `scripts/ready_probe.py` (exit 0, script sha256
`c77a296b…`, peak RSS 4 132 003 840 B), and the autotune-off measurement ran
it again (exit 0, same script sha256, peak RSS 4 117 823 488 B, wall 1.253 s);
the passage's and the window's pre-tunes and the autotune-on measurement
record that the archived probe's script sha256 equals the current
`rtf_baseline.py`, so no re-run was due.

### What the breakdown orders (2026-12-13)

The change's fix rule (its design, section 4) applied to this record's own
numbers: a fix is ordered only where the shares name a defect — work the
composition does that the reference's path does not need — or a lever the pins
carry and leave un-ruled on this line. What follows cuts no stage and writes no
file list, proof or gate, and it measures nothing: every figure is the record's
own or arithmetic on it, labelled where it is arithmetic, and every source line
is opened in the tree at this record's commit. The stages nest — `decode`'s
four children sit inside it, so a flat list of shares sums above 1 — and each
fixture is read as a tree.

**What the breakdown found.** Largest first, per fixture, with the instrumented
total beside the uninstrumented median it was taken beside.

- The human clip, instrumented total 0.902939111 s beside the uninstrumented
  median 0.886504994 s: `detector` 0.434606 s (0.4813); `decode` 0.260908 s
  (0.2890), with `decode_step_device` 0.228915 s (0.2535),
  `decode_step_host` 0.024441 s (0.0271), `decode_prefix` 0.006065 s (0.0067)
  and `decode_cache` 0.000304 s (0.0003) inside it; `encoder` 0.166589 s
  (0.1845); `call_setup` 0.024404 s (0.0270); `frontend` 0.009143 s (0.0101);
  `window_audio` 0.000223 s (0.0002); `segments` 0.000061 s (0.0001);
  `silence_map` 0.000012 s and `windowing` 0.000012 s (0.0000 each).
- The passage, instrumented total 0.846442324 s beside the uninstrumented
  median 0.850501237 s: `detector` 0.381433 s (0.4506); `decode` 0.259241 s
  (0.3063), with `decode_step_device` 0.229411 s (0.2710),
  `decode_step_host` 0.023480 s (0.0277), `decode_prefix` 0.005907 s (0.0070)
  and `decode_cache` 0.000332 s (0.0004) inside it; `encoder` 0.171233 s
  (0.2023); `call_setup` 0.019247 s (0.0227); `frontend` 0.009202 s (0.0109);
  `window_audio` 0.000210 s (0.0002); `segments` 0.000053 s (0.0001);
  `silence_map` 0.000011 s and `windowing` 0.000011 s (0.0000 each).
- The window cut, instrumented total 0.390740530 s beside the uninstrumented
  median 0.388153987 s: `encoder` 0.170649 s (0.4367); `detector` 0.108359 s
  (0.2773); `decode` 0.083009 s (0.2124), with `decode_step_device` 0.068456 s
  (0.1752), `decode_step_host` 0.007043 s (0.0180), `decode_prefix` 0.005996 s
  (0.0153) and `decode_cache` 0.000327 s (0.0008) inside it; `call_setup`
  0.020320 s (0.0520); `frontend` 0.009089 s (0.0233); `window_audio`
  0.000088 s (0.0002); `segments` 0.000023 s (0.0001); `silence_map`
  0.000013 s and `windowing` 0.000010 s (0.0000 each).

**What it orders.** Two defects, the larger share first. The decode step's
device span and the encoder are not defects under the rule — each does the
work the reference's path also does, a forward a token and an encoder pass a
window — and their numbers size the beyond-stock list below.

1. The detector's per-frame device round trip. The composition scores the
   recording one frame at a time and pays a device round trip for each: a
   64-context-sample plus 512-new-sample input is uploaded, run through the
   detector forward, and one probability is read back to the host through a
   blocking readback — `score_frame` (`crates/colcheia-voice-activity/src/
   streaming.rs:135`, the upload at :147-150, the forward at :151 and the
   readback at :152-158), called from `score_recording`'s loop (:183-186) at
   the framing's 64 + 512 samples (`crates/colcheia-voice-activity/src/
   framing.rs:168`). Measured cost: 0.434606 s and 0.4813 of the human clip,
   0.381433 s and 0.4506 of the passage, and 0.108359 s and 0.2773 of the
   window cut. Arithmetic on the record's sample counts at the 512-sample
   stride: 777, 674 and 188 frames over 397 600, 344 677 and 96 000 samples,
   0.56, 0.57 and 0.58 ms a frame. The reference's path does not make that
   round trip. Both sides run the same `silero_vad_v6.onnx` the record names;
   the reference scores the recording's frames in one batched session call —
   faster-whisper 1.2.1 hands the padded audio to the model once
   (`faster_whisper/vad.py:89`), and `SileroVADModel.__call__` runs the ONNX
   session in batches of up to 10 000 frames on the CPU execution provider
   (:295, :312, :339-345) — so its per-frame scores never cross a device
   boundary.
2. The per-call tokenizer rebuild. Every transcription call parses the
   committed tokenizer: `WhisperTokenizer::from_config` runs inside the
   composition (`crates/colcheia-whisper/src/long_form.rs:696`), and
   `from_json` parses the 2 710 337-byte JSON into the id table and the
   special-token set on every call (`crates/colcheia-whisper/src/decoder/
   tokenizer.rs:108` → :17 and :19, the `include_str!` at :7). Measured cost:
   0.024404 s and 0.0270 of the human clip, 0.019247 s and 0.0227 of the
   passage, and 0.020320 s and 0.0520 of the window cut — the `call_setup`
   stage, whose remaining work is the prefix and the length bound. The
   reference does not re-read a vocabulary per call: faster-whisper loads its
   tokenizer once with the model (`faster_whisper/transcribe.py:702-706`), and
   a call wraps that loaded object (`:507`).

The one lever the design names is the crate's `autotune` feature
(`crates/colcheia-whisper/Cargo.toml:8-9`, `autotune = ["burn/autotune"]`);
its mechanism at the cubecl pin is the tuner benchmarking a kernel's
candidates and ending a tune once one reaches the level's fraction of the
modeled roofline — `balanced` by default, 0.8
(`crates/cubecl-runtime/src/config/autotune.rs:160-176`,
`crates/cubecl-runtime/src/tune/bounds.rs:72-76`), the level overridable
through `CUBECL_AUTOTUNE_LEVEL` (`crates/cubecl-runtime/src/config/env.rs:19`)
— and caching the selection. This record rules that lever on this line: the
autotune-on sessions moved the median ratio from 1.436318 to 1.348612 on the
human clip, from 1.217069 to 1.144630 on the passage and from 1.079322 to
0.996942 on the window cut (each its own session's medians; 0.087706, 0.072439
and 0.082380 less in ratio, 6.1, 6.0 and 7.6 % of the autotune-off ratio,
arithmetic). It is therefore measured, not un-ruled, on this line: it names no
fix stage, and every timed repetition stays on the autotune-off build the
measurement spec requires.

**Beyond the stock levers.** Not built here; each is listed with the number
that sizes it.

- A kernel written by hand. The decode step's device share is 0.228915 s
  (0.2535) of the human clip, 0.229411 s (0.2710) of the passage and
  0.068456 s (0.1752) of the window cut; the record's launch accounting counts
  132.0 kernel dispatches a forward on its decoder line, whose step is the same
  forward, logits projection and readback this loop runs, so the step's
  0.228915 s over the decode's 87 ids is 2.63 ms an id and 19.9 µs a dispatch
  (arithmetic on the record's own figures; the passage and the window cut read
  2.64 ms and 2.74 ms an id). A step fused into a handful of dispatches is the
  hand-written kernel this share sizes.
- An on-device logits filter and selection — a mechanism the pins do not
  carry: the suppression lists, the timestamp rules and the argmax run on the
  host over the read-back logits (`crates/colcheia-whisper/src/decoder/
  generate.rs:590-621`), and the record's trace counts two host-to-device
  uploads and one device-to-host readback a step. Its number is the step's
  host span: 0.024441 s (0.0271) of the human clip, 0.023480 s (0.0277) of
  the passage and 0.007043 s (0.0180) of the window cut.
- Graph capture and replay, banned on this device. It targets the same launch
  path as the hand-written kernel — 132.0 dispatches a forward, 2.63 ms an id
  on the human clip — and no figure for it on this line is measured.
- Batch decoding across windows, a mechanism the line does not carry: every
  window is encoded and decoded on its own, so each pays the window-independent
  frontend and encoder again. The window cut's frontend 0.009089 s plus encoder
  0.170649 s is 0.179738 s a window; the human clip's 0.009143 s and
  0.166589 s stand 0.004060 s (2.4 %) away on the encoder. A recording cut into
  W windows pays it W times, and a pass that encodes the windows together pays
  it once, so the fixed cost beyond the first window is
  (W − 1) × 0.179738 s — labelled arithmetic on the measured overhead, the
  multiplication itself not measured.

## The detector scores the whole recording in one upload (2026-12-13)

The detector fix measured on the three committed voice fixtures — the base
build and the fixed build each against the standard in its own session, the
base first and the fixed second — under the measurement spec: ten warm-up calls
per arm, five interleaved timed repetitions against the standard's own chunked
transcription, the co-tenant snapshot before every repetition, the runner's
memory watchdog, and one instrumented breakdown pass per session. Six sessions,
all on 2026-12-13. The conformance guard ran the two builds' `whisper-conform`
binaries in the README's conformance container, each run alone on the GPU. These
figures sit beside the earlier sections' and replace none of them.

The base build is
`1e497b235e6d3ab1dee67b4b01549dd09df009abecd1b7200a4b8d897e5942fb` (release
`whisper-rtf`, its Rust sources at `f0a3ad485d93264b8c7e8852bbee2c194906d3f8`);
the fixed build is
`86c66aac551f796b7c432c3549235c0609b7ed47b81454e2276e532b401f4866` (its
sources at `6175f4762b7347437177500ad6c6509d37c47ce1`). Both are release
binaries built with `cargo build --locked --release -p colcheia-whisper
--no-default-features --bin whisper-rtf`, the autotune-off build the measurement
spec requires; the fixed build's feature read-back is `[fft,hip,persistence,std]`
with autotune absent. The guard's two `whisper-conform` binaries are
`ec95735248b3739b45bc03c014d8a8d822df035fc494401a271ff61dd7ace8bf` (base
sources `9e4dcd589ad8915c14db82849a31a21cdd63f670`, whose diff from
`f0a3ad485d93264b8c7e8852bbee2c194906d3f8` over `crates`, `Cargo.toml` and
`Cargo.lock` is the record alone) and
`3862ce052889e90568d48b19fc5dcba893b0df93a3634855207d4c1ddb2aa485` (fixed
sources `6175f4762b7347437177500ad6c6509d37c47ce1`, the fixed `whisper-rtf`
build's source).

The candidate image is
`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`,
its loader-path HIP `7.13.99004-3309c6114a` (`7.13.99004` as the runner reports
the session's userspace); the baseline is CTranslate2 4.8.2 (faster-whisper
1.2.1, torch 2.14.0+rocm10.1.0, HIP `7.16.26385`) in
`ghcr.io/donicrosby/speakeasy:rocm@sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e`.
The two arms ran in different containers on one kernel driver (`7.3.0-1007-oem`,
`amdgpu`) and one GPU (`1002:1586`). The first four sessions ran the runner at
`93c0b8a` and the last two at `76290a0`; the two trees differ in the change's
documents only and the runner script is identical between them. Each of the six
timing sessions ran the landed quiet-window gate and nothing else: the runner
names agent sandboxes and does not gate them, and it was unmodified at every
session's base. The baseline service script's sha256
`c77a296b9482be5fb6bb001a31355385cc72ded503f9e8df49fc776f8174b411` equals the
archived ready probe's verified script, so no probe was re-run.

### librispeech-scarlet-letter

The human fixture (LibriSpeech clip `1221-135767-0000`, 24.85 s, 397 600
samples). The base session is `run-1797188329-7858`; the fixed session
`run-1797188600-44200`. The fixture carries no committed waveform, so the
decoded waveform's sha256
`9fafbf7b5b19e4b4b1737db6f1cfa39b7bc1499c9bf150b330a0f988c082fd39` is
recorded in both sessions and no byte assertion applies.

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797188329-7858` (base) | candidate | 0.845282270, 2.916838706, 0.823877783, 0.828208643, 0.896066213 | 0.823877783 | 0.845282270 | 0.033154 | 0.034015 |
| `run-1797188329-7858` (base) | baseline | 0.614696576, 0.605749058, 0.600993311, 0.608558231, 0.695580321 | 0.600993311 | 0.608558231 | 0.024185 | 0.024489 |
| `run-1797188600-44200` (fixed) | candidate | 0.913911568, 0.912136157, 0.910070974, 0.892028942, 0.903227865 | 0.892028942 | 0.910070974 | 0.035897 | 0.036623 |
| `run-1797188600-44200` (fixed) | baseline | 0.606352407, 0.605248232, 0.595107398, 0.603081401, 0.600035248 | 0.595107398 | 0.603081401 | 0.023948 | 0.024269 |

**Movement.**

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.388991598 | 1.509035053 | ×1.086425 (+8.64 %) |
| ratio by minima | 1.370860154 | 1.498937746 | ×1.093429 (+9.34 %) |
| `detector` median (s), share | 0.385681663, 0.468785 | 0.472479682, 0.507860 | ×1.225051 (+22.51 %) |
| `detector` minimum (s) | 0.381324130 | 0.468248503 | ×1.227954 (+22.80 %) |
| instrumented total median (s) | 0.822726517 | 0.930334667 | ×1.130795 (+13.08 %) |
| candidate median (s) | 0.845282270 | 0.910070974 | ×1.076647 (+7.66 %) |
| baseline median (s) | 0.608558231 | 0.603081401 | ×0.991000 (−0.90 %) |

The movement on this fixture is adverse: the `detector` span's median rose
22.51 % and the ratio against the standard rose 8.64 % by medians and 9.34 % by
minima, while the standard arm itself read 0.90 % faster in the fixed session.
Recorded as measured; nothing here assigns the movement a cause, and no session
was repeated. The base candidate's second repetition (2.916838706 s) is a
single-repetition outlier, kept in the table; the minimum and median are used.

**Conformance guard.** For this fixture the guard's long-form runs wrote 87 ids
per build; the fixed build's and the base build's `ids_window_00.npy` are
byte-identical (sha256
`27b50f7d11feb3cc380a0cb6c55ec91ab1c8849eccb6adbda0ddae5a3d0bd0d1`), and
their summaries agree key by key except `run_id` — segments, texts and restored
times identical, both `pass: true`.

### kokoro-pride-and-prejudice

The synthesized fixture (21.5423125 s, 344 677 samples). The base session is
`run-1797189394-12941`; the fixed session `run-1797189664-48062`. No committed
waveform (`committed_waveform_sha256: null`); the decoded waveform's sha256
`75759610cc1db2508dd577d47db1eb7536b0a72705d4643238e30c0c8f67dca7` is recorded
in both sessions.

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797189394-12941` (base) | candidate | 0.776222748, 0.780324173, 0.773835179, 0.823196783, 0.765005602 | 0.765005602 | 0.776222748 | 0.035512 | 0.036032 |
| `run-1797189394-12941` (base) | baseline | 0.664825343, 0.659802546, 0.667803022, 0.663987634, 0.668891201 | 0.659802546 | 0.664825343 | 0.030628 | 0.030861 |
| `run-1797189664-48062` (fixed) | candidate | 0.811897555, 0.834491401, 0.835572451, 0.814741696, 0.823948018 | 0.811897555 | 0.823948018 | 0.037689 | 0.038248 |
| `run-1797189664-48062` (fixed) | baseline | 0.666024848, 0.658407867, 0.668126759, 0.665367833, 0.672212223 | 0.658407867 | 0.666024848 | 0.030563 | 0.030917 |

**Movement.**

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.167558903 | 1.237113030 | ×1.059572 (+5.96 %) |
| ratio by minima | 1.159446272 | 1.233122500 | ×1.063544 (+6.35 %) |
| `detector` median (s), share | 0.340003458, 0.436238 | 0.376661512, 0.457878 | ×1.107817 (+10.78 %) |
| `detector` minimum (s) | 0.338491211 | 0.369723759 | ×1.092270 (+9.23 %) |
| instrumented total median (s) | 0.779398449 | 0.822623975 | ×1.055460 (+5.55 %) |
| candidate median (s) | 0.776222748 | 0.823948018 | ×1.061484 (+6.15 %) |
| baseline median (s) | 0.664825343 | 0.666024848 | ×1.001804 (+0.18 %) |

The movement on this fixture is adverse as well: the `detector` span's median
rose 10.78 % and the ratio against the standard rose 5.96 % by medians and
6.35 % by minima, while the standard arm moved +0.18 %. Recorded as measured;
nothing here assigns the movement a cause, and no session was repeated.

**Conformance guard.** For this fixture the guard's long-form runs wrote 87 ids
per build; the fixed build's and the base build's `ids_window_00.npy` are
byte-identical (sha256
`29c99c3f13824f203515f649bfe9d621d057e5a4da067448d6dcbfdee0975737`), and
their summaries agree key by key except `run_id`. Both builds' summaries carry
the same library-reference offset — first differing id at index 18, 50636
against the reference's 50613, restored end 5.42 against 4.96 — so the offset
is no difference between the two builds.

### librispeech-scarlet-letter-window

The window cut (6.0 s, 96 000 samples). The base session is
`run-1797190376-18031`; the fixed session `run-1797190844-74592`. The committed
`waveform_f32.npy` (sha256
`5b03945edc7711d1630c2443d359578022d4e2e95a85af32ccef5d8eb0118592`) is
asserted byte for byte by both sessions.

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797190376-18031` (base) | candidate | 0.372284444, 0.387830068, 0.390930328, 0.384440242, 0.374248514 | 0.372284444 | 0.384440242 | 0.062047 | 0.064073 |
| `run-1797190376-18031` (base) | baseline | 0.380583240, 0.359018853, 0.385201348, 0.357800276, 0.364373797 | 0.357800276 | 0.364373797 | 0.059633 | 0.060729 |
| `run-1797190844-74592` (fixed) | candidate | 0.366236436, 0.354045498, 0.371291381, 0.375248742, 0.354645363 | 0.354045498 | 0.366236436 | 0.059008 | 0.061039 |
| `run-1797190844-74592` (fixed) | baseline | 0.346510740, 0.359110721, 0.376339660, 0.352069240, 0.354473225 | 0.346510740 | 0.354473225 | 0.057752 | 0.059079 |

**Movement.**

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.055071043 | 1.033185048 | ×0.979256 (−2.07 %) |
| ratio by minima | 1.040481154 | 1.021744659 | ×0.981992 (−1.80 %) |
| `detector` median (s), share | 0.108237462, 0.277975 | 0.094353429, 0.255791 | ×0.871726 (−12.83 %) |
| `detector` minimum (s) | 0.102830544 | 0.086972803 | ×0.845788 (−15.42 %) |
| instrumented total median (s) | 0.389378958 | 0.368868633 | ×0.947326 (−5.27 %) |
| candidate median (s) | 0.384440242 | 0.366236436 | ×0.952649 (−4.74 %) |
| baseline median (s) | 0.364373797 | 0.354473225 | ×0.972829 (−2.72 %) |

The movement on this fixture is favourable: the `detector` span's median fell
12.83 % (minimum −15.42 %), its share fell 0.277975 → 0.255791, and the ratio
against the standard fell 2.07 % by medians and 1.80 % by minima. The standard
arm also read 2.72 % faster in the fixed session — a session-level drift both
arms share, so the ratio is the comparable quantity. Recorded as measured, and
never a reason to re-run.

**Conformance guard.** For this fixture the guard's long-form runs wrote 25 ids
per build; the fixed build's and the base build's `ids_window_00.npy` are
byte-identical (sha256
`0b942392b82dd85c02e5d4d03b063532b868e4ae535223cc90b566e6975bf707`), and
their summaries agree key by key except `run_id` — segments, texts and restored
times identical, both `pass: true`.

### The conformance guard

The guard ran the fixed `whisper-conform` (`run-1797187001-9`) and then the base
one (`run-1797187037-9`), each run alone on the GPU in the README's conformance
container (`--memory=6g --memory-swap=6g`, `--rm`) with the container's own
watchdog sampling at 0.25 s. Eight runs completed — the two `detector` runs and
six `long-form` runs — and each exited 0 with its probe summary reading
`abort_reason: null`.

- **Detector.** The `detector` sub-test's probability arrays are byte-identical
  between the builds on both weight files and both inputs: the release weights
  `ae2f4bfd45981d0c0d62965fdbf1a8ffe81106f47d8b831f1df660098941a7eb` on the
  human clip and
  `2c2efa4eca66c0114b6f91293b27f0cba0d7459cb81ea8571e2ae63672141e87` on
  silence and tone, the baseline weights
  `e68d894938ae53a0f3bedb26e131d58bbdecab72df77715efdc2c038068d830d` on the
  human clip and
  `a1635142cd783401ee7c81527a3c55c1b0c03a90c514691501094561d0e94e68` on
  silence and tone. Four `cmp` comparisons, exit 0 each; the chunk lists are
  equal — `[[2816, 397600]]` and `[]` on the release weights, `[[3328,
  397600]]` and `[]` on the baseline weights.
- **Long-form.** Per fixture the ids and the summaries are equal as each
  fixture's block above states: three `cmp` comparisons, exit 0 each, and no
  summary key differs except `run_id`.

The guard's detector weights are the baseline file
`4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2` and the
release file
`64cf7fecff23d5f1c4053940a94290b21959efae78b32b6e535f69758591797d`.

### The bound, checked

The amendment sets, for this stage, the ratio a fixture would carry if the
`detector` span's whole measured cost vanished — the engine's median less the
span's median over the standard's median, an upper bound on the gain. Beside
it, per fixture, the ratio the fixed build measured:

| fixture | the amendment's bound (arithmetic on the pre-fix record) | fixed build's ratio by medians / minima | measured less the bound |
|---|---|---|---|
| human clip | (0.886504994 − 0.434606) / 0.617206693 = 0.732168 | 1.509035053 / 1.498937746 | +0.776867 |
| synthesized passage | (0.850501237 − 0.381433) / 0.698810793 = 0.671238 | 1.237113030 / 1.233122500 | +0.565875 |
| six-second window cut | (0.388153987 − 0.108359) / 0.359627596 = 0.778013 | 1.033185048 / 1.021744659 | +0.255172 |

On the human clip and the passage the span's median rose rather than fell
(22.51 % and 10.78 %), and the measured ratios sit 0.776867 and 0.565875 above
the amendment's bounds; on the window cut the span's median fell 12.83 % and
the measured ratio sits 0.255172 above its bound. The differences are stated as
measured; nothing here assigns them a cause.

### The quiet window and the co-tenants

All six sessions ran the landed gate, and each of the 66 snapshot records
carries `agent_sandbox_cpu` beside an empty `co_tenant_cpu_violations`.
GPU-device-holding tenants other than the arm's own read 0.00–8.37 % CPU across
the sessions; agent sandboxes read 0.00–372.14 % and are recorded, never gated.
Host `MemAvailable` ranged 88.57–100.14 GiB, above the 40 GiB floor in every
session. `gpu_busy_percent` read 69 in one human-clip base snapshot and 100 in
every other — a resident ROCm context holds it at its maximum; recorded, never
gated. Nothing live was stopped, restarted or reconfigured, and no model was
unloaded.

**Peaks.** The watchdog inside every timed bracket sampled at 1.0 s — the
`docker stats` fallback, because neither service container's host PID resolves
where the runner ran. Of the sixty timed calls, one `watchdog_peak` cell is
nonzero: the human clip's base session, candidate repetition 2, RSS
321,493,401 B, GTT delta 5,308,416 B, system-memory fraction 0.268. Every other
cell reads zero: not measured, never a small peak. Each service ran under a
12 GiB cgroup with no swap (`Memory=MemorySwap=12884901888` read back on the
running containers of every session).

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

## The tokenizer is parsed once per process (2026-12-14)

The tokenizer fix measured on the three committed voice fixtures — the base
build and the fixed build each against the standard in its own session, the
base first and the fixed second — under the measurement spec: ten warm-up calls
per arm, five interleaved timed repetitions against the standard's own chunked
transcription, the co-tenant snapshot before every repetition, the runner's
memory watchdog, and one instrumented breakdown pass per session. Six completed
sessions in all, the human clip's on 2026-12-13 and the passage's and the
window cut's on 2026-12-14. The conformance guard ran the two builds'
`whisper-conform` binaries in the README's conformance container, each run alone
on the GPU. These figures sit beside the earlier sections' and replace none of
them.

The base build is
`86c66aac551f796b7c432c3549235c0609b7ed47b81454e2276e532b401f4866` (release
`whisper-rtf`, its Rust sources at `6175f4762b7347437177500ad6c6509d37c47ce1`,
the detector stage's fixed build); the fixed build is
`751d37875b497e8b589eccf894f5ab92d985e0df89990a79998b367136777c98` (its
sources at `3d5bdabaffb881de401d8485a6a1f138d849764b`). Both are release
binaries built with `cargo build --locked --release -p colcheia-whisper
--no-default-features --bin whisper-rtf`, the autotune-off build the measurement
spec requires; the fixed build's feature read-back is
`burn-cubecl v0.23.0-pre.3 [fft,hip,persistence,std]` with autotune absent. The
guard's two `whisper-conform` binaries are
`49dbac1660ac6ecce0d7ce310edad4b350e4851ad50ab8a9ee068686814ab780` (base
sources `6175f4762b7347437177500ad6c6509d37c47ce1`) and
`6cde1f4bb5d0577b092d3407068b8451231fb4ea0fbf7ac18c25ab40ec77677b` (fixed
sources `3d5bdabaffb881de401d8485a6a1f138d849764b`).

The candidate image is
`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`,
its loader-path HIP `7.13.99004-3309c6114a` (`7.13.99004` as the runner reports
the session's userspace); the baseline is CTranslate2 4.8.2 (faster-whisper
1.2.1, torch 2.14.0+rocm10.1.0, HIP `7.16.26385`) in
`ghcr.io/donicrosby/speakeasy:rocm@sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e`.
The two arms ran in different containers on one kernel driver (`7.3.0-1007-oem`,
`amdgpu`) and one GPU (`1002:1586`). The human clip's two sessions ran the
runner at `7a3a823a188f4427d14c0bc85a72e550c768f04e` and the passage's and the
window cut's at `99be1510828aa4fc2502bfc60ea59d8e994ad1cb`; the two trees
differ in the change's documents only and the runner script is identical
between them. Each of the six sessions ran the landed quiet-window gate and
nothing else: the runner names agent sandboxes and does not gate them, and it
was unmodified at every session's base. The baseline service script's sha256
`c77a296b9482be5fb6bb001a31355385cc72ded503f9e8df49fc776f8174b411` equals the
archived ready probe's verified script, so no probe was re-run.

### librispeech-scarlet-letter

The human fixture (LibriSpeech clip `1221-135767-0000`, 24.85 s, 397 600
samples). The base session is `run-1797204782-7535`; the fixed session
`run-1797205046-44212`. The fixture carries no committed waveform, so the
decoded waveform's sha256
`9fafbf7b5b19e4b4b1737db6f1cfa39b7bc1499c9bf150b330a0f988c082fd39` is
recorded in both sessions and no byte assertion applies. The candidate
generated 87 ids ending `eos` in each session, and all ten timed rows of both
arms carry one text hash,
`1db3065dc8bbc58e713d80187f35d285bf75624372c40728c24e52090886492f`.

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797204782-7535` (base) | candidate | 0.889016066, 0.917948911, 0.919692682, 0.954792042, 0.960877519 | 0.889016066 | 0.919692682 | 0.035775 | 0.037010 |
| `run-1797204782-7535` (base) | baseline | 0.605597889, 0.614189651, 0.619132048, 0.610965716, 0.615175129 | 0.605597889 | 0.614189651 | 0.024370 | 0.024716 |
| `run-1797205046-44212` (fixed) | candidate | 0.910977958, 0.923498530, 0.935916590, 0.944318223, 0.946068541 | 0.910977958 | 0.935916590 | 0.036659 | 0.037663 |
| `run-1797205046-44212` (fixed) | baseline | 0.623005045, 0.604854205, 0.644360845, 0.614308993, 0.609410258 | 0.604854205 | 0.614308993 | 0.024340 | 0.024721 |

**Movement.**

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.497408301 | 1.523527412 | +0.026119110 (+1.74 %) |
| ratio by minima | 1.467997300 | 1.506111639 | +0.038114339 (+2.60 %) |
| `call_setup` median (s), share | 0.018248711, 0.019363 (1.94 %) | 0.000009287, 0.000009731 (0.0010 %) | −0.018239424 s |
| `call_setup` minimum (s) | 0.017458198 | 0.000008756 | −0.017449442 |
| instrumented total median (s) | 0.942470193 | 0.954405865 | +0.011935672 |
| candidate median (s) | 0.919692682 | 0.935916590 | +0.016223908 (+1.76 %) |
| baseline median (s) | 0.614189651 | 0.614308993 | +0.000119342 (+0.02 %) |

The movement on this fixture is adverse: the ratio against the standard rose
1.74 % by medians and 2.60 % by minima while the `call_setup` stage's median
fell from 18.249 ms to 9.287 µs and its share from 1.94 % to 0.0010 %. The
candidate arm read 1.76 % slower and the standard 0.02 %, and the `detector`
span's median rose 0.486346049 → 0.508000643 s in the same breakdown pass.
Recorded as measured; nothing here assigns the movement a cause, and no session
was repeated.

**Conformance guard.** For this fixture the guard's long-form runs wrote 87 ids
per build; the fixed build's and the base build's `ids_window_00.npy` are
byte-identical (sha256
`27b50f7d11feb3cc380a0cb6c55ec91ab1c8849eccb6adbda0ddae5a3d0bd0d1`), and
their summaries agree key by key except `run_id` — segments, texts and restored
times identical, both `pass: true`.

### kokoro-pride-and-prejudice

The synthesized fixture (21.5423125 s, 344 677 samples). The base session is
`run-1797213838-6859`; the fixed session `run-1797214067-42655` — attempt 2 of
both, the pair the first attempt's device fault left unused (Deviations). No
committed waveform (`committed_waveform_sha256: null`); the decoded waveform's
sha256 `75759610cc1db2508dd577d47db1eb7536b0a72705d4643238e30c0c8f67dca7` is
recorded in both sessions. The candidate generated 87 ids ending `eos` in each
session, and the text hashes are stable on all ten timed rows of each session:
candidate `119a7afe4129d4a0b0c183448bfbe9998a5feba79e61112c97935d7c73f8aeb1`,
baseline `ff66585a97770777b1e5e59265962ba0064e4587bca34767ab6c15d254ee7b1e`.

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797213838-6859` (base) | candidate | 0.842875579, 0.840935580, 0.817794735, 0.813560202, 0.826838901 | 0.813560202 | 0.826838901 | 0.037766 | 0.038382 |
| `run-1797213838-6859` (base) | baseline | 0.750003235, 0.662853207, 0.663168530, 0.674630249, 0.662635547 | 0.662635547 | 0.663168530 | 0.030760 | 0.030784 |
| `run-1797214067-42655` (fixed) | candidate | 0.805809103, 0.867069945, 0.857882749, 0.877034804, 0.813788475 | 0.805809103 | 0.857882749 | 0.037406 | 0.039823 |
| `run-1797214067-42655` (fixed) | baseline | 0.690327757, 0.664867690, 0.667584742, 0.689116271, 0.670947751 | 0.664867690 | 0.670947751 | 0.030863 | 0.031146 |

**Movement.**

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.246800570 | 1.278613346 | +0.031812776 (+2.55 %) |
| ratio by minima | 1.227764200 | 1.211984151 | −0.015780048 (−1.29 %) |
| `call_setup` median (s), share | 0.016510267, 0.020146 (2.01 %) | 0.000008977, 0.000010431 (0.0010 %) | −0.016501290 s |
| `call_setup` minimum (s) | 0.014571956 | 0.000008556 | −0.014563400 |
| instrumented total median (s) | 0.819517317 | 0.860614413 | +0.041097096 |
| candidate median (s) | 0.826838901 | 0.857882749 | +0.031043848 (+3.75 %) |
| baseline median (s) | 0.663168530 | 0.670947751 | +0.007779221 (+1.17 %) |

The movement on this fixture is adverse by medians and favourable by minima:
the ratio rose 2.55 % by medians and fell 1.29 % by minima while the
`call_setup` stage's median fell from 16.510 ms to 8.977 µs and its share from
2.01 % to 0.0010 %. The candidate arm read 3.75 % slower and the standard
1.17 %, and the `detector` span's median rose 0.377392686 → 0.407756445 s in
the same breakdown pass. Both ratio readings are stated as measured; nothing
here assigns the movement a cause, and no session was repeated.

**Conformance guard.** For this fixture the guard's long-form runs wrote 87 ids
per build; the fixed build's and the base build's `ids_window_00.npy` are
byte-identical (sha256
`29c99c3f13824f203515f649bfe9d621d057e5a4da067448d6dcbfdee0975737`), and
their summaries agree key by key except `run_id`. Both builds' summaries carry
the same library-reference offset — first differing id at index 18, 50636
against the reference's 50613, restored end 5.42 against 4.96 — so the offset
is no difference between the two builds.

### librispeech-scarlet-letter-window

The window cut (6.0 s, 96 000 samples). The base session is
`run-1797214879-9117`; the fixed session `run-1797215106-37793`. The committed
`waveform_f32.npy` (sha256
`5b03945edc7711d1630c2443d359578022d4e2e95a85af32ccef5d8eb0118592`) is
asserted byte for byte by both sessions. The candidate generated 25 ids ending
`eos` in each session, and the text hashes are stable on all ten timed rows of
each session: candidate
`4195703107a10d410f9ebeaffed446a93dcab5a405c584e0b60f5dbfb085863d`, baseline
`dac1c07c33044dbd2eddf679c11565eaf2402b6734ba37d250e7a1eb55daac25`.

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797214879-9117` (base) | candidate | 0.384085514, 0.356025763, 0.367246738, 0.361545318, 0.362828863 | 0.356025763 | 0.362828863 | 0.059338 | 0.060471 |
| `run-1797214879-9117` (base) | baseline | 0.368357716, 0.367721294, 0.356201344, 0.388739424, 0.377211188 | 0.356201344 | 0.368357716 | 0.059367 | 0.061393 |
| `run-1797215106-37793` (fixed) | candidate | 0.351526773, 0.335406093, 0.352355148, 0.345080477, 0.353291496 | 0.335406093 | 0.351526773 | 0.055901 | 0.058588 |
| `run-1797215106-37793` (fixed) | baseline | 0.352479623, 0.352894376, 0.353066031, 0.351656448, 0.362221584 | 0.351656448 | 0.352894376 | 0.058609 | 0.058816 |

**Movement.**

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 0.984990533 | 0.996124611 | +0.011134078 (+1.13 %) |
| ratio by minima | 0.999507074 | 0.953789117 | −0.045717957 (−4.57 %) |
| `call_setup` median (s), share | 0.019052748, 0.052770 (5.28 %) | 0.000008466, 0.000024381 (0.0024 %) | −0.019044282 s |
| `call_setup` minimum (s) | 0.016982959 | 0.000008045 | −0.016974914 |
| instrumented total median (s) | 0.361052818 | 0.347240417 | −0.013812401 |
| candidate median (s) | 0.362828863 | 0.351526773 | −0.011302090 (−3.11 %) |
| baseline median (s) | 0.368357716 | 0.352894376 | −0.015463340 (−4.20 %) |

The `call_setup` stage's median fell from 19.053 ms to 8.466 µs and its share
from 5.28 % to 0.0024 %. The candidate arm read 3.11 % faster and the standard
4.20 % faster — a session-level drift both arms share — so the ratio fell 4.57 %
by minima and rose 1.13 % by medians; the two ratio readings move in opposite
directions and both are stated as measured. Recorded as measured, and never a
reason to re-run.

**Conformance guard.** For this fixture the guard's long-form runs wrote 25 ids
per build; the fixed build's and the base build's `ids_window_00.npy` are
byte-identical (sha256
`0b942392b82dd85c02e5d4d03b063532b868e4ae535223cc90b566e6975bf707`), and
their summaries agree key by key except `run_id` — segments, texts and restored
times identical, both `pass: true`.

### The conformance guard

The guard ran the fixed `whisper-conform` first and the base one second, each
run alone on the GPU in the README's conformance container (`--memory=6g
--memory-swap=6g`, `--rm`) with the container's own watchdog sampling at 0.25 s.
Eight runs completed — three long-form runs per build, plus a second base run of
the passage and of the window cut — and each exited 0 with its probe summary
reading `pass: true` and `abort_reason: null`. The runs compared are the fixed
build's `run-1797197611-9` against the base build's `run-1797198044-9` on the
human clip, the fixed `run-1797197884-9` against the base `run-1797198568-9` on
the passage, and the fixed `run-1797197972-9` against the base
`run-1797198742-9` on the window cut.

- **Long-form.** Per fixture the ids and the summaries are equal as each
  fixture's block above states: three `cmp` comparisons, exit 0 each, and no
  summary key differs except `run_id`.

### The bound, checked

The amendment sets, for this stage, the ratio a fixture would carry if the
`call_setup` span's whole measured cost vanished — the engine's median less the
span's median over the standard's median, an upper bound on the gain. Beside
it, per fixture, the ratio the fixed build measured:

| fixture | the amendment's bound (arithmetic on the pre-fix record) | fixed build's ratio by medians / minima | measured less the bound (medians / minima) |
|---|---|---|---|
| human clip | (0.886504994 − 0.024404) / 0.617206693 = 1.396778 | 1.523527412 / 1.506111639 | +0.126749 / +0.109333 |
| synthesized passage | (0.850501237 − 0.019247) / 0.698810793 = 1.189527 | 1.278613346 / 1.211984151 | +0.089086 / +0.022457 |
| six-second window cut | (0.388153987 − 0.020320) / 0.359627596 = 1.022819 | 0.996124611 / 0.953789117 | −0.026695 / −0.069030 |

On the human clip and the passage the measured ratios sit 0.126749 and 0.089086
above the amendment's bounds by medians (0.109333 and 0.022457 by minima): the
ratio rose while the stage's cost fell, and the `detector` span's median rose in
both fixed sessions' breakdown passes. On the window cut the measured ratio
sits 0.026695 below its bound by medians and 0.069030 below by minima; its
fixed session read both arms faster than the base session did (−3.11 % and
−4.20 %). The differences are stated as measured; nothing here assigns them a
cause.

### The quiet window and the co-tenants

All six sessions ran the landed gate, and each of the 66 snapshot rows carries
`agent_sandbox_cpu` beside an empty `co_tenant_cpu_violations`; the 60 timed
rows carry a snapshot of their own with the same property, and every one reads
`co_tenants_quiet: true`. GPU-device-holding tenants other than the arm's own
read 0.00–6.10 % CPU across the sessions; agent sandboxes read 0.00–209.40 %
and are recorded, never gated. Host `MemAvailable` ranged 86.65–97.91 GiB,
above the 40 GiB floor in every session. `gpu_busy_percent` read 100 in every
in-session snapshot except one of the passage's fixed session, which read 96 —
a resident ROCm context holds it at its maximum; recorded, never gated.
Nothing live was stopped, restarted or reconfigured, and no model was unloaded.

**Peaks.** The watchdog inside every timed bracket sampled at 1.0 s — the
`docker stats` fallback, because neither service container's host PID resolves
where the runner ran. All sixty timed calls' `watchdog_peak` cells read zero or
null: not measured, never a small peak. Each service ran under a 12 GiB cgroup
with no swap (`Memory=MemorySwap=12884901888` read back on the running
containers of every session).

### Not measured (tokenizer fix)

- Process RSS and GTT peaks at a finer granularity than the watchdog's 1.0 s
  sample: the zero and null cells above are not measured, never a small peak.
- The baseline arms' generated-token counts: the reply carries segment records
  only.
- The human clip's and the passage's waveform bytes: neither carries a
  committed `waveform_f32.npy`, so no byte-for-byte assertion applies; their
  decoded waveform sha256s are recorded above.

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

## Long-form re-measure (2026-12-14)

The re-measure of the long-form line after both fix stages — the detector
scoring the whole recording in one upload and the tokenizer parsed once per
process — on the three committed voice fixtures. The figures are the
tokenizer stage's fixed sessions: one session per fixture, each against the
standard's own chunked transcription with the voice-activity filter in the
same session, under the measurement spec — ten warm-up calls per arm, five
interleaved timed repetitions, the co-tenant snapshot before every
repetition, the runner's memory watchdog, and one instrumented breakdown
pass per session. The human clip's fixed session ran at 23:38:33Z–
23:39:58Z on 2026-12-13 UTC and the passage's and the window cut's at
02:08:31Z–02:10:10Z and 02:25:31Z–02:26:47Z on 2026-12-14 UTC.
No further device session was run for this section: those sessions already
timed the final engine, both fix stages in it, against a same-session
standard, and a further session would measure the same engine on the same
fixtures again. These figures sit beside the earlier sections' and replace
none of them.

The fixed candidate binary is the release `whisper-rtf`
`751d37875b497e8b589eccf894f5ab92d985e0df89990a79998b367136777c98`, built
from engine commit `3d5bdabaffb881de401d8485a6a1f138d849764b` with `cargo
build --locked --release -p colcheia-whisper --no-default-features --bin
whisper-rtf` (`burn-cubecl` features `[fft,hip,persistence,std]`, autotune
absent). The tokenizer stage's base binary — the detector stage's fixed
build, sources at `6175f4762b7347437177500ad6c6509d37c47ce1` — is
`86c66aac551f796b7c432c3549235c0609b7ed47b81454e2276e532b401f4866`. The
candidate image is
`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`,
its loader-path HIP `7.13.99004-3309c6114a` (`7.13.99004` as the runner
reports the session's userspace); the baseline is CTranslate2 4.8.2
(faster-whisper 1.2.1, torch 2.14.0+rocm10.1.0, HIP `7.16.26385`) in
`ghcr.io/donicrosby/speakeasy:rocm@sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e`.
The two arms ran in different containers on one kernel driver
(`7.3.0-1007-oem`, `amdgpu`) and one GPU (`1002:1586`, `gfx1151`). The
human clip's session ran the runner at `7a3a823a188f4427d14c0bc85a72e550c768f04e`
and the passage's and window cut's at `99be1510828aa4fc2502bfc60ea59d8e994ad1cb`;
the runner script is identical between them. Every session ran the landed
quiet-window gate and nothing else: the runner names agent sandboxes and
does not gate them, and it was unmodified at every session's base.

### librispeech-scarlet-letter

The human fixture (LibriSpeech clip `1221-135767-0000`, 24.85 s, 397 600 samples, 777 detector frames).

Fixed session `run-1797205046-44212` (the stage's base session was
`run-1797204782-7535`). The fixture carries no committed waveform; the decoded
waveform's sha256
`9fafbf7b5b19e4b4b1737db6f1cfa39b7bc1499c9bf150b330a0f988c082fd39` is recorded
in the session and no byte assertion applies. The candidate generated 87 ids
ending `eos` in one window on every repetition; the standard returned 2
segments on every repetition, its token count not measured. The two arms'
segment texts agree exactly on this fixture.

**Times.**

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---:|---:|---:|
| candidate | 0.910977958, 0.923498530, 0.935916590, 0.944318223, 0.946068541 | 0.910977958 | 0.935916590 | 0.036659 | 0.037663 |
| baseline | 0.623005045, 0.604854205, 0.644360845, 0.614308993, 0.609410258 | 0.604854205 | 0.614308993 | 0.024340 | 0.024721 |

The candidate's total is 1.523527412× the baseline's at the median and
1.506111639× at the minima — above the 1.0 line: +52.35 % by medians and
+50.61 % by minima (52.35 % and 50.61 % slower; arithmetic: `(candidate −
baseline) / baseline`). The stage's base build read 1.497408301× by medians
and 1.467997300× by minima in its own session (`run-1797204782-7535`). The
seconds remaining to parity — the candidate's median less the standard's
median — are `0.935916590 − 0.614308993 = +0.321607597` s, **+0.322 s** to
three decimals; by minima, `0.910977958 − 0.604854205 = +0.306123753` s,
**+0.306 s**.

**Breakdown (instrumented pass).** Instrumented total, marked `instrumented:
true`: min 0.913586175 s, median 0.954405865 s (repetitions 0.913586175,
0.926479416, 0.954405865, 0.974063944, 0.979451308), one window. The
uninstrumented candidate median was 0.935916590 s, so the instrumented total
ran 0.018489275 s (1.98 %) above it.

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

The thirteen stages nest: `decode`'s four children sit inside it, so a flat list of shares sums above 1; read the tree, not the flat list.

### kokoro-pride-and-prejudice

The synthesized fixture (21.5423125 s, 344 677 samples, 674 detector frames).

Fixed session `run-1797214067-42655` (the stage's base session was
`run-1797213838-6859`). No committed waveform (`committed_waveform_sha256:
null`); the decoded waveform's sha256
`75759610cc1db2508dd577d47db1eb7536b0a72705d4643238e30c0c8f67dca7` is recorded
in the session. The candidate generated 87 ids ending `eos` in one window on
every repetition; the standard returned 5 segments on every repetition, its
token count not measured. The two arms' segment texts differ; the decoders are
not shared and no token identity is claimed.

**Times.**

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---:|---:|---:|
| candidate | 0.805809103, 0.867069945, 0.857882749, 0.877034804, 0.813788475 | 0.805809103 | 0.857882749 | 0.037406 | 0.039823 |
| baseline | 0.690327757, 0.664867690, 0.667584742, 0.689116271, 0.670947751 | 0.664867690 | 0.670947751 | 0.030863 | 0.031146 |

The candidate's total is 1.278613346× the baseline's at the median and
1.211984151× at the minima — above the 1.0 line: +27.86 % by medians and
+21.20 % by minima (27.86 % and 21.20 % slower; arithmetic: `(candidate −
baseline) / baseline`). The stage's base build read 1.246800570× by medians
and 1.227764200× by minima in its own session (`run-1797213838-6859`). The
seconds remaining to parity — the candidate's median less the standard's
median — are `0.857882749 − 0.670947751 = +0.186934998` s, **+0.187 s** to
three decimals; by minima, `0.805809103 − 0.664867690 = +0.140941413` s,
**+0.141 s**.

**Breakdown (instrumented pass).** Instrumented total, marked `instrumented:
true`: min 0.841544432 s, median 0.860614413 s (repetitions 0.841544432,
0.848383279, 0.860614413, 0.890489345, 0.893771984), one window. The
uninstrumented candidate median was 0.857882749 s, so the instrumented total
ran 0.002731664 s (0.32 %) above it.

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

The thirteen stages nest: `decode`'s four children sit inside it, so a flat list of shares sums above 1; read the tree, not the flat list.

### librispeech-scarlet-letter-window

The window cut (6.0 s, 96 000 samples, 188 detector frames).

Fixed session `run-1797215106-37793` (the stage's base session was
`run-1797214879-9117`). The committed `waveform_f32.npy` (sha256
`5b03945edc7711d1630c2443d359578022d4e2e95a85af32ccef5d8eb0118592`) is
asserted byte for byte by the session. The candidate generated 25 ids ending
`eos` in one window on every repetition; the standard returned 1 segment on
every repetition, its token count not measured. The two arms' segment texts
differ; the decoders are not shared and no token identity is claimed.

**Times.**

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---:|---:|---:|
| candidate | 0.351526773, 0.335406093, 0.352355148, 0.345080477, 0.353291496 | 0.335406093 | 0.351526773 | 0.055901 | 0.058588 |
| baseline | 0.352479623, 0.352894376, 0.353066031, 0.351656448, 0.362221584 | 0.351656448 | 0.352894376 | 0.058609 | 0.058816 |

The candidate's total is 0.996124611× the baseline's at the median and
0.953789117× at the minima — at or below the 1.0 line: −0.39 % by medians and
−4.62 % by minima (0.39 % and 4.62 % faster; arithmetic: `(candidate −
baseline) / baseline`). The stage's base build read 0.984990533× by medians
and 0.999507074× by minima in its own session (`run-1797214879-9117`). The
seconds remaining to parity — the candidate's median less the standard's
median — are `0.351526773 − 0.352894376 = −0.001367603` s, **−0.001 s** to
three decimals (0.001 s ahead of the standard); by minima, `0.335406093 −
0.351656448 = −0.016250355` s, **−0.016 s** (0.016 s ahead).

**Breakdown (instrumented pass).** Instrumented total, marked `instrumented:
true`: min 0.343598477 s, median 0.347240417 s (repetitions 0.343598477,
0.343978706, 0.347240417, 0.347488354, 0.349751119), one window. The
uninstrumented candidate median was 0.351526773 s, so the instrumented total
ran 0.004286356 s (1.22 %) below it.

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

The thirteen stages nest: `decode`'s four children sit inside it, so a flat list of shares sums above 1; read the tree, not the flat list.

### The verdict under the acceptance rule

The acceptance rule judges the long-form path by its same-session ratio to
the standard on each committed voice fixture: it meets the standard's speed
when every ratio is at or below 1.0, and faster than real time (RTF under
1.0) is the floor. All three real-time factors are far under 1.0, so the
floor is met. Of the three ratios:

- **At or below 1.0:** the six-second window cut — 0.996124611 by medians and
  0.953789117 by minima (0.39 % faster by medians, 4.62 % faster by minima).
- **Above 1.0:** the human clip — 1.523527412 by medians and 1.506111639 by
  minima (52.35 % slower by medians, 50.61 % slower by minima), with 0.322 s
  remaining to parity by medians; and the synthesized passage — 1.278613346 by
  medians and 1.211984151 by minima (27.86 % slower by medians, 21.20 % slower
  by minima), with 0.187 s remaining to parity by medians.

Not every committed fixture's ratio is at or below 1.0, so the long-form
path does not meet the standard's speed across the three fixtures: one
fixture is at or below 1.0 and two are above it. The lane ends after this
one re-measure whatever the ratio is; nothing here waits for parity, queues
an item from the beyond-stock list, or decides a gate's token.

### The stock levers and what lies beyond them

The three levers the line has now measured — the autotune, the parse-once
tokenizer and the detector's whole-recording framing — each carry their
measured figure from the record; what remains beyond the stock levers
follows, each entry with the number that sizes it. Every percentage below
is computed from the unrounded figures in one step.

**The autotune (stock lever, measured on the pre-fix build).** In the
2026-12-13 breakdown section, the autotune-on sessions moved the median
ratio from 1.436318 to 1.348612 on the human clip (−0.087706, −6.11 % of
the autotune-off ratio), from 1.217069 to 1.144630 on the passage
(−0.072439, −5.95 %) and from 1.079322 to 0.996942 on the window cut
(−0.082380, −7.63 %), after bounded pre-tunes of 88.0, 55.3 and 14.4 s.
On the final engine with both fixes the autotune-on line is not measured:
every fix-stage session ran autotune off. Its numerics on this line were
never judged, and the pre-tunes ran outside the quiet predicate
(`quiet: false`); adopting autotune on is not decided here and would be a
change to the measured default posture, not a stage of this lane.

**The parse-once tokenizer (measured).** Between the tokenizer stage's base
and fixed breakdown passes, the `call_setup` median fell from 0.018248711 s
(share 0.019363) to 0.000009287 s (0.000010) on the human clip, from
0.016510267 s (share 0.020146) to 0.000008977 s (0.000010) on the passage, and
from 0.019052748 s (share 0.052770) to 0.000008466 s (0.000024) on the window
cut — reductions of 0.018239424, 0.016501290 and 0.019044282 s a call (−99.95
%, −99.95 % and −99.96 %). In the final engine `call_setup` is the prefix and
the length-bound check alone: 8.466–9.287 µs a call at the median across the
three fixtures, 0.000010, 0.000010 and 0.000024 of the instrumented totals
(0.000992, 0.001046 and 0.002408 % of the uninstrumented medians, arithmetic).

**The detector's whole-recording framing (measured).** In the final engine's
three fixed sessions the `detector` span's median is 0.508000643 s (share
0.532269) on the human clip, 0.407756445 s (share 0.473797) on the passage and
0.090064559 s (share 0.259372) on the window cut. Arithmetic over the padded
frame counts (777, 674 and 188 at the 512-sample stride): 0.508000643 / 777 =
0.653797 ms a frame, 0.407756445 / 674 = 0.604980 ms a frame and 0.090064559 /
188 = 0.479067 ms a frame, against 0.434606 / 777 = 0.559338, 0.381433 / 674 =
0.565924 and 0.108359 / 188 = 0.576378 ms a frame in the pre-fix breakdown.
The per-frame device round trip is gone — one upload and one readback per
recording — and the residual cost is the 777, 674 and 188 on-device recurrent
steps themselves. Batching the frames as parallel rows is ruled out because
the rows would share one carried state and change the probabilities; on the
human clip and the passage the span read higher after the fix than in the
pre-fix breakdown while on the window cut it read lower, and nothing here
assigns that difference a cause. Scoring on the processor, as the reference
does, or a hand-written recurrent kernel is beyond the stock levers and is not
measured.

**Beyond the stock levers.** Not built here; each entry carries the number
that sizes it, measured in the final engine's fixed sessions or labelled
arithmetic with its inputs named.

- A kernel written by hand, fusing the decode step. Measured
  `decode_step_device` medians: 0.240890454 s (share 0.252398) of the human
  clip, 0.241317706 s (0.280402) of the passage and 0.065875509 s (0.189712)
  of the window cut. Labelled arithmetic on those medians and the generated
  ids (87, 87 and 25): 2.768856, 2.773767 and 2.635020 ms an id; at the
  record's 132.0 kernel dispatches a forward, 20.976180, 21.013384 and
  19.962275 µs a dispatch. A step fused into a handful of dispatches is the
  hand-written kernel this share sizes.
- An on-device logits filter and selection — a mechanism the pins do not
  carry: the suppression lists, the timestamp rules and the argmax run on the
  host over the read-back logits, with one device-to-host readback and two
  host-to-device uploads a step. Measured `decode_step_host` medians:
  0.022633139 s (share 0.023714) of the human clip, 0.024342959 s (0.028286)
  of the passage and 0.006512680 s (0.018756) of the window cut — 0.260151,
  0.279804 and 0.260507 ms an id (arithmetic over 87, 87 and 25 ids).
- Graph capture and replay, banned on this device. It targets the same launch
  path as the hand-written kernel — 132.0 dispatches a forward, 2.768856 ms an
  id on the human clip by the arithmetic above — and no figure for it on this
  line is measured.
- Batch decoding across windows, a mechanism the line does not carry: every
  window pays the window-independent frontend and encoder again. Measured
  per-window overhead in the final engine: the window cut's frontend
  0.009156876 s plus encoder 0.165777219 s is **0.174934095 s a window**; the
  passage reads 0.009327188 + 0.170714033 = 0.180041221 s; the human clip
  reads 0.009369494 + 0.164178418 = 0.173547912 s, its encoder −0.001598801 s
  (−0.96 %) against the six-second cut and its frontend +0.000212618 s (+2.32
  %). A recording cut into W windows pays that fixed part W times and a pass
  that encodes the windows together pays it once: the fixed cost beyond the
  first window is **(W − 1) × 0.174934095 s** — labelled arithmetic on the
  measured per-window overhead, the multiplication itself not measured.

### The quiet window and the co-tenants

All three fixed sessions ran the landed gate, and each of their 33 snapshot
rows carries `agent_sandbox_cpu` beside an empty `co_tenant_cpu_violations`;
the 30 timed rows carry a snapshot of their own with the same property, and
every one reads `quiet: true` and `co_tenants_quiet: true`. GPU-device-holding
tenants other than the arm's own read 0.00–5.82 % CPU across the three
sessions (the whisper server's container and the speech-service container
included); agent sandboxes read 0.00–207.56 % CPU and are recorded, never
gated. Host `MemAvailable` ranged 86.65–97.91 GiB across the three sessions,
above the 40 GiB floor throughout. `gpu_busy_percent` read 100 in every
snapshot except one of the passage's fixed session, which read 96 — a
resident ROCm context holds it at its maximum; recorded, never gated. The
prelaunch idle pairs read 0/0 before every session. Nothing live was
stopped, restarted or reconfigured, and no model was unloaded.

**Peaks.** The watchdog inside every timed bracket sampled at 1.0 s — the
`docker stats` fallback, because neither service container's host PID
resolves where the runner ran. All thirty timed calls' `watchdog_peak` cells
read RSS 0 B, GTT delta 0 B and system-memory fraction null: not measured,
never a small peak. Each service ran under a 12 GiB cgroup with no swap
(`Memory=MemorySwap=12884901888` read back on the running containers of
every session).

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

## Automation exit proof: long-form measurement from the moved runner (`librispeech-scarlet-letter`, 2026-12-14)

This section is the automation's exit proof: moving the measurement runner, ready probe and baseline server into the `colcheia` skill's `scripts/measure/` directory, outside every repository, and adapting them to take the engine checkout and tooling directory from environment variables left the long-form measurement working end to end. The run used the skill's `scripts/measure/rtf/run_rtf_measurement.py` (sha256 `6581ea91a281d443f3f52c750dd8f2d2ba7390a9f684c9877e86cd31c06d6b49`, matching that directory's `README.md` as-adapted row), after the repository's own copy was removed in `99be1510828aa4fc2502bfc60ea59d8e994ad1cb`. The tooling directory was supplied through `WHISPER_TOOLING_HOST` and mounted read-only at `/tooling` by the runner; the engine checkout root was supplied through `WHISPER_REPO_HOST` (read by the candidate from `/workspace` and mounted into the baseline container); and the crate's README runner invocation was run with `run_rtf_measurement.py --line long-form --fixture librispeech-scarlet-letter`.

### Identity

- **Run id:** `run-1797288197-22665` (2026-12-14 22:43:05 UTC to 22:45:55 UTC), launched from the worktree on the quiet window recorded below.
- **Candidate image:** `ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697` (resolved from `ghcr.io/beecave-homelab/insanely-fast-whisper-rocm:main`).
- **Candidate binary:** kept release `whisper-rtf` (autotune off), sha256 `751d37875b497e8b589eccf894f5ab92d985e0df89990a79998b367136777c98`, built 2026-12-13 21:14:30 UTC with the tokenizer fix.
- **Candidate userspace:** PyTorch `2.10.0+rocm7.13.0a20260513` (`torch.version.hip` `7.13.26183`); loader-path `libamdhip64.so.7.13.99004-3309c6114a` read in a CPU-only container without a device before the session; runtime-reported userspace `7.13.99004`.
- **Baseline image:** `ghcr.io/donicrosby/speakeasy:rocm@sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e` (the baseline's own tag resolved to this digest).
- **Baseline userspace:** CTranslate2 `4.8.2`, faster-whisper `1.2.1`, PyTorch `2.14.0+rocm10.1.0`, HIP `7.16.26385`, checkpoint snapshot `0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`, `vad_filter=true`.
- **Fixture:** `librispeech-scarlet-letter`, 24.85 s (397,600 samples at 16 kHz), waveform file sha256 `9fafbf7b5b19e4b4b1737db6f1cfa39b7bc1499c9bf150b330a0f988c082fd39` (raw float32 payload sha256 `385b7e864d55662632a089328df6cf78b8b1b79607f957187ceb4a9e3c8b40c1`, matching both arms' ready metadata).
- **Detector weights:** sha256 `4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`, mounted read-only.
- **Protocol:** the runner's own, unchanged — 10 warm-ups per arm, 5 interleaved timed repetitions, a co-tenant snapshot before every repetition and before the instrumented breakdown pass, the runner's memory watchdog on every call in both arms, then one untimed instrumented breakdown pass (`kind: "breakdown"` in the raw record and `breakdown` in the summary). The runner ran as landed, with no edited copy.
- **Raw records:** `crates/colcheia-whisper/results/raw/rtf-host/run-1797288197-22665.jsonl` (regenerable, git-ignored) with `long-form-timing-summary.json` beside it.

### Whole-clip times (lower is faster)

| Arm | Repetition | Elapsed (s) | Stop reason | Output segment-text sha256 |
|---|---:|---:|---|---|
| Baseline (CTranslate2) | 1 | 0.618266142 | — | `1db3065dc8bb…` |
| Baseline (CTranslate2) | 2 | 0.602939204 | — | `1db3065dc8bb…` |
| Baseline (CTranslate2) | 3 | 0.608005871 | — | `1db3065dc8bb…` |
| Baseline (CTranslate2) | 4 | 0.605188107 | — | `1db3065dc8bb…` |
| Baseline (CTranslate2) | 5 | 0.615065882 | — | `1db3065dc8bb…` |
| Candidate (`whisper-rtf`) | 1 | 0.931922746 | `eos` | `1db3065dc8bb…` |
| Candidate (`whisper-rtf`) | 2 | 0.908969265 | `eos` | `1db3065dc8bb…` |
| Candidate (`whisper-rtf`) | 3 | 2.312580402 | `eos` | `1db3065dc8bb…` |
| Candidate (`whisper-rtf`) | 4 | 0.903170107 | `eos` | `1db3065dc8bb…` |
| Candidate (`whisper-rtf`) | 5 | 0.966010644 | `eos` | `1db3065dc8bb…` |

| Arm | Minimum (s) | Median (s) | RTF (min) | RTF (median) | Ratio vs baseline (median / min) |
|---|---:|---:|---:|---:|---:|
| Baseline (CTranslate2) | 0.602939204 | 0.608005871 | 0.024263 | 0.024467 | 1.000000 |
| Candidate (`whisper-rtf`) | 0.903170107 | 0.931922746 | 0.036345 | 0.037502 | 1.532753 / 1.497946 |

RTF is elapsed seconds divided by the fixture's 24.85 s duration; the ratio is candidate over baseline in the same session on the same GPU. Candidate repetition 3 took 2.312580402 s while its pre-call snapshot was quiet (zero co-tenant CPU violations, `gpu_busy_percent` 100 % from resident ROCm contexts, `pp_dpm_sclk` 2900 MHz) and its output matched every other repetition; it is kept as measured. Both arms' five timed repetitions produced identical segment text (`1db3065dc8bbc58e713d80187f35d285bf75624372c40728c24e52090886492f`, matching the tokenizer-fix record's human clip above); every candidate repetition generated 87 tokens in 1 window with `stop: ["eos"]`, and the breakdown pass recorded 1 window.

### Instrumented breakdown (untimed pass)

Instrumented total: median 0.940045826 s, minimum 0.928766363 s. The `call_setup` span's median is 0.000009288 s (0.0010 % of the instrumented total), confirming the tokenizer fix remains in place. The dominant stage is the Silero voice-activity detector on the CPU (~51.8 % of the instrumented total), followed by the autoregressive decode loop (~29.2 %), the encoder (~18.1 %) and frontend feature extraction (~1.0 %).

| Stage | Median (s) | Minimum (s) | Share of instrumented total |
|---|---:|---:|---:|
| `call_setup` | 0.000009288 | 0.000009158 | 0.0010 % |
| `decode` | 0.274395964 | 0.269844458 | 29.1896 % |
| `decode_cache` | 0.000298885 | 0.000274288 | 0.0318 % |
| `decode_prefix` | 0.006368457 | 0.005922945 | 0.6775 % |
| `decode_step_device` | 0.242784300 | 0.239136686 | 25.8269 % |
| `decode_step_host` | 0.023112529 | 0.022724438 | 2.4587 % |
| `detector` | 0.486582772 | 0.480284798 | 51.7616 % |
| `encoder` | 0.170442993 | 0.167756639 | 18.1313 % |
| `frontend` | 0.009436752 | 0.009313349 | 1.0039 % |
| `segments` | 0.000058481 | 0.000058140 | 0.0062 % |
| `silence_map` | 0.000011231 | 0.000011181 | 0.0012 % |
| `window_audio` | 0.000230426 | 0.000209756 | 0.0245 % |
| `windowing` | 0.000010610 | 0.000010009 | 0.0011 % |

### Co-tenant snapshots and memory watchdog

Both services ran under the runner's 12 GiB cgroup with no swap. Because the services' host PIDs are not readable from the worker's command container, the runner used its `docker stats` fallback at a 1 s sampling interval; the process tree's resident memory and GTT growth were recorded on every timed call (the breakdown pass ran under the same watchdog, but its peak is not attached to the breakdown record). A 1 s sampler sees nothing inside a call shorter than 1 s: the zero cells on the nine sub-second calls below mean **not measured**, never a small peak. The one call longer than 1 s (candidate repetition 3, 2.313 s) recorded one sample: 599,051,468 bytes (0.558 GiB) resident, 0 bytes GTT delta, and 28.70 % system memory in use — far below the watchdog's 90 % trip line. Host `MemAvailable` stayed between 84.78 GiB and 87.44 GiB across all 11 snapshots, well above the 40 GiB floor.

The session ran the runner's landed quiet-window gate unchanged. All 11 snapshots (10 timed repetitions plus the breakdown pass) were quiet, with zero co-tenant CPU violations. Every other container holding the GPU device is named below by its role: the image-generation container (0.51–0.86 % CPU), the local model server's container (0.15–0.20 % CPU), the embedding server's container (0.24–0.60 % CPU), the speech server's container (0.11–4.54 % CPU), and the local model server's container-orchestration sidecar (0.00–5.84 % CPU). No resident model was unloaded or touched. `gpu_busy_percent` read 100 in every snapshot because of resident ROCm contexts; it is recorded and never gated on, and `pp_dpm_sclk` was 2895–2900 MHz. Agent sandboxes (containers running the worker's own image) held the device by default and were recorded and excluded from the gate: the runner's `agent_sandbox_cpu` field ranged 0.00–201.01 % across snapshots (0.00–206.23 % in `docker stats`).

| Arm / pass | Repetition | Quiet | `MemAvailable` (GiB) | System mem used | `gpu_busy_percent` | Co-tenant violations | Watchdog RSS (bytes) | Watchdog GTT delta (bytes) | Watchdog system mem fraction | Agent sandbox CPU (max %) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Candidate | 1 | `true` | 86.17 | 29.85 % | 100 | 0 | 0 | 0 | not measured | 197.95 |
| Baseline | 1 | `true` | 85.78 | 30.16 % | 100 | 0 | 0 | 0 | not measured | 195.31 |
| Candidate | 2 | `true` | 85.70 | 30.23 % | 100 | 0 | 0 | 0 | not measured | 198.45 |
| Baseline | 2 | `true` | 86.70 | 29.42 % | 100 | 0 | 0 | 0 | not measured | 132.44 |
| Candidate | 3 | `true` | 87.25 | 28.96 % | 100 | 0 | 599051468 | 0 | 0.2870 | 114.78 |
| Baseline | 3 | `true` | 87.44 | 28.81 % | 100 | 0 | 0 | 0 | not measured | 120.99 |
| Candidate | 4 | `true` | 85.97 | 30.01 % | 100 | 0 | 0 | 0 | not measured | 109.88 |
| Baseline | 4 | `true` | 87.00 | 29.18 % | 100 | 0 | 0 | 0 | not measured | 120.92 |
| Candidate | 5 | `true` | 86.43 | 29.63 % | 100 | 0 | 0 | 0 | not measured | 198.73 |
| Baseline | 5 | `true` | 84.78 | 30.98 % | 100 | 0 | 0 | 0 | not measured | 201.01 |
| Candidate (breakdown) | — | `true` | 85.53 | 30.37 % | 100 | 0 | not recorded | not recorded | not recorded | 198.25 |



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

## Dedicated test images

The test images are built from each runtime's official base image, pinned by
registry digest, and run without a network at test time.

The rebuilt benchmark image's final stage runs the decoder on the device: model load
5.0 s, transcribe 0.79 s for the 2 s fixture, one segment, and the probe exits
0. The decoder succeeds because the final stage carries rocBLAS's kernel pack
at `/opt/rocm/.kpack/blas_lib_<gfx>.kpack` beside `/opt/rocm/lib`; without it,
the first GEMM fails with `hipErrorInvalidKernelFile`.

- `CPU offline suite:` exit 0 on image
  `sha256:8a640e23891a4f3e6cb35f85d9a32ac0bde252c3c8bae15f654fd81548c7b7c4` —
  `cargo test -p colcheia-voice-activity --locked --offline` in
  `rust:1.98.1-slim-bookworm`, `--network none`, uid 1000 (`tester`): 46
  passed, 0 failed (43 unit, 3 integration); the crate's test targets were
  rebuilt from a clean state inside the same run.
- `CPU image rework:` image
  `sha256:6ad56e8933b4ec416baaeb6889299145299f0112148e5a78973497f841760c97`
  (1398294100 bytes; the `debian:bookworm-slim` base it carries measures
  113552730 bytes, both measured on the host, 2026-12-17) builds in two stages:
  the `rust:1.98.1-slim-bookworm` build stage compiles the detector crate's
  four test binaries and the `debian:bookworm-slim` final stage carries them
  under `/tests` with the `tester` user. Suite in the final image,
  `COLCHEIA_BACKEND=cpu`, the checkout mounted read-only at `/repo`,
  `--network none`: exit 0, 46 passed, 0 failed (43 unit, 3 integration). The
  toolchain check — `command -v` of `cargo`, `rustc`, `cc`, `gcc`, `g++`,
  `git`, `pip3`, `cmake` and `python3`, each alone — prints nothing. The
  previous image
  `sha256:8a640e23891a4f3e6cb35f85d9a32ac0bde252c3c8bae15f654fd81548c7b7c4`
  was removed from the host after these gates passed.
- `ROCm inventory:` ROCm 10.2.0 (`/opt/rocm/core-10.2/.info/version`), HIP
  `7.17.26434-0000000` (`hipconfig --version`),
  `libamdhip64.so.7.17.26434-0000000` and `libhiprtc.so.7.17.26434-0000000` in
  `/opt/rocm/lib`, both names listed by `ldconfig -p`, `libamd_comgr.so`
  present with no `librocclr.so`, `hipcc` at `/opt/rocm/bin/hipcc`, device
  libraries under `/opt/rocm/lib/llvm/amdgcn/bitcode`, `rustc 1.98.1`, uid
  1000 — image
  `sha256:50b7837c4afdf55d1cb3e7d9c0dfe794c57004fc89aafe0b1f280814be4c9641`,
  read 2026-12-17 with no device and no network.
- `ROCm test image (multi-stage rebuild):`
  `sha256:a03a1994538ab8cf7f4d94aeccb2a9e6643534af0a88fcd34dfc9a602c30557b`,
  5,590,121,043 bytes, final stage on
  `ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18`
  (117,452,701 bytes), both measured on the host on 2026-12-17. The final
  stage carries the ldd-resolved closure of the test binaries, `libamdhip64`,
  `libhiprtc` and `hipconfig`, the HIP headers (94,062,356 bytes), the
  compiler's device libraries in both spellings its loader and its own lookup
  read, its builtin headers, the version file `hipconfig` reads, the `tester`
  user and 19 stripped test binaries (3,768,097,098 bytes); the ROCm subset is
  507,845,647 bytes. The toolchain check `for b in cargo rustc cc gcc g++ git
  pip3 cmake python3; do command -v "$b"; done` prints nothing in a
  `--network none` container from it, `ldd` resolves every library of every
  test binary, `hipconfig -p` prints `/opt/rocm` with nothing on stderr, and
  a device-free `hiprtc` compile of a trivial kernel returns 0.
- `ROCm detector device suite:` 46 passed, 0 failed on `hip` (43 unit,
  `batched_encoder_framing` 1, `device_default` 1, `device_f16` 1) in the
  rebuilt image under `COLCHEIA_BACKEND=hip /opt/tests/run
  colcheia-voice-activity --nocapture`, container `--network none`, 24 GiB
  cap, uid 1000, `/dev/kfd` and `/dev/dri` only, checkout and models
  read-only; the memory watchdog sampled the container's cgroup memory every
  0.25 s (peak 473,473,024 bytes; host GTT peak 12,964,020,224 bytes and VRAM
  peak 307,216,384 bytes, no abort), the quiet window read `gpu_busy_percent`
  0 and 0 five seconds apart, and the co-tenant snapshots before and after
  are unchanged. The previous image
  `sha256:50b7837c4afdf55d1cb3e7d9c0dfe794c57004fc89aafe0b1f280814be4c9641`
  (33,616,462,173 bytes, inspected before the rebuild) was reclaimed when the
  new image took the tag — the image store leaves no dangling object, so no
  separate removal command was needed — and the benchmark image still
  references its layers until its own rebuild.
- `Benchmark stage:` the ROCm image's `bench` target carries the benchmark
  arms' baseline stack in `/opt/bench-venv` — CTranslate2 built from tag
  `v4.8.2` (commit `d44d2d0`) with the official HIP backend for `gfx1151`,
  torch `2.16.0+rocm10.2`, faster-whisper 1.2.1 and numpy 2.5.2 — over the
  tests stage's base
  `sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86`
  (`docker build --target bench -f docker/test-images/rocm.Dockerfile -t
  colcheia-bench-rocm docker/test-images/`, built 2026-12-17 with no device;
  image
  `sha256:eb541f058e27119844403edac9522050d63cf3f883bbe7c6cb3a1c3652b0b557`,
  66.1 GB). Read from the image with no device and no network:

      Bench stack: ctranslate2 4.8.2 (HIP), torch 2.16.0+rocm10.2 (HIP 7.17.26434), faster-whisper 1.2.1, numpy 2.5.2

  Scan of the added layers — the publication rules' form list over the
  stage's own files, the credential-marker, host-path, service-leftover and
  tracking-identifier patterns over its added paths, and credential-marker
  candidates in binary payloads judged by context, in a container with no
  network: no finding beyond the class-exempt stock third-party forms listed
  beside the image ID in `docker/test-images/README.md`.

Benchmark image (the first multi-stage build, since replaced by the rebuilt image the tag `colcheia-bench-rocm` now carries — its decoder proof is the "Rebuilt probe" line below): `sha256:fee1de146ca8c44100adbbce51b6498888a3e1ca170a2aca8beeb183e13347cd` — 38,535,224,001 bytes, beside its final stage's base `ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18` (117,452,701 bytes), both measured on the host on 2026-12-17. The previous single-stage image `sha256:eb541f058e27119844403edac9522050d63cf3f883bbe7c6cb3a1c3652b0b557` (66,070,663,125 bytes) is no longer on the host after the rebuild: `docker images -a` lists no tagged or dangling image of that ID, and the removal step found nothing to remove. The bench build stage extends the test build stage (cmake, python3-venv, the CTranslate2 4.8.2 HIP build for gfx1151, the venv at `/opt/bench-venv` with torch 2.16.0+rocm10.2, faster-whisper 1.2.1 and numpy 2.5.2); the bench final stage extends the test final stage and carries the installed stack only — the venv, the CTranslate2 install tree copied from a staging root the build installed a second time under, the ROCm closure the stack loads (25 shared objects by the test subset's ldd rule, seeded at `libctranslate2.so.4` and the venv's extension modules, plus the GEMM libraries' per-architecture kernel data for gfx1151, which the loader never names) and the python3 interpreter the venv's symlinks resolve to — none of the build tools, the sources, the build tree or the package caches. Toolchain check (`--network none`, as `tester`): `for b in cargo rustc cc gcc g++ git pip3 cmake; do command -v "$b"; done` prints nothing; `python3` present as the venv's interpreter (`/opt/bench-venv/bin/python3 --version` → `Python 3.12.3`). A build from a cold test build stage took 17 min 10 s; the build that produced this image, every earlier stage cached, took 0 min 29 s. Build log: captured in full (output and error streams) and kept with the run's evidence; reproducibility not claimed — a second build from the same tree was not run.
Bench stack (the first build's smoke; the re-run on the rebuilt image is in the build's evidence): (in `sha256:fee1de146ca8c44100adbbce51b6498888a3e1ca170a2aca8beeb183e13347cd`, read with no device and no network, 2026-12-17) ctranslate2 4.8.2 (HIP), torch 2.16.0+rocm10.2 (HIP 7.17.26434), faster-whisper 1.2.1, numpy 2.5.2; every library the CTranslate2 library and its python extension name resolves (24 from `/opt/rocm`), none missing.
Benchmark baseline probe (device, 2026-12-17): in `sha256:fee1de146ca8c44100adbbce51b6498888a3e1ca170a2aca8beeb183e13347cd` the converted model (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`, the models volume mounted read-only) loaded on the device in float16 through the CUDA compatibility name in 1.85 s and the encoder pass ran over two seconds of silence fed as features (every encoder GEMM in rocBLAS's call trace); the decoder's first GEMM — the vocabulary projection, 51872 by 1 by 1280, half in and single out — failed: rocBLAS could not find its kernel for this shape and architecture in the module it loaded and the launch returned `hipErrorInvalidKernelFile` (218; `cuBLAS failed with status CUBLAS_STATUS_INTERNAL_ERROR`). The same probe passes in the full build stage (model load 1.02 s, transcribe 0.48 s, one segment), and the build stage with this final image's `/opt/rocm` substituted fails the same way: the final stage's ROCm subset lacked a piece of the full tree that the kernel selection for this architecture needs, and that piece was not isolated by any of those — not the shared objects the loader names (the ldd closure is complete in both images), not the architecture's rocBLAS or hipBLASLt kernel files (byte-identical in both), not hipBLASLt's `rocisa` or `share/hipblaslt`, not `/opt/rocm/bin`, `.info`, `amdgcn`, `share` or `lib/llvm` taken one at a time, and not the LLVM, clang and MLIR libraries. The image therefore did not run the baseline end to end. The bisect ended at rocBLAS's per-architecture kernel pack: `librocblas.so.5` loads `/opt/rocm/.kpack/blas_lib_<gfx>.kpack` lazily at its first kernel launch, the final stage's subset had dropped that hidden directory, and the final stage stages it now. Container `--network none`, `--device /dev/kfd --device /dev/dri`, groups video and render, a 12 GiB cgroup with no swap, uid 1000, the memory probe as the entry point (0.25 s interval; peaks: process-tree RSS 2.50 GB, GTT delta 2.23 GB). Co-tenants before the run (the GPU-using containers' CPU in `docker stats --no-stream`): the local model server 0.70 %, the image server 0.56 %, the batch whisper server 0.17 %, the transcription server 0.15 %; the GPU 167 MB VRAM, 2,314 MB GTT, 0 % busy, and the same readings after it — the device answered, no fault. The runs carried neither `--cap-drop ALL` nor `--security-opt no-new-privileges`; both entered the README's run contract after them, and no record line claims them for a run.

Rebuilt probe (device): in the rebuilt `colcheia-bench-rocm` image the same converted model in float16 loads in 5.01 s and the encoder-and-decoder pass over the same two seconds of features fed directly takes 0.789 s, one segment, exit 0. Container `--network none`, `--device /dev/kfd --device /dev/dri`, groups 44 and 993 (video and render), a 24 GiB cgroup with no swap, uid 1000, the models volume mounted read-only, the memory probe as the entry point (0.25 s interval; peaks: process-tree RSS 2.47 GB, GTT delta 2.23 GB). Co-tenants before and after (the GPU-using containers' CPU in `docker stats --no-stream`, ten containers): the largest readings were the LLM proxy 38.52 % → 0.17 %, the proxy's database 0.77 % → 0.02 % and cache 0.18 % → 0.17 %, the local model server 0.50 % → 0.71 %, the image server 0.48 % → 0.46 %, the transcription server 0.13 % → 0.11 %, its second container 0.00 % → 0.00 %, the batch whisper server 0.15 % → 0.15 %, the context compressor 0.11 % → 0.12 %; one model-serving container read 0.00 % before and 5.66 % after as it picked up work. The GPU read 335 MB VRAM, 12.79 GB GTT and 0 % busy before and after — the device answered, no fault. The benchmark harness did not run in this image: the harness is not built at this record's tip (no bench target exists). Not run: the stack's audio decoder — faster-whisper 1.2.1's `decode_audio` calls the venv's PyAV with `metadata_errors=`, an argument the unpinned `av` 19.1.0 installed here no longer takes, so the probe fed features directly; the decoder's pin is the baseline stack's to correct. Same contract as the earlier probe.
