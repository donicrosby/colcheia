# Whisper encoder RTF against the CTranslate2 baseline

Encoder-line timing for the conformant Burn encoder (`WhisperEncoder`, F16,
autotune off) against `WhisperModel.encode` from CTranslate2 in a throwaway
container, with a per-stage breakdown. One session, interleaved arms, five
timed repetitions after a ten-call warm-up, `client.sync()` before and after
every timed forward.

## Protocol

- Candidate: `whisper-rtf` from the pinned ROCm image
  (`ghcr.io/beecave-homelab/insanely-fast-whisper-rocm@sha256:f1c38750…b3f697`,
  torch 2.10.0+rocm7.13.0a20260513, HIP 7.13.26183), built `--no-default-features`
  (Burn-CubeCL attention autotuner disabled), behind the documented 12 GiB
  cgroup and the 3 GiB RSS / 6 GiB GTT-delta watchdog. Batch 16 re-runs the
  same binary in a 36 GiB cgroup with a 32 GiB GTT budget; no watchdog abort
  occurred at either batch.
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
LayerNorm is noise at both batches.

Spec §7.4's stem reversal line is 300 ms (1.0 % of 30 s) at batch 1 or 16: the
stem measures 0.305 s at batch 1 and 4.390 s at batch 16, so the line is
crossed at batch 1 by 1.8 % and at batch 16 by a factor of 14.6.

## Co-tenant snapshots per rep

Every timed rep carried the bench-rule snapshot. Values are identical to
recording precision across the five batch-1 reps of both arms and the five
batch-16 reps, so one representative line per batch is given; each rep's own
record is in `results/raw/rtf-host/raw.jsonl`.

| Field | Batch 1 (each rep) | Batch 16 (each rep) |
|---|---|---|
| `docker stats --no-stream`, GPU holders | comfyui 0.43–0.50 % / 1.887 GiB, insanely-fast-whisper-rocm 0.11–0.16 % / 6.572 GiB, lemonade-server 0.01–0.64 % / 175 MiB, speakeasy 0.06–0.16 % / 398 MiB | same containers, same bands |
| co-tenant CPU violations (> 10 %) | none | none |
| `gpu_busy_percent` (recorded, not gated) | 100 | 100 |
| `pp_dpm_sclk` / `freq1_input` | 2882–2900 MHz / 2.88–2.90 GHz | 2884–2897 MHz / 2.88–2.90 GHz |
| `mem_info_gtt_used` | 13 262 794 752 bytes | 9 373 519 872 bytes |
| `mem_info_vram_used` | 259 203 072 bytes | 255 463 424 bytes |
| attributed GTT (DRM fdinfo) | comfyui 3.73 GB, speakeasy 3.50 GB, insanely-fast-whisper-rocm 2.14 GB | same containers |
| resident LLM (`lemonade-server`) GTT | not attributable in the snapshot (its process namespace exposes no DRM fdinfo allocation) | same |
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

## Autotune characterization (no fix attempted)

The knob is `CUBECL_DEBUG_LOG=<path>` at the pin
(`1f933c32852973c052e2eac3ae08eb62235aa725`): `cubecl-runtime`'s
`src/config/env.rs` reads it at `:14` and, for a value that is not
`stdout`/`stderr`/`1`/`true`/`0`/`false`, routes the debug sink to that file
(`:128-140`), while `DebugLevels::DEBUG` sets the compilation and autotune log
levels to `Full` (`:195-200`), so the tuner records each candidate step and
the winner. Two bounded attempts, both under a 12 GiB cgroup, the 3 GiB RSS /
6 GiB GTT watchdog and a hard 600 s wall cap:

- **Cold cache (fresh empty cache directory).** 137 767 log lines, 78 kernel
  compilations in the window. The last compilation begun was
  `burn_cubecl::ops::numeric::fill_device_dtype::FullKernel` — a fill kernel,
  not an attention matmul — and it had not reached its `[END_KERNEL_COMPILATION]`
  marker when the attempt was stopped at 420 s of its 600 s window (the outer
  tool limit, not the cap and not a watchdog abort). GTT delta stayed under
  40 MB and the RSS watchdog never fired (the process-tree RSS read is a
  host-namespace read of a container-scoped PID and returned null, see the
  not-measured list). The GPU sat at `gpu_busy_percent` 100 with `sclk` at
  2900 MHz for the whole window.
- **Warm cache (the cache left by the first attempt, same caps).** The cap
  fired at 608 s with the tuner still working: the log sink held 5 lines
  (most compilations were already cached) while the recorded last tuner
  activity was a lookup of `AttentionKey` — F16 query/key/value, 20 heads,
  head dim 64, queries and keys 2048, batch 1, unknown mask — reported as a
  cache `Miss`. GTT delta stayed at or below 0.11 GB, GPU busy 100, `sclk`
  2900 MHz.

So the suspect operator is the one the warmed run was last seen on, but the
**stall shape is not observed**: the cold attempt is compile-bound and never
reaches a tuner verdict, and the warm attempt's cap fires while the tuner is
still working on the attention family. No completion time and no peak
footprint for an autotune-on forward were obtained, and no tuning change was
made.

## Not measured

- The frontend (audio → mel), §7.4's stage 1: this is an encoder-only window
  that starts at the committed mel input, so the frontend's share of the 30 s
  window — Decision 3's 1 percent reversal line — is out of this breakdown and
  is not this window's to measure.
- Autotune-on RTF or completion time: both bounded attempts hit the 600 s cap.
- The autotune stall's exact operator and shape: see above.
- The process-tree RSS of the candidate during the autotune attempts (the
  probe read a container-namespace PID from the host and returned null).
- The baseline's batch-16 time: `WhisperModel.encode` takes one unbatched
  `(128, 3000)` mel and adds batch size 1 internally; no batch-16 API is
  invoked by the live server either.
- The resident LLM's attributed GTT per rep: its process namespace exposes no
  DRM fdinfo allocation, so only the aggregate system GTT is recorded.
- The bf16 comparison arm the design spec names for M1.4.
- Any numerics comparison in this record: the encoder's numerics are the
  conformance record's (`results/conformance.md`), not re-run here.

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
- The runner and the autotune probe are Python scripts under
  `crates/colcheia-whisper/scripts/`; they are development tooling, not part
  of the crate's shipped dependency set.
