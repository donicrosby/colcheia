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
  torch 2.10.0+rocm7.13.0a20260513, HIP 7.13.26183), built `--no-default-features`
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
