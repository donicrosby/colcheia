# Real-time factor against the CTranslate2 baseline

## What this record is

This record holds the engine's real-time factor (RTF) against a same-session CTranslate2 baseline, as the measurements stand. Five lines are measured: the window line — the encoder-only and decoder-line arms on the committed 30-second mel window at batch 1 and batch 16; the short-window decoder line on the voice fixtures; the long-form line on the voice fixtures — whole-recording transcription with the detector in the loop, autotune off — and its autotuner-on variant; the detector cost profile behind the long-form line; and the served endpoint line — the OpenAI-compatible transcription endpoint over container loopback against a faster-whisper baseline arm on the voice fixtures, both stream modes. The fixtures are the committed 30-second mel window, `librispeech-scarlet-letter` (a human clip, 24.85 s of audio), `kokoro-pride-and-prejudice` (a synthesized passage, 21.542 s) and `librispeech-scarlet-letter-window` (a 6.000 s cut of the human clip). No number stands alone: each is read with its conditions — fixture, mode, batch size, precision, autotune state and which build's session produced it — stated beside every table. RTF is elapsed time over audio length (lower is faster); a ratio is candidate/baseline by medians (parity 1.0, below 1.0 faster than the baseline), always against the baseline measured in the same session.

## Protocol

- The candidate: the engine's `whisper-rtf` binary (`crates/colcheia-whisper/src/bin/rtf.rs`) with its default autotune feature off — the conformance path, the build the committed goldens in `conformance.md` score — and a warm cache: the committed kernel caches for the encoder and decoder are pre-loaded, not cold.
- The baseline: CTranslate2's `WhisperModel.encode` over the `(128, 3000)` f32 feature frames with `compute_type float16`, the same checkpoint on the same device, inside the pinned baseline image the record's sessions ran; `encode` is the baseline call the design names for the encoder-line comparison. The image must ship the runtime's lazily loaded kernel-pack artifact (`libMIOpen.so` calls for the runtime's kernel-pack `fatbin` through its lazy-load path); without it the baseline's GEMM probes fail and no window table can be measured.
- Precision: both arms run the checkpoint's own F16 weights and float16 compute. A bf16 comparison arm the design names is not measured (see Not measured).
- The mel is identical: both arms consume `golden/mel_input_f16.npy`, the committed 30-second F16 mel window, so the frontend cost is excluded from both sides of the window line.
- Each rep runs the two arms in one runner process, the candidate first and the baseline second, behind the runner's documented cgroup and memory watchdog (RSS and GTT-delta budgets; the recorded window runs' budgets stand in the deviations under Not measured).
- 5 measured iterations after a 10-call warm-up, each timed with a host clock around a full device sync; min and median are reported.
- Ratios: candidate/baseline, parity 1.0, below 1.0 faster than the baseline. Every ratio is against the baseline measured in the same session on the same GPU — the two arms are comparable because they share one kernel driver and one device; the sessions' userspace versions stand in the evidence, not here.
- The engine's GPU test path builds with `--no-default-features` (autotune off).
- The quiet window: the long-form runner starts an arm only when `gpu_busy_percent` has read 0 for three consecutive samples at a 1.0 s interval, with no CPU floor (a co-tenant inference server idles above any useful CPU floor between requests). `gpu_busy_percent` is recorded and never gated: a co-tenant inference server holds the counter high while healthy work runs, so it cannot serve as a predicate.
- The pre-tune (autotune on only): the `rtf.rs` binary's `pre-tune` mode runs the tuner across both batches and commits its cache before any measurement, behind its own documented watchdog budgets; the autotune-off sessions do not run this step.
- Kernel caches: a committed cache is keyed by the binary and the device and reused across processes; an attention-tune miss is expected while the attention tuning remains undecided.
- `results/raw/` is ignored; the raw per-rep JSONs live there.

## Results as they stand

The standing numbers per line and fixture, gathered from the current tables; each row's build, mode and autotune state stand in its subsection below. The window line stands on the fused-LayerNorm build, the long-form line on the build with both fixes, the fused-recurrent-cell row on the detector build that followed it, and the autotuner-on rows on the build before the two fixes.

| line | fixture | audio | baseline min / median (s) | candidate min / median (s) | ratio |
|---|---|---|---|---|---|
| window encoder, batch 1 | committed 30-second mel window | 30 s | 0.220894 / 0.221661 | 0.184756 / 0.187274 | 0.844867 |
| window encoder, batch 16 | committed 30-second mel window | 30 s | not measured | 3.388640 / 3.496121 | — |
| window decoder line (444 generated tokens) | committed 30-second mel window | 30 s | 0.946024 / 0.993046 | 1.411127 / 1.428066 | 1.438066 |
| decoder line, 30-second window mode | `librispeech-scarlet-letter` (human clip) | 30 s window | 0.509010 / 0.510763 | 0.419013 / 0.428367 | 0.838681 |
| decoder line, 30-second window mode | `kokoro-pride-and-prejudice` (synthesized passage) | 30 s window | 0.490708 / 0.497329 | 0.410878 / 0.418926 | 0.842352 |
| long-form line, both fixes, autotune off | `librispeech-scarlet-letter` (human clip) | 24.85 s | 0.604854205 / 0.614308993 | 0.910977958 / 0.935916590 | 1.523527412 |
| long-form line, both fixes, autotune off | `kokoro-pride-and-prejudice` (synthesized passage) | 21.542 s | 0.664867690 / 0.670947751 | 0.805809103 / 0.857882749 | 1.278613346 |
| long-form line, both fixes, autotune off | `librispeech-scarlet-letter-window` (cut) | 6.000 s | 0.351656448 / 0.352894376 | 0.335406093 / 0.351526773 | 0.996124611 |
| long-form line, fused recurrent-cell detector | `librispeech-scarlet-letter` (human clip) | 24.85 s | — / 0.609293041 | — / 0.463373669 | 0.760510 |
| long-form line, autotuner on (pre-fix build) | `librispeech-scarlet-letter` (human clip) | 24.85 s | 0.602563878 / 0.606457388 | 0.799612575 / 0.817875543 | 1.348612 |
| long-form line, autotuner on (pre-fix build) | `kokoro-pride-and-prejudice` (synthesized passage) | 21.542 s | 0.657858160 / 0.662091780 | 0.738108698 / 0.757849791 | 1.144630 |
| long-form line, autotuner on (pre-fix build) | `librispeech-scarlet-letter-window` (cut) | 6.000 s | 0.351141203 / 0.354631252 | 0.352913210 / 0.353546758 | 0.996942 |

Ratios are candidate/baseline by medians; the standing long-form rows carry the ratios recorded in the tokenizer fix's movement tables, and every other ratio is computed from the medians beside it. The window line's batch-16 baseline was never measured — the baseline batcher was disabled for that session — so that row carries no ratio. The fused-recurrent-cell row is the post-build re-measure the detector profile's `Measured` paragraphs and their committed long-form timing summary record: only medians exist for it, its ratio is same-session, and against the standing long-form baseline median (0.614308993 s) the candidate reads 0.754.

The human-clip long-form candidate median disagrees between sessions on the same fixture and mode: 0.886504994 s on the pre-fix autotune-off build against 0.935916590 s after both fixes. The later build measured about 0.05 s slower although the pre-fix breakdown attributes 0.434606 s to the detector stage whose per-window re-upload the fix removes, and no recorded session explains the direction; the two fixes' own base arms measure 0.845282270 s and 0.919692682 s on the same fixture and mode, either side of the earlier value. The latest number stands in the table; the standing long-form tables' premise is that their numbers supersede none of the earlier ones.

### Decoder line on the voice fixtures: results

The short-window decoder line (the 30-second window mode) on the voice fixtures, autotune off; no later session re-measures it. The baseline decoder medians are derived by subtraction (see the deviations under Not measured), and RTF divides by the 30-second window, not by the fixture's audio length.

`librispeech-scarlet-letter` (human clip, 24.85 s of audio):

| Arm | total median (s) | total min (s) | encoder median (s) | decoder median (s) | RTF median |
|---|---|---|---|---|---|
| candidate | 0.428367 | 0.419013 | 0.184910 | 0.243464 | 0.014279 |
| baseline (end-to-end, measured) | 0.510763 | 0.509010 | — | — | 0.017025 |

`kokoro-pride-and-prejudice` (synthesized passage, 21.542 s of audio):

| Arm | total median (s) | total min (s) | encoder median (s) | decoder median (s) | RTF median |
|---|---|---|---|---|---|
| candidate | 0.418926 | 0.410878 | 0.188373 | 0.230794 | 0.013964 |
| baseline (end-to-end, measured) | 0.497329 | 0.490708 | — | — | 0.016578 |

### Window encoder and decoder line: results

The window line as it stands: the fused-LayerNorm build, F16, autotune off, on the committed 30-second mel window. A separate traced run behind these tables recorded a median of 2 uploads a generated step over 888 steps — an order-of-magnitude figure from a separate instrumentation session, not the step latency.

Encoder, batch 1 (candidate against the same-session baseline):

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, fused-LayerNorm build | 0.184756 | 0.187274 | 0.006242 | 0.190644, 0.185524, 0.187274, 0.192242, 0.184756 |
| CTranslate2 4.8.2, float16 | 0.220894 | 0.221661 | 0.007389 | 0.223671, 0.220894, 0.221661, 0.222136, 0.221456 |

Encoder, batch 16 (the baseline batcher was disabled for this session; the baseline columns are zeros):

| Arm | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, fused-LayerNorm build | 3.388640 | 3.496121 | 0.116537 | 3.507718, 3.454750, 3.498753, 3.388640, 3.496121 |
| CTranslate2 4.8.2, float16 | not measured | not measured | not measured | — |

The decoder line — the encoder plus the greedy decoder, 444 generated tokens:

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder + greedy decoder, autotune off, F16, fused LayerNorm | 1.411127 | 1.428066 | 0.047602 | 1.434193, 1.436785, 1.411127, 1.428066, 1.422978 |
| CTranslate2 4.8.2, greedy (`beam_size=1`), float16 | 0.946024 | 0.993046 | 0.033102 | 1.070520, 0.993046, 1.079149, 0.992043, 0.946024 |

Its per-stage medians and quantities:

| Quantity | Value |
|---|---|
| Encoder median | 0.187208 s (min 0.176673) |
| Decoder median (444 generated tokens) | 1.240857 s (min 1.234453) |
| Per-step mean (decoder median / 444) | 2.795 ms |
| Tokens per second (444 / decoder median) | 357.82 |
| End-to-end median | 1.428066 s |
| RTF, end to end (median / 30) | 0.047602 |

### Long-form line on the voice fixtures: results

The long-form line as it stands at the two fixes — the whole-recording detector upload and the once-per-process tokenizer are in; autotune off, one session per fixture. Ratios by medians — the record's acceptance figures: 1.523527412 on the human clip, 1.278613346 on the synthesized passage and 0.996124611 on the window cut. The stage medians are instrumented host-clock brackets (see the deviations under Not measured); read across the fixtures, the frontend (0.009157–0.009369 s) and encoder (0.164178–0.170714 s) medians are near-constant in the window length, so both are per-window costs independent of the recording's length.

`librispeech-scarlet-letter` (human clip, 24.85 s of audio):

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---:|---:|---:|
| candidate | 0.910977958, 0.923498530, 0.935916590, 0.944318223, 0.946068541 | 0.910977958 | 0.935916590 | 0.036659 | 0.037663 |
| baseline | 0.623005045, 0.604854205, 0.644360845, 0.614308993, 0.609410258 | 0.604854205 | 0.614308993 | 0.024340 | 0.024721 |

Its stage medians:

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

`kokoro-pride-and-prejudice` (synthesized passage, 21.542 s of audio):

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---:|---:|---:|
| candidate | 0.805809103, 0.867069945, 0.857882749, 0.877034804, 0.813788475 | 0.805809103 | 0.857882749 | 0.037406 | 0.039823 |
| baseline | 0.690327757, 0.664867690, 0.667584742, 0.689116271, 0.670947751 | 0.664867690 | 0.670947751 | 0.030863 | 0.031146 |

Its stage medians:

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

`librispeech-scarlet-letter-window` (6.000 s cut of the human clip):

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---:|---:|---:|
| candidate | 0.351526773, 0.335406093, 0.352355148, 0.345080477, 0.353291496 | 0.335406093 | 0.351526773 | 0.055901 | 0.058588 |
| baseline | 0.352479623, 0.352894376, 0.353066031, 0.351656448, 0.362221584 | 0.351656448 | 0.352894376 | 0.058609 | 0.058816 |

Its stage medians:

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

### Long-form line with the autotuner on: results

The autotuner-on long-form session, on the build before the two fixes. The first three tables are its autotune-off before-arm — superseded as current by the standing long-form tables above and by the fix sections under Levers; the last three are the autotuner-on arms, the only autotune-on long-form numbers on record. The engine's conformance path is autotune off, and the on line is not re-measured on the final engine (see Not measured).

Autotune off, `librispeech-scarlet-letter` (human clip):

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.863622866, 0.891647340, 0.929427542, 0.881856962, 0.886504994 | 0.863622866 | 0.886504994 | 0.034753 | 0.035674 |
| baseline | 0.610667033, 0.626207082, 0.617206693, 0.609541855, 0.621487567 | 0.609541855 | 0.617206693 | 0.024529 | 0.024837 |

Autotune off, `kokoro-pride-and-prejudice` (synthesized passage):

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.850501237, 0.858805852, 0.871943662, 0.819118840, 0.847674805 | 0.819118840 | 0.850501237 | 0.038024 | 0.039480 |
| baseline | 0.690563598, 0.703864965, 0.706559040, 0.698810793, 0.683137890 | 0.683137890 | 0.698810793 | 0.031711 | 0.032439 |

Autotune off, `librispeech-scarlet-letter-window` (6.000 s cut):

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.391249714, 0.387764855, 0.388153987, 0.387621056, 0.408323737 | 0.387621056 | 0.388153987 | 0.064604 | 0.064692 |
| baseline | 0.376965139, 0.355911186, 0.377019462, 0.358773933, 0.359627596 | 0.355911186 | 0.359627596 | 0.059319 | 0.059938 |

Autotuner on, `librispeech-scarlet-letter` (human clip). This session's pre-tune ran outside the quiet predicate (`quiet: false`): its second sample recorded a GPU-holding co-tenant at 15.05 % CPU, so the kernels were selected under processor contention; the difference from a quiet-window selection is not measured. Timed line run id `run-1797143756-4623`:

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.830842841, 0.799612575, 0.817553333, 0.817875543, 1.357174535 | 0.799612575 | 0.817875543 | 0.032178 | 0.032912 |
| baseline | 0.604307453, 0.602563878, 5.129673853, 0.606457388, 0.607660064 | 0.602563878 | 0.606457388 | 0.024248 | 0.024405 |

Autotuner on, `kokoro-pride-and-prejudice` (synthesized passage):

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.738108698, 0.757849791, 0.758777996, 0.743958929, 0.780066032 | 0.738108698 | 0.757849791 | 0.034263 | 0.035180 |
| baseline | 0.662091780, 0.670424599, 0.657858160, 0.661013552, 0.678112481 | 0.657858160 | 0.662091780 | 0.030538 | 0.030734 |

Autotuner on, `librispeech-scarlet-letter-window` (6.000 s cut) — ratio by medians 0.996942, against the off arm's 1.079322:

| arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|
| candidate | 0.359041755, 0.352913210, 0.353546758, 0.352943075, 0.354584263 | 0.352913210 | 0.353546758 | 0.058819 | 0.058924 |
| baseline | 0.370665004, 0.352774972, 0.360996423, 0.354631252, 0.351141203 | 0.351141203 | 0.354631252 | 0.058524 | 0.059105 |

### Cache slot: reset against a fresh allocation

`whisper-rtf slot-decode` times the `CacheStart` → `CacheReady` span of the
served timestamped decode's KV-cache preparation: one arm prepares a fresh
`KVCache::allocate` per decode, the other prepares the startup slot reset by
`KVCache::reset`. The span sits between `client.sync()` brackets on the
decoder line's own clock, so it covers only the allocation or the reset
refill, never the decode steps. One warm-up, then five timed repetitions per
arm; min and median over the five.

| arm | min (ms) | median (ms) |
|---|---|---|
| fresh allocation | 0.0711 | 0.0754 |
| reset slot | 0.2029 | 0.2152 |

Ratio reset/fresh: 2.86× by minima, 2.85× by medians — the reset refill costs
about three times the fresh allocation and stays sub-millisecond at this
window, so a request served on the slot pays no cache preparation above a
fraction of a decode step (the decoder line above runs 2.795 ms a step).

Conditions: whisper-large-v3-turbo, batch 1, f16 decode, autotune off, the
decoder line's 3000-frame mel window, the greedy decode of the golden mel
fixture (8 tokens to EOT).
### The served endpoint line on the voice fixtures: results

This section's table names, per fixture and stream mode, both arms' stack, the figures the protocol fixes, and what remains to parity. The endpoint arm is this repository's audio server built at the tree that carries this section (release profile; autotune on by build, see Deviations), running in the pinned candidate image against the HIP 7.13 userspace, checkpoint whisper-large-v3-turbo, the checkpoint's own f32 weights; the server binds a loopback address inside its container and the client posts from the same container over that loopback. The server's one structured log line per request supplies the engine composition wall. Both stream modes are sent as form fields; the handler answers complete — no SSE exists yet — so the two modes measure the same code path, and first-delta latency is not measured (on these single-window fixtures the first delta would be the only delta, the whole composition's latency; multi-window first-delta latency is not measured). The baseline arm is faster-whisper 1.2.1 on CTranslate2 4.8.2 with torch 2.16.0+rocm10.2, the local float16 conversion of the same checkpoint, beam 1, language fixed to English, VAD filter off, no previous-text conditioning, resident across the session. One session; the arms interleaved per request on the same GPU; concurrency 1; ten warm-ups and five repetitions per cell; min and median; the memory watchdog at its 0.25 s sample interval is the entrypoint; a co-tenant snapshot stands before and after every repetition, `gpu_busy_percent` recorded, never gated. The cell figures pair the served composition wall with the client bytes: endpoint overhead (last byte minus composition wall) is derived per cell, and endpoint RTF is the client last byte over the served decoded seconds.

| fixture | stream mode | composition wall min / median (ms) | first byte min / median (s) | last byte min / median (s) | overhead median (ms) | endpoint RTF min / median |
|---|---|---|---|---|---|---|
| `librispeech-scarlet-letter` (24.85 s) | `stream=false` | 468 / 482 | 0.469472772 / 0.483901396 | 0.469501476 / 0.483928427 | 1.93 | 0.018893420 / 0.019473981 |
| `librispeech-scarlet-letter` (24.85 s) | `stream=true` | 474 / 495 | 0.476094598 / 0.496493058 | 0.476123814 / 0.496520319 | 1.60 | 0.019159912 / 0.019980697 |
| `kokoro-pride-and-prejudice` (21.5423125 s) | `stream=false` | 493 / 565 | 0.495101168 / 0.566852400 | 0.495125233 / 0.566883228 | 2.01 | 0.022983848 / 0.026314873 |
| `kokoro-pride-and-prejudice` (21.5423125 s) | `stream=true` | 475 / 560 | 0.477143023 / 0.562255780 | 0.477172048 / 0.562282751 | 2.17 | 0.022150456 / 0.026101318 |

| fixture | baseline wall min / median (s) | baseline RTF min / median | same-session ratio (endpoint RTF median / baseline RTF median) | what remains to parity |
|---|---|---|---|---|
| `librispeech-scarlet-letter` | 0.456876633 / 0.458078220 | 0.018385378 / 0.018433731 | 1.056431862 | engine composition, ~1.06× |
| `kokoro-pride-and-prejudice` | 0.469505046 / 0.472102860 | 0.021794552 / 0.021915143 | 1.200762114 | engine composition, ~1.20× |

Serving overhead is 1.5–2.2 ms per request — loopback transport plus response encoding around an engine the server reports at 468–565 ms on these fixtures. The gap to the baseline is the engine's composition, not the serving layer; first-byte and last-byte min/median are separated by under 40 µs because the response is answered complete.

## Levers and their measured effect

A lever is a change to the candidate measured against the baseline in its own same-session arms; each paragraph names what the lever changes and the ratio it measured, and its tables follow. Ratios are candidate/baseline by medians, computed from the tables' medians where no ratio is recorded. The window line's progression starts from the base build (batch-1 encoder ratio 2.839541); its standing tables are in Results as they stand.

**Stem as unfold + GEMM.** The window encoder's convolutional stem runs as an unfold + GEMM instead of the stock convolution path. The batch-1 encoder ratio moves 2.839541 → 1.454643 (candidate median 0.622206 → 0.326819 s); at batch 16 the candidate median falls from 9.368637 s to 5.813290 s, with no baseline to ratio against. Its instrumented breakdown leaves the block loop dominant (96.31 % of the batch-1 forward).

**Direct-launch attention.** The window line's attention dispatches its kernels directly. The batch-1 encoder ratio is 0.880385 (candidate median 0.193455 s) — the first window measurement with the candidate ahead of the baseline; the decoder line measures 2.186718 (2.066444 s against 0.944998 s), 4.221 ms per decode step (236.90 tokens/s). Batch 16: candidate median 3.511140 s, no baseline. Its breakdown tables are the latest instrumented window breakdown on record.

**Fused LayerNorm.** The encoder's layer normalisations run as fused kernels. The batch-1 encoder ratio is 0.844867 (0.187274 s against 0.221661 s), the decoder line 1.438066 (1.428066 s against 0.993046 s) at 2.795 ms per decode step (357.82 tokens/s); batch 16 candidate median 3.496121 s, no baseline. These are the window line's standing tables.

**Whole-recording detector upload.** The detector's `score_recording` uploaded the recording per scored window; the fix uploads it once for the whole recording. On the long-form line, base against fixed: the window cut improves (ratio by medians 1.055071043 → 1.033185048, candidate −4.74 %), while the human clip and the synthesized passage measure slower (1.388991598 → 1.509035053, +8.64 %; 1.167558903 → 1.237113030, +5.96 %), their detector stages +22.51 % and +10.78 % against the window cut's −12.83 %. All three fixed ratios lie outside the predicted movement bounds the tables carry.

**Once-per-process tokenizer.** The tokenizer is constructed once per process instead of per call; the `call_setup` medians fall by 0.016501290–0.019044282 s on all three fixtures. Candidate ratios move +1.74 % (human clip, 1.497408301 → 1.523527412), +2.55 % (passage, 1.246800570 → 1.278613346) and +1.13 % (window cut, 0.984990533 → 0.996124611) — inside the predicted bounds. The fixed arms are the standing long-form line's sessions.

**Autotune on.** CubeCL's autotuner selects the long-form session's kernels at run time. On the build before the two fixes the ratios by medians move -0.087706 (-6.11 %) on the human clip, -0.072440 (-5.95 %) on the passage and -0.082380 (-7.63 %) on the window cut, which reaches parity at 0.996942 from 1.079322. The engine's conformance path is autotune off, and the on line is not re-measured on the final engine (see Not measured); its tables stand in Results as they stand.

**Fused recurrent cell with the batched convolutional stack and head (detector).** The profile priced the detector's lever options, and the decision took the batched convolutional stack and head over the whole recording beyond the stock levers on its recorded go — the highest-ranked option by predicted wall-time and GPU-busy reduction, zero net copied bytes, no arithmetic rewrite, no numerics re-validation. The build's re-measure records the fused recurrent cell launching once per layer per frame, detector medians 22.974 / 19.897 / 5.879 ms against the profile build's recurrence stage medians 137.471 / 117.128 / 32.530 ms, and the human-clip long-form ratio 0.754 against the record's baseline median — candidate median 0.463373669 s beside its same-session baseline arm's 0.609293041 s. The profile section below carries the pricing, the cost model and the per-fixture measurements.

### Encoder line on the 30-second window, batch 1 (base build): results

The progression's starting point: the base build, F16, autotune off, batch 1.

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16 | 0.614467 | 0.622206 | 0.020740 | 0.614467, 0.645510, 0.624900, 0.614920, 0.622206 |
| CTranslate2 4.8.2, float16 | 0.217995 | 0.219122 | 0.007304 | 0.217995, 0.218594, 0.221511, 0.219870, 0.219122 |

### Encoder line on the 30-second window, batch 16 (base build): results

The same build at batch 16; the baseline batcher was disabled for this session, so no batch-16 encoder baseline exists on record.

| Arm | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16 | 9.355627 | 9.368637 | 0.312288 | 9.421838, 9.393895, 9.355627, 9.356709, 9.368637 |
| CTranslate2 4.8.2, float16 | not measured | not measured | not measured | — |

### Encoder line with the unfold + GEMM stem: results

The stem lever's arms. Batch 1:

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, stem as unfold + GEMM | 0.321252 | 0.326819 | 0.010894 | 0.326819, 0.321252, 0.330165, 0.326650, 0.339177 |
| CTranslate2 4.8.2, float16 | 0.220058 | 0.224673 | 0.007489 | 0.222989, 0.224673, 0.220058, 0.229845, 0.228603 |

Batch 16 (no baseline):

| Arm | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, stem as unfold + GEMM | 5.780469 | 5.813290 | 0.193776 | 5.986649, 5.806873, 5.813290, 5.780469, 5.842234 |
| CTranslate2 4.8.2, float16 | not measured | not measured | not measured | — |

Its instrumented breakdown, batch 1 (sync-bracketed; see the deviations under Not measured):

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total | Share of the 30 s window |
|---|---:|---:|---:|---:|
| full forward (sync overhead included) | 0.342652 | 0.348891 | 100.00 % | 1.163 % |
| stem + positional embedding | 0.011070 | 0.011649 | 3.34 % | 0.039 % |
| block loop (32 blocks) | 0.330614 | 0.336018 | 96.31 % | 1.120 % |
| final layer norm | 0.000357 | 0.000380 | 0.11 % | 0.001 % |
| block 0 attention | 0.008695 | 0.008992 | 81.4 % of the sampled block | — |
| block 0 MLP | 0.002040 | 0.002052 | 18.6 % of the sampled block | — |

Batch 16:

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total | Share of the 30 s window |
|---|---:|---:|---:|---:|
| full forward (sync overhead included) | 5.819770 | 7.427062 | 100.00 % | 24.76 % |
| stem + positional embedding | 0.285876 | 0.293782 | 3.96 % | 0.979 % |
| block loop (32 blocks) | 5.508982 | 7.124782 | 95.93 % | 23.75 % |
| final layer norm | 0.009845 | 0.010186 | 0.14 % | 0.034 % |
| block 0 attention | 0.135721 | 0.156239 | 80.4 % of the sampled block | — |
| block 0 MLP | 0.036426 | 0.038201 | 19.6 % of the sampled block | — |

### Decoder line on the 30-second window (base build): results

The base build's decoder line:

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder + greedy decoder, autotune off, F16 | 5.822075 | 5.993635 | 0.199788 | 6.726099, 6.430426, 5.993635, 5.822075, 5.827483 |
| CTranslate2 4.8.2, greedy (`beam_size=1`), float16 | 1.101261 | 1.136068 | 0.037869 | 1.146911, 1.102800, 1.210176, 1.136068, 1.101261 |

Its per-stage medians and quantities; the encoder median here (0.342473 s) is a same-session re-measure, 1.048× the encoder line's recorded 0.326819 s (see the deviations under Not measured):

| Quantity | Value |
|---|---|
| Encoder median | 0.342473 s (min 0.336733) |
| Decoder median (444 generated tokens) | 5.655289 s (min 5.455924) |
| Per-step mean (decoder median / 444) | 12.737 ms |
| Tokens per second (444 / decoder median) | 78.51 |
| End-to-end median | 5.993635 s |
| RTF, end to end (median / 30) | 0.199788 |

### Instrumented window breakdown (base build): results

The base build's instrumented window breakdown — the before-arm of the breakdown progression. Batch 1:

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total | Share of the 30 s window |
|---|---:|---:|---:|---:|
| full forward (sync overhead included) | 0.625728 | 0.625925 | 100.00 % | 2.086 % |
| stem + positional embedding | 0.304234 | 0.305493 | 48.80 % | 1.018 % |
| block loop (32 blocks) | 0.319151 | 0.319931 | 51.11 % | 1.066 % |
| final layer norm | 0.000331 | 0.000359 | 0.06 % | 0.001 % |
| block 0 attention | 0.008525 | 0.008801 | 82.0 % of the sampled block | — |
| block 0 MLP | 0.001908 | 0.001934 | 18.0 % of the sampled block | — |

Batch 16:

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total | Share of the 30 s window |
|---|---:|---:|---:|---:|
| full forward (sync overhead included) | 9.368479 | 9.374683 | 100.00 % | 31.25 % |
| stem + positional embedding | 4.377153 | 4.389749 | 46.83 % | 14.63 % |
| block loop (32 blocks) | 4.973013 | 4.988264 | 53.21 % | 16.63 % |
| final layer norm | 0.008712 | 0.008856 | 0.09 % | 0.030 % |
| block 0 attention | 0.122054 | 0.122374 | 78.3 % of the sampled block | — |
| block 0 MLP | 0.033765 | 0.033943 | 21.7 % of the sampled block | — |

### Window line with direct-launch attention: results

The attention lever's arms on the window line. Its two breakdown tables are the latest instrumented window breakdown on record — the fused-LayerNorm build has none. Encoder, batch 1:

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, direct-launch attention | 0.178863 | 0.193455 | 0.006449 | 0.178863, 0.193455, 0.196272, 0.194593, 0.185631 |
| CTranslate2 4.8.2, float16 | 0.214973 | 0.219739 | 0.007325 | 0.214973, 0.219219, 0.222233, 0.222158, 0.219739 |

Encoder, batch 16 (no baseline):

| Arm | Min (s) | Median (s) | RTF (median) | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder, autotune off, F16, direct-launch attention | 3.435734 | 3.511140 | 0.117038 | 3.511140, 3.544787, 3.521885, 3.493665, 3.435734 |
| CTranslate2 4.8.2, float16 | not measured | not measured | not measured | — |

Breakdown, batch 1:

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total |
|---|---:|---:|---:|
| full forward (sync overhead included) | 0.199654 | 0.200767 | 100.00 % |
| stem + positional embedding | 0.012670 | 0.013391 | 6.67 % |
| block loop (32 blocks) | 0.185585 | 0.186714 | 93.00 % |
| final layer norm | 0.000299 | 0.000338 | 0.17 % |
| block 0 attention | 0.003840 | 0.003939 | 68.0 % of the sampled block |
| block 0 MLP | 0.001819 | 0.001850 | 32.0 % of the sampled block |

Breakdown, batch 16:

| Instrumented segment | Min (s) | Median (s) | Share of instrumented total |
|---|---:|---:|---:|
| full forward (sync overhead included) | 3.367059 | 3.375845 | 100.00 % |
| stem + positional embedding | 0.232329 | 0.237317 | 7.03 % |
| block loop (32 blocks) | 3.120921 | 3.127049 | 92.63 % |
| final layer norm | 0.008806 | 0.008853 | 0.26 % |
| block 0 attention | 0.061666 | 0.062185 | 64.5 % of the sampled block |
| block 0 MLP | 0.033733 | 0.034153 | 35.5 % of the sampled block |

The decoder line:

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder + greedy decoder, autotune off, F16, direct-launch attention | 2.025579 | 2.066444 | 0.068881 | 2.169523, 2.029550, 2.025579, 2.066444, 2.145778 |
| CTranslate2 4.8.2, greedy (`beam_size=1`), float16 | 0.754466 | 0.944998 | 0.031500 | 0.812420, 0.944998, 0.949645, 0.754466, 0.962064 |

Its per-stage medians and quantities:

| Quantity | Value |
|---|---|
| Encoder median | 0.191757 s (min 0.182638) |
| Decoder median (444 generated tokens) | 1.874240 s (min 1.833821) |
| Per-step mean (decoder median / 444) | 4.221 ms |
| Tokens per second (444 / decoder median) | 236.90 |
| End-to-end median | 2.066444 s |
| RTF, end to end (median / 30) | 0.068881 |

### Whole-recording detector upload: base-vs-fixed results

The detector lever's record on the long-form line: `base` is the build before the fix, `fixed` the build with the whole-recording upload; both arms autotune off, one session per fixture, 5 timed iterations after one warm-up. The movement tables give the ratio and stage movements; the bound table checks the fix's predicted movement bounds (arithmetic on the recorded pre-fix medians and shares).

`librispeech-scarlet-letter` (human clip) — arms:

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797188329-7858` (base) | candidate | 0.845282270, 2.916838706, 0.823877783, 0.828208643, 0.896066213 | 0.823877783 | 0.845282270 | 0.033154 | 0.034015 |
| `run-1797188329-7858` (base) | baseline | 0.614696576, 0.605749058, 0.600993311, 0.608558231, 0.695580321 | 0.600993311 | 0.608558231 | 0.024185 | 0.024489 |
| `run-1797188600-44200` (fixed) | candidate | 0.913911568, 0.912136157, 0.910070974, 0.892028942, 0.903227865 | 0.892028942 | 0.910070974 | 0.035897 | 0.036623 |
| `run-1797188600-44200` (fixed) | baseline | 0.606352407, 0.605248232, 0.595107398, 0.603081401, 0.600035248 | 0.595107398 | 0.603081401 | 0.023948 | 0.024269 |

Movement:

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.388991598 | 1.509035053 | ×1.086425 (+8.64 %) |
| ratio by minima | 1.370860154 | 1.498937746 | ×1.093429 (+9.34 %) |
| `detector` median (s), share | 0.385681663, 0.468785 | 0.472479682, 0.507860 | ×1.225051 (+22.51 %) |
| `detector` minimum (s) | 0.381324130 | 0.468248503 | ×1.227954 (+22.80 %) |
| instrumented total median (s) | 0.822726517 | 0.930334667 | ×1.130795 (+13.08 %) |
| candidate median (s) | 0.845282270 | 0.910070974 | ×1.076647 (+7.66 %) |
| baseline median (s) | 0.608558231 | 0.603081401 | ×0.991000 (−0.90 %) |

`kokoro-pride-and-prejudice` (synthesized passage) — arms:

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797189394-12941` (base) | candidate | 0.776222748, 0.780324173, 0.773835179, 0.823196783, 0.765005602 | 0.765005602 | 0.776222748 | 0.035512 | 0.036032 |
| `run-1797189394-12941` (base) | baseline | 0.664825343, 0.659802546, 0.667803022, 0.663987634, 0.668891201 | 0.659802546 | 0.664825343 | 0.030628 | 0.030861 |
| `run-1797189664-48062` (fixed) | candidate | 0.811897555, 0.834491401, 0.835572451, 0.814741696, 0.823948018 | 0.811897555 | 0.823948018 | 0.037689 | 0.038248 |
| `run-1797189664-48062` (fixed) | baseline | 0.666024848, 0.658407867, 0.668126759, 0.665367833, 0.672212223 | 0.658407867 | 0.666024848 | 0.030563 | 0.030917 |

Movement:

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.167558903 | 1.237113030 | ×1.059572 (+5.96 %) |
| ratio by minima | 1.159446272 | 1.233122500 | ×1.063544 (+6.35 %) |
| `detector` median (s), share | 0.340003458, 0.436238 | 0.376661512, 0.457878 | ×1.107817 (+10.78 %) |
| `detector` minimum (s) | 0.338491211 | 0.369723759 | ×1.092270 (+9.23 %) |
| instrumented total median (s) | 0.779398449 | 0.822623975 | ×1.055460 (+5.55 %) |
| candidate median (s) | 0.776222748 | 0.823948018 | ×1.061484 (+6.15 %) |
| baseline median (s) | 0.664825343 | 0.666024848 | ×1.001804 (+0.18 %) |

`librispeech-scarlet-letter-window` (6.000 s cut) — arms:

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797190376-18031` (base) | candidate | 0.372284444, 0.387830068, 0.390930328, 0.384440242, 0.374248514 | 0.372284444 | 0.384440242 | 0.062047 | 0.064073 |
| `run-1797190376-18031` (base) | baseline | 0.380583240, 0.359018853, 0.385201348, 0.357800276, 0.364373797 | 0.357800276 | 0.364373797 | 0.059633 | 0.060729 |
| `run-1797190844-74592` (fixed) | candidate | 0.366236436, 0.354045498, 0.371291381, 0.375248742, 0.354645363 | 0.354045498 | 0.366236436 | 0.059008 | 0.061039 |
| `run-1797190844-74592` (fixed) | baseline | 0.346510740, 0.359110721, 0.376339660, 0.352069240, 0.354473225 | 0.346510740 | 0.354473225 | 0.057752 | 0.059079 |

Movement:

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.055071043 | 1.033185048 | ×0.979256 (−2.07 %) |
| ratio by minima | 1.040481154 | 1.021744659 | ×0.981992 (−1.80 %) |
| `detector` median (s), share | 0.108237462, 0.277975 | 0.094353429, 0.255791 | ×0.871726 (−12.83 %) |
| `detector` minimum (s) | 0.102830544 | 0.086972803 | ×0.845788 (−15.42 %) |
| instrumented total median (s) | 0.389378958 | 0.368868633 | ×0.947326 (−5.27 %) |
| candidate median (s) | 0.384440242 | 0.366236436 | ×0.952649 (−4.74 %) |
| baseline median (s) | 0.364373797 | 0.354473225 | ×0.972829 (−2.72 %) |

Bounds:

| fixture | the amendment's bound (arithmetic on the pre-fix record) | fixed build's ratio by medians / minima | measured less the bound |
|---|---|---|---|
| human clip | (0.886504994 − 0.434606) / 0.617206693 = 0.732168 | 1.509035053 / 1.498937746 | +0.776867 |
| synthesized passage | (0.850501237 − 0.381433) / 0.698810793 = 0.671238 | 1.237113030 / 1.233122500 | +0.565875 |
| six-second window cut | (0.388153987 − 0.108359) / 0.359627596 = 0.778013 | 1.033185048 / 1.021744659 | +0.255172 |

### Once-per-process tokenizer: base-vs-fixed results

The tokenizer lever's record: `base` is the detector-fix build, `fixed` the build with the tokenizer constructed once per process. The fixed arms are the standing long-form line's sessions — their medians are the standing tables' numbers.

`librispeech-scarlet-letter` (human clip) — arms:

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797204782-7535` (base) | candidate | 0.889016066, 0.917948911, 0.919692682, 0.954792042, 0.960877519 | 0.889016066 | 0.919692682 | 0.035775 | 0.037010 |
| `run-1797204782-7535` (base) | baseline | 0.605597889, 0.614189651, 0.619132048, 0.610965716, 0.615175129 | 0.605597889 | 0.614189651 | 0.024370 | 0.024716 |
| `run-1797205046-44212` (fixed) | candidate | 0.910977958, 0.923498530, 0.935916590, 0.944318223, 0.946068541 | 0.910977958 | 0.935916590 | 0.036659 | 0.037663 |
| `run-1797205046-44212` (fixed) | baseline | 0.623005045, 0.604854205, 0.644360845, 0.614308993, 0.609410258 | 0.604854205 | 0.614308993 | 0.024340 | 0.024721 |

Movement:

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.497408301 | 1.523527412 | +0.026119110 (+1.74 %) |
| ratio by minima | 1.467997300 | 1.506111639 | +0.038114339 (+2.60 %) |
| `call_setup` median (s), share | 0.018248711, 0.019363 (1.94 %) | 0.000009287, 0.000009731 (0.0010 %) | −0.018239424 s |
| `call_setup` minimum (s) | 0.017458198 | 0.000008756 | −0.017449442 |
| instrumented total median (s) | 0.942470193 | 0.954405865 | +0.011935672 |
| candidate median (s) | 0.919692682 | 0.935916590 | +0.016223908 (+1.76 %) |
| baseline median (s) | 0.614189651 | 0.614308993 | +0.000119342 (+0.02 %) |

`kokoro-pride-and-prejudice` (synthesized passage) — arms:

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797213838-6859` (base) | candidate | 0.842875579, 0.840935580, 0.817794735, 0.813560202, 0.826838901 | 0.813560202 | 0.826838901 | 0.037766 | 0.038382 |
| `run-1797213838-6859` (base) | baseline | 0.750003235, 0.662853207, 0.663168530, 0.674630249, 0.662635547 | 0.662635547 | 0.663168530 | 0.030760 | 0.030784 |
| `run-1797214067-42655` (fixed) | candidate | 0.805809103, 0.867069945, 0.857882749, 0.877034804, 0.813788475 | 0.805809103 | 0.857882749 | 0.037406 | 0.039823 |
| `run-1797214067-42655` (fixed) | baseline | 0.690327757, 0.664867690, 0.667584742, 0.689116271, 0.670947751 | 0.664867690 | 0.670947751 | 0.030863 | 0.031146 |

Movement:

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 1.246800570 | 1.278613346 | +0.031812776 (+2.55 %) |
| ratio by minima | 1.227764200 | 1.211984151 | −0.015780048 (−1.29 %) |
| `call_setup` median (s), share | 0.016510267, 0.020146 (2.01 %) | 0.000008977, 0.000010431 (0.0010 %) | −0.016501290 s |
| `call_setup` minimum (s) | 0.014571956 | 0.000008556 | −0.014563400 |
| instrumented total median (s) | 0.819517317 | 0.860614413 | +0.041097096 |
| candidate median (s) | 0.826838901 | 0.857882749 | +0.031043848 (+3.75 %) |
| baseline median (s) | 0.663168530 | 0.670947751 | +0.007779221 (+1.17 %) |

`librispeech-scarlet-letter-window` (6.000 s cut) — arms:

| session | arm | repetition times (s) | min (s) | median (s) | RTF min | RTF median |
|---|---|---|---|---|---|---|
| `run-1797214879-9117` (base) | candidate | 0.384085514, 0.356025763, 0.367246738, 0.361545318, 0.362828863 | 0.356025763 | 0.362828863 | 0.059338 | 0.060471 |
| `run-1797214879-9117` (base) | baseline | 0.368357716, 0.367721294, 0.356201344, 0.388739424, 0.377211188 | 0.356201344 | 0.368357716 | 0.059367 | 0.061393 |
| `run-1797215106-37793` (fixed) | candidate | 0.351526773, 0.335406093, 0.352355148, 0.345080477, 0.353291496 | 0.335406093 | 0.351526773 | 0.055901 | 0.058588 |
| `run-1797215106-37793` (fixed) | baseline | 0.352479623, 0.352894376, 0.353066031, 0.351656448, 0.362221584 | 0.351656448 | 0.352894376 | 0.058609 | 0.058816 |

Movement:

| quantity | base session | fixed session | movement |
|---|---|---|---|
| ratio by medians | 0.984990533 | 0.996124611 | +0.011134078 (+1.13 %) |
| ratio by minima | 0.999507074 | 0.953789117 | −0.045717957 (−4.57 %) |
| `call_setup` median (s), share | 0.019052748, 0.052770 (5.28 %) | 0.000008466, 0.000024381 (0.0024 %) | −0.019044282 s |
| `call_setup` minimum (s) | 0.016982959 | 0.000008045 | −0.016974914 |
| instrumented total median (s) | 0.361052818 | 0.347240417 | −0.013812401 |
| candidate median (s) | 0.362828863 | 0.351526773 | −0.011302090 (−3.11 %) |
| baseline median (s) | 0.368357716 | 0.352894376 | −0.015463340 (−4.20 %) |

Bounds:

| fixture | the amendment's bound (arithmetic on the pre-fix record) | fixed build's ratio by medians / minima | measured less the bound (medians / minima) |
|---|---|---|---|
| human clip | (0.886504994 − 0.024404) / 0.617206693 = 1.396778 | 1.523527412 / 1.506111639 | +0.126749 / +0.109333 |
| synthesized passage | (0.850501237 − 0.019247) / 0.698810793 = 1.189527 | 1.278613346 / 1.211984151 | +0.089086 / +0.022457 |
| six-second window cut | (0.388153987 − 0.020320) / 0.359627596 = 1.022819 | 0.996124611 / 0.953789117 | −0.026695 / −0.069030 |

## Detector cost profile on the voice fixtures: results

The detector's `score_recording` — the long-form line's per-recording voice-activity pass — profiled on the three voice fixtures, measured on the Strix Halo (`gfx1151`). The engine is the production engine at crate `crates/colcheia-whisper`; `score_recording` is unmodified, and the detector is loaded once per process and its weights cached. Every figure in this section is read from the committed JSON summaries under the two detector-profile results directories in `crates/colcheia-whisper/results/`: the profiling session's (`session.json` and one `<fixture>.json` per fixture) and the post-build re-measure session's (the same layout plus `long-form-timing-summary.json`).

Method (read this before any table below):

- The harness is throwaway and never committed (the production `score_recording` is unmodified); its numbers are reduced to the committed JSON summaries this section cites.
- Two builds are never mixed in one number: the untimed figures come from the untraced build's own passes, and the traced figures (kernel durations, launches, copies) from the traced build's single pass under `rocprofv3` (`--hip-trace --kernel-trace --marker-trace --memory-copy-trace --stats`).
- GPU-busy fraction = the traced pass's `kernel_time_sum_ms` over its own traced span end to end (sum of kernel durations over the traced wall). It is a share of the traced pass, not of the untimed wall: tracing inflates the span with per-dispatch submission and buffer overhead, so the traced wall is never an expected-wall base.
- The profile honours the checkpoint's `decoder_precision=f32` (an engine-config knob): the detector runs in f32 whatever the surrounding model's precision.
- Flamegraph: not run — the host's `perf` opens no event for recording under its perf-event restriction, so no host-side stack samples exist to attribute.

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

Verdict: dispatch-bound on all three fixtures (using the untimed pass's GPU-busy fraction `gpu_busy_fraction_of_untraced_e2e_median` from each fixture's committed summary; the traced-span fraction `gpu_busy_fraction` is lower still and selects the same branch). `librispeech-scarlet-letter` (777 frames): 68.002574 kernels launched per frame (52,838 kernels) and untimed GPU-busy fraction 0.312775 (traced 0.130389). `kokoro-pride-and-prejudice` (674 frames): 68.002967 kernels launched per frame (45,834 kernels) and untimed GPU-busy fraction 0.326306 (traced 0.115488). `librispeech-scarlet-letter-window` (188 frames): 68.010638 kernels launched per frame (12,786 kernels) and untimed GPU-busy fraction 0.376596 (traced 0.111580). All three exceed 4 launches/frame and sit below 0.5 GPU-busy, so `dispatch-bound` holds. `compute-bound` does not fire: the GPU-busy fraction is below 0.5 on every fixture, and the three largest kernels (`direct_conv2d` twice and `kernel_binop`) hold only 39.15 % / 39.28 % / 39.94 % of kernel time, also below 0.5. `copy-bound` does not fire: per-frame copied bytes are 2,312.66 / 2,312.76 / 2,314.72 B/frame (one batched waveform upload, one 512 B zero-state upload, one 4 B scalar upload per frame, one batched readback), flat rather than growing with recording length. Mixed picture: the recurrence launches 30.00 kernels/frame (23,311 / 20,221 / 5,641) and holds 39.01 % / 40.61 % / 52.49 % of untimed stage wall time on 28.63 % / 28.57 % / 29.37 % of GPU kernel time, and the convolutional stack launches 17.00 kernels/frame (13,209 / 11,458 / 3,196) with `copy_kernel*` layout variants among its five largest kernels, so the dispatch cost sits in both the recurrent step and the convolutional stack's layout chain.

Cost model (fitted across the three fixtures from `untraced.e2e_ms.median` `W_f`, `traced.e2e_pass.kernel_time_sum_ms` `G_f` and `traced.e2e_pass.kernel_count` `L_f` in each `<fixture>.json`): untimed wall per fixture `W_f = G_f + L_f × c + r_f`, where `c` is the per-launch host cost and `r_f` is the residual. Ordinary least squares of `W_f - G_f` on `L_f` with an intercept gives `c = 4.673404 µs/launch` (`0.004673404 ms/launch`; a zero-intercept fit gives `c = 4.234728 µs/launch`, shifting every expected wall by under 10 ms and changing no option's ranking) and shared intercept `R = -19.900 ms`. The per-fixture residuals `r_f = W_f - G_f - L_f × c` are `-14.158 ms` on the human clip (`338.717054 - 105.942073 - 52,838 × 0.004673404 = 232.774981 - 246.933344`), `-26.858 ms` on the synthesized passage (`278.083102 - 90.740259 - 45,834 × 0.004673404 = 187.342843 - 214.200819`) and `-18.683 ms` on the window cut (`65.882129 - 24.810949 - 12,786 × 0.004673404 = 41.071180 - 59.754149`); they are negative because `G_f` sums kernel durations on the traced pass while untimed host submission overlaps device execution, so `G_f + L_f × c` slightly overshoots the untimed wall. Each option changes only launches and GPU-busy time, holding `r_f` fixed: `W'_f = W_f - ΔL_f × c - ΔG_f`, and untimed staged total `S'_f = S_f - ΔL_f × c - ΔG_f` from `untraced.staged_total_ms.median` `S_f` (`352.393396 / 288.387066 / 61.977982 ms`). For the human clip's long-form ratio, the same-session standing long-form tables (`### Long-form line on the voice fixtures: results`) recorded uninstrumented candidate median `T = 0.935916590 s` and CTranslate2 baseline median `B = 0.614308993 s` over 24.85 s of audio (baseline RTF 0.024721, candidate RTF 0.037663, candidate/baseline 1.5235×); each option projects `T' = T - (W - W'_human)` (holding non-detector long-form time at `0.935916590 - 0.338717054 = 0.597200 s`) and reports candidate/baseline `T' / B` (parity is 1.0×, below 1.0× beats the baseline) and candidate RTF `T' / 24.85 s`. Every expected figure below is derived from `librispeech-scarlet-letter.json`, `kokoro-pride-and-prejudice.json` and `librispeech-scarlet-letter-window.json` in the profiling session's detector-profile results directory under `crates/colcheia-whisper/results/`.

- Lever option: Fused recurrent cell — expected untimed detector wall 233.407 ms (human clip), 186.732 ms (synthesized passage), 40.398 ms (window cut); human-clip long-form ratio 1.3521× baseline (RTF 0.033425)
- Lever option: Cheaper recurrence (3-gate GRU) — expected untimed detector wall 331.134 ms (human clip), 271.601 ms (synthesized passage), 64.061 ms (window cut); human-clip long-form ratio 1.5112× baseline (RTF 0.037357)
- Lever option: Removing the per-frame copy — expected untimed detector wall 335.086 ms (human clip), 274.933 ms (synthesized passage), 65.004 ms (window cut); human-clip long-form ratio 1.5176× baseline (RTF 0.037517)
- Lever option: Fused recurrent cell + cheaper recurrence — expected untimed detector wall 225.824 ms (human clip), 180.250 ms (synthesized passage), 38.577 ms (window cut); human-clip long-form ratio 1.3398× baseline (RTF 0.033120)
- Lever option: Batched convolutional stack and head — expected untimed detector wall 251.675 ms (human clip), 202.594 ms (synthesized passage), 44.903 ms (window cut); human-clip long-form ratio 1.3818× baseline (RTF 0.034160)
- Lever option: Fused recurrent cell + batched convolutional stack and head — expected untimed detector wall 146.364 ms (human clip), 111.243 ms (synthesized passage), 19.419 ms (window cut); human-clip long-form ratio 1.2104× baseline (RTF 0.029922)

Lever decision: fewer, fused launches per step — the fused recurrent cell, with the batched convolutional stack and head over the whole recording taken beyond the stock levers on its recorded go; expected untimed detector wall 146.364 ms (human clip), 111.243 ms (synthesized passage), 19.419 ms (window cut); human-clip long-form ratio 1.2104× baseline (RTF 0.029922). Declined: removing the per-frame copy — the batched stack removes the per-frame copy by construction; the cheaper recurrence — a 3-gate GRU changes the model and its outputs.

Method of the re-measure: a scratch harness outside the repository loads the detector once and calls the unmodified `score_recording` on each pass — one warm-up and five measured passes under a single host clock in timing mode, one pass under `rocprofv3` in trace mode; the harness is deleted after the session, and its build line and binary digest are not recorded in the committed summaries. The session ran on the same device as the profiling session, on the engine built with autotune off and the fused recurrent cell in.

Measured after the build: librispeech-scarlet-letter — 777 frames over 24.850 s of audio, the baseline ONNX decoder: 2,435 kernel dispatches in one traced pass, 3.134 per frame; the fused recurrent cell `lstm_step_f32_51ed5990` launches 777 times — exactly one per layer per frame — and the 36 frame-independent dispatches are the same at 777, 674 and 188 frames, the total following 3 × frames + 104; the pass pays 843 device-to-device copies (one per frame plus 66) and 779 state writes; detector median 22.974 ms, min 22.902 ms (one warm-up and five timed passes, one host clock around `score_recording`; 36.026, 22.974, 22.902, 22.946 and 32.017 ms); the human clip's long-form ratio 0.754 against the record's baseline 0.614308993 s — candidate median 0.463373669 s beside its own baseline arm's 0.609293041 s in the same session, the detector's stage in that pass 44.851 ms against the profile's 338.717 ms.

Measured after the build: kokoro-pride-and-prejudice — 674 frames over 21.542 s of audio, the baseline ONNX decoder: 2,126 kernel dispatches in one traced pass, 3.154 per frame; the fused recurrent cell `lstm_step_f32_51ed5990` launches 674 times — exactly one per layer per frame — and the 36 frame-independent dispatches are the same at 777, 674 and 188 frames, the total following 3 × frames + 104; the pass pays 740 device-to-device copies (one per frame plus 66) and 676 state writes; detector median 19.897 ms, min 19.874 ms (one warm-up and five timed passes, one host clock around `score_recording`; 20.050, 19.897, 19.874, 19.880 and 26.264 ms).

Measured after the build: librispeech-scarlet-letter-window — 188 frames over 6.000 s of audio, the baseline ONNX decoder: 668 kernel dispatches in one traced pass, 3.553 per frame; the fused recurrent cell `lstm_step_f32_51ed5990` launches 188 times — exactly one per layer per frame — and the 36 frame-independent dispatches are the same at 777, 674 and 188 frames, the total following 3 × frames + 104; the pass pays 254 device-to-device copies (one per frame plus 66) and 190 state writes; detector median 5.879 ms, min 5.621 ms (one warm-up and five timed passes, one host clock around `score_recording`; 6.090, 5.621, 5.660, 5.879 and 6.462 ms).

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

The profile's three fixtures, their committed audio and their waveform digests; each digest is recorded as `waveform_sha256` in the fixture's summary JSON.

| fixture | frames | samples | waveform sha256 | summary JSON (in the profiling session's detector-profile directory) |
| --- | ---: | ---: | --- | --- |
| `librispeech-scarlet-letter` | 777 | 397600 | `9fafbf7b5b19e4b4b1737db6f1cfa39b7bc1499c9bf150b330a0f988c082fd39` | `librispeech-scarlet-letter.json` |
| `kokoro-pride-and-prejudice` | 674 | 344677 | `75759610cc1db2508dd577d47db1eb7536b0a72705d4643238e30c0c8f67dca7` | `kokoro-pride-and-prejudice.json` |
| `librispeech-scarlet-letter-window` | 188 | 96000 | `5b03945edc7711d1630c2443d359578022d4e2e95a85af32ccef5d8eb0118592` | `librispeech-scarlet-letter-window.json` |

Session summary: `session.json` in the profiling session's detector-profile results directory (identity, quiet-window pair, watchdog peaks and intervals, and the attribution table).

## Not measured

- Endpoint first-delta latency: the handler answers complete and emits no SSE deltas, so no per-delta latency exists to measure yet.
- Multi-window first-delta latency (the served line's fixtures are single-window; the first delta is the only delta there and equals the whole composition's latency).
- Endpoint concurrency above one request at a time and batch above one (the served line ran one request at a time, both arms interleaved).
- End-to-end STT RTF (decode → text): the window line times the encoder-only `encode` and the decoder line (the encoder plus the greedy decoder); the frontend stage (audio → mel) is timed nowhere on it, and both arms consume the same committed mel.
- Batch sizes beyond 1 and 16.
- Windows longer than 30 seconds, and streaming chunked windows.
- Cold-cache candidate RTF: no session loads an empty kernel cache.
- Autotune-on numbers on the window line: the recorded pre-tune did not complete inside its budget, so no tuned window-line number exists; the committed cache holds no attention-tuned kernel, so the window tables run untuned attention whatever the autotune flag.
- Autotune-on batch 16: the recorded pre-tune was a batch-1 pre-tune, and no fresh batch-16 pre-tune ran.
- The bf16 comparison arm the design names: both arms run F16.
- A CPU-only baseline and the CPU runtime: every arm is the accelerator.
- The baseline with pre-batching: the baseline is called once per rep on a single window.
- Per-kernel occupancy and register pressure.
- Concurrent multi-stream serving.
- The baseline's generated-token count and identity: the baseline runs under the same `GenerationConfig` as the candidate (`max_new_tokens=444`, no explicit pad → eos), but its output tokens are neither logged nor decoded on any line. The candidate's 444 generated tokens are its own output, not checked against a reference text.
- The candidate's kernel-launch count on the window line: the execution observer records one graph per call, not the launches inside it, so no launches-per-forward figure exists for the window tables.
- Upload counts beyond the traced run's median of 2 uploads a generated step over 888 steps, quoted beside the window tables — an order-of-magnitude figure from a separate instrumentation session, not the step latency itself.
- The stem and block-loop instrumented segments do not sum to the full forward: the sum falls short by the per-layer sync brackets between them, which no segment times.
- A real-audio path: no window-line, voice-fixture or long-form run re-asserts the exact waveform bytes it reads at run time; the fixtures' waveform digests and sample counts stand in the detector profile's fixture-conditions table, and no session verifies the decoded audio or the generated-token count against a reference.
- The batch-16 encoder-line baseline: never measured in a recorded session, so no absolute batch-16 ratio and no batch scaling on the baseline side.
- A breakdown comparison across builds: stage boundaries shift between builds, so a cross-build stage comparison carries the instrumentation drift.
- Encoder-only against decoder-line candidate medians on the window line: different sessions.
- Warm-up drift beyond the 10-call warm-up.
- The baseline's decoder medians on the voice fixtures are derived by subtraction (end-to-end minus encoder), arithmetic on recorded medians — see the deviations below.
- The candidate's instrumented stage medians on the long-form line do not sum to its whole-call median, and the baseline's stage split is not recorded.
- The long-form stage instrumentation differs from the window breakdown's.
- The instrumented long-form breakdown and the standing long-form tables disagree on the human clip's candidate median: the instrumented autotune-off build's own sum, in that session's evidence, stands below the 0.935916590 s the standing table records; no recorded session explains the difference.
- The multiplication of the per-window overhead across windows: every committed fixture yields one window, so the frontend's and the encoder's per-window costs are never multiplied across a multi-window recording.
- The multiplication of the per-stage overhead across windows.
- The instrumented long-form medians come from 5 timed reps, not 7.
- The detector fix: no separate detector arm (the detector stage is timed inside the candidate's whole call), no re-upload count, the whole-recording upload's memory trade-off, and the baseline arm — unaffected by the fix.
- The tokenizer fix's bounds are projections (arithmetic on the recorded pre-fix medians), not measurements; its setup-only harness times no full call.
- The autotuner-on long-form line on the final engine: the on tables stand on the build before the two fixes.

### Deviations that still apply

- The recorded sessions ran under the quiet-window predicate, not a `gpu_busy_percent` gate (Protocol); `gpu_busy_percent` stands in every rep's raw JSON.
- The instrumented breakdowns' totals carry the per-layer sync-bracket overhead inside them.
- The stem stage's tiling (conv1's output channels tiled as a power of two).
- The baseline generate call the design names omits `prompts`; `prompts` is a required argument at the pinned API and is filled with the tokenizer's `sot_sequence` plus `no_timestamps` — the same forced prefix the candidate decodes from.
- The recorded window runs' budgets: batch 1 and batch 16 ran behind different cgroup and memory-watchdog budgets, carried in each run's evidence; the watcher fell back to `docker stats` sampling at 1.0 s, so absolute factors are comparable only within one batch's runs.
- The recorded pre-tune attempts enforced no separate RSS abort; their measured peaks stayed under the budget the pre-tune tool later enforced.
- Cross-session variance: each table is one process on one device, and no cross-process variance is measured. The drift between recorded sessions is the evidence of it: the decoder-line quantity table's encoder median is a same-session re-measure, 1.048× the encoder line's recorded median (0.342473 s against 0.326819 s), and the long-form baseline arms drift between sessions by +1.76 % (human-clip median), +3.75 % (passage) and −3.11 % (window cut), the candidate arms by +0.02 %, +1.17 % and −4.20 %.
- The cache-reuse claim rests on one fresh-container check; a second was not run.
- The recorded pre-tune window was not perfectly quiet: 8 of 303 samples read a GPU-holding co-tenant above the predicate; no attention tune committed a winner.
- The attention kernel names differ between the breakdown builds.
- The long-form stage tables are host-clock brackets around a per-stage device sync; the brackets' own overhead is inside each stage median, so the stages sum above the whole call.
- The standing long-form tables come from one session per fixture.
- The human clip's detector-fix base arm carries a single-repetition outlier (2.916838706 s), kept in the table.
- The detector fix's base-arm stage attribution disagrees with the long-form breakdown's autotune-off table on the same fixture and mode (detector 0.385681663 s against 0.434606 s; the breakdown's decode-stage pair is in that session's evidence) while the two sessions' uninstrumented candidate medians agree inside 0.017 s — 0.919692682 s here against the breakdown sum in its session's evidence; nothing reconciles the attribution.
- The detector fix's bounds are arithmetic on the recorded pre-fix medians and shares; the post-fix detector lower bound is an assumption (a whole-recording upload is invisible to the per-window instrumentation), not a measurement.
- The tokenizer fix's movement was measured with a setup-only harness around the tokenizer construction.
- Runs stopped by a device fault are no figure's source: every table comes from a session that completed, and no completed session printed a stop-reason line.
- The served endpoint line's binary builds with autotune on: the serving crate's dependency edge on the engine crate requests default features, autotune included, and this section's change carries the record and the spec delta only. The tuner tuned during the session's first warm-up; no tuning occurs mid-repetition. The engine lines above keep the autotune-off protocol build.
- The served endpoint line's binary was built in a pinned rust container (glibc 2.36) because the build host's glibc (2.43) exceeds the candidate image's (2.41); the runtime remains the candidate image's HIP 7.13 userspace on one kernel driver and one device.
