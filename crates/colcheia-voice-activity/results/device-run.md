# Device run — the voice-activity detector suite

## 2026-12-17 — the suite on the HIP runtime

Measured (2026-12-17): the detector suite passes on the HIP runtime — 46 tests,
0 failed — with the fused recurrent step inside its `1e-5` parity bound against
burn's own step, and the golden probabilities inside the `1e-05` rule against
the committed oracle. This is a correctness record; the suite claims no timing
figure.

### Conditions

Run at `560c5cc0f3dd` (the merge of the test section's documentation), in the
dedicated ROCm test image built from `docker/test-images/rocm.Dockerfile`: base
`rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86`,
image `sha256:50b7837c4afdf55d1cb3e7d9c0dfe794c57004fc89aafe0b1f280814be4c9641`,
ROCm userspace `hipconfig 7.17.26434` selected into `cubecl-hip-sys`'s binding
table with the crate's own `CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850`; the
inbox `amdgpu` driver on the `7.3.0-1007-oem` kernel; the gfx1151 device.

The container ran as uid 1000 with `--network none`, `--memory=24g
--memory-swap=24g`, `--cap-drop ALL`, `--security-opt no-new-privileges`, the
two device nodes only (`/dev/kfd`, `/dev/dri`) and the `video` and `render`
groups; the checkout was mounted read-only, the registry and LLVM-bundle
caches read-write, the weights read-only. The invocation is the crate README's
documented one, with the run's own flags: `--locked --offline` over the warm
registry cache, `--no-fail-fast` so every binary reports, and `--nocapture` so
each body's reported runtime shows.

```
COLCHEIA_BACKEND=hip cargo test --locked --offline --no-fail-fast \
    -p colcheia-voice-activity -- --nocapture
```

The fixture variables named the committed golden directory, the release
safetensors export, the baseline ONNX asset and a writable probability
directory, so no body returned early. The run took 2 min 25 s in all
(18:19:39Z to 18:22:04Z), of which the compile was 1 min 22 s.

### Counts, each on `hip`

Every body prints its name with the runtime it selected: all four integration
bodies' first lines carry `[hip]`, and no line in the run names another
runtime.

| binary | runtime | passed | failed | time |
| --- | --- | --- | --- | --- |
| `src/lib.rs` (unit tests) | `hip` | 43 | 0 | 13.69 s |
| `tests/batched_encoder_framing.rs` | `hip` | 1 | 0 | 33.30 s |
| `tests/device_default.rs` | `hip` | 1 | 0 | 7.44 s |
| `tests/device_f16.rs` | `hip` | 1 | 0 | 7.41 s |

46 passed, 0 failed, 0 ignored on `hip`; the doctest target holds no tests.

### Parity, on `hip`

`the_fused_cell_matches_burn_s_step_within_bound [hip]` compares the fused
recurrent step with burn's own LSTM step and with the per-step reference, on
both weights files; the bound is `1e-5`. Greatest difference: release
safetensors 2.549030e-6, baseline ONNX 2.533197e-6; burn's step against the
per-step reference is 0e0 on every arm, and 2 weights files were checked.

`the_batched_detector_reproduces_the_per_frame_framing [hip]` reproduces the
per-frame framing on both files: max difference 0e0 on 777, 674 and 188 frames
of each file.

### Golden agreement, on `hip`

`the_default_device_probabilities_are_recorded [hip]` compares the device's
probability arrays with the committed oracle dumps under the `1e-05` rule:

| weights | clip | frames | greatest absolute difference | frame |
| --- | --- | --- | --- | --- |
| release safetensors | human-clip | 777 | 1.4305115e-6 | 579 |
| release safetensors | silence-and-tone | 188 | 2.3767352e-6 | 48 |
| baseline ONNX | human-clip | 777 | 7.1525574e-7 | 374 |
| baseline ONNX | silence-and-tone | 188 | 6.7055225e-7 | 126 |

`the_detector_is_the_same_on_a_device_configured_for_f16 [hip]` reports all
four arrays bit for bit equal to the default-configured device's arrays; each
pair carries one sha256 (`2e892cd0…`, `a4600ae7…`, `723d86b4…`, `24ce5ad8…`).

The weight readers' own golden checks agree on `hip` too: the baseline ONNX
file against the installed detector's probabilities (4.7683716e-7 on
human-clip, 1.5646219e-7 on silence-and-tone), the release safetensors file
against the export (1.1324883e-6 and 7.249415e-6), and the framing candidates
are settled — `reflect-64-right` reproduces the oracle, and
`reflect-64-right` and `reflect-128-right` are the candidates within the rule.

### Watchdog probe

The run was wrapped in the measurement tooling's memory watchdog
(`whisper_memory_probe.py`, sampling every 0.25 s; 573 samples over 144 s;
system-memory ceiling 90 %): no abort (`abort_reason: null`), return code 0;
peak process-tree resident memory 17,521,909,760 B (16.32 GiB, the compile
processes included); peak system memory used 39.6 %; VRAM peaked at its
starting reading, 479,346,688 B. The device's GTT never rose above its starting
reading during the run (peak delta 0 B) and ended 11,978,141,696 B below it:
the co-tenants' movement over the window is larger than any GTT the suite could
have held, so the suite's own GTT footprint is not separately measured.

### Co-tenants

`docker stats --no-stream` and the GPU counters, before 18:18:13Z and after
18:23:25Z:

| reading | before | after |
| --- | --- | --- |
| `gpu_busy_percent` | 0 | 0 |
| `mem_info_vram_used` | 478,298,112 | 364,228,608 |
| `mem_info_gtt_used` | 24,781,623,296 | 12,803,481,600 |

| co-tenant (by role) | resident memory before | after |
| --- | --- | --- |
| image-generation server | 120.9 MiB | 121.7 MiB |
| speech-to-text server | 22.86 MiB | 22.86 MiB |
| whisper server | 1.621 GiB | 1.614 GiB |
| LLM server | 558.2 MiB | 188.6 MiB |
| speech-synthesis server | 34.99 MiB | 23.25 MiB |
| speech-protocol bridge | 13.7 MiB | 13.71 MiB |
| photo indexer | 25.48 MiB | 24.98 MiB |

All seven ran throughout; none was stopped, restarted or reconfigured, and no
model was unloaded by this run. The LLM server's resident memory fell from
558.2 MiB to 188.6 MiB across the window — its own movement, and the reading
consistent with the GTT fall above. The GPU-idle gate before the start read
`gpu_busy_percent` 0 on two reads 5 s apart.

### What this record does not measure

Timing. The suite is a correctness instrument: no wall-clock figure here says
how fast the device runs the detector, and no figure in this record compares
against another runtime — it is one run on `hip`, at the conditions above.
