# NPU research: what the Ryzen AI Max+ 395's XDNA 2 block could do for Colcheia

Research note, 2026-11-27. Nothing here is scheduled; this is the record for
when the perf gate is decided. Facts are sourced; estimates are labelled.

## 1. What is on the box (probed 2026-11-27)

| Item | Value | How verified |
|---|---|---|
| APU | AMD Ryzen AI Max+ 395 (Strix Halo), 16C/32T Zen 5, Radeon 8060S (gfx1151, 40 CU RDNA 3.5) | `/proc/cpuinfo`, PCI 1022:1586 |
| NPU | XDNA 2, `aie2p`, name `RyzenAI-npu5`, PCI `1022:17f0` rev `0x11`, class 0x118000 | `/sys/bus/pci/devices/0000:c3:00.1/{device,revision}`, sysfs `vbnv` |
| Topology | 6 rows x 8 columns: 4 compute rows x 8 = 32 AIE2P cores, 1 mem-tile row, 1 shim-DMA row | mlir-aie `docs/Devices.md` (`npu2`), `xrt-smi` docs ("all 32 cores") |
| Peak | 50 TOPS INT8 (AMD spec); `xrt-smi validate --run gemm` reports 51 TOPS on Strix Halo | AMD product page; three independent Strix Halo reports (halo project, ROG Flow guide, BudEcosystem) |
| Memory | shared LPDDR5X-8000, 256-bit, 256 GB/s theoretical (8000 MT/s x 256 bit); AMD lists speed, not bandwidth | AMD spec; derivation |
| Driver | in-tree `amdxdna`, kernel 7.0.0-43-generic, bound, `/dev/accel/accel0` (root:993, host group render) | `/proc/modules`, sysfs, `ls /dev/accel` |
| Firmware | 1.1.2.65 | `/sys/class/accel/accel0/device/fw_version` |
| Live tenant | `lemonade-server` container has `/dev/accel/accel0` passed through, `memlock` unlimited, groups incl. 993; it runs `flm-real serve qwen3.5:9b --ctx-len 262144` on the NPU (started 2026-11-27 19:40) | `docker inspect lemonade-server`, `ps` inside |

The driver/firmware/XRT tuple on this host (in-tree 7.0 driver, firmware
1.1.2.65, XRT inside the container) is the tuple three community write-ups
report as working without the out-of-tree driver. The classic failure is a
three-way version skew: an in-tree driver with an older fixed protocol check
plus newer XRT userspace aborts every kernel (`ERT_CMD_STATE_ABORT`,
`aie2_get_info: Not supported request parameter 4`), so any NPU spike starts
with `xrt-smi examine` and `validate`.

Operational facts that shape any design: the NPU holds 16 hardware contexts
across every process (FastFlowLM docs; the `taconite` crate docs agree), and
an LLM plus Whisper plus an embedding model can exceed it; FastFlowLM keeps
one model loaded per type (asr, llm, embedding) per server; XRT maps device
buffers locked, so `memlock` must be unlimited; "the NPU can use only about
half of system memory" (FastFlowLM docs); the NPU powers down 5 s after its
last work and the driver has no utilisation counter.

## 2. The one number that matters for us

FastFlowLM (AMD's closed-source NPU runtime, now part of AMD, repo
ROCm/FastFlowLM) runs whisper-large-v3-turbo on the NPU, measured on the
Ryzen AI MAX+ PRO 395 ("comparable to other Strix Halo"):

| Metric | Before (<= v1.0.12) | Now (after kernel work, PR 941) |
|---|---|---|
| Encoder, per 30 s window | 1889 ms | 606 ms |
| Decoder, per token | 20.3 ms | 20.0 ms |
| 308 s recording, wall time | 44.7 s | 25.3 s |
| End-to-end RTF (FLEURS) | 0.14-0.29 | 0.08-0.17 |
| Memory, Whisper-only server | 1.0-1.1 GB | 2.3-2.4 GB (dequantised encoder weights cached) |

Source: fastflowlm.com/docs/benchmarks/whisper_results and
/docs/models/whisper. The before/after columns are the same runtime with new
kernels: kernel engineering moved the encoder 3.1x. The end-to-end RTF is
decoder-bound (20 ms per token).

My derivation, not a vendor figure: a batch-1 encoder pass is about 2.3
TFLOP (GEMMs 1.89 T, attention 0.37 T, conv stem 0.02 T), so 606 ms is about
3.8 TFLOPS effective, roughly 7-8 percent of the synthetic 51 TOPS. Treat
that as the realistic ceiling for tuned closed-source kernels on this
workload today.

Against the iGPU on the same APU: a Strix Halo owner measured single-stream
LLM decode at 12.8 tok/s on the NPU versus 53 tok/s on the iGPU
(llama.cpp/Vulkan), 4.1x (ROG Flow Z13 guide, 2026-07-15). Our own GPU
number for the encoder comes from spike 003 (CTranslate2 on gfx1151); expect
the iGPU several times faster than the NPU. The NPU is not a speed play.

Power is the play: FastFlowLM quotes under 2 W (CPU+NPU) for chat workloads
against a ~25 W GPU baseline, and 67x less energy per token than the iGPU
(vendor measurement, direction consistent with the architecture). For a
24/7 speech box this is the argument: an always-on listener on the NPU keeps
the iGPU idle and its VRAM untouched (the NPU uses pinned host RAM).

## 3. Three ways to use it, cheapest first

### A. Federate to FastFlowLM (days, no kernel work)

`flm serve --asr whisper-v3:turbo` exposes an OpenAI-compatible
`/v1/audio/transcriptions`; `flm serve <llm> -a whisper-v3:turbo` runs both.
It also ships R2T2 streaming ASR, Hy-MT3 translation, EmbeddingGemma, Gemma 4
audio, Inkling (MoE, 11.6 tok/s decode on Strix Halo). Colcheia could route
STT requests to it as an "NPU tier" backend when the GPU is busy or in
low-power mode, and use it as the NPU baseline in the perf gate.

Limits: closed kernels, only their model list, text out only (no encoder
outputs for our own decoder), one ASR model per server, and it shares the
16-context budget with whatever LLM is already on the NPU (on this box,
lemonade's qwen3.5:9b).

### B. ONNX Runtime Vitis AI EP (weeks; closed compiler, our models)

Ryzen AI Software 1.9.0 for Linux supports an NPU-only flow: CNN models in
INT8 and BF16, NLP encoder models in BF16, LLMs (ryzenai.docs.amd.com,
Linux Installation). Models compile at session start (minutes) and are cached
as ORT EP context files. AMD's APU table lists PCI 1022:17f0 rev 0x11 as
type STX, so the EP accepts Strix Halo; one June 2026 write-up says Vitis AI
"doesn't support Strix Halo on Linux", an October 2026 one runs it on Gorgon
Point (also aie2p) with Ryzen AI 1.8 and XRT 2.26: verify on this box before
planning around it. Known warts: multi-output graphs can return NaN
(RyzenAI-SW issue 369); a 421M-parameter ModernBERT ran at CPU parity on a
Gorgon Point box (craigchandler/ryzen-ai-arch), so the EP is not a
performance showcase for every graph. From Rust this is the `ort` crate with
a custom ONNX Runtime build that carries `VitisAIExecutionProvider`; the
compiler decides the operator assignment.

Fit: Whisper encoder in INT8/BF16, diarization segmentation, speaker
embeddings, denoisers, punctuation/ITN, wake word. Small int8 models with
latency slack.

### C. Open path: IRON / MLIR-AIE kernels plus a Rust XRT runtime (months)

IRON (amd/IRON, built on Xilinx/mlir-aie v1.4.5, 2026-11-03) is the open
route to the array: operators (GEMM, GEMV, attention, norm, RoPE,
activations) declared in Python, a model's graph recorded once per input
shape and compiled into one xclbin plus instruction stream, autotuned per
device profile. It targets `npu2` (Strix, Strix Halo, Krackan). On NPU2 the
whole decode loop runs on the device (full-ELF dispatch). Models include
Llama 3.2 1B/3B, Granite 4, EmbeddingGemma 2, and Gemma 4 E2B with its
audio tower, log-mel spectrogram included, on the NPU. FastFlowLM's engine
itself runs IRON's operators (IRON Models page).

Calibration of the open path: a Feb 2026 Strix Halo run of Llama 3.2 1B
through IRON reached 4.4 tok/s decode; a hobbyist kernel project on Strix
Halo reached 83 GOP/s INT8 on a single core and found one dispatch costs
about 0.3 ms, so throughput comes from many tiles per dispatch with
on-device accumulation; multi-core `whole_array` GEMM was parked. MLIR-AIE
v1.4.5 improved Llama 3.2 1B A8W8 decode and prefill and expanded AIE2P
vector lowering. Expect to start below FastFlowLM's "before" column.

Rust side is not greenfield: `xrt` crate (papeg/xrt-rs, thin XRT C-API
wrapper plus a managed layer), `taconite` crate (XDNA-specific
Session/Kernel/Run/Buffer, bf16 helpers, loads IRON xclbin + instruction
stream, rewrites run-time words, documents the 16-context limit),
`rlx-xdna` (dlopen binding to `libxrt_coreutil`, zero-copy
`xrtBOAllocUserPtr`, ~90 us-class dispatch, notes the amdxdna ioctl ABI as
the bypass). IRON and MLIR-AIE are open source; Peano is the open AIE
compiler, no Vitis needed.

Fit in Colcheia: a third device kind whose "kernels" are prebuilt images
keyed by shape, built offline by the Python toolchain and shipped as
artifacts, driven from Rust over XRT; the graph partitioner routes whole
fused subgraphs (an encoder block, a conv stem) to it, never single tensor
ops. Handoff NPU-to-GPU goes through host pinned memory (an XRT user-ptr BO
over a `hipHostRegister`ed buffer is the zero-copy candidate; unverified).

### Not worth doing

A CubeCL or Burn backend for XDNA. The array is a spatial VLIW/vector
machine with per-tile local memory and DMA streams, not a SIMT target; the
compiler problem is already solved by MLIR-AIE, and the useful seam in the
engine is the image boundary, not the op boundary.

## 4. Where it pays, where it does not

Pays: an always-on low-power tier (VAD plus a small or quantised STT at
under 2 W class while the iGPU sleeps); parallelism when the iGPU is busy
with TTS or LLM decode (STT keeps flowing on the NPU, no VRAM/GTT used);
utility models with slack (diarization, speaker embeddings, punctuation,
wake word); prefill-heavy batch encode when the GPU is saturated.

Does not pay: raw speed on the main models (iGPU several times faster);
anything that needs the NPU and a big LLM on the NPU at once (context
budget); latency-critical small steps (0.3 ms dispatch class per image,
though full-ELF dispatch on NPU2 amortises it inside one image).

## 5. Spikes, when wanted (each with a kill criterion)

N1, stack and baseline, about a day. In a throwaway container off the
lemonade image (it already carries XRT, FLM and the device setup), never
inside the live one: `xrt-smi examine` and `validate --run all` (needs the
NPU idle: coordinate with the live FLM process and the context budget),
then `flm serve --asr whisper-v3:turbo` on our audio set for RTF and the
`WHISPER_PROFILE=1` stage breakdown; package power via the AMD energy
counters, NPU-only versus GPU-only Whisper. Informational, no kill.

N2, open-path GEMM plus Rust runtime, one to two weeks. IRON GEMM on the
full `npu2` array for the spec's S1/S2/S3 encoder shapes in INT8 (BF16 if
the lowering supports it), against the rocBLAS baselines from spike 001; a
Rust driver on `taconite` or `xrt`: dispatch overhead, buffer transfer
bandwidth, numerics against fp32. Kill: under 10 percent of the synthetic
peak on the full array after IRON's autotune, which means encoder work on
the NPU needs a kernel project, not an integration.

N3, partition and handoff, one week, only if N2 lives. NPU-to-GPU handoff
through pinned memory, a power-tier routing policy for a three-device
engine (CPU, iGPU, NPU), and the context budget with lemonade's LLM
co-resident.

## 6. Decision (owner, 2026-11-27)

Not now. The NPU spikes are created after the perf gate's initial tests are
done, and only if the project is worth doing (`Decision: BUILD` in
`spikes/perf-gate-results.md`). They then run in parallel with the project's
other lanes. Prepared so creation is one command: the wiring script
`/work/board/boards/colcheia/make-npu.py` (run inside the agent
container) refuses to create anything unless main's verdict file says
BUILD; `FORCE=1` overrides after an explicit owner decision and records the
override on every task; `DRY_RUN=1` renders the bodies only.

Lane shape: N1 (`spikes/101-npu-stack`) and N2 (`spikes/102-npu-iron-gemm`)
start together as roots; both need the same NPU measurement window, which
the owner grants by pausing the live FLM process inside lemonade-server
(cards ask through the board, never act). N3 (`spikes/103-npu-handoff`) is
gated on N2's kill line: best full-array GEMM at least 5 TOPS INT8 (10
percent of the synthetic 51) on S2 or S3 at batch 4 after IRON's autotune.
One implementation review closes the lane; landing is the coordinator's.

## Sources

- AMD Ryzen AI Max+ 395 specifications: amd.com product page (NPU 50 TOPS,
  platform 126 TOPS, FP16 AI compute up to 60 TFLOPS, LPDDR5x-8000 256-bit).
- Driver and topology: linux-hardware.org PCI 1022:17f0 (amdxdna since
  6.14), github.com/amd/xdna-driver README, Xilinx/mlir-aie
  `docs/Devices.md` (`npu2`), ryzenai.docs.amd.com `xrt-smi` page (gemm on
  all 32 cores).
- Version-skew failure and fix: muchdevsuchcode.github.io/halo
  (`npu-heterogeneous-inference`, `WRITEUP`), 51 TOPS and the IRON kernel
  numbers.
- Known-good in-tree stack: gist routhjim (ROG Flow Z13, Fedora 44, kernel
  7.x, firmware 1.1.2.65, 51 TOPS, NPU 12.8 vs GPU 53 tok/s);
  BudEcosystem/AMD-Ryzen-AI-Halo-Setup; Octanium91 amd-ai-linux-genai-platform
  `docs/hardware.md` (kernel 7.2, firmware 1.1.2.64, `flm validate`, 8
  columns).
- FastFlowLM: github.com/ROCm/FastFlowLM, fastflowlm.com (benchmarks,
  models/whisper, instructions/server: 16 contexts, one model per type).
- IRON and MLIR-AIE: amd.github.io/IRON (Models page, Gemma 4 audio tower),
  github.com/Xilinx/mlir-aie releases v1.4.5.
- Vitis AI EP: ryzenai.docs.amd.com (Linux install, model compilation,
  app development APU table), onnxruntime Vitis AI EP page,
  craigchandler/ryzen-ai-arch (Gorgon Point run, Laya benchmark).
- Rust crates: crates.io `xrt`, `taconite`, docs.rs `rlx-xdna` (xrt.rs).
