# Colcheia

A streaming-first speech inference engine, STT and TTS, written in Rust. Kernels on
CubeCL, model code in Burn. The working description is "vLLM for speech, in Rust".

Status: the Whisper encoder and the greedy decoding line are built and conformed
against the PyTorch reference; their speed is measured against CTranslate2, with
the hardware named in every record. See `crates/colcheia-whisper` and its
`crates/colcheia-whisper-harness/results/` records.

The name is the Portuguese word for the eighth note (quaver). An engine that emits
audio one small unit of time at a time.

## Specs

Requirements live in OpenSpec. `openspec/specs/` holds the current contract,
one spec per capability, and `openspec/changes/` holds proposed and in-flight
work; `openspec/config.yaml` says how a spec is written here. A change is
coded only after its delta validates (`scripts/openspec-validate.sh`) and is
archived with the CLI when it lands. Commit-time checks run with
`uvx --from pre-commit pre-commit run --all-files`. Commit subjects follow the
conventional format, `type(scope): subject`, with a merge's subject beginning
`Merge `; the commit-message hook refuses any other subject at commit time.
The hooks are installed once per clone: install pre-commit as a persistent
tool (`uv tool install pre-commit`, or `pipx install pre-commit`), then run
`pre-commit install --hook-type pre-commit --hook-type commit-msg`.

Work that belongs to another repository is specified the same way, in a store
kept beside that repository's clone rather than inside it. The CubeCL lowering
fix, a one-plane cube-sync lowering rule with a per-unit bounded wait beside it,
is the active change `one-plane-cube-sync` in the store beside the CubeCL fork
clone: built and correctness-verified on two fork branches rebased onto upstream
`main`, and no engine code depends on it. What remains is the upstream
submission (two ordered pull requests, not yet opened) and the test items that
need CUDA and WGPU hardware.

## Why this exists

- No Rust engine batches or streams speech models. mistral.rs runs LLM-backbone
  speech models only; Burn and Candle have single-model ports with no scheduler.
- vLLM's TTS batching degrades latency under concurrency (orpheus-streaming #5,
  open since Aug 2025), and vLLM still has no native RNNT/TDT streaming.
- One binary that runs on CUDA, ROCm and CPU, streams first, speaks the OpenAI
  audio API, and has no Python. On AMD, where CTranslate2's ROCm wheels hurt,
  CubeCL is the only Rust stack that covers the hardware.

The niche is portability, streaming and no-Python. It is not beating vLLM
throughput on an H100.

## Locked decisions (kickoff)

- Stack: CubeCL for kernels, CubeK reused for GEMM, attention, convolution and
  quantization, Burn for model code. Only kernels CubeK lacks get written here
  (transposed conv1d for codec decoders, frame-level multi-codebook sampling,
  chunk-streaming attention with cached states, paged decode at our block size).
- Pins at kickoff: cubecl 0.11.x, cubek 0.3.x, burn 0.22.x. CubeCL is alpha and
  breaks between minor versions. Isolate every dependency behind one `kernel`
  crate and never bump without a ruling.
- Targets, in order: AMD gfx1151 (Strix Halo, ROCm 7.2+), CUDA, cubecl-cpu for
  correctness CI. Metal and Vulkan: compiles and passes tests, nothing more.
- Four scheduler paradigms in scope for v1: Whisper-class encoder-decoder,
  LLM-backed autoregressive audio tokens, flow-matching TTS, streaming
  RNNT/TDT/CTC. Out of scope for v1: tensor and pipeline parallel, MoE,
  speculative decoding, multi-LoRA hot-swap, disaggregated prefill, real prefix
  caching.
- "Any model family" means building-block coverage plus a fixed-shape graph
  contract per family (`encode -> state`, `step(state) -> frame`,
  `decode(frames) -> pcm`) plus a conformance harness with golden outputs from
  the PyTorch reference. It is never enumeration.
- Repo stayed local-only until there was something to show; it is published
  now.

## The gate before any engine code

CubeCL HIP bf16 GEMM must reach at least 75 percent of rocBLAS on
Whisper-large-v3-turbo encoder shapes on gfx1151, measured on the real box. If it
does not, the STT story is portability, streaming and no-Python rather than
throughput, and the roadmap is re-planned before a line of engine code is written.
The gate's requirement, its thresholds and its measured figures live in
`openspec/specs/performance-gate/spec.md`; how a measurement is taken here is
under `Benchmarks` in `AGENTS.md`.

## Layout

- `openspec/`: the requirements — each capability's current contract under
  `openspec/specs/`, proposed and in-flight work under `openspec/changes/`.
- `notes/`: research and decisions that are not code.
- `crates/`: the engine code.

## Building and testing

`cargo test` builds without debuginfo; `CARGO_PROFILE_DEV_DEBUG=2 cargo test`
builds it back for a backtrace.

## Rules

Workers and agents read `AGENTS.md` before touching anything.
