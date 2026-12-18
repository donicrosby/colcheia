# Scoping notes, 2026-11-27

How big is "vLLM for TTS and STT in Rust, kernels in CubeCL", and what does it take
to support any family that ships? Condensed from the kickoff research. Sources are
named inline; versions were read on crates.io and GitHub on this date.

## Scale anchors

- vLLM's MVP: one model family, one custom kernel, everything else PyTorch, one
  PhD student, first commit 2023-02-09, v0.1.0 June 2023. Today: 615k lines of
  Python, 82k of C++/CUDA, 3,251 contributors (Factory "by the numbers", snapshot
  2026-04-30; State of vLLM 2026 slides). Open-model release cadence is about ten
  days (same slides). That cadence is the permanent cost of "any family".
- vLLM-Omni (late 2026) serves 12 TTS architectures and 14 native transcription
  architectures, with two more through the Transformers backend and Parakeet TDT
  through a plugin. The plugin precomputes the greedy TDT transcript and replays
  forced logits through the decode loop (vLLM PR #41708). Streaming RNNT/TDT is
  still not native in vLLM.
- vLLM TTS under concurrency: TTFB 0.13 s to 0.67 s and RTF 0.47 to 1.40 at 12
  concurrent requests on an H100 (orpheus-streaming #5, open since Aug 2025).
- Rust today: mistral.rs runs LFM3-Audio, LFM3-Omni, Voxtral Realtime and Dia
  (Dia does not stream); Whisper encoder-decoder is an open RFC (#2156). Burn
  community ports: whisper-burn (two), wav2vec-burn, OmniVoice,
  cohere-transcribe-burn, and `kingwingfly/voice` (Whisper STT, GPT-SoVITS TTS,
  RVC, Seed-VC in Burn). Candle ports: qwen3-tts-candle (talker, code predictor,
  Decoder12Hz, streaming), pocket-tts-rs (FlowLM + Mimi, CPU), flow-like's
  any-speech-to-text (21 STT types) and any-tts (6 TTS types). Most predate the
  Burn 0.22 API break. Reference material, not dependencies.

## What the stack already provides

- CubeCL: kernel language, JIT and runtimes (CUDA, HIP, Metal, Vulkan/WebGPU, CPU).
  Self-described alpha; breaking changes between minor versions. 0.11.0 to 0.11.4
  shipped in five weeks; 0.12 is in pre-release. CUDA graph capture and replay
  exist at the client level, with an open pool-aliasing corruption issue when eager
  ops interleave with replays (cubecl #1612, Sept 2026; Burn #4838 open).
- CubeK (split out Dec 2025): matmul (MMA, TMA, multi-stage), attention (dense or
  packed queries; per-sequence or paged KV with page tables; float or
  packed-quantized cache; several combinations explicitly declined), convolution
  (im2col, MMA, TMA), reductions, RNG, quantization (q2/q4/q8/fp4, per-block and
  per-tensor). Burn 0.22.1 pins cubecl 0.11.x and cubek 0.3.x.
- Burn 0.22: no backend generics, graph capture crate for exporters, LoRA, the
  burnpack record format, `burn-signal` with rfft, irfft, stft, istft as native
  CubeCL kernels. burn-cubecl overrides conv_transpose2d and 3d but not 1d, so
  transposed conv1d falls to the generic path. Every codec decoder is built on
  strided transposed conv1d. Polyphase (reshape to channels x stride, GEMM,
  overlap-add) is the intended workaround.

## Four scheduler paradigms, not one

1. Whisper-class encoder-decoder: encoder-bound, fixed 30 s windows. Paged KV buys
   little. Batching fixed shapes, VAD-chunked long-form and a cheap decoder is 90
   percent of it. Reference: 411x RTF for Whisper-turbo on an RTX 5090 through
   vLLM (uttera-stt-vllm).
2. LLM-backed autoregressive audio tokens (Orpheus, Qwen3-TTS, VoxCPM2, Dia,
   LFM3-Audio, Voxtral, Qwen3-ASR): continuous batching, paged KV, frame-level
   streaming emission. This is the vLLM part.
3. Flow-matching TTS (F5, CosyVoice3, Kokoro, Fish S2): N ODE steps with CFG, no KV
   cache. A batch queue with length buckets and one shared sampler.
4. Streaming RNNT/TDT/CTC (zipformer, Parakeet, Nemotron 3.5 ASR): per-stream
   state caches, chunk cadence, endpointing. The rabbit hole.

## What makes a new family cheap

About a dozen building blocks cover every family above: conv1d/2d including
depthwise and transposed, linear, attention variants with RoPE, MRoPE and ALiBi,
norms with weight-norm folded at load, SiLU, GELU and Snake, embedding, STFT and
iSTFT, RVQ lookup, a shared CFM sampler, a shared AR sampler, vocoder blocks. A
family that composes existing blocks is two to five days: a Burn module, a
weight-mapping file through burn-store, a config parser, golden tests. One that
introduces a new codec, attention variant or vocoder is two to four weeks.

Frontends: the `tokenizers` crate, espeak-ng G2P bindings, three feature
extractors (Whisper mel, kaldi fbank, Mimi), a Silero VAD port, rubato for
resampling, symphonia for decoding. Static shapes are a feature: bucket by shape,
capture per bucket.

The conformance harness is the real enabler: golden logits and PCM from the
PyTorch reference at fp32 and bf16 tolerances, plus property tests (streaming
equals offline within tolerance, batch-size invariance, chunk-boundary
invariance).

## Time, solo, full-time (judgment, plus or minus 50 percent)

- Weeks 1 to 3: perf gate.
- Weeks 3 to 12: Whisper-class STT server (batching, VAD-chunked long-form,
  timestamps, OpenAI endpoints, int8).
- Weeks 12 to 24: LLM-backed AR TTS with continuous batching and streaming codec
  emission.
- Weeks 24 to 34: streaming STT.
- Weeks 34 to 42: flow-matching TTS.
- Weeks 42 to 52: hardening (int4 and int8, ROCm and CUDA parity, autotune
  tables, metrics).

Eight to fourteen months to a v1 covering four paradigms and 15 to 20 families;
18 to 24+ months to vLLM-grade robustness; 40k to 80k lines of Rust plus tests.
Three strong people: four to six months to v1. The estimate blows up on CubeCL
churn, gfx1151 tuning time, and the streaming STT rabbit hole.

## Cut from v1

Tensor and pipeline parallel, speculative decoding, multi-LoRA hot-swap,
disaggregated prefill, real prefix caching (copy prompt KV for fixed voice
prefixes instead), Metal and Vulkan beyond compile and tests.
