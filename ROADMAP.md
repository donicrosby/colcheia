# Roadmap

## Release

- **Continuous integration.** GitHub Actions on every push and pull
  request: build, test, lint, and the spec validation gates.
- **Serving image.** A multi-stage Docker image published to GitHub
  Container Registry (GHCR) that carries the binary, its runtime
  userspace, and nothing else.
- **Dependency locking.** Locked GitHub Actions and Dependabot
  configuration so dependencies update through a deliberate bump, not
  a surprise break.
- **License file.** A `LICENSE` file at the repository root.

## Speech synthesis

Qwen3-TTS served alongside Whisper transcription in the same binary.

- **Preset voices with instruction control.** A voice is chosen from a
  preset set; a short instruction text steers delivery — tone, pace,
  emphasis — without training a new voice.
- **Voice cloning.** A reference clip and a text produce speech in that
  voice.
- **Voice design.** A text description of a voice produces speech in
  that voice without a reference clip.
- The small Qwen3-TTS model lands first as the latency tier; the large
  model follows as the quality tier.

## Hardware

- **CUDA performance.** Measure the server's throughput and latency on
  an NVIDIA GPU with the CUDA backend.
- **CPU performance.** Measure the server's throughput and latency on
  the CPU backend.

## Models beyond Whisper

The architecture registry and the executor are model-agnostic by
construction. Additional architectures — speech-to-text models beyond
Whisper, other modalities — register through the same facade and share
the server's intake, admission, and routing.
