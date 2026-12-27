# Whisper encoder

Every module is built from the checkpoint's configuration — the
`config.json`, `generation_config.json` and `preprocessor_config.json` files
beside `model.safetensors` — and the engine refuses a configuration it does
not build. Every dimension the modules are built to — the model width, the
layer and head counts, the mel-bin count, the position tables — is read from
that record rather than compiled into the crate. On every build the attention
call launches the fused routine directly through cubek's selection at the
pins, without the tuner.

Device-run procedures — building the ROCm image, the conformance run,
pre-tuning the autotuner, the RTF measurement — are in
[docs/whisper-device-runs.md](../../docs/whisper-device-runs.md).
