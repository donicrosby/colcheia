# Proposal: `config-driven-model`

## Why

Every dimension the engine's modules are built to is a compile-time constant:
`N_LAYERS = 32`, `D_MODEL = 1280`, `VOCAB_SIZE = 51_866`, the loader's
`ENCODER_TENSOR_COUNT = 487` and `DECODER_TENSOR_COUNT = 100`, the harnesses'
expected shapes. A second checkpoint cannot be loaded, and a performance lever
keyed to any of those numbers cannot be told from one that generalizes. The
performance lane's standing rule — nothing it builds may depend on a constant
of this checkpoint — needs the engine itself to honour it. The store's own
config already carries the rule: "New work may not depend on a constant of one
model checkpoint." This lane makes the engine build its modules from the
checkpoint's own `config.json` and `generation_config.json`, removes the
constants, and proves on the committed checkpoint that nothing the goldens
measure changed.

## What Changes

A new capability `model-configuration`: a record built from `config.json` and
`generation_config.json` beside `model.safetensors`, derived by serde, carrying
every dimension that varies across the Whisper family — model width, layer
counts, head counts, vocabulary size, feed-forward dimensions, position
counts, token IDs, generation constants. The loader's two fixed counts become
formulas of the record, verified against the safetensors header before any
tensor moves. The encoder, decoder, cache, frontend and tokenizer table are
each built from the record; every module constant is either replaced by a
record field, kept as an architecture constant with its source cited, or
moved to where it is used (the harnesses' expected shapes, read from the
record). Fields the reference can build but the engine does not are refused
with an error naming both sides. On the committed checkpoint, every golden
and property passes unchanged; on a second checkpoint's configuration (host
backend only, no GPU), the module tree is built and its state names compared
against the reference's own.

Affected capabilities: `whisper-encoder`, `whisper-decoder`, `whisper-frontend`,
`whisper-checkpoint-loader`, `greedy-decoding`, `conformance-harness`,
`model-configuration`, `performance-gate`, `rtf-measurement`.

## Impact

- Adds `openspec/specs/model-configuration/spec.md`. Modifies the encoder,
  decoder, frontend, loader, greedy-decoding, conformance-harness,
  performance-gate and rtf-measurement specs to
  replace checkpoint-constant requirements with record-driven ones, recording
  this checkpoint's numbers in scenarios as the record of what was measured.
- Removes the `Decoder constants match the checkpoint's dimensions`
  requirement from `whisper-decoder`.
- No timed figure and no GPU measurement: the regression guard runs the
  existing conformance under the crate README's invocation and records it as a
  pin against overreach.
- No change to any recorded figure under `results/`.

## Non-goals

- A second checkpoint on the GPU. INT8 or any dtype other than F16.
  Per-checkpoint frontend arrays (Hann window, filterbank). Any model family
  other than Whisper. `num_beams` from the configuration. Any timed
  measurement or change to a recorded figure.
