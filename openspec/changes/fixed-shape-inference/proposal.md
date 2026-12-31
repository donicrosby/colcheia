## Why

The current warm-up covers a frontend, encoder and first decoder operation,
not the complete served transcription path. Input-dependent detector tensors,
window uploads and growing decoder attention can reach other kernel shapes
on the first request. A persistent cache does not establish that a fresh
process has prepared every operation it will serve.

## What Changes

- Restrict the served Whisper path to a finite, checkpoint-compatible set of
  waveform, mel, detector and decoder-cache shapes; keep request-dependent
  lengths as host metadata and mask padded decoder cache positions.
- Warm every reachable model-specific combination, including the detector,
  cross-attention initialization and generation to the positional limit,
  before reporting readiness. A device proof, not the existence of a cache
  file, determines whether a request compiles.
- Preserve full-window Whisper frontend padding and the existing long-form
  output contract. Keep the proposed smaller encoder buckets out of the
  serving path until a separate parity-preserving design is established.

## Non-Goals

- Changing the speech-window collector, splitting oversized chunks, or
  widening the current long-form or decoder correctness tolerances.
- Claiming that a different backend, checkpoint or warm-up duration has been
  measured, or adding a backend-specific serving path.
- Batching windows or requests, changing input formats, or adding dependencies.

## Capabilities

### New Capabilities

- `fixed-shape-inference`: bounded tensors and complete warm-up for served
  long-form transcription.

### Modified Capabilities

- `long-form-transcription`: retains its full-window padding and per-window
  semantics while the tensor preparation moves to fixed shapes.
- `voice-activity`: preserves the probability and state contract while serving
  rows at a fixed device extent.
- `audio-serving`: readiness additionally requires the complete served path.

## Impact

The long-form composition, voice-activity detector, decoder attention and
cache, architecture warm-up, and server startup need changes. This change
builds on the existing `engine-executor` architecture and the `probes`
readiness contract: the listener binds after configuration, reports
`503 starting` while loading and warming, and serves only when warm-up
completes. The `engine-executor` bind-after-warm-up statement and its
no-compilation evidence need reconciliation with the `probes` bind-before-load
contract and the complete-path proof when those changes are folded.
