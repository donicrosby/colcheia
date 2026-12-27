# colcheia-voice-activity

A model-independent voice-activity detector: one speech probability per
512-sample frame of 16 kHz audio, with streaming context and recurrent
state carried across frames.

## What it does

Long-form transcription needs to know where speech is; the detector
answers one probability per frame. The crate implements the detector
release's operation list: a spectral convolution over the framed input,
a magnitude step, four convolutions with their activations, a recurrent
cell carrying its state, and a projection. The tensors run on burn with
CubeCL kernels beneath.

Two weights files are supported — the detector release's safetensors
export and the speed baseline's bundled ONNX file — each with its
declared input framing and recurrent cell-row order; the repository
bundles neither. Weights are an operator-supplied input: a loader reads
the file's header first and proves the bidirectional key equality
against the module's parameter census, and only then reads tensor
payloads.

The portable CPU path is always built; the accelerator sits behind the
`accel` feature and is backend-agnostic by construction. Burn compiles
that path only when the consumer enables a runtime feature; this crate
enables none. Which runtimes the accelerator has been measured on is a
record, never an exclusion.

## What lives here

- `framing`: the two weights files' configurations (`DetectorConfig`,
  `WeightsFile`, `CellRowOrder`, `PadSide`).
- `loader`: the key proof (`KeyProof`) and the two weights-file passes
  (`load_network`, `load_network_from_bytes`).
- `network`: the per-frame forward (`VoiceActivityNetwork`).
- `recurrent`: the fused recurrent cell.
- `streaming`: the stateful `VoiceActivityDetector` a caller feeds
  samples to.

The crate names no model and depends on no model's crate; a manifest
scan in the tests keeps it so. Anything that consumes probabilities —
windowing policy, transcription — lives elsewhere:
`colcheia-speech-windowing` and the model crates.

## Using it

Load with `VoiceActivityDetector::from_file` (or `from_bytes`) and the
`DetectorConfig` matching the file (`DetectorConfig::for_file`). Feed
samples in order; each frame's probability carries the running context
and the cell's state. One detector serves one stream; a fresh detector
starts from zero state.

A detector's tensors live on the device it loaded on, and creating them
locks the device's float dtype process-wide. On a device a checkpoint
still has to configure, configure the device first: a detector loaded on
a fresh device locks it at the backend default, and the checkpoint's
configuration is refused after.

## What it does not do

It emits probabilities, never decisions: thresholds and windowing are
`colcheia-speech-windowing`. Weights are never bundled and never
fetched: the caller supplies the file. The device run's record is
`results/device-run.md`.
