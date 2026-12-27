# colcheia-whisper

The Whisper encoder-decoder model, its preprocessor, and the tokenizer.

## What it does

The crate holds the Whisper encoder, decoder, preprocessor (log-mel
spectrogram), and a greedy decoder with KV cache. It depends on the CubeCL
kernel layer through Burn and compiles for every runtime.

## Invariants

- The window is 30 seconds of 16 kHz mono f32. Shorter audio is padded
  inside the preprocessor; a longer clip is split into 30-second windows
  whose log-mel outputs stack along the batch dimension.
- The mel specification is the Whisper reference's: 80 bins, 25 ms frame
  length, 10 ms stride, 400-sample Hann window. Changing any of them
  changes the numerics; the golden files are computed under this
  specification.
- The checkpoint's weights are F16. The device must be configured to F16
  before any tensor operation; the decoder's KV cache is allocated in the
  device's configured dtype. A device left at its default (F32) would
  allocate the cache at F32 and change the decode's numerics.
- Every tensor created on a device is created on that device from the
  start — the preprocessor's Hann window, the mel filterbank, the
  positional-encoding table, the KV cache. No host-to-device transfer after
  the first forward pass.
- `device_configured_for_checkpoint` must be called before the
  preprocessor, because the preprocessor reads the configured dtype to
  decide whether to create the Hann window and filterbank on the device
  or on the host.
- The KV cache is per-batch: one allocation for the whole batch. A batch
  whose sequences diverge in length is handled by the causal mask, not by
  per-sequence caches.
- The tokenizer's `decode` method is byte-level: it maps token ids to
  UTF-8 bytes and decodes only at segment boundaries. A token-by-token
  decode that calls it per token would produce mojibake for multi-byte
  characters.
- The long-form pipeline borrows `WhisperConfig` immutably; the window
  iterator yields borrowed slices. The borrow checker enforces the
  single-consumer rule.

## Pitfalls

- The mel filterbank is committed in the repository. Regenerating it from
  the reference implementation produces the same values byte for byte only
  when the same Hann window coefficients and the same FFT library are used;
  a different FFT library will produce slightly different filterbank
  values, and the golden cases will fail.
- The positional encoding is a learned parameter, not a sinusoidal table.
  It is loaded from the checkpoint and must not be replaced with a computed
  sinusoid.
- The preprocessor's output dtype is the device's configured dtype. If a
  caller configures the device to F16 after the preprocessor runs, the
  preprocessor's output is still F32 (the Burn backend's default) and the
  encoder receives a mismatched dtype.

## What it does not do

No audio decoding, no resampling, no voice activity detection, no beam
search. The greedy decoder is one token per step; beam search lives in the
harness crate. The tokenizer reads a committed `tokenizer.json` and does
not fetch it from the hub.
