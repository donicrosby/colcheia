# colcheia-whisper

The Whisper speech model on burn: configuration, weights, and inference.

## What it does and why

The crate carries every Whisper-specific module — the encoder, the decoder,
the tokenizer, the configuration record, the weight loader and the long-form
transcription pipeline — built on burn with CubeCL kernels beneath.

Every dimension the modules are built to is read from the checkpoint's
configuration files (`config.json`, `generation_config.json`,
`preprocessor_config.json`) rather than compiled into the crate. The engine
refuses a configuration it does not build, and it cross-checks the
preprocessor record against the embedded Hann window and mel filterbank
before any tensor is created.

The crate defines the Whisper log-mel frontend (`WhisperFrontend`): it turns
raw audio at 16 kHz into the log-mel spectrogram the encoder consumes,
covering the whole 30-second window, enforcing the 400-point window and
128-bin mel specification at construction, and computing on the caller's
burn device.

## What lives here

- **`config.rs`** — the checkpoint configuration records
  (`WhisperModelConfig`, `WhisperCheckpointConfig`,
  `WhisperGenerationConfig`, `WhisperPreprocessorConfig`), the safetensors
  header cross-check, and the provenance guard.
- **`encoder.rs`** — `WhisperEncoder`: the convolutional stem, the
  sinusoidal position encoding and the stacked encoder blocks, each with
  self-attention, feed-forward and two layer norms.
- **`decoder.rs`** — `WhisperDecoder`: the token embedding, the learned
  position encoding and the stacked decoder blocks, each with self-attention,
  cross-attention, feed-forward and three layer norms.
- **`loader.rs`** — `load_encoder` and `load_decoder`: load the checkpoint's
  `model.safetensors` file onto a device, remapping the Hugging Face key
  names to the crate's parameter paths.
- **`long_form.rs`** — `transcribe_long_form` and its variants: the
  voice-activity detector, the sliding-window machine, the frontend, the
  encoder and the timestamped greedy loop composed into one pipeline.
- **`provenance.rs`** — the configuration provenance guard: the expected
  SHA-256 of the configuration files, checked at load time.
- **`tokenizer.json`** — the committed byte-level BPE tokenizer, read by
  `WhisperTokenizer`.

What is Whisper-specific stays here. Shared code lives elsewhere: the audio
decode pipeline in `colcheia-audio-decode`, the serving executor in
`colcheia-executor`, the beam search in `colcheia-beam-search`, and the
sliding-window machine in `colcheia-speech-windowing`.

## Using it

A caller meets the crate in this order:

1. **Read the configuration.** `WhisperCheckpointConfig` reads the
   checkpoint's `config.json`, `generation_config.json` and
   `preprocessor_config.json`. Construction cross-checks the safetensors
   header and the provenance guard.

2. **Configure the device.** `device_configured_for_checkpoint` sets the
   device's default float dtype to F16, matching the checkpoint's dtype.
   It must be called before any tensor is created on the device; the
   decoder's attention cache is allocated in the configured dtype.

3. **Load the weights.** `load_encoder` and `load_decoder` apply the
   checkpoint's `model.safetensors` file to freshly-initialized modules.
   The loader remaps Hugging Face key names (the `model.encoder.` prefix,
   the stem nesting, the LayerNorm spelling) and cross-checks the applied,
   missing and unused tensor counts against the expected values derived from
   the configuration's layer counts. The `_report` variants return the
   counts so a caller can assert them.

4. **Build the frontend.** `WhisperFrontend` is defined in this crate's
   `frontend` module. It embeds a fixed 400-point Hann window and a
   `(128, 201)` mel filterbank; construction cross-checks the preprocessor
   record's `n_fft` and `num_mel_bins` against the embedded arrays and
   refuses a mismatch.

5. **Encode.** `WhisperEncoder::forward` takes a mel spectrogram and returns
   the encoder hidden state. The encoder runs once per 30-second window;
   the long-form pipeline calls it for each window the detector identifies.

6. **Decode.** The decode functions — `greedy_decode`,
   `greedy_decode_timestamped`, `beam_decode` — take the encoder hidden
   state and return token ids. The greedy variants run one forward pass per
   generated token; the beam variant runs `num_beams` parallel beams. The
   tokenizer (`WhisperTokenizer`) converts token ids to text.

7. **Transcribe long-form audio.** `transcribe_long_form` composes the
   detector, the windowing machine, the frontend, the encoder and the
   timestamped greedy loop. It takes the loaded pieces (detector, encoder,
   decoder, frontend, configuration), the raw audio samples and the
   long-form options (`LongFormOptions`), and returns timestamped segments.
   The `_windows` variant returns the per-window tokens; the `_observed`
   variants take a timing observer.

### Invariants

- **The 30-second window.** The preprocessor record's `n_samples` is 30
  seconds at 16 kHz (480,000 samples). Waveforms longer than this are
  windowed by the long-form pipeline; a single window passed to the frontend
  must not exceed it. Shorter waveforms are zero-padded on the right.

- **The mel specification.** The frontend enforces `n_fft` 400 and 128 mel
  bins. The embedded Hann window and mel filterbank are fixed; a checkpoint
  whose preprocessor record disagrees is refused at construction.

- **Dtype.** The checkpoint's weights are F16. The device must be configured
  to F16 before any tensor operation; the decoder's KV cache is allocated in
  the device's configured dtype. A device left at its default (F32) would
  allocate the cache at F32 and change the decode's numerics.

- **Device.** The encoder, decoder and frontend must reside on the same
  device. The loader places them on the device it is given; a caller that
  moves one must move all three.

- **Padding.** Waveforms shorter than `n_samples` are zero-padded on the
  right by the frontend. The caller need not pad; passing an unpadded
  waveform of any length up to `n_samples` is correct.

### Pitfalls

- Calling `device_configured_for_checkpoint` after the first tensor
  operation on the device returns `DeviceError::AlreadyInitialized`. Call it
  first.

- The decoder's KV cache is per-batch. A new decode needs a new cache;
  reusing a cache across decodes produces wrong output.

- The tokenizer's `decode` method strips special tokens by default. The
  transcript text a caller presents should pass through the tokenizer's
  decode, not be assembled from raw token ids.

- The long-form pipeline borrows the loaded pieces mutably (the detector)
  and immutably (the encoder, decoder, frontend). A caller that needs
  concurrent transcriptions must clone the pieces or serialize access.

## What it does not do

The crate does not download checkpoints, manage a model home, or select a
device — those are the caller's or the executor's responsibility. It does
not serve HTTP; the server is `colcheia-audio-server`. It does not decode audio containers or resample; audio decoding is
`colcheia-audio-decode`. It does not run the sliding-window machine or the
voice-activity detector directly; the long-form pipeline composes them.

Performance figures are in the harness results records
(`crates/colcheia-whisper-harness/results/`). Device-run procedures —
building the ROCm image, the conformance run, pre-tuning the autotuner, the
RTF measurement — are in [docs/whisper-device-runs.md](../../docs/whisper-device-runs.md).
