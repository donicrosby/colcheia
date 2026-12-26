## Why

The engine serves transcription only. Speech synthesis lands as a first-class
capability on the same executor, checkpoint resolution and serving stack, with
Qwen3-TTS as the model: the QwenLM/Qwen3-TTS repository and the technical
report (arXiv 2601.15621) release the models and both tokenizers under
Apache-2.0, and the 12 Hz family is built for exactly the serving shape this
repository already runs — an autoregressive decoder over discrete speech codes
with a KV cache, a per-frame generation loop, and a causal code-to-waveform
decoder with no look-ahead.

The 12 Hz variant, not the 25 Hz one: the Qwen-TTS-Tokenizer-12Hz runs at
12.5 frames per second with 16 codebooks, the backbone predicts the zeroth
codebook per step and a multi-token prediction module emits the rest, and the
code-to-waveform decoder is a lightweight causal ConvNet that emits audio
immediately (VERIFIED, arXiv 2601.15621 §2.2, §3.1). Real time therefore needs
about 12.5 decoder steps per second of audio. The 25 Hz variant reconstructs
waveforms through a chunk-wise diffusion decoder with look-ahead (VERIFIED,
arXiv 2601.15621 §2.1, §3) and is out of this change.

All three released 12 Hz families land under this one change: CustomVoice
(preset timbres; instruction control at the 1.7B size), Base (voice cloning
from seconds of reference audio), and VoiceDesign (a voice described in
words), in the 0.6B and 1.7B sizes each family releases (VERIFIED,
QwenLM/Qwen3-TTS README, commit 022e286b98fbec7e1e916cb940cdf532cd9f488e).
The engine brings up CustomVoice 0.6B first.

No phonemizer anywhere: text enters as the model's own text tokens and the
model aligns speech to text itself. Nothing from espeak-ng, misaki or any
other front end enters the repository.

Parity comes before serving. The model is sampled and autoregressive, so
waveform identity is not the measure: the oracle is the reference
implementation (`qwen-tts`, PyTorch, pinned release) run in a one-off
container on the device host. Logit-level agreement under teacher forcing
first, then round-trip intelligibility through this repository's own Whisper
and speaker similarity against the reference's output.

If the Qwen3 decoder cannot be brought to parity at the repository's pinned
burn and cubek — the grouped-query attention or the interleaved rotary
embedding proving numerically unreachable and unfixable at the pin — the
fallback named for this change is Kokoro-82M (hexgrad/Kokoro-82M, Apache-2.0,
VERIFIED at the model card): a small non-autoregressive synthesizer whose
blocks the pin already runs, at the cost of the cloning, design and
instruction capabilities this change specifies. The reason for invoking it is
recorded in the parity evidence before any fallback work starts.

## What Changes

- A new model crate `colcheia-qwen3-tts`: the configuration record built from
  each checkpoint's `config.json` and `generation_config.json`, the safetensors
  loader following the whisper checkpoint loader's shape, the byte-level BPE
  text tokenizer over the checkpoint's `vocab.json` and `merges.txt`, the
  talker decoder (dual-track text and codec input, grouped-query attention,
  interleaved rotary embedding, RMSNorm, SwiGLU), the multi-token prediction
  module that fills codebooks 1–15 per frame, and the causal ConvNet
  code-to-waveform decoder. For cloning: the speaker encoder and the
  tokenizer's audio encoder that turn reference audio into the conditioning
  the Base models take. For design: the description prompt path. Registered as
  an executor architecture, resolved from the shared model home.
- The serving crate gains `POST /v1/audio/speech`, OpenAI-compatible where it
  can be, with every departure stated:  non-streaming wav, pcm and mp3 responses and
  streaming raw audio at the model's own packet framing (one packet per four
  frames, about 320 ms), voice selection across preset, clone and description,
  instruction control where the served model honors it, the existing
  authentication, request logging and single-inference admission, and a
  synthesis-specific inference deadline. The served-model table gains a
  modality so each route validates its own subset.
- Clone references are request-scoped on first use and may be stored under a
  name through the voice management routes behind the `stored-voices` feature
  (off by default, on in the serving image). A request naming a stored voice
  skips the reference encode, using the prebuilt voice-clone prompt from the
  reference's own storage format. The biometric-data obligations are stated as
  requirements: deletion works and is proven; no voice content reaches the
  request log; the directory is the operator's to protect and back up.
- Parity and measurement harnesses: teacher-forced logit agreement against the
  pinned reference with the threshold set from a first measurement, round-trip
  WER through the engine's own Whisper, speaker similarity for clones and
  presets, and timing (time to first packet, real-time factor per family and
  size, concurrent streams under batched decode) against the reference
  measured in the same session on the same accelerator.
- Long-form synthesis rides the model's own long-context handling up to its
  recorded position limit, with request caps; no sentence-level chunking.

## Capabilities

### New Capabilities

- `speech-synthesis-model`: the Qwen3-TTS engine — configuration record,
  checkpoint loading, text tokenizer, talker decoder, multi-token prediction,
  code-to-waveform vocoder, voice conditioning for preset, clone and
  description, generation and streaming framing, long-form limits, and
  backend-agnostic operation.
- `speech-synthesis-endpoint`: the `/v1/audio/speech` serving surface —
  request and response contract, voice selection and validation, instruction
  and speed handling, response formats (wav, pcm and mp3), streaming packets, synthesis admission
  and deadlines, clone intake under the request caps, client disconnect, and
  the served-model modality split.
- `synthesis-parity`: the parity oracle — teacher-forced logit agreement per
  family against the pinned reference, round-trip intelligibility, speaker
  similarity, and the sampling conditions recorded with every figure.
- `synthesis-measurement`: the timing record — time to first packet, real-time
  factor per family and size, and concurrent streams, each against a
  same-session reference baseline on the device host.

### Modified Capabilities

None. The transcription serving surface keeps its requirements as they stand:
this change reuses the existing authentication, admission, intake and logging
behaviour in code and adds synthesis requirements under its own capabilities.
The served-model allowlist requirement is route-agnostic as written; the
modality split refines which ids each route accepts without changing that
requirement's text.

## Non-goals

- The 25 Hz tokenizer family and its chunk-wise diffusion decoder, including
  the VoiceEditing model that only exists at 25 Hz.
- Per-user voice stores: the voice store is server-wide and
  operator-managed. Cloned-voice intake and stored-voice retrieval are
  what this change measures.
- Additional compressed formats beyond MP3 (ogg, opus): optional and only
  with permissively licensed encoders at tags.
- Any phonemizer or text-normalization front end.
- Numeric speed beyond the documented mapping: the model takes no numeric rate
parameter; `speed` is mapped to a rate instruction in documented steps
(default 1.0 emits no instruction) and refused with 400 naming `speed`
where the served model takes no rate instruction — never silently ignored.
- Training and fine-tuning of any Qwen3-TTS model.

## Impact

- Crates: new `crates/colcheia-qwen3-tts`; changed `crates/colcheia-audio-server`
  (route, synthesis admission limit, served-model modality, clone intake),
  `crates/colcheia` (registry wiring for the new architecture). The executor
  and its checkpoint resolution are reused as specified; no change to their
  requirements.
- Dependencies: `base64` joins the serving crate at an exact pin (the standard
  crate for the encoding, already present transitively in the lock file),
  recorded in that crate's README. No other new dependency; the burn, cubek
  and cubecl pins are unchanged. The reference oracle (`qwen-tts` at a pinned
  release) never enters the repository's dependency set: it runs only inside
  one-off containers on the device host and is named in the parity evidence.
- Checkpoints: the five released Qwen3-TTS 12 Hz model repositories and the
  tokenizer repository resolve from the shared model home; every artifact is
  Apache-2.0 and the license is recorded where the crate depends on it.
- Device work: every parity run and every measurement runs on the device host
  inside the ROCm container under the existing benchmark discipline; the tasks
  that need the device are named as the device host's.
- Records: measured results land in the new crate's `results/` directory as
  evergreen markdown; raw captures stay out of the repository.
