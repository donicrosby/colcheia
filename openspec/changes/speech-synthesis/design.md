## Context

The engine runs one served architecture today (Whisper) through an executor
that owns checkpoint resolution, cache-slot allocation and warmup, behind an
audio server with bearer authentication, request-shape intake caps, a
single-inference admission with a bounded queue, and SSE streaming for
transcription. Speech synthesis joins the same stack: a new model crate
registered as an executor architecture, a new route on the same server, and
the same benchmark and conformance discipline.

Sources cited below by short key:

- `[REPORT]` Qwen3-TTS Technical Report, arXiv 2601.15621 (Qwen Team).
- `[REPO]` github.com/QwenLM/Qwen3-TTS, commit
  `022e286b98fbec7e1e916cb940cdf532cd9f488e` (the default branch; the
  repository publishes no tags). Files cited: `README.md`, `LICENSE`,
  `qwen_tts/core/models/modeling_qwen3_tts.py`,
  `qwen_tts/core/models/configuration_qwen3_tts.py`,
  `qwen_tts/core/models/processing_qwen3_tts.py`,
  `qwen_tts/core/tokenizer_12hz/modeling_tokenizer_12hz.py`,
  `qwen_tts/inference/qwen3_tts_model.py`.
- `[HF-*]` Hugging Face repositories at the revisions read (citations, not
  runtime revision defaults):
  - `[HF-CV06]` Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice at
    `85e237c12c027371202489a0ec509ded67b5e4b5`.
  - `[HF-CV17]` Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice at
    `0c0e3051f131929182e2c023b9537f8b1c68adfe`.
  - `[HF-VD17]` Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign at
    `5ecdb67327fd37bb2e042aab12ff7391903235d3`.
  - `[HF-B06]` Qwen/Qwen3-TTS-12Hz-0.6B-Base at
    `5d83992436eae1d760afd27aff78a71d676296fc`.
  - `[HF-B17]` Qwen/Qwen3-TTS-12Hz-1.7B-Base at
    `fd4b254389122332181a7c3db7f27e918eec64e3`.
  - `[HF-TOK]` Qwen/Qwen3-TTS-Tokenizer-12Hz at
    `7dd38ad4e9bad454aae9cd937d0cd577604fe229`.
  The source files, tree inventory, and record's inputs are distinguished in
  the configuration mapping below.
- `[PYPI]` the `qwen-tts` package's PyPI release list (latest 0.1.1).
- `[BURN]` burn at the repository's pin
  `b4c723732f2819c5952df1a54b9f587b6a3e477a`; `[CUBEK]` cubek at
  `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`.
- `[ENGINE]` this repository at the change's base commit: the files named in
  each fact.

## Facts

### Upstream model

- F1 — The models and both tokenizers are released under Apache-2.0.
  VERIFIED (`[REPO]` LICENSE, first line "Apache License / Version 2.0";
  `[REPORT]` abstract).
- F2 — Five 12 Hz checkpoints are released: 0.6B and 1.7B CustomVoice, 0.6B
  and 1.7B Base, 1.7B VoiceDesign, plus the tokenizer repository. Each model
  repository ships `model.safetensors`, `speech_tokenizer/model.safetensors`,
  `config.json`, `generation_config.json`, `preprocessor_config.json`,
  `vocab.json`, `merges.txt`, `tokenizer_config.json`. VERIFIED (`[HF-*]`
  file listings, all five).
- F3 — The 12 Hz tokenizer runs at 12.5 frames per second with 16 codebooks
  (one semantic codebook of 2048 entries, fifteen acoustic RVQ codebooks of
  2048), 24 kHz input and output, 1920-sample down- and up-sampling per frame,
  fully causal encoder and decoder, first-packet emission at 97 ms (0.6B) and
  101 ms (1.7B). VERIFIED (`[REPORT]` §1, §2.2; `[HF-TOK]` config.json:
  `input_sample_rate`/`output_sample_rate` 24000,
  `encode_downsample_rate`/`decode_upsample_rate` 1920,
  `encoder_valid_num_quantizers` 16, `semantic_codebook_size` 4096,
  `codebook_size` 2048).
- F4 — The 12 Hz backbone ingests aggregated codebook features and predicts
  the zeroth codebook per step; a multi-token prediction (MTP) module emits
  the residual codebooks; a Code2Wav module turns frames into waveform. The
  dual-track representation concatenates the textual and acoustic tracks along
  the channel axis, and a learnable speaker encoder is jointly trained with
  the backbone for identity control. VERIFIED (`[REPORT]` §3.1).
- F5 — One speech packet is 4 frames — 320 ms of audio at 12.5 Hz — and the
  12 Hz codec decoder is pure left-context, emitting waveform immediately
  after the frames are available. VERIFIED (`[REPORT]` §3: "we define one
  speech packet as 4 tokens, which means 320 ms of speech per packet").
- F6 — The 25 Hz variant reconstructs waveform through a chunk-wise diffusion
  transformer with look-ahead (its first packet waits on 16 generated tokens
  plus vocoder right context). VERIFIED (`[REPORT]` §2.1, §3). This change
  excludes it.
- F7 — Talker (backbone) shapes, both sizes: 28 layers, 16 query heads and 8
  key/value heads of 128 features (grouped-query attention), RMSNorm ε 1e-6,
  SiLU feed-forward, rotary base 1e6, codec vocabulary 3072, 16 code groups,
  text vocabulary 151936 at text width 2048, maximum positions 32768,
  interleaved multi-section rotary embedding with sections [24, 20, 20] and
  13 position ids per second. 0.6B: width 1024, feed-forward 3072. 1.7B: width
  2048, feed-forward 6144. VERIFIED (`[HF-CV06]`, `[HF-CV17]`, `[HF-VD17]`,
  `[HF-B06]` config.json `talker_config`).
- F8 — The code predictor (MTP module), identical at both sizes: 5 layers,
  width 1024, feed-forward 3072, 16/8 heads of 128, per-codebook vocabulary
  2048, 16 code groups; each generation step embeds the previous codebook's
  token through that step's own embedding table, projects the talker hidden
  state into the predictor width, and reads that step's own output head.
  VERIFIED (`[HF-*]` config.json `code_predictor_config`; `[REPO]`
  modeling_qwen3_tts.py, `Qwen3TTSTalkerCodePredictor.forward` —
  `get_input_embeddings()[generation_steps - 1]`, `lm_head[generation_steps]`).
- F9 — Special token ids: text-track `im_start` 151644, `im_end` 151645,
  `tts_pad` 151671, `tts_bos` 151672, `tts_eos` 151673, assistant role id
  77091; codec-track pad 2148, bos 2149, eos 2150, language ids 2050–2074
  (ten languages plus Beijing and Sichuan dialect ids at the CustomVoice
  sizes), think 2154, nothink 2155, think bos/eos 2156/2157. Preset timbres
  are codec-vocabulary ids: nine speakers (`[HF-CV06]`, `[HF-CV17]`
  config.json `spk_id`, `codec_language_id`; `[REPO]` README speaker table).
  VERIFIED.
- F10 — Sampling defaults: talker and code predictor each sample with
  temperature 0.9, top-k 50, top-p 1.0; repetition penalty 1.05; minimum 2
  new frames; stop at codec eos 2150; the top 1024 codec ids except eos are
  suppressed; `max_new_tokens` defaults to 4096 in the API and 8192 in the
  checkpoint's generation record. VERIFIED (`[HF-CV06]` generation_config.json;
  `[REPO]` modeling_qwen3_tts.py `Qwen3TTSForConditionalGeneration.generate`).
- F11 — Prompt composition: a ChatML assistant prefix on the text track; a
  codec prefill of think/nothink, think-bos, an optional language id and
  think-eos; the voice conditioning (a preset speaker id's embedding, or a
  clone's x-vector embedding, or nothing for design); then codec pad and bos;
  then the dual-track body, where each position's input is the text-track
  embedding (text-vocabulary embedding at width 2048 through a projection
  into the talker width, framed by `tts_bos`/`tts_eos`) added to the codec
  track (the previous frame's aggregated codebook embeddings). In streaming
  mode the two tracks are aligned position by position and trailing text
  states are appended as generation proceeds; in non-streaming mode the whole
  text track is laid down first against codec pad. VERIFIED (`[REPO]`
  modeling_qwen3_tts.py, `generate_talker` and `prepare_inputs_for_generation`);
  the engine's reimplementation is ASSUMED correct until the parity task
  proves it.
- F12 — Voice cloning (Base models): the reference audio yields (i) an
  x-vector from a jointly trained speaker encoder — ECAPA-TDNN shape:
  Res2Net blocks with squeeze-excitation, attentive statistics pooling,
  multi-head attention, fully connected projection to 1024 dimensions, mel
  input at 24 kHz — and/or (ii) in-context conditioning: the tokenizer's
  causal audio encoder turns the reference audio into codec frames placed
  against the reference text. `x_vector_only_mode` uses (i) alone and needs no
  reference transcript, at reduced quality per the reference documentation.
  Clone prompts are reusable across generations. VERIFIED (`[HF-B06]`
  config.json `speaker_encoder_config` — `enc_dim` 1024, `sample_rate` 24000;
  `[HF-B06]` model.safetensors header — `speaker_encoder.blocks/asp/fc/mfa`;
  `[REPO]` modeling_qwen3_tts.py `Qwen3TTSSpeakerEncoder`, README
  `create_voice_clone_prompt`, `x_vector_only_mode`).
- F13 — Preset timbres ship as data with the model in the sense that the
  speaker table is checkpoint configuration: each preset is an id inside the
  codec vocabulary, and the CustomVoice repositories contain no separate
  speaker-embedding artifact (no `speaker_encoder` prefix in their safetensors
  headers). VERIFIED (`[HF-CV06]`, `[HF-CV17]` config.json `spk_id`;
  `[HF-CV06]` model.safetensors header key set: `talker.model`,
  `talker.code_predictor`, `talker.codec_head`, `talker.text_projection`
  only).
- F14 — Instruction control is a property of the served model: 1.7B
  CustomVoice and 1.7B VoiceDesign take instructions; 0.6B CustomVoice and
  both Base sizes take none. VERIFIED (`[REPO]` README released-models table,
  Instruction Control column; `[REPORT]` Table 1, Instruction Following
  column).
- F15 — The text tokenizer is a Qwen2-style byte-level BPE shipped as
  `vocab.json` + `merges.txt`; the reference processor wraps
  `Qwen2TokenizerFast`. VERIFIED (`[REPO]` processing_qwen3_tts.py
  `tokenizer_class`; `[HF-*]` file listings).
- F16 — Long form: the report states stable synthesis beyond ten minutes, and
  the long-context training stage extended the maximum from 8192 to 32768
  tokens, matching the talker's `max_position_embeddings`. VERIFIED as the
  upstream claim (`[REPORT]` §1, §3; `[HF-*]` config.json); the engine's own
  long-form stability is ASSUMED until measured.
- F17 — Reference efficiency on the report's hardware (context, not a target):
  12 Hz 0.6B real-time factor 0.288 at concurrency 1 rising to 0.434 at
  concurrency 6; 1.7B 0.313 to 0.463; language-model time-to-first-packet
  93–328 ms across those concurrencies. VERIFIED as reported figures
  (`[REPORT]` §3, Table 2).
- F18 — The tokenizer's code-to-waveform decoder: latent width 1024,
  codebook embeddings at width 512, a decoder transformer of 8 layers (16
  heads of 64, sliding window 72, rotary base 1e4, RMSNorm ε 1e-5) followed by
  upsampling convolution stacks of rates [8, 5, 4, 3] and ratios [2, 2]
  (product 1920), SiLU activation; the reference decodes in chunks of 300
  frames with 25 frames of left context and drops the context's samples from
  the output. The tokenizer's audio encoder (used for clone references):
  causal convolutions, 12.5 frames per second, 8 transformer layers of 8
  heads, sliding window 250, GELU, 16 valid quantizers of 32. VERIFIED
  (`[HF-TOK]` config.json `decoder_config`/`encoder_config`; `[REPO]`
  modeling_tokenizer_12hz.py `chunked_decode`).

### The pin

- F19 — burn at `[BURN]` ships no Qwen3 model: the decoder is ported by hand,
  as the Whisper decoder was. The blocks exist at the pin: RMSNorm
  (`crates/burn-nn/src/modules/norm/rms.rs`), rotary embedding with a start
  offset for incremental decoding (`crates/burn-nn/src/modules/rope_encoding.rs`
  — plain single-section RoPE), 1-D convolution and transposed convolution
  (`crates/burn-nn/src/modules/conv/`), SiLU and SwiGLU activations
  (`crates/burn-nn/src/activation/`), and the attention entry
  (`burn_tensor::module::attention` with `AttentionModuleOptions`) whose own
  bench at the pin runs Qwen3-8B's grouped-head shape — 32 query heads of 128
  features against 8 key heads — through the same call
  (`crates/burn-backend-tests/benches/attention.rs`, `mod transformer`).
  VERIFIED (sources read at the pin).
- F20 — The engine reaches that attention through `colcheia-layers`'
  `attention_direct`, which wraps the cubek fused-attention kernels with a KV
  cache (`[ENGINE]` crates/colcheia-layers/src/attention_direct.rs; `[CUBEK]`
  kernels). Grouped query shapes (query heads ≠ key/value heads) through this
  wrapper are ASSUMED supported until the talker parity task measures them on
  the device; the pin's own bench exercises the shape through burn's entry.
- F21 — The interleaved multi-section rotary embedding the talker needs
  (sections [24, 20, 20], 13 position ids per second) is not a feature of
  burn-nn's `RotaryEncoding`: the model crate implements it, ported from the
  reference (`[REPO]` modeling_qwen3_tts.py,
  `apply_multimodal_rotary_pos_emb` and the talker attention). VERIFIED that
  the pin lacks it and the reference defines it; the engine's port is ASSUMED
  correct until parity.

### The engine

- F22 — The whisper checkpoint loader's shape, which this change follows: the
  safetensors header is cross-checked against the configuration record before
  any tensor moves; the store applies tensors through a key remapper and a
  PyTorch-to-burn adapter; applied, missing and unused counts are asserted
  against the record (`[ENGINE]` crates/colcheia-whisper/src/loader.rs,
  `load_encoder_report`). VERIFIED.
- F23 — An executor architecture implements `Architecture`: an id, loading
  from a `CheckpointSource`, per-decode cache-slot allocation and reset, and
  warmup shapes (`[ENGINE]` crates/colcheia-executor/src/architecture.rs);
  architectures register in the `ArchitectureRegistry` and resolve checkpoints
  from the shared model home (`[ENGINE]` crates/colcheia-executor/src/
  checkpoints/). VERIFIED.
- F24 — The serving surface: the router exposes `POST
  /v1/audio/transcriptions` and `GET /v1/models` behind bearer authentication
  and a request logger; intake caps the body (25 MiB default), field shapes,
  decoded duration (1800 s) and intake time (60 s); admission runs one
  inference at a time behind a bounded queue (capacity 8, queue wait 30 s,
  inference deadline 600 s, write stall 30 s); the served-model table is one
  constant behind both the models listing and the model validation; the
  transcription stream frames JSON events (`[ENGINE]`
  crates/colcheia-audio-server/src/{lib.rs,intake.rs,admit.rs,models.rs,
  stream.rs}). VERIFIED.
- F25 — The reference oracle: `qwen-tts` on PyPI, latest release 0.1.1; its
  inference wrapper's own docstring states the released package simulates
  streaming text input rather than performing true streaming generation, while
  the model code carries the dual-track streaming composition
  (`[PYPI]`; `[REPO]` qwen3_tts_model.py, `non_streaming_mode`). VERIFIED.
  Parity runs therefore compare teacher-forced steps and free-running
  non-streaming generation against the reference, never a reference streaming
  packet sequence.

## Goals / Non-Goals

Goals: bring up CustomVoice 0.6B end to end first; land all three families
and both sizes under this change; logit-level then perceptual parity against
the pinned reference; OpenAI-compatible serving with stated departures;
timing measured against a same-session reference baseline; backend-agnostic
throughout.

Non-goals: the proposal's Non-goals section carries them (25 Hz family,
compressed formats beyond MP3, phonemizer front end, numeric speed beyond
the documented mapping, training).

## Decisions

- D1 — New model crate `crates/colcheia-qwen3-tts`. Every module specific to
  this model lives in it: the configuration record, loader, text BPE, talker,
  code predictor, vocoder, speaker encoder, clone audio encoder, generation
  loop. Shared primitives stay where they are (`colcheia-layers` attention and
  cache, burn modules); nothing model-named enters a shared crate. Reason: the
  repository's code-layout rule — model-specific code in the model's crate,
  reusable algorithms in shared crates.
- D2 — The engine registers as an executor `Architecture` (F23): checkpoint
  resolution, model-home layout, cache-slot allocation and reset, and warmup
  are reused as specified, with one cache slot per synthesis stream. Reason:
  the executor already owns this lifecycle for Whisper; a second path would
  duplicate slot discipline.
- D3 — Port the 12 Hz family only (F3–F6); CustomVoice 0.6B is brought up
  first and gates the rest: no later stage starts before its teacher-forced
  parity run passes. Reason: the owner's decision; parity early bounds the
  numerical risk (F20, F21) before the peripheral stages invest in it.
- D4 — Preset timbres are read from the checkpoint's configuration record
  (F9, F13): the endpoint's voice allowlist derives from the loaded record,
  never from a list written into the code. Reason: one source of truth; a
  checkpoint update changes the allowlist without an engine edit.
- **D5 — Stored voices behind a feature (served clones without re-encoding
  the reference on every request).** The server stores the reference's
  voice-clone prompt — `ref_code`, `ref_spk_embedding`,
  `x_vector_only_mode`, `icl_mode`, `ref_text` (`VoiceClonePromptItem`
  at qwen-tts 0.1.1) — under a voices directory (`COLCHEIA_VOICE_DIR`,
  default `./voices/` beside the runtime database, created on first use)
  in a file versioned by model id and tokenizer variant, so a model
  change refuses a stored voice made for another. A request whose
  `voice` names a stored voice skips the reference encode entirely; the
  timing record measures what the skip saves.

  The capability is the Cargo feature `stored-voices` of the server, off
  by default and on in the serving image's build (the release change's
  image carries it; this change records that requirement). The endpoint
  gains `POST /v1/voices` (reference audio and text, an optional name;
  `201` with the stored name), `GET /v1/voices` (names only), and
  `DELETE /v1/voices/{name}` (`204`). A name is validated at the
  boundary: `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$` — no path separators,
  no leading dot, no `..`; a name failing the test is a 400. Caps are
  configuration with typed refusals: `COLCHEIA_VOICES_MAX` (count) and
  `COLCHEIA_VOICES_MAX_BYTES` (total store bytes), exceeded → 507 naming
  the variable. A build without `stored-voices` answers 404 on the three
  routes.

  Stored voices are biometric data. The obligations are requirements:
  deletion works and is proven (DELETE returns 204, the file is gone, a
  subsequent GET or POST-by-name returns 404); nothing of a voice's
  content reaches the request log; the directory is the operator's to
  protect and back up. Reason: the owner requires that a clone be served
  without re-encoding its reference on every request; the storage format
  is the reference's own prompt representation, so version-skew is caught
  at the model id; the feature-gate keeps the default binary free of the
  storage surface.
- D6 — Endpoint contract for `POST /v1/audio/speech` (JSON in, audio out):
  `model` (a served synthesis id), `input` (the text), `voice`, `instructions`,
  `response_format` (`wav` | `pcm` | `mp3`, default `wav`),
  `speed` (a number default 1.0, recorded range [0.5, 2.0]; mapped to a
  rate instruction in documented steps per family and size; out of range
  refused 400 naming `speed`; where the served model takes no rate
  instruction a `speed` other than 1.0 SHALL be refused 400 — never
  silently ignored; the mapping table and the per-family verified-at-tag
  facts are the decision record below),
  `stream` (boolean), plus the extensions the
  OpenAI shape has no field for: `language` (optional, defaults to the model's
  automatic selection), `reference_audio` (base64 audio bytes for clones),
  `reference_text` (its transcript; required unless x-vector-only), and
  `reference_mode` (`x_vector_only` | `in_context`, default `in_context`).
  `voice` semantics follow the served model: CustomVoice — a preset name from
  the record (required); Base — omitted (the reference fields carry the
  voice); VoiceDesign — the natural-language description of the voice
  (required). `instructions` is honored on the models that take instruction
  control (F14) and refused with 400 on those that do not. An empty or
  whitespace-only `input` and a `language` the served model's record does
  not list are client faults refused at the boundary with 400 naming the
  field. Every departure from the OpenAI contract is stated in the endpoint
  capability. Reason:
  compatible where the model honors it, explicit elsewhere; a refused field
  beats a silently ignored one.

  **Speed mapping table** (verified at qwen-tts 0.1.1, PyPI — no numeric
  rate parameter exists at the tag; rate is controlled through the
  `instruct` text only). The mapping is a step function with no finer
  control:

  | Family | Size | Takes instruct | Rate behavior |
  |---|---|---|---|
  | CustomVoice | 1.7B | yes | Instruction appended to `instruct` |
  | CustomVoice | 0.6B | no (reference forces `instruct = None`) | `speed != 1.0` refused 400 |
  | Base (clone) | both | no (no `instruct` parameter in generate signature) | `speed != 1.0` refused 400 |
  | VoiceDesign | 1.7B | required (`instruct` is positional) | Instruction embedded; out of the change's scope |

  | Speed range | Rate instruction |
  |---|---|
  | [0.50, 0.80) | Speak very slowly. |
  | [0.80, 0.95) | Speak slowly. |
  | [0.95, 1.05] | _(no instruction)_ |
  | (1.05, 1.50] | Speak quickly. |
  | (1.50, 2.00] | Speak very quickly. |

  The achieved rate is qualitative — the server does not measure or
  guarantee it.
- D7 — Served synthesis ids: `qwen3-tts-customvoice-0.6`,
  `qwen3-tts-customvoice-1.7`, `qwen3-tts-base-0.6`, `qwen3-tts-base-1.7`,
  `qwen3-tts-voicedesign-1.7`. The served-model table gains a modality
  (transcription | synthesis); each route validates model ids against its own
  modality's subset, and the models listing reports both. Reason: ids read as
  what they serve; the modality split keeps a synthesis id out of the
  transcription route and conversely.
- D8 — Streaming framing: one packet per four frames — about 320 ms of audio
  (F5) — written as chunked-transfer raw pcm (s16le, 24 kHz, mono). `wav` is
  non-streaming only, since a wav header states a length the stream does not
  know yet. The transcription stream's JSON-event framing does not apply: an
  audio stream carries audio. Reason: the model's own packet definition; the
  OpenAI speech endpoint's streaming shape is bytes, not events.
- D9 — Admission: the single-inference worker and bounded queue are unchanged;
  the limits configuration gains a synthesis inference deadline
  (`max_synthesis`, environment-configurable, default 600 s) and a synthesis
  batch cap (`max_synthesis_streams`, default 6). The default is the figure
  the server's inference deadline already uses (F24), so the worker's two
  availability limits form one consistent pair, and the arithmetic holds at
  the reference figures: the API default for generation length stays 4096
  frames (F10) — about 328 s of audio at 12.5 frames per second (F3), about
  152 s to generate at the worst reference real-time factor, the 1.7B's
  0.463 at concurrency 6 (F17), which is the default batch cap — and even
  the long-form limit's 8192 frames (D12), about 655 s of audio, is about
  303 s: both inside 600 s. A 300 s default would sit below that 8192-frame
  corner, so a maximal 1.7B request could answer 503 in the default
  configuration. A synthesis that passes its deadline is answered 503 and
  abandoned at the next packet boundary. The reference figures bound the
  worst case but are not a promise: the timing stage measures the engine's
  own real-time factor per family and size before this default is relied on,
  and that stage's record states this reconciliation again with the measured
  figures. Reason: the deadline must bound the longest legitimate synthesis
  without letting a runaway hold the worker, and one figure shared with the
  inference deadline keeps the two availability limits consistent.
- D10 — Concurrent streams are served as one batched decode: the worker
  composes the admitted synthesis streams into a single batched generation
  (cache slots carry batch rows, the pattern beam decoding already uses), and
  the batch yields to the scheduler at every packet boundary so a queued
  transcription can interleave and a newly admitted stream can join the next
  composition. Each stream keeps its slot across yields. Reason: the
  reference's concurrency behaviour (F17) presumes batching; yielding keeps
  the single-worker admission invariant and bounds transcription latency
  behind one packet of work. The yield-and-join mechanism is engine work of
  this change, ASSUMED sound until the concurrency task measures it.
- D11 — Client disconnect: when a streaming client's connection closes, that
  stream's generation stops at the next packet boundary and its slot is
  released; the remaining streams continue. This departs from the
  transcription rule that an in-flight composition runs to completion: a
  synthesis runs for minutes, and completing a dead stream would hold the
  single worker on output nobody reads. Reason: stated departure, bounded
  waste.
- D12 — Long form rides the model's own handling (F16): no sentence-level
  chunking. Limits: the prompt plus generated frames must fit the talker's
  32768 positions, generation is capped at the record's `max_new_tokens`
  (8192 frames), and the endpoint refuses an `input` whose tokens cannot fit
  the prompt budget with a 400 naming the bound. Reason: the report's evidence
  is for single-generation long form; chunking adds a second code path and
  boundary artifacts for no measured gain.
- D13 — Parity, staged. Stage A (per family, per size): teacher-forced
  per-step logit agreement — the reference's talker codebook-0 logits and the
  code predictor's per-codebook logits against the engine's for identical
  prefixes, in fp32, threshold set from the first measurement the way the
  Whisper parity thresholds were set. Stage B (perceptual): round-trip WER —
  the engine's synthesized audio transcribed by this repository's own Whisper
  against the fixture texts — and speaker similarity for clones and presets,
  the cosine distance between x-vectors the reference's own speaker encoder
  extracts from the reference's and the engine's audio for the same input.
  Sampling controls (temperature, top-k, top-p, repetition penalty, seed) and
  the precision and runtime are recorded with every figure. The oracle is
  `qwen-tts` 0.1.1 (`[PYPI]`) in a one-off container on the device host —
  never inside a live container, never on a billable resource. Reason: a
  sampled autoregressive model has no waveform identity to compare; logit
  agreement localizes numerical drift, perceptual metrics prove the product.
- D14 — Fixtures: committed fixtures stay small — short utterances' inputs
  with reference logits, codes and waveform slices — generated on CPU in a
  one-off container from the pinned reference by a script under the new
  crate's `scripts/`, justified in its commit body like the whisper golden
  generator. Large arrays are not committed; their hashes ride the parity
  record. Reason: the whisper golden discipline, already proven in this
  repository.
- D15 — The text tokenizer is implemented in the model crate directly over
  `vocab.json` + `merges.txt` (byte-level BPE, Qwen2 merge order), with a
  parity test against fixtures from the reference processor. The whisper
  crate's tokenizer is not reused: it reads a `tokenizer.json` the Qwen
  checkpoints do not ship (F15). Reason: different artifact formats; keeping
  each model's tokenizer in its own crate.
- D16 — Output encoding: pcm s16le 24 kHz mono, wav as its container for
  non-streaming responses, and mp3 (MPEG-2 layer III, 24 kHz mono, 64 kbps
  CBR, content type `audio/mpeg`) behind the server's `mp3` Cargo feature
  (off by default, on in the serving image). The serving crate's encode
  module grows the synthesis writer beside the transcription writers. The
  encode runs on the CPU after synthesis, per finalized audio (the
  streaming writer encodes each packet boundary; the non-streaming writer
  encodes at close), within the timing stage's write deadline. The timing
  record carries the encode cost. Other compressed formats (ogg, opus) are
  listed as optional and only with permissively licensed encoders at tags.
- D17 — `response_format` default: `wav`, not the OpenAI default (`mp3`),
  because wav is the format a parity test consumes and the format always
  available regardless of the mp3 feature gate. The three supported formats
  are listed in the 400 response when an unknown one is requested.
- DM — MP3 encoder license decision. At tags read on 2026-12-26:
  `mp3lame-encoder` 0.3.0 (crates.io, LGPL-3.0) vendors LAME inside
  `mp3lame-sys` under `lame/` and compiles it statically via `cc` — no
  system-link feature. `shine-rs` 0.1.6 (crates.io, LGPL-2.0) is a
  pure-Rust port, statically linked. Neither is maintainably permissive;
  both carry an LGPL license that forbids static linking into a binary
  the posture requires to be free of copyleft code (the espeak-ng
  precedent). The reached decision: LAME (libmp3lame 3.100, LGPL v2 per
  its COPYING, the license text ("Link to LAME as separate library …
  dynamically linked") explicitly blesses dynamic linking) through a
  `libmp3lame-sys`-style crate linking the system library dynamically,
  behind the server's `mp3` feature (off by default). The serving image
  installs the `libmp3lame0` Debian package. Other compressed formats
  (ogg, opus) are listed as optional and only with permissively licensed
  encoders at tags (e.g. audiopus 0.3.0-rc.0 ISC, libopus BSD).

  Bitrate: 64 kbps CBR, MPEG-2 layer III at 24 kHz mono (the model's
  native sample rate, verified at the tokenizer tag — no resampling).
  64 kbps is above the speech-bandwidth transparency knee at 24 kHz and
  keeps voice-bridge payloads small.
- D18 — Streaming packet decode: the vocoder runs incrementally at packet
  granularity with its own left-context state (its transformer window is 72
  frames and it is pure left-context, F5, F18), rather than the reference's
  300-frame offline chunks. The equivalence of incremental and chunked decode
  within tolerance is a parity obligation of the vocoder task. Reason: a
  320 ms packet cannot wait for a 24 s chunk.

- D19 — Talker attention cache: prefix-then-steps writes on the bucketed
  self-attention cache. After the fixed-shape inference change (#93) the shared
  `KVCache::write_self` accepts exactly one position per call and returns
  `SelfAttentionStep` (a bucket-sized view plus the fixed-depth `AttentionCache`).
  The talker writes its full prompt — text tokens plus codec prefill frames — as
  a single forward pass with `seq > 1` positions, then generates codebook tokens
  one position at a time. The prompt prefill needs a multi-position write.

  **The write: `write_self_prefix`** (`crates/colcheia-layers/src/cache.rs`,
  new method). Writes `positions` key/value pairs at the current committed
  length `[self.len, self.len + positions)` and returns the same
  `SelfAttentionStep` as `write_self`. The bucket end is
  `bucket_end(self.len + positions)` — the smallest from `position_bucket_ends`
  (cache.rs:34) that holds the new fill level. The method does not advance
  `self.len`; the caller calls `advance_by(positions)` after the forward pass.

  Shared invariants with `write_self` (cache.rs:232):
  - Writes at `self.len` (no gap allowed); `start = self.len` (cache.rs:264)
  - Returns `Err(CacheError::CapacityExceeded)` when `self.len + positions >
    self.capacity` (cache.rs:242-248)
  - Returns `Err(CacheError::InvalidLayer)` for a layer not in the cache
    (cache.rs:250-255)
  - The returned `SelfAttentionStep` carries a bucket view `[0..bucket)` from
    the owning cache tensor (cache.rs:275-278)
  - The returned `AttentionCache::lengths` carries `end` filled positions
    (cache.rs:271-274) — unfilled slots inside the bucket view are masked and
    never reach the result
  - Does NOT advance `self.len` (cache.rs:465: "writing does not advance the
    cache") — the caller calls `advance_by(positions)`

  Differing invariants:
  - Accepts any `positions >= 1` where `self.len + positions <= self.capacity`,
    rather than rejecting `positions != 1` (cache.rs:256-262)
  - The caller must call `advance_by(positions)` after the forward pass;
    `advance()` is unchanged and advances by 1 (cache.rs:175-183)

  **`advance_by(n)`** (cache.rs:175, new method). Commits `n` positions:
  `self.len = self.len.checked_add(n)` with the same `CapacityExceeded` guard.
  `advance()` becomes `advance_by(1)`.

  **Bucket ends for prompts.** Prompt lengths vary per request (text tokens
  plus 0–N codec prefill frames). The same `position_bucket_ends` table
  (cache.rs:34-51) is used for prefix extents. With `max_prefix_len` read
  from the checkpoint's `max_position_embeddings`, the bucket ends are
  `position_bucket_ends(max_prefix_len)`: for a 448-position capacity,
  `[16, 32, 64, 128, 256, 448]`. A prefix of 50 positions lands in the 64
  bucket; 75 lands in 128. No separate prefix bucket table is needed — the
  decode step positions after the prefix use the same buckets.

  Kernel-count consequence: the prefix forward pass uses attention score shape
  `[batch, heads, prefix_len, bucket]` instead of the decode step's
  `[batch, heads, 1, bucket]`. Each prefix bucket adds one distinct kernel
  shape to the warm-up set (at most `len(bucket_ends)` shapes).

  **Decode steps after the prefix.** After the prefix write and
  `advance_by(prefix_len)`, each talker step writes one position with
  `write_self` (1 position) and advances with `advance`. The unfilled tail
  (positions `[filled, bucket)`) is zero after `reset()`
  (`fill_unfilled_self_slots(0.0)`, cache.rs:212-215), and masked regardless.
  `SelfAttentionStep`'s struct-level doc at cache.rs:55-69 states "its
  `lengths` tensor carries the filled length `L` as data and its `depth` is
  the bucket end. The portable fallback builds the `[batch, heads, seq_q,
  bucket]` boolean mask from `lengths` and masks every position at or beyond
  `L` — the unfilled tail, whose values never reach the scores".

  **Warm-up.** Warm-up uses the same discipline as the transcription decoder:
  the requirement "Readiness follows complete served-path warm-up"
  (`openspec/changes/fixed-shape-inference/specs/fixed-shape-inference/spec.md:82`)
  applies. The talker's architecture returns
  `WarmupShape` entries: `talker:prefix:<N>` per prefix bucket and
  `talker:decode:<N>` per decode bucket, in the order the served path
  encounters them. The warm-up function runs the real talker forward pass
  through each shape: for prefix shapes, a dummy input of the bucket length
  with a fresh cache; for decode shapes, one step at that bucket position.
  The enumeration is described in task 2.6 of the task list.

  **Compatibility with the Whisper decoder spec.** The Whisper decoder spec
  (`openspec/specs/whisper-decoder/spec.md`, requirement "Incremental cache
  writes accept exactly one position") is unchanged. The Whisper decoder
  continues to write one position per step through `write_self`, which still
  carries the `positions != 1` guard (cache.rs:256). `write_self_prefix` is
  a separate API surface used only by the talker; it does not modify
  `write_self`. No delta to the Whisper decoder spec is needed.

## Configuration record and checkpoint files

The record has two typed, visibly separate parts. `checkpoint` contains values
read from the three files below; `architecture` contains the documented
constants below, not values attributed to a checkpoint. A Base record has a
speaker-encoder component; other families do not. Consumers use these parts
rather than supplying unrecorded dimensions or silently substituting numeric
fallbacks. Parsing, unsupported settings, and missing required fields produce
typed errors before tensor loading. The revision in a source citation is not
a runtime revision default: resolution continues to use the configured
checkpoint and shared model home.

### Checkpoint configuration inventory

VERIFIED: the recursive `[HF-CV06]` tree at the cited revision contains these
configuration files. The record reads only the first three; the other files
were inspected but do not supply configuration-record fields:

| File | Record reads it? | Role |
| --- | --- | --- |
| `config.json` | Yes | Family, talker, predictor, text and codec IDs and tables. |
| `generation_config.json` | Yes | Generation defaults, including subtalker defaults. |
| `speech_tokenizer/config.json` | Yes | Codec encoder and decoder, rates and quantizers. |
| `preprocessor_config.json` | No | Processor padding metadata, not speaker mel parameters. |
| `speech_tokenizer/configuration.json` | No | Framework and task metadata. |
| `speech_tokenizer/preprocessor_config.json` | No | Waveform feature-extractor metadata. |
| `tokenizer_config.json` | No | Text-tokenizer metadata; the tokenizer, not this record, consumes it. |

`vocab.json` and `merges.txt` are text-tokenizer data, not configuration
files read by the record. The tables below enumerate the complete JSON object
structure at `[HF-CV06]`, including keys the record does not consume. A path
begins at the named file's root; a dot separates object members. Arrays are
leaves unless their element structure is stated. Unknown metadata does not
supply model dimensions. VERIFIED means the source file was read at the
revision above; it does not mean this repository's implementation has run.

### Complete configuration object structure

VERIFIED (`[HF-CV06]` `config.json`): the root keys are `architectures`,
`assistant_token_id`, `im_end_token_id`, `im_start_token_id`,
`tts_bos_token_id`, `tts_eos_token_id`, `tts_pad_token_id`, `model_type`,
`tokenizer_type`, `tts_model_size`, `tts_model_type`, `talker_config`, and
`transformers_version`. `talker_config` has these members:

- `attention_bias`, `attention_dropout`, `code_predictor_config`,
  `codec_bos_id`, `codec_eos_token_id`, `codec_think_id`,
  `codec_language_id`, `codec_nothink_id`, `codec_pad_id`,
  `codec_think_bos_id`, `codec_think_eos_id`, `spk_id`, `spk_is_dialect`;
- `head_dim`, `hidden_act`, `hidden_size`, `initializer_range`,
  `intermediate_size`, `max_position_embeddings`, `model_type`,
  `num_attention_heads`, `num_code_groups`, `num_hidden_layers`,
  `num_key_value_heads`, `position_id_per_seconds`, `rms_norm_eps`,
  `rope_scaling`, `rope_theta`, `sliding_window`, `text_hidden_size`,
  `text_vocab_size`, `use_cache`, `use_sliding_window`, and `vocab_size`.

`talker_config.rope_scaling` has `interleaved`, `mrope_section`, `rope_type`,
and `type`. `talker_config.codec_language_id`, `spk_id`, and
`spk_is_dialect` are string-keyed maps, with the entries in the mapping
below. `talker_config.code_predictor_config` has these members:

- `_name_or_path`, `add_cross_attention`, `architectures`, `attention_bias`,
  `attention_dropout`, `bad_words_ids`, `begin_suppress_tokens`,
  `bos_token_id`, `chunk_size_feed_forward`, `cross_attention_hidden_size`,
  `decoder_start_token_id`, `diversity_penalty`, `do_sample`,
  `early_stopping`, `encoder_no_repeat_ngram_size`, `eos_token_id`,
  `exponential_decay_length_penalty`, `finetuning_task`,
  `forced_bos_token_id`, `forced_eos_token_id`, `head_dim`, `hidden_act`,
  `hidden_size`, `id2label`, `initializer_range`, `intermediate_size`,
  `is_decoder`, `is_encoder_decoder`, `label2id`, `layer_types`,
  `length_penalty`, `max_length`, `max_position_embeddings`,
  `max_window_layers`, `min_length`, `model_type`, `no_repeat_ngram_size`;
- `num_attention_heads`, `num_beam_groups`, `num_beams`, `num_code_groups`,
  `num_hidden_layers`, `num_key_value_heads`, `num_return_sequences`,
  `output_attentions`, `output_hidden_states`, `output_scores`,
  `pad_token_id`, `prefix`, `problem_type`, `pruned_heads`,
  `remove_invalid_values`, `repetition_penalty`, `return_dict`,
  `return_dict_in_generate`, `rms_norm_eps`, `rope_scaling`, `rope_theta`,
  `sep_token_id`, `sliding_window`, `suppress_tokens`,
  `task_specific_params`, `temperature`, `tf_legacy_loss`,
  `tie_encoder_decoder`, `tie_word_embeddings`, `tokenizer_class`, `top_k`,
  `top_p`, `dtype`, `torchscript`, `typical_p`, `use_bfloat16`, `use_cache`,
  `use_sliding_window`, and `vocab_size`.

The predictor's `id2label` contains keys `0` and `1`, `label2id` contains
`LABEL_0` and `LABEL_1`, and `pruned_heads` is empty; `rope_scaling` and
`task_specific_params` are null at this revision. The predictor's generic
sampling-looking metadata is not the synthesis sampling default: those
defaults come from `generation_config.json`.

VERIFIED (`[HF-CV06]` `generation_config.json`): its complete root key set is
`do_sample`, `repetition_penalty`, `temperature`, `top_p`, `top_k`,
`subtalker_dosample`, `subtalker_temperature`, `subtalker_top_p`,
`subtalker_top_k`, and `max_new_tokens`; it contains no nested objects.

VERIFIED (`[HF-CV06]` `speech_tokenizer/config.json`): root keys are
`architectures`, `model_type`, `encoder_valid_num_quantizers`,
`input_sample_rate`, `output_sample_rate`, `decode_upsample_rate`,
`encode_downsample_rate`, `decoder_config`, `encoder_config`, and
`transformers_version`. `decoder_config` contains `attention_bias`,
`attention_dropout`, `latent_dim`, `codebook_dim`, `codebook_size`,
`decoder_dim`, `hidden_act`, `hidden_size`, `intermediate_size`,
`layer_scale_initial_scale`, `max_position_embeddings`, `head_dim`,
`num_attention_heads`, `num_hidden_layers`, `num_key_value_heads`,
`num_quantizers`, `num_semantic_quantizers`, `rms_norm_eps`, `rope_theta`,
`semantic_codebook_size`, `sliding_window`, `upsample_rates`,
`upsampling_ratios`, and `vector_quantization_hidden_dimension`.
`encoder_config` contains `_frame_rate`, `attention_bias`,
`attention_dropout`, `audio_channels`, `codebook_dim`, `codebook_size`,
`compress`, `dilation_growth_rate`, `dtype`, `head_dim`, `hidden_act`,
`hidden_size`, `initializer_range`, `intermediate_size`, `kernel_size`,
`last_kernel_size`, `layer_scale_initial_scale`, `max_position_embeddings`,
`norm_eps`, `normalize`, `num_attention_heads`, `num_filters`,
`num_hidden_layers`, `num_key_value_heads`, `num_quantizers`,
`num_residual_layers`, `num_semantic_quantizers`, `pad_mode`,
`residual_kernel_size`, `rope_theta` (`encoder_config.rope_theta`, 10000.0),
`sampling_rate`, `sliding_window`,
`transformers_version`, `trim_right_ratio`, `upsample_groups`,
`upsampling_ratios`, `use_cache`, `use_causal_conv`, `use_conv_shortcut`,
`use_streaming`, and `vector_quantization_hidden_dimension`. Neither nested
object contains another object at this revision.

VERIFIED (`[HF-CV06]` `config.json` and `speech_tokenizer/config.json`):
`talker_config.rope_theta` is 1000000 and `encoder_config.rope_theta` is
10000.0 in the released CustomVoice 0.6B checkpoint.

### Checkpoint-read fields

The following values are examples from the cited files, not fixed dimensions
for every checkpoint. Each mapping names the exact JSON path from which that
field is read. The two attention widths are independent: `hidden_size` need
not equal `num_attention_heads * head_dim`.

| Record fields | File and exact paths | `[HF-CV06]` values |
| --- | --- | --- |
| Family, size, model and tokenizer kind | `config.json`: `tts_model_type`, `tts_model_size`, `model_type`, `tokenizer_type` | `custom_voice`, `0b6`, `qwen3_tts`, `qwen3_tts_tokenizer_12hz` |
| Talker layers, width, FFN | `config.json`: `talker_config.num_hidden_layers`, `talker_config.hidden_size`, `talker_config.intermediate_size` | 28, 1024, 3072 |
| Talker query heads, KV heads, head dimension | `config.json`: `talker_config.num_attention_heads`, `talker_config.num_key_value_heads`, `talker_config.head_dim` | 16, 8, 128 |
| Talker vocabulary, groups, text vocabulary and width | `config.json`: `talker_config.vocab_size`, `talker_config.num_code_groups`, `talker_config.text_vocab_size`, `talker_config.text_hidden_size` | 3072, 16, 151936, 2048 |
| Talker positions, normalization, activation, RoPE | `config.json`: `talker_config.max_position_embeddings`, `talker_config.rms_norm_eps`, `talker_config.hidden_act`, `talker_config.rope_theta`, `talker_config.rope_scaling.interleaved`, `talker_config.rope_scaling.mrope_section`, `talker_config.rope_scaling.rope_type`, `talker_config.rope_scaling.type` | 32768, 1e-6, `silu`, 1000000, true, [24,20,20], `default`, `default` |
| Predictor layers, width, FFN | `config.json`: `talker_config.code_predictor_config.num_hidden_layers`, `talker_config.code_predictor_config.hidden_size`, `talker_config.code_predictor_config.intermediate_size` | 5, 1024, 3072 |
| Predictor query heads, KV heads, head dimension | `config.json`: `talker_config.code_predictor_config.num_attention_heads`, `talker_config.code_predictor_config.num_key_value_heads`, `talker_config.code_predictor_config.head_dim` | 16, 8, 128 |
| Predictor vocabulary, groups, positions, normalization and RoPE | `config.json`: `talker_config.code_predictor_config.vocab_size`, `talker_config.code_predictor_config.num_code_groups`, `talker_config.code_predictor_config.max_position_embeddings`, `talker_config.code_predictor_config.rms_norm_eps`, `talker_config.code_predictor_config.rope_theta`, `talker_config.code_predictor_config.rope_scaling`, `talker_config.code_predictor_config.layer_types` | 2048, 16, 65536, 1e-6, 1000000, null, five `full_attention` entries |
| Text special IDs | `config.json`: `assistant_token_id`, `im_start_token_id`, `im_end_token_id`, `tts_bos_token_id`, `tts_eos_token_id`, `tts_pad_token_id` | 77091, 151644, 151645, 151672, 151673, 151671 |
| Codec special IDs | `config.json`: `talker_config.codec_bos_id`, `talker_config.codec_eos_token_id`, `talker_config.codec_pad_id`, `talker_config.codec_think_id`, `talker_config.codec_nothink_id`, `talker_config.codec_think_bos_id`, `talker_config.codec_think_eos_id` | 2149, 2150, 2148, 2154, 2155, 2156, 2157 |
| Talker sampling | `generation_config.json`: `do_sample`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `max_new_tokens` | true, 0.9, 50, 1.0, 1.05, 8192 |
| Predictor sampling | `generation_config.json`: `subtalker_dosample`, `subtalker_temperature`, `subtalker_top_k`, `subtalker_top_p` | true, 0.9, 50, 1.0 |
| Encoder `rope_theta` | `speech_tokenizer/config.json`: `encoder_config.rope_theta` | 10000.0 |
| Rates, valid quantizers | `speech_tokenizer/config.json`: `input_sample_rate`, `output_sample_rate`, `encode_downsample_rate`, `decode_upsample_rate`, `encoder_valid_num_quantizers` | 24000, 24000, 1920, 1920, 16 |
| Vocoder transformer | `speech_tokenizer/config.json`: `decoder_config.num_hidden_layers`, `decoder_config.hidden_size`, `decoder_config.intermediate_size`, `decoder_config.num_attention_heads`, `decoder_config.num_key_value_heads`, `decoder_config.head_dim`, `decoder_config.max_position_embeddings`, `decoder_config.sliding_window` | 8, 512, 1024, 16, 16, 64, 8000, 72 |
| Vocoder quantizers and widths | `speech_tokenizer/config.json`: `decoder_config.num_quantizers`, `decoder_config.num_semantic_quantizers`, `decoder_config.semantic_codebook_size`, `decoder_config.codebook_size`, `decoder_config.codebook_dim`, `decoder_config.vector_quantization_hidden_dimension`, `decoder_config.latent_dim`, `decoder_config.decoder_dim` | 16, 1, 4096, 2048, 512, 512, 1024, 1536 |

The config field `decoder_config.codebook_dim` is 512 (the quantizer's pre-projection input and post-projection output width), not the codebook embedding width. The actual codebook embedding width is 256, proven by the released safetensors header: `input_proj.weight [256, 512, 1]`, `output_proj.weight [512, 256, 1]`, and every `embedding_sum` tensor at `[2048, 256]`. The halving from 512 to 256 is performed by the `input_proj` and `output_proj` 1-D convolutions; the embedding width 256 is `vq_hidden_dim / 2` and is recorded as `embedding_dim` in the derivation legend below.
| Vocoder upsampling and normalization | `speech_tokenizer/config.json`: `decoder_config.upsample_rates`, `decoder_config.upsampling_ratios`, `decoder_config.rms_norm_eps`, `decoder_config.rope_theta`, `decoder_config.layer_scale_initial_scale`, `decoder_config.hidden_act` | [8,5,4,3], [2,2], 1e-5, 10000, 0.01, `silu` |
| Reference-audio codec encoder | `speech_tokenizer/config.json`: `encoder_config` members enumerated above, including `_frame_rate`, `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `sliding_window`, `num_quantizers`, `num_semantic_quantizers`, `codebook_size`, `codebook_dim`, `upsampling_ratios`, `use_causal_conv` | 12.5, 512, 2048, 8, 8, 8, 64, 250, 32, 1, 2048, 256, [8,6,5,4], true |

VERIFIED (`[HF-CV06]` `config.json`): `talker_config.spk_id` maps serena
3066, vivian 3065, uncle_fu 3010, ryan 3061, aiden 2861, ono_anna 2873,
sohee 2864, eric 2875, and dylan 2878. `talker_config.spk_is_dialect`
maps eric to `sichuan_dialect`, dylan to `beijing_dialect`, and the other
seven entries to false. `talker_config.codec_language_id` maps chinese 2055,
english 2050, german 2053, italian 2070, portuguese 2071, spanish 2054,
japanese 2058, korean 2064, french 2061, russian 2069, beijing_dialect 2074,
and sichuan_dialect 2062. Read the maps as maps, not as a hard-coded list;
Base and VoiceDesign can have empty speaker tables.

VERIFIED (`[HF-B06]`, `[HF-B17]` `config.json`): Base
`speaker_encoder_config.enc_dim` is respectively 1024 and 2048, and
`speaker_encoder_config.sample_rate` is 24000 in both. Neither checkpoint
names the remaining speaker-encoder shape or mel parameters. The fields
below are therefore not described as checkpoint-read numbers.

### Safetensors inventory and shape derivation

VERIFIED (`[HF-CV06]` `model.safetensors` header, 49,224 bytes, sha256
`b125649e98d52f4ac605666a212eee68c6f4f5faf9b9a5e7b930565b578f96a1`): the single
weights file contains 402 tensors, all BF16, under the `talker.` prefix. No other
top-level prefix appears. The file is read **header-only**: the first 8 bytes are the
little-endian u64 header length; the next `n` bytes are the UTF-8 JSON dictionary.
Tensor data is never read during loading — the header's name, dtype and shape entries
are the loader's input, and the actual weight bytes are memory-mapped on first use.

#### Top-level prefix set

Every tensor name starts with `talker.`. The second segment names the module:

| Prefix | Module | Count | Loaded? |
| --- | --- | --- | --- |
| `talker.model.` | Transformer backbone (28 layers) | 311 | Yes |
| `talker.code_predictor.` | Autoregressive code predictor (5 layers) | 86 | Yes |
| `talker.codec_head.` | Single output projection | 1 | Yes |
| `talker.text_projection.` | Text-to-hidden projection (2 linear + biases) | 4 | Yes |

No `talker.tokenizer.`, `talker.codec.`, `talker.vocoder.` or other prefix
appears. A tensor under no known prefix, or a module missing a required tensor, is
refused.

#### Shape derivation — every tensor family

Each shape is a function of the **record** alone (`[R]` = `CheckpointRecord` fields
as named in the configuration-record table above). No dimension is hard-coded;
a mismatch between the computed shape and the header entry is a refusal naming the
tensor, its expected shape and its header shape.

Let `H = checkpoint.talker.hidden_size` (1024),
`I = checkpoint.talker.intermediate_size` (3072),
`L = checkpoint.talker.num_hidden_layers` (28),
`Q = checkpoint.talker.num_attention_heads` (16),
`KV = checkpoint.talker.num_key_value_heads` (8),
`D = checkpoint.talker.head_dim` (128),
`T_vocab = checkpoint.talker.vocab_size` (3072),
`T_text_vocab = checkpoint.talker.text_vocab_size` (151,936),
`T_hidden = checkpoint.talker.text_hidden_size` (2048),
`N = checkpoint.talker.num_code_groups − 1` (15),
`C_vocab = checkpoint.talker.predictor_vocab_size` (2,048).

Let `PH = checkpoint.talker.predictor.hidden_size` (1024),
`PI = checkpoint.talker.predictor.intermediate_size` (3072),
`PL = checkpoint.talker.predictor.num_hidden_layers` (5),
`PQ = checkpoint.talker.predictor.num_attention_heads` (16),
`PKV = checkpoint.talker.predictor.num_key_value_heads` (8),
`PD = checkpoint.talker.predictor.head_dim` (128).

`N` is `num_code_groups − 1` because each generation step embeds the *previous* codebook's token
into the model (F8, the "delayed pattern"); the first codebook has no predecessor, so the step-1
embedding is unconditional and there are `num_code_groups − 1` `lm_head` and `codec_embedding`
instances.

Every weight follows the PyTorch `nn.Linear` convention `[out_features, in_features]`
because the safetensors file was exported from PyTorch.

##### talker.model (backbone)

| Tensor pattern | Shape | Notes |
| --- | --- | --- |
| `norm.weight` | `[H]` | RMS norm scale |
| `text_embedding.weight` | `[T_text_vocab, T_hidden]` | Map text tokens to text-hidden space |
| `codec_embedding.weight` | `[T_vocab, H]` | Map codec tokens to model hidden space; codec tokens use the talker codec vocabulary (`vocab_size` = 3072) |
| `layers.{i}.input_layernorm.weight` | `[H]` | `i` in `0..L` |
| `layers.{i}.post_attention_layernorm.weight` | `[H]` | `i` in `0..L` |
| `layers.{i}.self_attn.q_proj.weight` | `[Q*D, H]` | QKV-gated (separate projections) |
| `layers.{i}.self_attn.k_proj.weight` | `[KV*D, H]` |  |
| `layers.{i}.self_attn.v_proj.weight` | `[KV*D, H]` |  |
| `layers.{i}.self_attn.o_proj.weight` | `[H, Q*D]` |  |
| `layers.{i}.self_attn.q_norm.weight` | `[D]` | Per-head query norm (Qwen2-style) |
| `layers.{i}.self_attn.k_norm.weight` | `[D]` | Per-head key norm |
| `layers.{i}.mlp.gate_proj.weight` | `[I, H]` | SwiGLU gate |
| `layers.{i}.mlp.up_proj.weight` | `[I, H]` | SwiGLU up |
| `layers.{i}.mlp.down_proj.weight` | `[H, I]` | SwiGLU down |

No `layers.{i}.self_attn.{q,k,v}_bias` or `layers.{i}.mlp.{}.bias` — the architecture
omits all bias terms except for the text projection.

##### talker.codec_head (single projection)

| Tensor pattern | Shape |
| --- | --- |
| `weight` | `[T_vocab, H]` |

##### talker.code_predictor

| Tensor pattern | Shape | Notes |
| --- | --- | --- |
| `lm_head.{g}.weight` | `[C_vocab, PH]` | Per-group output head; `g` in `0..N` |
| `model.codec_embedding.{g}.weight` | `[C_vocab, PH]` | Per-group code embedding; `g` in `0..N` |
| `model.norm.weight` | `[PH]` |  |
| `model.layers.{i}.input_layernorm.weight` | `[PH]` | `i` in `0..PL` |
| `model.layers.{i}.post_attention_layernorm.weight` | `[PH]` | `i` in `0..PL` |
| `model.layers.{i}.self_attn.q_proj.weight` | `[PQ*PD, PH]` |  |
| `model.layers.{i}.self_attn.k_proj.weight` | `[PKV*PD, PH]` |  |
| `model.layers.{i}.self_attn.v_proj.weight` | `[PKV*PD, PH]` |  |
| `model.layers.{i}.self_attn.o_proj.weight` | `[PH, PQ*PD]` |  |
| `model.layers.{i}.self_attn.q_norm.weight` | `[PD]` |  |
| `model.layers.{i}.self_attn.k_norm.weight` | `[PD]` |  |
| `model.layers.{i}.mlp.gate_proj.weight` | `[PI, PH]` |  |
| `model.layers.{i}.mlp.up_proj.weight` | `[PI, PH]` |  |
| `model.layers.{i}.mlp.down_proj.weight` | `[PH, PI]` |  |

##### talker.text_projection

| Tensor pattern | Shape | Notes |
| --- | --- | --- |
| `linear_fc1.weight` | `[T_hidden, T_hidden]` |  |
| `linear_fc1.bias` | `[T_hidden]` | Only biases in the model |
| `linear_fc2.weight` | `[H, T_hidden]` | Map text-hidden → model-hidden |
| `linear_fc2.bias` | `[H]` |  |

#### Deferred: the other three checkpoints

The inventory above describes the `[HF-CV06]` 0.6B talker checkpoint. The headers of the other
three pinned checkpoints ([HF-CV17] 1.7B, [HF-B06] 0.6B, [HF-B17] 1.7B) are not yet read;
their inventory is deferred to a later amendment.

**Shard handling is not needed** (VERIFIED against the review's API file listings for all four
revisions): every pinned revision carries a single root `model.safetensors` with no shard index.
The loader therefore reads one safetensors file per checkpoint; no concatenation or index
resolution path exists.

#### Tokenizer safetensors: `speech_tokenizer/model.safetensors`

The file (header sha256 `2ba4e8dcbacb8aca087f1f8cfd8b7a2ab144d32486e635afaf2b3f6918b8cb65`,
63,320 bytes) holds 496 F32 tensors: 271 under `decoder.` and 225 under `encoder.`.

**Snapshot provenance:** the committed header snapshots in the evidence directory are
captured from the released files listed above, never produced by the derivation.
A snapshot that disagrees with the released header is a design defect caught by
the rule that the snapshot is the oracle. The derivation must reproduce the
snapshot's key set and shapes exactly; the snapshot cannot be regenerated from
the derivation to match.
The speech-synthesis pipeline uses the decoder; the encoder tensors are loaded but
not used at inference time. All shapes below are derived from the record path
`checkpoint.speech_tokenizer.decoder` (or `checkpoint.speech_tokenizer.encoder` for
the encoder tables). The decoder's record fields are:

| Field | Value | Source |
|---|---|---|
| `hidden_size` | 512 | `decoder_config.hidden_size` |
| `num_hidden_layers` | 8 | `decoder_config.num_hidden_layers` |
| `num_attention_heads` | 16 | `decoder_config.num_attention_heads` |
| `num_key_value_heads` | 16 | `decoder_config.num_key_value_heads` |
| `head_dim` | 64 | `decoder_config.head_dim` |
| `intermediate_size` | 1024 | `decoder_config.intermediate_size` |
| `latent_dim` | 1024 | `decoder_config.latent_dim` |
| `decoder_dim` | 1536 | `decoder_config.decoder_dim` |
| `num_quantizers` | 16 | `decoder_config.num_quantizers` |
| `codebook_size` | 2048 | `decoder_config.codebook_size` |
| `codebook_dim` | 512 | `decoder_config.codebook_dim` — the quantizer's pre-projection width, not the codebook embedding width |
| `vq_hidden_dim` | 512 | `decoder_config.vector_quantization_hidden_dimension` |
| `embedding_dim` | 256 | Released safetensors: the first axis of `input_proj.weight` (= `vq_hidden_dim / 2`). This is the actual codebook embedding width. |
| `upsample_rates` | [8,5,4,3] | `decoder_config.upsample_rates` |
| `upsampling_ratios` | [2,2] | `decoder_config.upsampling_ratios` |

Let `DH = hidden_size`, `DI = intermediate_size`, `DL = latent_dim`,
`DD = decoder_dim`, `DA = num_attention_heads × head_dim` (= 1024),
`DC = codebook_size`, `DW = embedding_dim`, `DV = vq_hidden_dim`.

##### decoder.pre_conv (2 tensors)

| Tensor | Shape | Notes |
|---|---|---|
| `pre_conv.conv.weight` | `[DL, DH, 3]` | First: `[1024, 512, 3]` |
| `pre_conv.conv.bias` | `[DL]` | `[1024]` |

##### decoder.pre_transformer (93 tensors)

| Tensor | Shape | Notes |
|---|---|---|
| `input_proj.weight` | `[DH, DL]` | `[512, 1024]` |
| `input_proj.bias` | `[DH]` | `[512]` |
| `layers.{i}.input_layernorm.weight` | `[DH]` | `i` in `0..num_hidden_layers` (0..8); `[512]` |
| `layers.{i}.mlp.gate_proj.weight` | `[DI, DH]` | `[1024, 512]` |
| `layers.{i}.mlp.up_proj.weight` | `[DI, DH]` | `[1024, 512]` |
| `layers.{i}.mlp.down_proj.weight` | `[DH, DI]` | `[512, 1024]` |
| `layers.{i}.mlp_layer_scale.scale` | `[DH]` | `[512]` |
| `layers.{i}.post_attention_layernorm.weight` | `[DH]` | `[512]` |
| `layers.{i}.self_attn.q_proj.weight` | `[DA, DH]` | `[1024, 512]` |
| `layers.{i}.self_attn.k_proj.weight` | `[DA, DH]` | `[1024, 512]` |
| `layers.{i}.self_attn.v_proj.weight` | `[DA, DH]` | `[1024, 512]` |
| `layers.{i}.self_attn.o_proj.weight` | `[DH, DA]` | `[512, 1024]` |
| `layers.{i}.self_attn_layer_scale.scale` | `[DH]` | `[512]` |
| `norm.weight` | `[DH]` | `[512]` |
| `output_proj.weight` | `[DL, DH]` | `[1024, 512]` |
| `output_proj.bias` | `[DL]` | `[1024]` |

Range: first layer `i=0` fills `[512]`, `[1024,512]` or `[512,1024]`; last layer
`i=7` has the same shapes. Layer count from `num_hidden_layers`.

##### decoder.decoder — upsampling conv decoder (118 tensors)

The decoder upsampling path has 7 blocks (0..6). The channel progression is
DL → DD → DD/2 → DD/4 → DD/8 → DD/16 → 1, with upsampling kernel sizes
derived from `upsample_rates` = [8,5,4,3]. (Blocks 1–4 upsample with a
transposed convolution whose kernel is `rate × 2`; the following ConvNeXt
blocks operate at the downsampled channel count without further resizing.)

| Block | Entry | Shape | Notes |
|---|---|---|---|
| 0 | `decoder.decoder.0.conv.weight` | `[DD, DL, 7]` | First: `[1536, 1024, 7]` |
| 0 | `decoder.decoder.0.conv.bias` | `[DD]` | `[1536]` |
| 1 | `decoder.decoder.1.block.0.alpha` | `[DD]` | `[1536]` |
| 1 | `decoder.decoder.1.block.0.beta` | `[DD]` | `[1536]` |
| 1 | `decoder.decoder.1.block.1.conv.weight` | `[DD, DD//2, 16]` | `[1536, 768, 16]` (upsample rate 8 × 2) |
| 1 | `decoder.decoder.1.block.1.conv.bias` | `[DD//2]` | `[768]` |
| 1 | `decoder.decoder.1.block.{2,3,4}` | each 8 tensors | 3 ConvNeXt blocks at channels DD//2: alpha/beta, act1/act2, conv1 `[c,c,7]`+bias, conv2 `[c,c,1]`+bias |
| 2 | `decoder.decoder.2.block.*` | | Upsample to DD//4 (rate 5), then 3 ConvNeXt at DD//4 |
| 3 | `decoder.decoder.3.block.*` | | Upsample to DD//8 (rate 4), then 3 ConvNeXt at DD//8 |
| 4 | `decoder.decoder.4.block.*` | | Upsample to DD//16 (rate 3), then 3 ConvNeXt at DD//16 |
| 5 | `decoder.decoder.5.alpha` | `[DD//16]` | `[96]` |
| 5 | `decoder.decoder.5.beta` | `[DD//16]` | `[96]` |
| 6 | `decoder.decoder.6.conv.weight` | `[1, DD//16, 7]` | `[1, 96, 7]` |
| 6 | `decoder.decoder.6.conv.bias` | `[1]` | `[1]` |

Block counts: block 0 (2), block 1 (28), block 2 (28), block 3 (28), block 4 (28), block 5 (2), block 6 (2) = 118.
The ConvNeXt block per stage (blocks 2/3/4 within each upsample block) has:
`act1` alpha+beta `[c]`, `act2` alpha+beta `[c]`, `conv1.conv` weight+bias `[c,c,7]`, `conv2.conv` weight+bias `[c,c,1]` = 8 tensors.
Block 0 entry is a single conv; blocks 1–4 each start with `block.0` alpha+beta and `block.1` upsampling transposed conv. `act1`/`act2` alpha+beta appear only in the ConvNeXt blocks (2–4), two activations per block.

First: `decoder.decoder.0.conv.weight [1536, 1024, 7]`; last: `decoder.decoder.6.conv.bias [1]`.

##### decoder.quantizer (36 tensors)

| Entry | Shape | Notes |
|---|---|---|
| `rvq_first.input_proj.weight` | `[DW, DV, 1]` | `[256, 512, 1]` |
| `rvq_first.output_proj.weight` | `[DV, DW, 1]` | `[512, 256, 1]` |
| `rvq_first.vq.layers.0._codebook.cluster_usage` | `[DC]` | `[2048]` |
| `rvq_first.vq.layers.0._codebook.embedding_sum` | `[DC, DW]` | `[2048, 256]` |

**Confirmed against the released header:** the four `rvq_first` rows above match the released safetensors header key for key — the released keys carry the `vq.layers.0` segment (`decoder.quantizer.rvq_first.vq.layers.0._codebook.{cluster_usage,embedding_sum}`), exactly as the rows list them. The loader must not drop the `vq.layers.0` segment.
| `rvq_rest.input_proj.weight` | `[DW, DV, 1]` | `[256, 512, 1]` |
| `rvq_rest.output_proj.weight` | `[DV, DW, 1]` | `[512, 256, 1]` |
| `rvq_rest.vq.layers.{q}._codebook.cluster_usage` | `[DC]` | `q` in `0..num_quantizers−1` (0..15); `[2048]` |
| `rvq_rest.vq.layers.{q}._codebook.embedding_sum` | `[DC, DW]` | `q` in `0..15`; `[2048, 256]` |

Total: rvq_first has 4 tensors (layer 0 only); rvq_rest has 15 layers × 2 = 30, plus 2 input/output proj = 32.

##### decoder.upsample (22 tensors)

Two stages (`0` and `1`), each:

| Entry | Shape | Notes |
|---|---|---|
| `<s>.0.conv.weight` | `[DL, DL, 2]` | First: `[1024, 1024, 2]` (×2 upsampling) |
| `<s>.0.conv.bias` | `[DL]` | `[1024]` |
| `<s>.1.dwconv.conv.weight` | `[DL, 1, 7]` | `[1024, 1, 7]` |
| `<s>.1.dwconv.conv.bias` | `[DL]` | `[1024]` |
| `<s>.1.gamma` | `[DL]` | `[1024]` |
| `<s>.1.norm.weight` | `[DL]` | `[1024]` |
| `<s>.1.norm.bias` | `[DL]` | `[1024]` |
| `<s>.1.pwconv1.weight` | `[DL×4, DL]` | `[4096, 1024]` |
| `<s>.1.pwconv1.bias` | `[DL×4]` | `[4096]` |
| `<s>.1.pwconv2.weight` | `[DL, DL×4]` | `[1024, 4096]` |
| `<s>.1.pwconv2.bias` | `[DL]` | `[1024]` |

Stage count from `upsampling_ratios` = [2,2].

##### decoder total: 271 (2 + 93 + 118 + 36 + 22)

All decoder tensors are F32.

##### Encoder (225 tensors)

| Family | Count | Summary |
|---|---|---|
| `downsample.conv.weight` | 1 | `[512, 512, 4]` (no bias) |
| `encoder.layers.*` | 28 | Depthwise-separable conv encoder, 10 layers |
| `encoder_transformer.layers.{0..7}` | 96 | 8-layer transformer, 12 tensors/layer |
| `quantizer.acoustic_residual_vector_quantizer` | 95 | 31 acoustic codebooks, codebook size 2048 |
| `quantizer.semantic_residual_vector_quantizer` | 5 | 1 semantic codebook, codebook size 2048 |

**encoder_transformer** per layer (`hidden_size=512`, `intermediate_size=2048`):
input_layernorm (weight+bias `[512]`), mlp.fc1 `[2048,512]`, mlp.fc2 `[512,2048]`,
mlp_layer_scale.scale `[512]`, post_attention_layernorm (weight+bias `[512]`),
self_attn.{q,k,v,o}_proj (each `[512,512]`), self_attn_layer_scale.scale `[512]`.

**encoder.encoder.layers** (conv stack): 28 tensors (all F32) across 10 layers.
Stride-convolution and terminal-convolution layers: `I_conv = {0, 3, 6, 9, 12, 14}`.
Residual-block layers: `I_res = {1, 4, 7, 10}`.
Every key shares the prefix `encoder.encoder.layers`. Each `{idx}` below expands
over its index set. The stage index `s` is the 0‑based position in `I_conv` for stride
convs (0→{0}, 1→{3}, 2→{6}, 3→{9}, 4→{12}); the residual-block index `r` is the
0‑based position in `I_res` (0→{1}, 1→{4}, 2→{7}, 3→{10}).

**Stride convolutions**: one per channel‑rung step, plus a terminal conv.

| Key template | Index set | Shape |
|---|---|---|
| `{idx}.conv.weight` | `{0,3,6,9,12}` | `[N_s, in(s), K_s]` |
| `{idx}.conv.bias` | `{0,3,6,9,12}` | `[N_s]` |
| `{idx}.conv.weight` | `{14}` | `[N_3, N_4, K_last]` |
| `{idx}.conv.bias` | `{14}` | `[N_3]` |

**Residual blocks**: four blocks, each with two weight‑bias pairs.

| Key template | Index set | Shape |
|---|---|---|
| `{idx}.block.1.conv.weight` | `{1,4,7,10}` | `[N_r / 2, N_r, K_res]` |
| `{idx}.block.1.conv.bias` | `{1,4,7,10}` | `[N_r / 2]` |
| `{idx}.block.3.conv.weight` | `{1,4,7,10}` | `[N_r, N_r / 2, 1]` |
| `{idx}.block.3.conv.bias` | `{1,4,7,10}` | `[N_r]` |

#### Encoder inventory symbol legend

Every symbol in the conv‑stack and downsample tables is defined once here.
`N_i` denotes the channel count at stage `i` where
`N_i = num_filters × 2^i` and `i` ranges `0..|upsampling_ratios|` (= 0..4).
Values are for the 12Hz‑0.6B tokenizer (`[HF-TOK]`).

| Symbol | Definition | From | Value (12Hz‑0.6B) |
|---|---|---|---|
| `N_i` | `num_filters × 2^i` for `i ∈ {0,1,2,3,4}` | `encoder_config.num_filters` (= 64), stage count `len(upsampling_ratios) + 1` (= 5) | `[64, 128, 256, 512, 1024]` |
| `s` | The 0‑based stride stage: `s` ↦ layer index `I_conv[s]` | architecture constant (the conv‑stack ordering) | s=0↦0, s=1↦3, s=2↦6, s=3↦9, s=4↦12 |
| `N_s` | `N_i` at `i = s` (the channel count of stride stage `s`) | derived from `N_i` | `[64, 128, 256, 512, 1024]` |
| `in(s)` | Input channels to stride conv at stage `s`: `N_{s−1}` when `s > 0`, else `1` (mono audio) | derived | `[1, 64, 128, 256, 512]` |
| `K_s` | Stride kernel size at stage `s` | architecture constant `C_stride_kernel_sizes` (= `[7, 8, 10, 12, 16]`) | `[7, 8, 10, 12, 16]` |
| `r` | The 0‑based residual‑block position: `r` ↦ layer index `I_res[r]` | architecture constant | r=0↦1, r=1↦4, r=2↦7, r=3↦10 |
| `N_r` | `N_s` of the stride stage that precedes residual block `r`: `N_r = N_{s=r}` (block `r` follows stride `s=r`) | derived | `[64, 128, 256, 512]` |
| `K_res` | Residual‑block kernel size | `encoder_config.residual_kernel_size` | `3` |
| `N_3` | `N_i` at `i = 3` | derived from `num_filters × 2^3` | `512` |
| `N_4` | `N_i` at `i = 4` | derived from `num_filters × 2^4` | `1024` |
| `K_last` | Terminal‑conv kernel size | `encoder_config.last_kernel_size` | `3` |
| `D_k` | Downsample‑conv kernel size | architecture constant `C_downsample_kernel_size` | `4` |

`/` is integer division.

**encoder.downsample**: a single convolution (weight only, no bias) that
projects the encoder's output before the transformer.

| Key template | Shape |
|---|---|
| `encoder.downsample.conv.weight` | `[N_3, N_3, D_k]` = `[512, 512, 4]` |

**Encoder quantizer key grammar**

Prefix: `encoder.quantizer`. Two RVQ instances: an acoustic residual vector
quantizer of `A = num_quantizers − 1` (= 31) codebook layers, and a
semantic residual vector quantizer of `S = num_semantic_quantizers` (= 1)
layer, where the configuration keys are from `encoder_config`. Both share
`codebook_size = 2048` and `codebook_dim = 256`; the semantic codebook size
is not `encoder_config.semantic_codebook_size` (4096) — the loader derives
the shape from the header, never from that configuration key. Every weight
is a 1‑D convolution (`out_channels, in_channels, kernel_size`). The
projection hidden dimension is `encoder_config.hidden_size` (= 512), not
`encoder_config.vector_quantization_hidden_dimension` (= 256). Values
are 12Hz‑0.6B (`[HF-TOK]`).

**Acoustic RVQ** — 95 tensors

| Key template | Index set | Shape |
|---|---|---|
| `acoustic_residual_vector_quantizer.input_proj.weight` | — | `[codebook_dim, hidden_size, 1]` = `[256, 512, 1]` |
| `acoustic_residual_vector_quantizer.output_proj.weight` | — | `[hidden_size, codebook_dim, 1]` = `[512, 256, 1]` |
| `acoustic_residual_vector_quantizer.layers.{q}.codebook.cluster_usage` | `q ∈ 0..A` (0..30) | `[codebook_size]` = `[2048]` |
| `acoustic_residual_vector_quantizer.layers.{q}.codebook.embed_sum` | `q ∈ 0..A` (0..30) | `[codebook_size, codebook_dim]` = `[2048, 256]` |
| `acoustic_residual_vector_quantizer.layers.{q}.codebook.initialized` | `q ∈ 0..A` (0..30) | `[1]` |

**Semantic RVQ** — 5 tensors

| Key template | Index set | Shape |
|---|---|---|
| `semantic_residual_vector_quantizer.input_proj.weight` | — | `[codebook_dim, hidden_size, 1]` = `[256, 512, 1]` |
| `semantic_residual_vector_quantizer.output_proj.weight` | — | `[hidden_size, codebook_dim, 1]` = `[512, 256, 1]` |
| `semantic_residual_vector_quantizer.layers.0.codebook.cluster_usage` | — | `[codebook_size]` = `[2048]` |
| `semantic_residual_vector_quantizer.layers.0.codebook.embed_sum` | — | `[codebook_size, codebook_dim]` = `[2048, 256]` |
| `semantic_residual_vector_quantizer.layers.0.codebook.initialized` | — | `[1]` |

Totals: acoustic 2 + 31 × 3 = 95; semantic 2 + 1 × 3 = 5. The
two‑direction proof — every key in the listing matches a grammar product
and every grammar product appears in the listing — is in the evidence
file.

**Encoder total: 225 = 1 + 28 + 96 + 95 + 5.** All encoder tensors are F32.

#### Loader contract

The loader reads the configuration record and the safetensors header, then
validates the union before touching any weight bytes. The checklist for the
loader card:

1. **Header-only read.** Parse the 8-byte little-endian length, then the JSON
   header. Never read tensor data — that is memory-mapped at load time.
2. **Record is the dimension source.** Compute the expected shape for every
   tensor name from the record's fields using the rules above. Never use the
   header's shape as the expected. **Shapes are compared exactly — the released
   header carries tensors with unit axes where present (e.g., `input_proj.weight
   [DW, DV, 1]`, `decoder.decoder.6.conv.weight [1, DD//16, 7]`). The design
   rows in each inventory table list the exact shape including unit axes; the
   loader compares the full shape tuple against the header with no axis
   collapsing. A unit axis that is present in the header and absent from
   the computed shape, or vice versa, is a shape mismatch.**
3. **Every refusal names what disagreed.** Diagnosis surface per refusal class:
   - Missing file: `model.safetensors` not found at the checkpoint path.
   - Unreadable header: the first 8 bytes refused decode, or the JSON is
     invalid UTF-8 or not a valid safetensors header.
   - Shape mismatch: `tensor <file>/<name>: expected <shape from record>, got
     <header shape>`. `<file>` is the leaf safetensors filename
     (`model.safetensors` for the talker, `model.safetensors` for the tokenizer
     — each checkpoint is in its own directory).
   - Unplaced tensor: `unexpected tensor in <file>: <name>` — the name's
     dotted prefix matches no module in the inventory.
   - Missing tensor: `missing tensor in <file>: <name>` (every pattern has a
     corresponding entry; every `i` in `0..L` is present).
   - Dtype mismatch: `tensor <file>/<name>: expected <expected_dtype>, got
     <actual_dtype>` (BF16 for the talker; F32 for the tokenizer).
4. **Disagreement is a refusal, not a guess.** A shape that does not match is
   an error. The loader does not substitute a record field for a header shape
   that disagrees, and does not proceed with a partial load.
5. **The header's `__metadata__` entry is not validated.** Both safetensors
   headers in this checkpoint set carry a `__metadata__` key (e.g. `format:
   "pt"`). The loader enumerates tensor names, dtypes and shapes only;
   `__metadata__` is a dictionary of string keys that may differ across
   revisions and is neither checked nor refused.

### Architecture constants

VERIFIED (`[REPO]` at its cited commit,
`qwen_tts/core/models/configuration_qwen3_tts.py` and
`qwen_tts/core/models/modeling_qwen3_tts.py`): where the Base checkpoint omits
speaker-encoder shape, its architecture part contains mel dimension 128,
channels [512,512,512,512,1536], kernels [5,3,3,3,1], dilations [1,2,3,4,1],
attention channels 128, Res2Net scale 8 and squeeze-excitation channels 128.
The checkpoint still supplies `enc_dim` and `sample_rate`; they are not
replaced by those source-code defaults. The mel extraction constants in
`modeling_qwen3_tts.py` are FFT 1024, 128 mel bins, sample rate 24000,
hop 256, window 1024, minimum 0 Hz and maximum 12000 Hz; the function uses a
Hann window, reflect padding, and `center=false`. The record's architecture
part exposes these separately from the two checkpoint-read Base fields, and
checks the speaker sample rate against the architecture's 24000 Hz. The
reference implementation's generation path also fixes minimum new tokens to
2 and suppresses the last 1024 talker-vocabulary IDs except the codec EOS;
these are architecture/generation constants rather than invented JSON keys.
`[REPORT]` sections 2.2 and 3 describe the 12.5 Hz, multi-codebook codec and
causal decoder; they do not supply the Base mel constants.

- **Encoder conv-stack stride kernel sizes**: `C_stride_kernel_sizes = [7, 8, 10, 12, 16]`.
  These are the kernel sizes for the five stride-convolution layers (indices 0, 3, 6, 9, 12
  in the encoder's layer stack). They are not individually carried in the checkpoint's
  `encoder_config` — only the residual block's kernel size (`residual_kernel_size = 3`) and
  the final layer's kernel size (`last_kernel_size = 3`) are record fields. The stride variants
  are hard-coded in the architecture (`[HF-TOK]` encoder_config, VERIFIED by the header's
  per-layer kernel sizes).
- **Encoder downsample kernel size**: `C_downsample_kernel_size = 4`.
  VERIFIED (`[HF-TOK]` encoder_config: the `downsample` convolution uses a kernel of 4).

### Unsupported configurations and fixtures

The following are configuration-validation decisions, not claims that the
reference rejects these values. Errors identify the source file, JSON path,
and offending value. Refuse a non-finite or non-positive
`speech_tokenizer/config.json` `encoder_config.rope_theta`, naming the file,
JSON path, and offending value. Dimensions are positive integers; query and KV head
counts are positive and query heads are divisible by KV heads; rotary head
sizes are even, the three nonnegative `mrope_section` entries sum to half
of `talker_config.head_dim`, and corresponding group counts in
`talker_config.num_code_groups`,
`talker_config.code_predictor_config.num_code_groups`, and
`speech_tokenizer/config.json` `decoder_config.num_quantizers` agree. The
vocoder has one semantic quantizer and the valid encoder quantizer count
covers the decoder count. Upsampling factors are positive and their product
matches `decode_upsample_rate`; rates, widths, position limits, codebook
sizes and layer counts must be positive. `hidden_act` must be the supported
`silu` for talker, predictor and decoder; talker RoPE must be interleaved
with default type, predictor RoPE scaling null, and predictor layer types
full attention. These restrictions describe the modules specified here, not
one backend or one released width.

For example, `config.json` `talker_config.num_key_value_heads=0` cannot form
attention groups; a value such as `talker_config.spk_id.serena=3072`, or
`talker_config.codec_language_id.english=3072`, is outside the talker
vocabulary [0,3072) and cannot address its embedding. A request naming a
speaker or language absent from the appropriate map is refused separately;
its name is not treated as an ID found in the file. A text special ID must
be in the text vocabulary; a codec special ID must be in the talker
vocabulary. A dialect string must name an entry in the language table.

`generation_config.json` rejects non-finite numbers, `temperature <= 0`
when sampling, `top_p <= 0` or `top_p > 1`, `top_k` outside zero through
the respective vocabulary size, `repetition_penalty <= 0`, and
`max_new_tokens <= 0`: these cannot define the specified sampler or a
positive frame budget. Zero `top_k` disables top-k filtering. Apply the same
range checks to subtalker sampling fields using the predictor vocabulary.
For example, `generation_config.json` `top_p=1.1` is refused. An unknown
JSON metadata key is not itself an unsupported dimension; do not reject it
solely for being unknown.

The host configuration test uses verbatim copies of all three record inputs
from `[HF-CV06]`, in `crates/colcheia-qwen3-tts/tests/fixtures/custom-voice-0.6b/`
with the checkpoint's own relative directory structure. Its `README.md`
names the repository, revision, and Apache-2.0 license. Copies must be
byte-identical to the revision's served files: SHA-256 for `config.json` is
`81aca2b6fac304944d8acf345272d8a9a727d5fc2e2e66b222ab4729340c7455`,
for `generation_config.json` is
`f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa`,
and for `speech_tokenizer/config.json` is
`ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167`.
These are fixture provenance values, not a runtime download check.
Hand-typed numbers are claims;
verbatim files are evidence of the input the parser actually receives. The
test asserts the stated dimensions, all maps and defaults, the Base/architecture
separation, and representative unsupported values, rather than testing a
JSON library's internals. The fixture copies and test are part of the
configuration-record implementation, not prerequisites silently replaced by
handwritten test data.

## Module shapes at the released sizes

All shapes from `[HF-*]` config.json and safetensors headers (F7, F8, F12,
F18); widths per size:

| Module | 0.6B | 1.7B |
| --- | --- | --- |
| Talker: layers × width × FFN | 28 × 1024 × 3072 | 28 × 2048 × 6144 |
| Talker attention: query heads × KV heads × head dim | 16 × 8 × 128 | 16 × 8 × 128 |
| Codec embedding / head (vocab 3072) | 3072 × 1024 | 3072 × 2048 |
| Text embedding (vocab 151936, width 2048) → projection | 151936 × 2048 → 1024 | 151936 × 2048 → 2048 |
| Talker KV cache per layer | 2 × (batch, 8, seq, 128) | 2 × (batch, 8, seq, 128) |
| Code predictor: layers × width × FFN, heads | 5 × 1024 × 3072, 16 × 8 × 128 | same |
| Code predictor: per-codebook embedding tables / heads | 15 × (2048 × 1024) / 15 × (1024 → 2048) | same |
| Code predictor input projection (talker width → 1024) | 1024 → 1024 | 2048 → 1024 |
| Speaker encoder (Base only): x-vector | 1024 @ 24 kHz mel | 2048 @ 24 kHz mel |
| Vocoder (shared): transformer 8 × (16 × 64), window 72; upsample [8,5,4,3] × [2,2] = 1920 → 24 kHz | same | same |
| Vocoder codebooks: semantic 2048, acoustic 15 × 2048, embedding width 256, latent 1024 | same | same |
| Clone audio encoder: 12.5 fps, causal conv, transformer 8 × 8 heads, window 250, 16 of 32 quantizers | same | same |

The Base speaker encoder's mel parameters are architecture constants rather
than checkpoint-file values; their sources and the record's separation of
constants from checkpoint-read fields are specified below.

## Risks / Trade-offs

- R1 — Grouped-query attention and the interleaved multi-section rotary
  embedding are the two blocks the pin has not run for this model (F20, F21).
  Mitigation: CustomVoice 0.6B teacher-forced parity gates every later stage
  (D3); if parity is unreachable at the pin, the proposal's Kokoro-82M
  fallback decision point is reached with evidence, before peripheral work.
- R2 — The code predictor's per-step embedding/head structure is unusual; a
  wrong port shows up as drift in later codebooks only. Mitigation: parity
  compares per-codebook logits, not just the aggregate frame.
- R3 — Incremental vocoder decode (D18) departs from the reference's chunked
  call. Mitigation: the vocoder task proves incremental and chunked outputs
  agree within tolerance on fixtures before streaming ships.
- R4 — Batched streaming synthesis with yield-and-join (D10) is the largest
  engine mechanism this change adds; device memory at 1.7B × 6 streams is
  unmeasured. Mitigation: the batch cap is configuration, the memory watchdog
  discipline is unchanged, and the concurrency task measures before the
  default is relied on.
- R5 — The reference package does not itself perform true streaming
  generation (F25), so no reference packet sequence exists to compare
  against; streaming parity rests on teacher-forced agreement plus the
  non-streaming free-run comparison. Accepted: stated in the parity record.

## Alternatives discarded

- The 25 Hz family: diffusion decoder with look-ahead (F6) against this
  change's low-latency causal target; the owner's decision excludes it.
- A phonemizer or text-normalization front end: the model consumes its own
  text tokens end to end (F11, F15); a front end would add a dependency and a
  second alignment path the model was not trained with.
- Per-user voice stores: a multi-user store with per-tenant isolation adds a
  tenancy layer and authentication complexity the server does not carry
  today; the shared store behind the `stored-voices` feature (D5) is the
  reached decision.
- Sentence-level chunking for long form: the model handles long context
  natively (F16); chunking adds boundary artifacts and a second code path.
- A second worker or thread for synthesis: breaks the single-inference
  admission invariant; batched decode with packet-boundary yield (D10) serves
  concurrency inside the existing admission.
- Reusing the whisper crate's tokenizer: it reads `tokenizer.json`, which
  these checkpoints do not ship (F15, D15).
- SSE framing for audio streaming: the transcription stream frames JSON
  events because its payload is structured; an audio stream's payload is
  bytes, and chunked transfer of raw packets is the compatible shape (D8).
- Refusing `speed` entirely (the prior non-goal): the mapping to a rate
  instruction is documented, stable per release, and the reference's
  instruct channel exists on the served families where it is honored;
  refusal would deny the user what the model can already do.

## Open Questions

None. The threshold values for logit parity and the perceptual bounds are set
from first measurements by design (D13), the way the Whisper parity thresholds
were; they are recorded in the parity evidence when measured, not chosen here.
