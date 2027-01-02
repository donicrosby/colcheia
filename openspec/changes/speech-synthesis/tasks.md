## 1. Configuration record, loader and text tokenizer (CustomVoice 0.6B)

- [x] 1.1 Scaffold `crates/colcheia-qwen3-tts` (workspace member, burn and
      cubek at the repository's pins, thiserror, serde) and implement the
      configuration record: talker and code-predictor dimensions, codec
      vocabulary and special ids, speaker and language tables, sampling
      defaults, vocoder dimensions, and the Base family's speaker-encoder
      dimensions from the checkpoint's `config.json`, `generation_config.json`,
      and `speech_tokenizer/config.json`; Base mel parameters are separately
      typed architecture constants. Use the verbatim fixture files specified
      in the design; unsupported settings are refused with typed errors.
      Gate: `cargo test -p colcheia-qwen3-tts` green on the host.
- [x] 1.2 Implement the checkpoint loader following the whisper loader's
      shape: safetensors header cross-checked against the record before any
      tensor moves, key remapping, applied/missing/unused counts asserted
      against the record's derivation, family-prefix mismatch refused; both
      the model file and its `speech_tokenizer` file load. Commit a header
      snapshot fixture per family and size (key names and shapes only, no
      tensor bytes). Gate: `cargo test -p colcheia-qwen3-tts loader` green on
      the host.
- [x] 1.3 Implement the byte-level BPE text tokenizer over the checkpoint's
      `vocab.json` and `merges.txt` with the record's special ids, and the
      fixture generator script that produces reference token ids from the
      pinned reference processor in a CPU-only one-off container. Gate:
      `cargo test -p colcheia-qwen3-tts tokenizer` green against the
      committed fixtures. Script justification (commit body): a developer
      regenerates the tokenizer fixtures on their own system; the parity
      tests need reference outputs from the pinned processor.

## 2. Talker decoder and generation loop

- [x] 2.0 Add `write_self_prefix` and `advance_by(n)` to `KVCache`
      (`crates/colcheia-layers/src/cache.rs`). `write_self_prefix` writes
      `positions` key/value pairs at the committed length and returns
      `SelfAttentionStep` with the bucket view at
      `bucket_end(self.len + positions)`; `advance_by(n)` commits `n`
      positions. Gate: `cargo test -p colcheia-layers cache` green, including
      a new test `prefix_write_views_the_full_bucket_and_masks_the_unfilled_tail`
      that writes a multi-position prefix, verifies the bucket-sliced view
      matches the committed positions, and proves the tail is zero.

- [x] 2.1 Implement the talker decoder block: dual-track input composition
      (text embedding through the projection added to the aggregated codec
      embeddings), grouped-query attention with the interleaved
      multi-section rotary embedding (sections and positions-per-second from
      the record) over the executor's cache slot. The attention forward
      calls `write_self_prefix` + `advance_by` for the prompt pass
      (`seq > 1`) and `write_self` + `advance` for each decode step
      (`seq == 1`). RMSNorm and SwiGLU blocks, codec head.
      Gate: `cargo test -p colcheia-qwen3-tts talker` green —
      incremental decode equals full-context decode on the fixture prefix,
      and teacher-forced logits equal the committed reference logits within
      the fixture tolerance.
- [x] 2.2 Implement the prompt composer: ChatML assistant prefix, codec
      prefill (think/nothink, think-bos, language id, think-eos), voice
      conditioning slot, codec pad and bos, then the aligned dual-track body
      for streaming and the laid-down text track for non-streaming. Gate:
      `cargo test -p colcheia-qwen3-tts prompt` green — composed prompts
      equal the reference fixtures token for token and embedding for
      embedding.
- [x] 2.3 Implement sampling and the frame loop: temperature, top-k, top-p,
      repetition penalty, the recorded stop and suppression ids, minimum
      frames, seed determinism, and the record's maximum-frame cap. Gate:
      `cargo test -p colcheia-qwen3-tts sampling` green — a fixed seed
      reproduces an identical code sequence on the default runtime.
- [x] 2.4 Register the architecture with the executor: `Architecture` impl
      (id, load from `CheckpointSource`, per-stream cache-slot allocation and
      reset, warmup shapes — prefix buckets from
      `position_bucket_ends(max_prefix_len)` and decode buckets from the same
      table, enumerated as `talker:prefix:<N>` and `talker:decode:<N>`),
      loader-registry entry, model-home resolution,
      and the wiring crate's registry addition. Gate: `cargo test -p
      colcheia-qwen3-tts -p colcheia-executor -p colcheia` green on the host.
- [x] 2.5 Use the prefix write in the talker attention and prove prompt-then-steps
      equals the reference: pass the prompt through `write_self_prefix` with
      the fixed-depth cache, then each decode step through `write_self`. Gate:
      `cargo test -p colcheia-qwen3-tts talker` proves prompt-then-steps equals
      the committed reference within the fixture test's tolerance.
- [ ] 2.6 Enumerate the talker's shapes in the executor's warm-up: derive the
      prefix and decode bucket ends from the cache's tables, and warm each
      prefix bucket end and each step shape before readiness only when the
      talker is loaded. Gate: the executor warm-up tests verify all enumerated
      shapes are run before readiness and skipped when the talker is not loaded.

## 3. Code predictor, vocoder and end-to-end synthesis

- [ ] 3.1 Implement the multi-token prediction module: per-step embedding
      tables and output heads, the talker-hidden projection, and the
      per-frame loop filling codebooks 1–15. Gate: `cargo test -p
      colcheia-qwen3-tts predictor` green — per-codebook teacher-forced
      logits equal the committed reference within tolerance.
- [ ] 3.2 Implement the code-to-waveform vocoder: codebook embedding
      aggregation, the sliding-window decoder transformer, the upsampling
      convolution stack to 24 kHz mono, whole-sequence and incremental
      packet-granular decode with left-context state. Gate: `cargo test -p
      colcheia-qwen3-tts vocoder` green — committed reference codes decode to
      the reference waveform within tolerance, and incremental equals whole.
- [ ] 3.3 Wire end-to-end non-streaming synthesis (text → codes → wav bytes)
      and the crate's synthesis entry the executor and server will call.
      Gate: `cargo test -p colcheia-qwen3-tts synthesis` green — a seeded
      fixture input produces a finite waveform whose codes match the
      reference's greedy prefix.

## 4. Device bring-up and parity gate for CustomVoice 0.6B (device host)

- [ ] 4.1 Device-host task: run the CustomVoice 0.6B engine on the device
      inside the ROCm container under the crate README's documented
      invocation — seeded non-streaming synthesis of the fixture texts,
      alone on the accelerator, memory watchdog attached. Gate: the run's
      evidence directory holds the container command, the test log, the
      co-tenant snapshots and the watchdog probe.
- [ ] 4.2 Device-host task: teacher-forced logit parity against `qwen-tts`
      0.1.1 in a one-off ROCm container — talker and per-codebook predictor
      logits on identical prefixes in fp32; set the parity threshold from
      this first measurement and record its derivation. Gate: the parity
      record names family, prefixes, agreement, threshold and verdict. This
      gate blocks every later family stage: on failure, the fallback
      decision point in the proposal is reached with evidence before any
      further stage starts.
- [ ] 4.3 Device-host task: perceptual parity for CustomVoice 0.6B —
      round-trip WER through this repository's own Whisper and the
      reference-vs-engine comparison, speaker similarity per preset against
      the reference's output, sampling conditions recorded. Gate: the parity
      record's perceptual section is complete with its conditions.

## 5. Serving the endpoint

- [ ] 5.1 Add the synthesis modality to the served-model table and the route
      `POST /v1/audio/speech` with its JSON contract, field validation,
      voice-selection rules per family, per-family speed handling (mapped to
      a rate instruction on CustomVoice 1.7B, refused 400 on other
      families/sizes),
      `wav`/`pcm`/`mp3` encoding and the 400 on unsupported formats — over a stub
      synthesizer. Gate: `cargo test -p colcheia-audio-server synthesis`
      green, including the cross-modality allowlist refusals.
- [ ] 5.2 Add streaming: chunked raw-pcm packets at the engine's four-frame
      framing, the wav+stream refusal, the synthesis deadline and batch cap
      in the admission limits with their environment configuration, the 503
      on a passed deadline, and disconnect cancellation at packet boundaries.
      Gate: `cargo test -p colcheia-audio-server stream` green over the stub.
- [ ] 5.3 Add batched composition of admitted streams with packet-boundary
      yield, join-at-next-composition, and the clone intake path: base64
      reference audio under the existing body cap, decode and resample to
      24 kHz through the existing intake, request-scoped conditioning with
      the lifecycle test proving nothing persists. Add the `base64`
      dependency at an exact pin and record it in the serving crate's README.
      Gate: `cargo test -p colcheia-audio-server` green, including batching,
      clone-lifecycle and auth-reuse tests.
- [ ] 5.4 Implement MP3 output behind the server's `mp3` feature: LAME
      (libmp3lame, LGPL v2) linked dynamically — never vendored or statically
      linked — through a system-library binding crate; 24 kHz mono, 64 kbps
      CBR, MPEG-2 layer III. The encode runs on the CPU after synthesis.
      Gate: `cargo test -p colcheia-audio-server mp3` green, response body
      starts with the MPEG sync word `0xFF 0xE`, and a round-trip decode
      recovers the PCM waveform.
- [ ] 5.5 Wire the engine synthesizer into the server under the `engine`
      feature, as the transcriber is; the stub remains the host-test seam.
      Extend startup so the served synthesis models resolve and warm
      through the executor registry. Gate:
      `cargo test -p colcheia-audio-server -p colcheia` green, and a host
      smoke run of the server answering a seeded CustomVoice request on the
      default runtime.

Stages 6–8 are gated only by stage 4 and run in parallel with stage 5; no
engine task depends on a serving artifact.

## 6. The 1.7B tier and instruction control

- [ ] 6.1 Extend the record, loader and modules for the 1.7B dimensions
      (width 2048, feed-forward 6144) and implement the instruction-text
      prompt path for the models whose records grant instruction control.
      Gate: `cargo test -p colcheia-qwen3-tts tier` green — 1.7B fixture
      logits and instruction-prompt fixtures match the reference.
- [ ] 6.2 Device-host task: CustomVoice 1.7B device run, teacher-forced
      parity and perceptual parity, same protocol as stage 4. Gate: the
      parity record's 1.7B section is complete with its verdict.

## 7. Voice cloning (Base)

- [ ] 7.1 Implement the speaker encoder (the checkpoint's ECAPA-shaped
      module) and its mel front end from the record's parameters, producing
      the 1024-dimension x-vector. Gate: `cargo test -p colcheia-qwen3-tts
      speaker` green — fixture x-vectors match the reference within
      tolerance.
- [ ] 7.2 Implement the clone audio encoder path (reference audio → codec
      frames at 12.5 fps through the tokenizer encoder the checkpoint ships)
      and the in-context clone prompt with the reference transcript; both
      reference modes compose. Gate: `cargo test -p colcheia-qwen3-tts
      clone` green — reference codec frames and prompt fixtures match.
- [ ] 7.3 Device-host task: Base 0.6B and 1.7B device runs, teacher-forced
      parity, and clone similarity (engine audio vs reference audio x-vector
      cosine) for both modes. Gate: the parity record's Base sections are
      complete with their verdicts.

- [ ] 7.4 Implement the stored-voices feature in the server: the voice store
      (serialized `VoiceClonePromptItem` versioned by model id and tokenizer
      variant), the three voice routes (`POST /v1/voices`, `GET /v1/voices`,
      `DELETE /v1/voices/{name}`) with name validation and cap refusals,
      `404` on every route when the Cargo feature `stored-voices` is off,
      reference-encode skip for a request naming a stored voice, the inline
      reference taking precedence when both are present, and the data
      obligations (no voice content in the request log, the reference text
      included; deletion is file removal and a synthesis naming the deleted
      voice is 404; the operator's directory). Gate: `cargo test -p
      colcheia-audio-server voices` green — store, retrieve, reuse, delete,
      restart recover, cap 507, feature-off 404, deleted-voice 404 (a
      synthesis naming a deleted voice), cross-model refusal (a voice stored
      for one model presented to a server serving another — created for
      CustomVoice 0.6B, presented to a server serving CustomVoice 1.7B —
      refused with the typed error, proved by the serving crate's host
      voice-lifecycle test), no-leak assertions (no voice content
      — reference audio bytes, reference text, embedding bytes, codec tokens
      — reaches the request log for the voices and synthesis routes), and the
      four malformed-name cases (`..`, leading dot, slash and decoded `%2F` in
      a DELETE path segment, name over the 64-character bound) each 400 naming
      the field and none touching the voices directory.
- [ ] 7.5 Device-host task: measure time-to-first-packet for a stored voice
      versus the same reference served inline, and record the saving (the
      reference encode time) in the timing record. Gate: the measurement
      record's stored-voice section names the inline and stored first-packet
      latencies and their difference.

## 8. Voice design

- [ ] 8.1 Implement the VoiceDesign description path: the description as
      instruction text, no speaker conditioning, and the record's think-token
      handling. Gate: `cargo test -p colcheia-qwen3-tts design` green —
      design prompt and fixture logits match the reference.
- [ ] 8.2 Device-host task: VoiceDesign 1.7B device run, teacher-forced
      parity and perceptual parity. Gate: the parity record's VoiceDesign
      section is complete with its verdict.

## 9. Long form, concurrency and the timing record (device host)

- [ ] 9.1 Implement the long-form budget check (prompt tokens plus maximum
      frames against the position limit) with its typed refusal, and the
      device-side long single-generation run for one family. Gate:
      `cargo test -p colcheia-qwen3-tts limits` green on the host, and the
      device run's record shows a whole finite waveform for a multi-minute
      input.
- [ ] 9.2 Device-host task: the timing record — time to first packet and
      real-time factor per family and size, concurrent streams at the named
      concurrency levels under the batch cap, five repetitions after a
      warm-up, min and median, against `qwen-tts` 0.1.1 measured in the same
      session on the same accelerator; co-tenant state in evidence only; the
      evergreen record lands under the crate's `results/`. Gate: the
      measurement record holds every figure with its conditions and
      same-session ratios, and restates the synthesis-deadline
      reconciliation with the measured figures.

## 10. Documentation and final gates

- [ ] 10.1 Write the crate README: what the engine is, how to build, run and
      test it, the checkpoint layout in the shared model home, the
      dependencies with their pins and why each is used, the Apache-2.0
      license of every artifact, the GPU invocation, and the results as they
      stand; extend the serving crate's README with the synthesis surface and
      the new pin. Every document evergreen. Gate: `uvx --from pre-commit
      pre-commit run --all-files` passes.
- [ ] 10.2 Run the final gates at the tip: `bash scripts/openspec-validate.sh`
      printing `openspec: OK`, `uvx --from pre-commit pre-commit run
      --all-files` passing, and the publication scan over the branch's range
      printing nothing refused. Gate: all three outputs recorded in the
      change's evidence.
