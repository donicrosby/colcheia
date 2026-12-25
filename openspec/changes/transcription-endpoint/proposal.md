# Proposal

## Why

The engine transcribes recordings through its long-form line, but nothing
serves that line over a network: a client written for the OpenAI audio API
has nothing to call. The roadmap's OpenAI audio API row asks for a
`/v1/audio/transcriptions` endpoint with a streaming response, so an existing
client works against this engine unchanged. This change specifies that
endpoint: the wire contract, the crate that serves it, the network surface's
security decisions, the transcription path behind it, and the measurement
that prices the serving overhead. It builds nothing; the implementation
follows as stages cut from the task list.

## What Changes

- Add the `colcheia-audio-server` crate: the HTTP transport, multipart request
  parsing, allow-list validation, response encoding (`json`, `text`,
  `verbose_json`, `srt`, `vtt`), the served-model listing, server-sent-event
  streaming, and the admission, authentication, timeout, logging and
  device-state behaviors. It depends on the engine crate; transcription itself
  stays in the engine crate, and the server names no backend.
- Add `GET /v1/models`: the reference's list object over one served-model
  constant — the interim hard-coded entry `whisper-1` with the model object's
  metadata — and accept `whisper-1` as the served model's alias beside the
  engine's own model id on the transcription endpoint. Both surfaces read that
  one constant; the list derived from the models the engine can load is a later
  change.
- Add one additive entry point to the engine's long-form composition that
  reports each window's segments as the window completes — the streaming
  source. The production entry points, the composed output and the timing
  observer seam are unchanged; a no-op reporter composes byte-identical output.
- Add the `audio-serving` capability spec and one additive requirement on
  `long-form-transcription`. The `rtf-measurement` spec is cited as the
  measurement protocol, not edited.
- Measure the served line once on the device: a record section in
  `crates/colcheia-whisper-harness/results/rtf.md` carrying the endpoint's own overhead
  (request to first byte, request to last byte) beside the engine's composition
  line, under the measurement protocol and the device discipline the archived
  long-form performance design states.

## Impact

- New workspace member `crates/colcheia-audio-server`; one additive public
  function in `crates/colcheia-whisper/src/long_form.rs`; a dated section in
  `crates/colcheia-whisper-harness/results/rtf.md`; the crate's README.
- The endpoint measurement client lives in the measurement host's own tooling,
  beside the existing runner; nothing of it is committed here.
- Every claim about the reference API is marked VERIFIED (page named, date
  read) or ASSUMED in the design; the deviations from the reference are named
  there with what the endpoint does instead.

## Non-goals

- No other endpoint: `/v1/audio/translations`, `/v1/audio/speech`, the model
  retrieve and delete routes (`/v1/models/{model}`) and Realtime stay unbuilt.
  The models list is the interim hard-coded entry, not a catalogue derived
  from the models the engine can load.
- No word timestamps, token logprobs, speaker diarization, prompt conditioning,
  sampling at nonzero temperature, multilingual serving or tunable chunking:
  the engine's served line does not produce them, and the endpoint rejects the
  fields that ask for them rather than silently ignoring them.
- No per-token streaming: deltas are per segment, at window completion.
- No TLS in the server: a non-loopback deployment terminates TLS at the
  deployer's proxy.
- No edit to the `rtf-measurement` spec and no change to the long-form line's
  output, its defaults or its measurement observer seam.
