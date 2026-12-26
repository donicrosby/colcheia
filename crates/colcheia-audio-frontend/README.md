# colcheia-audio-frontend

Container decode, resampling to the engine rate, and Whisper log-mel
feature extraction.

## What it does

An upload arrives as container bytes; the engine consumes mono f32 at
16 kHz and, downstream, log-mel features. The crate covers that distance:
it probes and decodes the container, downmixes to mono, resamples to the
engine rate, and computes log-mel features. The feature pipeline runs on
burn tensors; the decode and resample path is host code.

The log-mel surface is built to the Whisper mel specification and named
for it: the crate's only public log-mel type is `WhisperFrontend`. It is
not a model-independent frontend.

The request path never holds the whole clip at its source rate: each
packet is downmixed as it decodes and fed to a sinc resampler that holds
one input chunk, so only the resampled output accumulates. A duration cap
refuses as soon as the running total crosses it, before the rest is
decoded. A resampler that fails on audio that decoded is an error, never
a refusal.

## What lives here

- Container decode (`decode`, `decode_and_resample`), the resamplers
  (`StreamingResampler` fed chunk by chunk, `resample` for a clip already
  in memory), and the engine-rate constant (`ENGINE_RATE`).
- The log-mel pipeline (`WhisperFrontend`: `new`, `forward`,
  `log_mel_f32`, `src/features.rs`).

Belongs elsewhere: the Whisper model that consumes the mel lives in
`colcheia-whisper`; the HTTP handling of an upload lives in
`colcheia-audio-server`; voice activity detection lives in
`colcheia-voice-activity`.

## Using it

Two paths meet two callers. The request path calls `decode_and_resample`
on the upload bytes and receives engine-rate mono f32 in one pass. A
caller that already holds audio calls `decode`, then `resample` — audio
already at the engine rate passes through unchanged. The duration cap is
enforced during decode; a refusal reports the measured seconds, the
configured limit and how many packets were consumed.

`WhisperFrontend` is built on the caller's device; the caller settles the
backend.

## What it does not do

No container writing, no playback, no speech detection and no windowing.
Resampling targets the engine rate only.
