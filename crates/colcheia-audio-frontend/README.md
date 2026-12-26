# colcheia-audio-frontend

Container decode and resampling to the engine rate.

## What it does

An upload arrives as container bytes; the engine consumes mono f32 at
16 kHz. The crate covers that distance: it probes and decodes the
container, downmixes to mono, and resamples to the engine rate. The
decode and resample path is host code, and the crate names no model.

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

Belongs elsewhere: the HTTP handling of an upload lives in
`colcheia-audio-server`; voice activity detection lives in
`colcheia-voice-activity`.

## Using it

Two paths meet two callers. The request path calls `decode_and_resample`
on the upload bytes and receives engine-rate mono f32 in one pass. A
caller that already holds audio calls `decode`, then `resample` — audio
already at the engine rate passes through unchanged. The duration cap is
enforced during decode; a refusal reports the measured seconds, the
configured limit and how many packets were consumed.

## What it does not do

No container writing, no playback, no speech detection and no windowing.
Resampling targets the engine rate only.
