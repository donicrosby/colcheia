# colcheia-audio-decode

Container decode and resampling to the engine rate.

## What it does

An upload arrives as container bytes; the engine consumes mono f32 at
16 kHz. The crate decodes the container, downmixes to mono, and resamples
to the engine rate. The decode and resample path is host code, and the
crate names no model.

## Using it

`decode_and_resample` takes the upload bytes and returns engine-rate mono
f32 in one pass. A caller that already holds audio calls `decode`, then
`resample` — audio already at the engine rate passes through unchanged.
The duration cap is enforced during decode.

## What it does not do

No container writing, no playback, no speech detection and no windowing.
Resampling targets the engine rate only.
