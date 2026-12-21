# Intake fixtures

Audio files the intake tests read. Two are byte copies of the engine crate's
committed goldens; every other file is produced once from the WAV twin with
ffmpeg, and the command that produced it is listed here so the file can be
regenerated. No tool version is recorded: a fixture is valid because it
decodes to what its oracle expects, not because of the build that encoded it.

Run the commands in this directory. `-y` overwrites; `-loglevel error`
keeps the output quiet.

| file | produced by | what it proves |
|---|---|---|
| `passage.wav` | byte copy of `crates/colcheia-whisper-harness/golden/voice/kokoro-pride-and-prejudice/speech.wav` | the lossless twin: 24 kHz mono PCM, 21.542 s; decodes to its own samples exactly |
| `librispeech.flac` | byte copy of `crates/colcheia-whisper-harness/golden/voice/librispeech-scarlet-letter/1221-135767-0000.flac` | the FLAC container: 16 kHz mono, 24.85 s; decodes to its own samples exactly |
| `passage.mp3` | `ffmpeg -y -loglevel error -i passage.wav -c:a libmp3lame -b:a 64k passage.mp3` | the MP3 container (MPEG audio layer III) |
| `passage.mpga` | `ffmpeg -y -loglevel error -i passage.wav -c:a libmp3lame -b:a 64k -f mp3 passage.mpga` | a bare MPEG-audio stream (the upload API's `mpga`) — the MP3 demuxer without an ID3 header |
| `passage.mpeg` | `ffmpeg -y -loglevel error -i passage.wav -c:a libmp3lame -b:a 64k -f mp3 passage.mpeg` | the MPEG audio elementary stream the upload API names `mpeg`: the same bytes as `passage.mp3` under its other name. An MPEG program stream wrapping MP3 is a different container, one the pinned decoder refuses; the API does not name it |
| `passage.m4a` | `ffmpeg -y -loglevel error -i passage.wav -c:a aac -b:a 64k passage.m4a` | the ISO media container with AAC-LC (the upload API's `m4a`) |
| `passage.mp4` | `ffmpeg -y -loglevel error -i passage.wav -c:a aac -b:a 64k passage.mp4` | the same container under the upload API's `mp4` name |
| `passage.ogg` | `ffmpeg -y -loglevel error -i passage.wav -c:a libvorbis -q:a 4 passage.ogg` | the Ogg container with Vorbis |
| `passage.webm` | `ffmpeg -y -loglevel error -i passage.wav -c:a libvorbis -q:a 4 passage.webm` | the WebM container with Vorbis |
| `passage.opus` | `ffmpeg -y -loglevel error -i passage.wav -c:a libopus -b:a 32k passage.opus` | the Ogg container with Opus — the codec the intake refuses: this file answers 415 |

## What the decode tests assert

- Lossless fixtures (`passage.wav`, `librispeech.flac`): the decoded samples
  equal the file's own samples exactly.
- Lossy fixtures: the decoded duration equals the twin's within one frame of
  the codec's frame size (the MP3, AAC, Vorbis and MPEG-stream encoders pad
  to whole frames; the durations measured on these files are 21.542 s for
  `mp3`, `mpga`, `m4a`, `mp4` and `ogg`, 21.552 s for `mpeg`, 21.554 s for
  `webm`), and the decoded signal correlates with the twin's at the
  resampled rate above the bound the decode test states — the per-codec
  distortion is why the bound is a correlation, not a sample equality.
- `passage.opus`: the probe refuses it before any decode; nothing is asserted
  about its samples.

A regenerated lossy file is a new fixture only if the decode tests still
pass against it; if they do not, the encoder changed the signal beyond the
stated bound and the bound, not the file, is what needs looking at.
