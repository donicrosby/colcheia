# colcheia

A speech inference server in Rust on burn, with CubeCL as the kernel
backend, serving Whisper transcription over an OpenAI-compatible HTTP API
on AMD GPUs through ROCm, with CUDA and CPU builds.

## About

The server exposes the OpenAI transcription endpoint so existing clients
call it unmodified. Audio is decoded on intake, chunked by voice activity
for long-form transcription, and served through bounded admission: one
inference in flight, a bounded queue, and deadlines at every stage.

## Features

- `POST /v1/audio/transcriptions` — multipart file upload with the
  request fields the reference accepts
- `GET /v1/models` — the served model listing
- Response formats: `json`, `text`, `verbose_json`, `srt`, and `vtt`
- Streaming responses as server-sent events (`stream=true`)
- Timestamped segments with `verbose_json` and
  `timestamp_granularities[]=segment`
- Long-form audio chunked by voice activity detection
- Bearer-token authentication when `COLCHEIA_API_TOKEN` is set
- Bounded admission: one inference in flight, a bounded queue, a wait
  limit, an inference deadline, and per-write and intake deadlines
- Fault latch: an engine error latches the server unhealthy until it is
  restarted

## Quickstart

### Build

```sh
cargo build --release -p colcheia-audio-server
```

### Run

```sh
colcheia-audio-server --model openai/whisper-large-v3-turbo
```

### Run in a container

The published image carries the audio server and the ROCm runtime it loads; the checkpoint and the detector weights are read from mounts, and the device comes from the host.

```sh
docker run --rm \
  --device /dev/kfd --device /dev/dri \
  -p 127.0.0.1:8000:8000 \
  -v /path/to/whisper-large-v3-turbo:/models/whisper-large-v3-turbo:ro \
  -v /path/to/voice-activity-detector.safetensors:/models/voice-activity-detector.safetensors:ro \
  -e COLCHEIA_BIND=0.0.0.0:8000 \
  -e COLCHEIA_API_TOKEN \
  -e MODEL=/models/whisper-large-v3-turbo \
  -e ENGINE=whisper \
  -e VOICE_ACTIVITY_BASELINE_WEIGHTS=/models/voice-activity-detector.safetensors \
  ghcr.io/donicrosby/colcheia:main
```

`COLCHEIA_API_TOKEN` is taken from the caller's environment, and the bind beyond loopback requires it. The binary accepts the flags `--model`, `--engine`, `--revision`, `--detector-weights`, `--logit-margins` and `--bind`; `docker run --rm ghcr.io/donicrosby/colcheia:main colcheia-audio-server --help` prints their reference, and each falls back to the environment variable in [Configuration](#configuration). Posting an audio file to it as in [Call](#call) returns the transcript.

### Call

```sh
curl http://localhost:8000/v1/audio/transcriptions \
  -F model=whisper-1 \
  -F file=@audio.wav
```

```json
{"text": "Good morning. How are you?"}
```

With a bearer token:

```sh
curl http://localhost:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $COLCHEIA_API_TOKEN" \
  -F model=whisper-1 \
  -F file=@audio.wav
```

## Supported models and hardware

| Model | Checkpoint |
|---|---|
| `whisper-1` | `openai/whisper-large-v3-turbo` |

| Backend | Status |
|---|---|
| ROCm (Strix Halo) | Measured |
| CUDA | Correctness through the test image; performance not measured |
| CPU | Correctness only |

## Configuration

Every input arrives by long flag or by its mirrored environment variable;
a flag wins over a variable, a variable over the default. The bearer token
and the admission limits are environment-only — a flag's value is visible
in the process list.

| Input | Flag | Variable | Default |
|---|---|---|---|
| The model input | `--model` | `MODEL` | Required |
| The engine type | `--engine` | `ENGINE` | Required with a local directory |
| The model revision | `--revision` | `REVISION` | Latest |
| The VAD weights | `--detector-weights` | `VOICE_ACTIVITY_BASELINE_WEIGHTS` | The measured file from its upstream repository: a local path, a hub reference (`org/name:file@<revision>`), a git reference (`git+<url>#<revision>:<path>`), or a release asset (`release:<owner>/<repository>#<tag>:<asset>`) |
| Logit-margins capture | `--logit-margins` | `COLCHEIA_LOGIT_MARGINS` | Unset |
| The bind address | `--bind` | `COLCHEIA_BIND` | `127.0.0.1:8000` |
| The bearer token | — | `COLCHEIA_API_TOKEN` | Unset |
| Queue capacity | — | `COLCHEIA_QUEUE_CAPACITY` | `8` |
| Queue-wait deadline | — | `COLCHEIA_QUEUE_WAIT_SECS` | `30` |
| Inference deadline | — | `COLCHEIA_INFERENCE_DEADLINE_SECS` | `600` |
| Response-write deadline | — | `COLCHEIA_WRITE_DEADLINE_SECS` | `30` |
| Upload deadline | — | `COLCHEIA_UPLOAD_DEADLINE_SECS` | `60` |

A bind address beyond loopback without a token is refused at startup.

## Contributing

Commits follow the conventional-commits format, enforced by the
commit-msg hook. Install the hooks:

```sh
pre-commit install
```

The hooks check staged files at commit time. Before
committing a spec change, run:

```sh
bash scripts/openspec-validate.sh
```

## Release

A release starts from a `v*` tag pushed to the default branch.

1. Bump the workspace version in the root `Cargo.toml` and merge the change by
   pull request.
2. Tag the merged commit and push the tag:

   ```sh
   git tag v<version>
   git push origin v<version>
   ```

3. Read the workflow's result on the repository's Actions page: the release
   workflow verifies that the tagged commit is reachable from the default
   branch and that the tag matches the workspace version, then builds and
   pushes `ghcr.io/donicrosby/colcheia:v<version>` from the serving
   Dockerfile with provenance and an SBOM attestation, and creates the GitHub
   Release with generated notes, the attestation link and the SBOM attached.

A tag that does not match the workspace version fails the run before any
image is built.

## License

The project is licensed under Apache-2.0; see `LICENSE`.
