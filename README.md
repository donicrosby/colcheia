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

### Install

```sh
cargo install colcheia --locked
```

### Build

```sh
cargo build --release -p colcheia
```

### Run

```sh
colcheia --model openai/whisper-large-v3-turbo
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

`COLCHEIA_API_TOKEN` is taken from the caller's environment, and the bind beyond loopback requires it. The binary accepts the flags `--model`, `--engine`, `--revision`, `--detector-weights`, `--logit-margins` and `--bind`; `docker run --rm ghcr.io/donicrosby/colcheia:main colcheia --help` prints their reference, and each falls back to the environment variable in [Configuration](#configuration). Posting an audio file to it as in [Call](#call) returns the transcript.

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

### Release notes

The package and the binary are renamed from `colcheia-audio-server` to
`colcheia`; the serving image's entrypoint binary is
`/usr/local/bin/colcheia`. No earlier binary name is kept as an alias.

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

## Running with Compose

The Compose deployment runs the serving image on an AMD ROCm host. Install the
host ROCm driver and Docker Compose v2. If the package is private, authenticate
with `docker login ghcr.io` first. Prepare `.env` before starting the service:

1. Copy the example settings and restrict the file mode. `.env` holds the
   deployment's only credential:

   ```sh
   cp .env.example .env
   chmod 600 .env
   ```

2. Generate the required token and set `COLCHEIA_API_TOKEN` in `.env` to the
   generated value. The server refuses a non-loopback bind without a token:

   ```sh
   openssl rand -hex 32
   ```

Confirm `COLCHEIA_VIDEO_GID` and `COLCHEIA_RENDER_GID` in `.env` match the host
using `getent group video render`. `COLCHEIA_IMAGE_TAG=main` is a moving tag
because no versioned release is published yet. Replace it with `vX.Y.Z` when a
release is available; available tags are listed on the
[container package page](https://github.com/donicrosby/colcheia/pkgs/container/colcheia).
Pull the chosen image explicitly, then start the service:

```sh
docker compose pull
docker compose up -d
```

Compose passes variables from `.env` to the container and does not pull on
every start. Run `docker compose pull` after changing the image tag or when you
want to refresh a moving tag. The `colcheia-cache` volume keeps downloaded model
files across container updates; remove it with `docker compose down --volumes`
when deploying a moving tag and you need to discard a cached model that may
outlive an image update. Follow startup and request logs with:

```sh
docker compose logs -f colcheia
```

Check service health with `docker compose ps`; Docker reports the
healthcheck as `starting`, `healthy`, or `unhealthy`. The check requests
`GET /health`; model loading can take several minutes, so the healthcheck
allows a thirty-minute startup period.

The `compose.yaml` stop grace period (660 s) must exceed the configured inference
deadline (default 600 s). If the deadline is raised, raise the stop grace to
match.

The port is published on host loopback at `http://127.0.0.1:8000`. To expose it
on other interfaces, change the host address in `compose.yaml`'s `ports` entry
to `0.0.0.0:8000:8000` and set a strong `COLCHEIA_API_TOKEN` in `.env` first.
Requests from remote clients must send that value as a bearer token.

To select a different model, update `MODEL` in `.env` to a remote model
reference or a local model directory. Set `ENGINE` when `MODEL` points to a
local directory. Restart the service after changing settings:

```sh
docker compose up -d
```

## License

The project is licensed under Apache-2.0; see `LICENSE`.
