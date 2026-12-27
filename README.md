# colcheia

A speech inference server in Rust on burn, with CubeCL as the kernel
backend, serving Whisper transcription over an OpenAI-compatible HTTP API
on AMD GPUs through ROCm, with CUDA and CPU builds.

Licensed under Apache-2.0.

## About

Whisper serving on an integrated AMD GPU, where the usual stacks do not
run: the numerics were proven against the reference model first, then the
performance was measured and the conformance guard established.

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

The engine is the default feature. `--no-default-features` builds a
listener-only binary for host tests — no transcription route, no engine.

### Run

```sh
colcheia-audio-server \
  --model openai/whisper-large-v3-turbo \
  --detector-weights /path/to/voice-activity-detector.safetensors
```

The server prints `colcheia-audio-server listening on <addr> on <device>`
and serves until killed. A remote reference is fetched into the shared
model home; a local directory is read as it stands. The voice-activity
detector weights are resolved beside a local checkpoint directory or
fetched with a remote reference. Bind beyond loopback requires a token
(see Configuration).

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
| The revision pin | `--revision` | `REVISION` | Latest |
| The VAD weights | `--detector-weights` | `VOICE_ACTIVITY_BASELINE_WEIGHTS` | Required |
| Logit-margins capture | `--logit-margins` | `CONFORM_LOGIT_MARGINS` | Unset |
| The bind address | `--bind` | `COLCHEIA_BIND` | `127.0.0.1:8000` |
| The bearer token | — | `COLCHEIA_API_TOKEN` | Unset |
| Queue capacity | — | `COLCHEIA_QUEUE_CAPACITY` | `8` |
| Queue-wait deadline | — | `COLCHEIA_QUEUE_WAIT_SECS` | `30` |
| Inference deadline | — | `COLCHEIA_INFERENCE_DEADLINE_SECS` | `600` |
| Response-write deadline | — | `COLCHEIA_WRITE_DEADLINE_SECS` | `30` |
| Upload deadline | — | `COLCHEIA_UPLOAD_DEADLINE_SECS` | `60` |

A bind address beyond loopback without a token is refused at startup.

## Repository layout

Each crate carries its charter in its own README.

| Crate | Purpose |
|---|---|
| `colcheia` | Architecture registry, the `start_engine` entry point, and the serving surface's arguments |
| `colcheia-audio-server` | HTTP server: routes, intake, validation, and response encoders |
| `colcheia-whisper` | Whisper model: encoder, decoder, checkpoint loader, and long-form transcription |
| `colcheia-executor` | Architecture registry, startup device factory, and checkpoint resolution |
| `colcheia-voice-activity` | Voice-activity detector shared across models |
| `colcheia-speech-windowing` | Speech windowing for long-form transcription |
| `colcheia-audio-decode` | Audio decode and resample |
| `colcheia-beam-search` | Beam-search decoding |
| `colcheia-layers` | Shared layer utilities |
| `colcheia-test-backends` | Runtime selection for tests |
| `colcheia-whisper-harness` | Measurement harness: conformance scoring and timing |

A model's code lives in its own crate; an algorithm shared across models
lives in a shared crate and depends on no model crate.

## Documentation

- Crate READMEs: `crates/*/README.md`
- Specifications: `openspec/specs/`
- Contributor instructions: `AGENTS.md`
- Roadmap: `ROADMAP.md`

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

## License

Apache-2.0.
