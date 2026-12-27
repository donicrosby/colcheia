# Proposal: Detector weights from a remote source

## Why

The voice-activity detector's weights are currently a local path only — the
operator must lay the ONNX file beside the deployment. The owner asked that the
detector's weights resolve from a remote source — a git repository or a release
— by repository and revision, the same way the model resolves from the hub.
This change adds that resolution, makes the measured file the default pinned to
its upstream home, and leaves the local path as the operator's override.

## What changes

- **A new `VOICE_ACTIVITY_BASELINE_WEIGHTS` grammar.** The variable (and its
  `--detector-weights` flag) accepts a local path — as today — or a remote
  reference in a documented grammar: a hub reference (`org/name:file`, as
  `MODEL` accepts), a git reference (`git+<url>#<commit>:<path>`), or a release
  reference (`release:<owner>/<repository>#<tag>:<asset>`).
- **A new `VOICE_ACTIVITY_BASELINE_REVISION` variable.** Applies to the hub and
  git forms exactly as `REVISION` applies to `MODEL`; the release form names
  its tag itself. Unset means the default's pinned commit for the hub and git
  defaults, and `latest` for an operator-supplied hub reference without a pin.
- **A default when both variables are unset.** The measured file from its
  upstream home: the ONNX asset bundled in faster-whisper 1.2.1 at
  `faster_whisper/assets/silero_vad_v6.onnx`, pinned to commit
  `65882eee9f5cdbeeb2d877f1131d48cf241b327d`. The variable's default carries
  the git reference; the revision variable's default carries the commit sha
  (not the tag — tags move). The file's sha256
  `4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2` is
  checked on every fetch, and a mismatch refuses startup.
- **A fetch in the model-load step.** All three remote forms are fetched at
  startup before the detector is constructed. A failed, unreachable, or
  mismatched fetch is a typed startup error naming the source and revision, and
  the process exits — never a server without its detector, never a fallback
  file.
- **An optional `VOICE_ACTIVITY_BASELINE_WEIGHTS_SHA256` for operator-supplied
  references.** An operator who supplies a remote reference without a recorded
  hash loads at their own risk; setting this variable adds an integrity check.
  Set-but-empty refuses; a mismatch refuses.
- **Logs.** The startup step logs the detector weights resolution (source kind,
  repository, revision; "local" for a path). The request log is untouched.
- **The README and the config table.** Rows for the weights (path or remote
  reference; default: the measured file's upstream reference), the revision
  (default: the pinned commit), the optional sha256. Evergreen — no shas in
  the README; the sha lives in the code's default and in the measurement
  record.

## Impact

- **Capabilities touched:** `audio-serving` (new requirement for detector
  weights resolution), `voice-activity-detection` (the loader already accepts
  bytes — no spec change needed).
- **Crates changed:** `colcheia-audio-server` (config, startup),
  `colcheia-executor` (the fetch types — a new module beside the hub loader,
  or a small addition to the checkpoint module).
- **New dependency:** either `gix` (gitoxide, MIT/Apache, pure Rust, shallow
  fetch of one ref and one blob) or the git CLI (GPLv2, subprocess only); the
  design recommends `gix`. No new HTTP dependency — the release download
  reuses the `reqwest` client that `hf-hub` already pulls in.

## Non-goals

- **The v6.3 safetensors export is out of scope for a remote default.** It is
  this project's own export of the release's jit and lives nowhere public. The
  local path is the way to run it.
- **No fallback file, no graceful degradation.** If the fetch fails, the server
  does not start. The operator must provide a reachable source.
- **No automatic weight selection by file format.** The operator picks the file
  (ONNX or safetensors) by pointing at it; the format is chosen by
  `DetectorConfig`'s constant default (`WeightsFile::BaselineOnnx` for the
  default; the operator explicitly selects the file —
  `DetectorConfig::for_file`, `framing.rs:222`). The loader's tensor-name
  check is a validation — the format is decided before the loader sees the
  bytes.
