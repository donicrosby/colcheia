# Proposal: Detector weights from a remote source

## Why

The voice-activity detector's weights are currently a local path only — the
operator must lay the ONNX file beside the deployment. The owner asked that the
detector's weights resolve from a remote source — a git repository or a release
— by repository and revision, the same way the model resolves from the hub.
This change adds that resolution, makes the measured file the default pinned to
its upstream home, and leaves the local path as the operator's override.

## What changes

- **One `VOICE_ACTIVITY_BASELINE_WEIGHTS` grammar.** The variable (and its
  `--detector-weights` flag) accepts a local path or a remote reference:
  `org/name:file` with an optional `@<revision>` suffix for a hub file,
  `git+<url>#<revision>:<path>` for a git file, or
  `release:<owner>/<repository>#<tag>:<asset>` for a release asset.
- **A default when the weights variable is unset.** The measured file from its
  upstream home: the ONNX asset bundled in faster-whisper 1.2.1 at
  `faster_whisper/assets/silero_vad_v6.onnx`, pinned to commit
  `65882eee9f5cdbeeb2d877f1131d48cf241b327d`. The default git reference
  carries the commit sha. The commit names the tree, the tree names the file,
  so nothing else can sit under it. No hash check is performed; the measured
  file's sha256 stays a measurement fact in the measurement record.
- **Weights resolution in the model-load step.** Remote forms are resolved at
  startup before the detector is constructed. A cached copy is served on a
  transient failure, never on a refusal. A refusal or a transient failure with
  no cached copy is a typed startup error naming the source and revision; the
  process exits rather than serving without its detector.
- **Logs.** The startup step logs the detector weights resolution (source kind,
  repository, revision; "local" for a path). The request log is untouched.
- **The README and the config table.** Document the weights variable as a path
  or remote reference, with the measured file's upstream reference as default;
  the commit lives in the code's default.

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
- **No startup without detector weights.** A transient failure may use a
  cached copy; a refusal does not. Without a usable copy, startup fails.
- **No automatic weight selection by file format.** The operator picks the file
  (ONNX or safetensors) by pointing at it; the format is chosen by
  `DetectorConfig`'s constant default (`WeightsFile::BaselineOnnx` for the
  default; the operator explicitly selects the file —
  `FramingConfig::for_file`, `framing.rs:222`). The loader's tensor-name
  check is a validation — the format is decided before the loader sees the
  bytes.
