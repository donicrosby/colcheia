# Shared engine executor: load before bind, warm before serve

## Why

The served line's startup settles the configuration and the device, then
binds the port; no engine exists when the listener opens, and the router the
transcription endpoint change adds is wired around an engine the startup
never loads or warms. Each decode allocates the full decoder key/value cache
zero-filled and drops it when the request ends. The framework's compile
cache is on and global, so a cold-cache process pays every served shape's
kernel compilation inside the first request that uses it.

Where the checkpoint comes from has the same gap: the loaders take a
directory, the server's configuration refuses startup when the environment
names none, and no code path fetches a model — a machine without a
hand-placed tree cannot start serving at all. Every architecture can share
one home, so one fetched tree serves every consumer.

A second serving task — a speech-synthesis engine ported to this stack —
and a second serving surface are planned, and both need the same startup
machinery: device selection, checkpoint resolution and loading, cache
allocation and warm-up. That machinery is model-independent, so it belongs in a shared
crate, not in a model crate or in one server's `main`. The structure
follows the serving-engine startup pattern — an architecture registry,
load before bind, warm before serve, key/value state allocated once from
the model's own configuration — adapted where it fits this stack: the load
shape is adopted, not the paging machinery of a server that juggles many
models and concurrency levels, because this engine serves one inference at
a time.

## What Changes

- A new shared crate `colcheia-executor` owns startup device selection
  (moved from the server without behavior change: probe order, typed
  absence, never a CPU fallback), checkpoint resolution from one shared
  model home, loading behind an
  architecture registry, cache-slot ownership and warm-up. It names no
  model and depends on no model crate.
- The server crate implements the executor's architecture trait over the
  Whisper loaders and registers the Whisper architecture; the server's
  device module becomes a re-export of the executor's factory.
- The Whisper crate gains a decode trait whose method takes an externally
  allocated cache slot as a parameter, its setup written once in the
  implementation, added beside the existing free entries; the existing free
  functions stay exactly as they are in this change — a later, separate
  change refactors them — and once the transcription endpoint change has
  landed the served path calls the trait method on the executor-owned slot.
- The executor resolves every architecture's checkpoint from one shared
  model home — the selected loader's cache layout, located by that
  loader's own cache environment when set, else the server's model-home
  setting, else the loader tooling's default: latest by default, pinning
  the user's option — an unpinned source resolves the source's head
  revision at startup with one request, and a pinned source — a full
  commit sha or a tag in the user's configuration — loads from the home
  without any request when the home holds it. Checkpoint loaders register
  by name behind the executor's loader trait — given a source and the
  home, make the declared files present and return the directory, parsing
  no weights — and the configuration selects one, the first registered
  serving by default, so a second loader is a registration, never a design
  change; the hub-backed loader is the first registration. An absent
  revision is fetched into the home first, atomically and under the home's
  lock; an unresolved head whose home holds a snapshot serves it with one
  metadata-only log line naming the revision — the choice the user made
  by not pinning. Each architecture's source is typed registry data — the
  remote reference and the files its loader reads, revision latest by
  default — and a remote source that cannot serve answers a typed refusal
  naming the source, the revision and the home, never a fallback to a
  different revision or source. The configuration's model input — a remote
  reference or a local path, passed with the engine type that names the
  registered architecture, the shape the serving engine's precedent gives
  it — selects the source: a local path is read directly, with no remote
  contact. The checkpoint environment variable and its startup refusal go:
  the shared model home is the only source of a remote-resolved
  checkpoint, and no test skips for want of one. Resolution runs at
  startup and on explicit test paths only — never on a request path — and
  no gate touches a network: the resolution tests run against a fake
  loader behind the executor's trait, and at most one integration test
  drives the real hub-backed loader against a loopback endpoint and
  asserts the trait's contract only.
- Server startup becomes: configuration, checkpoint resolution, device,
  load, allocate one cache
  slot, warm every served shape, `router(engine)`, bind — in that order,
  with the bind last. The configuration inputs — the bind address, the
  checkpoint path, the detector weights — arrive by flag or by environment
  through clap, one long flag per input named `--<kebab-case of the
  input>`; the authentication token stays environment-only, never a flag;
  the second stage's startup task builds the wiring. Each served shape is
  run once at startup and logs one
  structured line with its duration, metadata only. A configuration field
  skips the warm-up for host tests; the served-models list stays the
  hard-coded constant.
- The `model-configuration` capability gains the cache-slot requirement
  (this change's delta, added now). The new `checkpoint-resolution`
  capability carries the shared-home requirements (this change's delta,
  added now; its proofs are built by the first stage). The `audio-serving`
  capability gains
  the startup and configuration-flag requirements and the amended
  device-absence requirement as a delta added by a gated stage, once
  `audio-serving` exists as a main spec
  (the transcription endpoint change archived); the intended requirement
  text is decided in this change's design.
- A measurement record of startup timing — cold against warm compile
  cache, first against second request — and README updates for the
  startup sequence and the crate layout.

No wire behavior changes: no HTTP route, request field or response shape
moves.

## Non-goals

- No paged attention, no batching, no prefix caching, no CUDA-graph-style
  capture or replay (banned on the device this repository measures on:
  capture runs have taken the host down), no memory profiling.
- No served-models list derived from the loaded engines; the list stays the
  hard-coded constant and a derived list is a later change.
- No speech-synthesis engine and no TTS seam; the executor stays
  task-agnostic and a second task seam lands beside `Transcriber` in a
  later change.
- No per-token deltas; lifting the decode loop out of the model crate
  behind a step seam is a follow-up, not this change.
- No post-load weight-repack hook until a kernel or a quantization path
  needs one.
- No measurement figure in any document; numbers live in the results
  records.
- No GGUF or ONNX loading designed here — and none precluded: the engine
  type is an open `ArchitectureId`, the source is a typed enum with
  `Remote { reference, revision }` and `Local { path }` variants, and
  loaders register by name, so a GGUF source, an ONNX engine or a second
  loader registers later without touching the inputs.

## Impact

- Capabilities: `model-configuration` (two ADDED requirements, now),
  `whisper-checkpoint-loader` (the landed proofs and the one requirement
  line naming the removed checkpoint variable; their MODIFIED blocks ride
  the resolution build task's commit, which settles the rewritten
  invocations — the open transcription-endpoint change's two mentions are
  its own documents, re-based against this change after its archive, and
  archived changes name the variable as history and stand),
  `checkpoint-resolution` (new capability, ten ADDED requirements, now —
  its proofs are built by the first stage) and
  `audio-serving` (the ADDED startup and configuration-flag requirements
  and one MODIFIED device-absence requirement, added by the stage gated on
  that capability's main spec existing — today it stands only as the
  transcription endpoint change's delta).
- Crates: new `colcheia-executor`, which owns the loader trait and its
  registry and carries the hub-backed loader (`hf-hub`, pinned) as its
  first registered implementation —
  the change's only new runtime dependency;
  `colcheia-audio-server` (device module
  becomes a re-export, startup wiring, configuration warm-up field, a
  model-home setting and the optional revision pin);
  `colcheia-whisper` (a decode trait whose cache-taking method serves the
  executor-owned slot, added beside the existing free entries, which stay
  unchanged, the published checkpoint-source constants, the executor as a
  test-only dependency for the real-checkpoint tests' home resolve, and
  the loaders unchanged). `colcheia-voice-activity` is
  untouched; its own loader stays its own.
- Records and docs: the startup measurement joins the results records under
  `crates/colcheia-whisper/results/`; the READMEs gain the startup sequence
  and the executor crate in the layout.
