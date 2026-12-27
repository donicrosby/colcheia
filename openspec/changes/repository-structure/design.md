# Design — repository-structure

Facts about this repository were read in the tree at `main` (`ff0fc09`), the
base of this change. Facts about vLLM were read at tag `v0.35.0` (the newest
stable tag; `v0.36.0` exists only as release candidates) through the GitHub
API — the recursive tree and the file contents named beside each claim.
Everything else is marked VERIFIED or ASSUMED.

## 1. The target crate tree

Dependency direction is upward only: foundations ← engine ← model crates ←
facade ← applications. A shared crate names no model and depends on no model
crate (the repository rule file, Code layout).

| crate | what lives there | may depend on | names |
|---|---|---|---|
| `colcheia-layers` (new) | the key-value cache with its in-place aliasing guard, the direct attention and layernorm kernels | burn, cubek | no model |
| `colcheia-audio-decode` (new) | container decode, resample, log-mel feature extraction, parameterized by plain numeric config values | burn, speech-windowing, symphonia, rubato | no model |
| `colcheia-speech-windowing`, `colcheia-beam-search`, `colcheia-test-backends` (unchanged) | window functions, beam search, test runtime selection | burn | no model |
| `colcheia-executor` (the engine; extended) | startup and device selection, the transcriber trait, cache-slot ownership, warmup, the decode loop machinery, the long-form pipeline stages, the speech-activity provider seam, engine knobs | layers, audio-decode, speech-windowing, beam-search, burn | no model |
| `colcheia-whisper` (slimmed) | the model file only: encoder and decoder graphs, tokenizer, loader, provenance, model configuration, sampling policy | executor, layers, audio-decode, beam-search, speech-windowing, voice-activity | whisper |
| `colcheia-voice-activity` (unchanged home) | the VAD model | the engine's seam trait when the pipeline binds it, test-backends | the VAD model |
| `colcheia` (new; the facade) | the architecture registry — one explicit list — and re-exports of the engine's handles | executor, whisper, later model crates | every model it registers |
| `colcheia-audio-server` (slimmed) | the wire surface: HTTP routes, admission, validation, response encoding, serving config | facade, audio-decode | no model |
| `colcheia-whisper-harness` (new) | the conformance and timing binaries and their fixture loading | whisper, engine, layers, audio-decode, speech-windowing, voice-activity | whisper |

Correction to the first cut of the direction chain ("model file ← engine"):
the edge between the engine and a model crate points the other way. The
model crate implements the engine's trait, so it depends on the engine; an
engine that depended on model files would name models, which the rule file
forbids and which the engine-executor design's trait decision already settles
(VERIFIED, read in that change's design before its landing: the model crate
implements the engine's trait, so the dependency edge points from the model to
the engine). Everything else in the chain holds.

Every external crate a new manifest carries is copied verbatim — same
source, same revision or version, the features the moved files use — from
the manifest of the crate its code leaves, and no external crate beyond
that copied set enters any manifest at any stage; the "may depend on"
column above names the workspace edges the stage gate reads. The pins the
copies come from, as the source manifests hold them at `ff0fc09`: the burn
family (burn, burn-cubecl, burn-signal, burn-store) at git `tracel-ai/burn`
rev `b4c723732f2819c5952df1a54b9f587b6a3e477a`, and cubek at git
`tracel-ai/cubek` rev `736edc96064e5a5e8ac3cd19d47dd41dfef842dd` — git
dependencies because they are the repository's standing pins of a
pre-release stack — and from crates.io serde `1.0.229`, serde_json
`=1.0.154`, symphonia `=0.6.1` with the server's codec feature set, and
rubato `=5.1.1`. Per new crate: harness — the burn family, serde,
serde_json; layers — burn, burn-cubecl, cubek; colcheia-audio-decode — burn,
symphonia, rubato, serde; facade — none; the executor's additions copy from
the whisper manifest what the moved loop and pipeline files import, under
the same rule. Pins stay restated per crate: the root manifest has no
`[workspace.dependencies]` table and this change adds none — hoisting the
pins would rewrite every existing manifest, which is not a
behavior-preserving move.

## 2. The mapping table

Line counts read at `ff0fc09` (`find … | xargs wc -l`). The stage column
names the migration stage that moves the module (section 8).

| current module (lines) | target | stage |
|---|---|---|
| `colcheia-whisper/src/bin/conform.rs` (4,804) | `colcheia-whisper-harness/src/bin/conform.rs` | harness |
| `colcheia-whisper/src/bin/rtf.rs` (3,130) | `colcheia-whisper-harness/src/bin/rtf.rs` | harness |
| `colcheia-whisper/golden/` with its `PROVENANCE.json` — except `golden/second_config/`, which stays with the model crate under `tests/fixtures/` — `scripts/make_golden.py` and the `golden_voice`, `golden_voice_restore`, `voice_text` scripts it chains, the `scripts/tests/` capture set with `test_golden_voice.py` and `test_decode_identity.py`, `results/conformance.md`, `results/rtf.md` | `colcheia-whisper-harness` — the binaries are the fixtures' runtime consumer and the records are their runs'; the staying readers of moved files are served by re-pointed paths, never copies; the whisper row's "provenance" is `src/provenance.rs`, which stays, and the remaining scripts and results contents stay with the model crate | harness |
| `colcheia-audio-server/src/intake.rs`, decode and resample machinery (858 total) | `colcheia-audio-decode` decode and resample modules | frontend |
| `colcheia-audio-server/src/intake.rs`, admission guards and limits | stays in the server, calling the frontend with its limits | frontend |
| `colcheia-whisper/src/frontend.rs` (756), the crate-root `frontend/` arrays its `include_bytes!` embeds and their repo-root generator `scripts/make_frontend_constants.py` | `colcheia-audio-decode` features module — the arrays move with it as committed bytes into the new crate's crate-root `frontend/` directory and the generator beside them into the crate's `scripts/` directory; whisper maps its preprocessor config to the module's plain-value parameters | frontend |
| `colcheia-whisper/src/attention_direct.rs` (404) | `colcheia-layers` | layers |
| `colcheia-whisper/src/layernorm_direct.rs` (310) | `colcheia-layers` | layers |
| `colcheia-whisper/src/decoder/cache.rs` (563) | `colcheia-layers` cache module; the in-place aliasing guard travels with the cache | layers |
| `colcheia-whisper/src/decoder/generate.rs`, loop machinery (2,629 total) | executor crate decode module: the loop searches through the shared beam-search crate it already imports and calls the model through the transcriber trait | engine |
| `colcheia-whisper/src/decoder/generate.rs`, sampling and suppression policy | stays in `colcheia-whisper` as model policy behind the seam | engine |
| `colcheia-whisper/src/long_form.rs`, generic stages — windows, encode, decode, segment assembly, timing instrumentation (2,017 total; the entry point is already generic over `<Score, Decode>`) | executor crate pipeline module, generic over the transcriber and speech-activity seams | engine |
| `colcheia-whisper/src/long_form.rs`, pieces loading and whisper glue | stays in `colcheia-whisper` | engine |
| `colcheia-whisper/src/config.rs` (1,366: model, generation, preprocessor and checkpoint config) | stays in `colcheia-whisper` — it is the model's configuration; the engine holds it opaquely as the trait's associated type | — |
| `colcheia-whisper` encoder (792 across three files), decoder graph (528 across three), tokenizer (401), loader (238), provenance (397), `lib.rs` | stay in `colcheia-whisper` | — |
| `colcheia-audio-server/src/error.rs` (224) | stays; its shape belongs to the error-handling change | — |
| `colcheia-audio-server/src/device.rs` (186) | thinned to a call by the engine-executor change before these stages; what remains, stays | — |
| `colcheia-audio-server` config (198), validate (180), encode (156), models (108), main (91), `lib.rs` (16) | stay in the server | — |
| `colcheia-voice-activity` (5,569) | stays; tensor names become constants | vad names |
| `colcheia-beam-search` (1,064), `colcheia-speech-windowing` (966), `colcheia-test-backends` (417) | stay | — |

The registration the engine-executor change wires in the server crate moves
to the facade in the facade stage; the trait and the registry lookup it keys
stay in the engine.

## 3. The minimal-split rule, and what was not split

A crate exists only with a second consumer or a different build unit.
Applied:

- Four new crates, each with its second consumer at birth: layers (engine and
  model crates), colcheia-audio-decode (server and model crates), facade (server
  now, any later entry point, and the registry list that must live above the
  models), harness (a different build unit — binaries, not a library).
- One harness crate with two binaries, not two crates: they share fixture
  and checkpoint loading and have no separate consumer.
- Not split: no `colcheia-config` crate — the config that exists is the
  whisper model configuration and a shared crate may not carry it; the
  engine's own knobs are its startup module. This corrects the first cut
  ("config … as modules of the engine"): model config stays in the model
  crate, engine knobs already live in the engine.
- Not split: no `colcheia-long-form` crate — the pipeline is a module of the
  engine; its only consumer is the engine's run path.
- Not merged: speech-windowing is not folded into colcheia-audio-decode. It is
  a settled shared crate with its own capability spec; folding rewrites ten
  requirement homes for no behavior or grok-ability gain.
- Not split: no platforms crate. vLLM's `platforms/` puts device-specific
  operations behind one interface (`vllm/platforms/interface.py` with
  `cuda.py`, `rocm.py`, `cpu.py` beside it, VERIFIED at v0.35.0); here
  burn/cubecl already abstract the runtime, the test selector picks the
  backend by environment variable, and startup picks the device. A second
  consumer for a platforms crate does not exist.
- Not split: encoder/decoder graphs, tokenizer, loader and provenance stay
  in the model crate — they are the model file's contents.

## 4. The registry seam

The checkpoint configuration's architecture name resolves through one
explicit list in the facade crate: architecture-name constant → a factory
for the model implementation. The pattern is vLLM's
`vllm/model_executor/models/registry.py` (VERIFIED at v0.35.0): one file,
explicit dictionaries such as `_MULTIMODAL_MODELS = {` (opens at line 344)
whose entries pair an architecture string with a module and class —
`"WhisperForConditionalGeneration": ("whisper", "WhisperForConditionalGeneration")`
at line 676 — resolved by `resolve_model_cls` (line 1,561) over the models directory's 291
`.py` files — model files one per architecture beside helper modules —
`whisper.py` among them. No auto-registration, no
linkme-style crates, no dylibs: the list is compile-time, readable in one
sitting, and fails closed.

- The architecture-name literal is spelled once, as a constant in the model
  crate that owns it; the facade's list cites the constant.
- An unknown architecture name fails closed with the engine startup's
  no-implementation answer, naming the unknown name and the registered set.
  The answer's error type belongs to the error-handling change; this design
  pins the behavior, not the type.
- The lookup machinery (trait, architecture keying) stays in the engine
  crate, which names no model; only the list — which must name models —
  lives in the facade. The server never names a model crate.

## 5. The names policy

Every literal that is a name — environment variable, JSON key, wire field,
header, tensor or special token, CLI flag, error code — is a typed constant
or enum in the crate that owns it, spelled as a string exactly once, at its
definition. Format strings, log prose and test names are not boundary names;
the census includes test modules, so its counts are an order, not a defect
list. The vLLM reference for environment names is `vllm/envs.py` (VERIFIED
at v0.35.0): one module, an `environment_variables` dictionary (line 632)
mapping every name to its accessor, resolved through one `__getattr__`
(line 2,468).

Boundary with the error-handling change: error types, their Display strings
and the wire error mapping (the `invalid_request_error` code among them) are
that change's; this change types the remaining name literals and moves error
code as-is.

Current offenders and their targets:

| class (examples read at `ff0fc09`) | home now | target |
|---|---|---|
| harness flags and keys: `pass` (15 occurrences), `subcommand` (14), `run_id` (13), `device` (14), `rocm:0` (13), `--beams` | whisper crate binaries | constants and enums in the harness crate, at the harness-names stage; the accepted flags are unchanged |
| checkpoint tensor names: `conv1.bias`, `_v_142` | voice-activity `loader/mapping.rs` literals | constants in the voice-activity crate, at the voice-activity-names stage |
| wire field names: `model`, `timestamp_granularities[]`, `temperature`, `file`, `data` | server literals | constants or serde-renamed enum fields in the server crate, at the frontend stage |
| environment names: the checkpoint path variable, the warmup-skip variable | server config literals | a constant in the reading crate: the server's at the frontend stage; the startup's in the engine-executor change, which lands the startup code that reads them |
| special-token strings in the decode path | whisper literals | constants in the whisper crate, at the whisper-names stage |
| error codes: `invalid_request_error` (7) | server literals | the error-handling change (excluded here) |

## 6. Relation to the engine-executor change

The engine crate is the engine-executor change's `colcheia-executor`, kept
under its name and extended by the engine and facade stages — not renamed.
Reasons: that change lands before these stages run, and its folded specs,
the server wiring and its README cite the crate home; a rename immediately
after landing rewrites freshly archived citation homes for no behavior gain.
The name's lineage is recorded in its own design, and the crate's internal
modules (startup, decode, pipeline) carry the grok. Discarded alternative:
renaming to `colcheia-engine` during the engine stage, which would add one
more sweep over the folded model-configuration and audio-serving specs.

This change is the follow-up that the engine-executor design defers: the
decode-loop lift behind a step seam — that design's discarded-alternatives
item reads "A follow-up.", the lift deferred because doing it there would
edit the files the transcription-endpoint change was editing — and the
decode loop's one-readback-per-step shape moves with the loop. Where its first stage has the server crate implement the trait over
the whisper loader and hold the registration, the facade stage moves that
list to the facade; the trait, the slot and warmup decisions stand
unchanged. Its cache slot stays the only allocation point; the layers stage
changes only the crate the cache type lives in, which the slot holds
opaquely either way.

## 7. The long-form pipeline as engine stages

The pipeline (windows → encode → decode → segments) becomes modules of the
engine running over seams: windowing from the shared speech-windowing crate,
speech activity from a provider seam (the voice-activity crate implements
it or is bound at the facade's wiring, so the engine names no model), encode
and decode from the transcriber trait, segment assembly and the timing
instrumentation generic. The whisper-specific constants the pipeline reads
come from the checkpoint configuration through the trait, not from literals
in the engine. There is no TTS seam: the pipeline is transcribe-only and
stays that way.

## 8. The migration stages

Every stage is behavior-preserving, lands on a green `main`, and none runs
before the engine-executor change has landed. The gates of every stage: the
golden conformance harness bitwise-identical on the committed fixtures
through the moved code paths; the whole host suite; the device suite for the
crates touched, in the dedicated test images with the runtime selected by
environment variable; `scripts/openspec-validate.sh`; the publication scan
over the branch range; and the stage's citation sweep committed with the
move. Each stage is one behavior-preserving step with one concern.

1. **Harness binaries out.** `colcheia-whisper-harness` with `conform` and
   `rtf`, their `[[bin]]` target names `whisper-conform` and `whisper-rtf`
   preserved verbatim, flags, subcommands and output formats unchanged; the
   "Running on the GPU" section stays in the whisper crate's README with its
   commands updated — the updated commands differ from the pre-move ones
   only in the crate selector, and the container mounts and environment
   values that cite the binaries by target name survive unchanged, so the
   specs citing the section by name survive. The committed `golden/`
   fixtures with their `PROVENANCE.json`, the fixture-generating scripts
   (`make_golden.py`, the `golden_voice` and `voice_text` chain it
   imports, and the standalone restore step `golden_voice_restore.py`,
   whose window outputs the voice path consumes) and the records
   `results/conformance.md` and `results/rtf.md` move with the
   binaries, together with the `scripts/tests/` capture set and the two
   tests whose subjects move — `test_golden_voice.py` loads
   `golden_voice.py` and reads the committed record,
   `test_decode_identity.py` loads `voice_text.py` and reads the samples,
   and the moved `rtf.rs` writer tests include the samples themselves;
   the frontend-rule derivation test, its script, the second-config
   generator and a copy of the module loader stay behind.
   `golden/second_config/` is no harness fixture — no binary reads it —
   and relocates within the crate to `tests/fixtures/second_config/`,
   beside the ignored loader test and the generator that consume it. The
   staying readers of moved files are served by re-pointed paths, never
   copies: the frontend property tests' waveform and the provenance
   tests' record resolve against the sibling harness crate's `golden/`,
   as the crate's tests already read their siblings' golden directories,
   and the generator's default output, the README's citations and the
   ignore rules serving the moved directories follow the files they
   name. Staying documents beyond the crate's own README cite the moved
   files too, and their citations follow in the same move commit: the
   byte-copy provenance of the server fixtures README
   (`crates/colcheia-audio-server/tests/fixtures/README.md`) names the
   voice fixtures under the harness crate's `golden/`, the root
   `README.md`'s records line names the run records under the harness
   crate's `results/`, and every record citation in
   `notes/roadmap-replan.md` and `notes/m1-results.md` names the
   conformance and RTF records under the harness crate's `results/`;
   their citations of the model crate itself and of the staying
   `results/` contents stay. The stage
   records build time before and after (cold and incremental) in its run's
   evidence — the repository's only build-time datum, not measured before.
   Sweep: the unowned capabilities citing a moved path — the binary paths,
   `golden/`, the generating scripts, the capture samples and their two
   moved tests, the two records in full-path and bare-directory citation
   form alike — and the staying documents citing moved paths (the server
   fixtures README, the root `README.md`, `notes/roadmap-replan.md`,
   `notes/m1-results.md`), named by the
   stage's own base grep, run first at the base as a positive control (at
   `ff0fc09`: beam-search, conformance-harness, greedy-decoding,
   model-configuration, performance-gate, voice-activity-detection,
   whisper-checkpoint-loader, whisper-decoder, whisper-encoder,
   whisper-frontend, and every stale line of those documents). One
   surfaced line no MODIFIED block reaches: the bare-directory term also
   prints the performance-gate spec's Purpose-section records citation,
   and the CLI applies a delta's MODIFIED blocks under `## Requirements`
   only and ignores a delta's `## Purpose` where the capability's spec
   already carries one — so that line is repaired in the same move
   through the store's archived-content path: un-archive every archived
   change that shares the performance-gate capability, re-point the
   Purpose citation in the creating change's delta to the harness
   crate's `results/` path, re-archive in the original order, and prove
   only the intended line differs. The gate's pass condition holds on it
   because the repaired Purpose carries the harness crate's full path
   and filters out. The class-wide citation sweep at the same base —
   `git grep -nE
   "golden/|scripts/make_golden|test_golden_voice|make_frontend_constants|results/records"
   -- . ':(exclude)openspec/changes/repository-structure'`
   over the whole tree — prints 290 hits; the change's own text is not
   counted because it is self-referential: a count that included this
   recording would move with every edit to it, and the excluded count no
   edit to the change's own text moves. Every hit is classified, so no
   live citation of a moved path escapes a sweep or a gate: the whisper
   crate's files and the frontend generator (58) are in the move set,
   their citations re-pointed by the stage texts or valid as relative
   paths inside the moved trees; the main-spec lines (42) and the active
   bench-harness change's delta lines (2) are served by the re-points —
   the unowned capabilities' MODIFIED blocks, the owned rtf-measurement
   lines and the bench-harness delta by task 9's staging sweeps, which
   re-point the owned capabilities' citations after each owning change
   archives; the server fixtures README's two byte-copy lines are a
   staying document the reader clause names. The remainder are no live
   citation of a moved path: the frozen archive directories (159) name
   old paths as history, sit outside every gate's pathspec, and are
   never re-pointed — archived content changes only through the CLI
   repair path, which this
   stage uses for the one spec-of-record line above; and the windowing
   and voice-activity citations (27) name their own staying `golden/`
   directories and generators, which the classifier's bare-word pattern
   matches but no move touches — the two crates' own files, and the
   voice-activity-detection spec's two citations of that crate's own
   staying directory, which the stage's voice-activity-detection block
   rewrites to the crate's full staying path so the gate's pass
   condition names them. The classifier's
   `results/records` term matched nothing; the staying documents' and
   specs' records citations ride the gate's bare-directory term, and
   the frontend citation forms ride the frontend stage's tree grep,
   neither of them this classifier.
2. **Audio decode crate.** Decode and resample move out of the server's
   intake; the log-mel frontend moves out of the whisper crate, its config
   arriving as plain values. The module's two committed arrays — the Hann
   window and the mel filterbank its `include_bytes!` embed — move with it
   out of the whisper crate's `frontend/` directory as committed bytes,
   byte-identical: the data directory keeps its place at the crate root,
   so the two include paths resolve unchanged inside the new crate, and no
   step regenerates the arrays or changes numerics. Their generator, the
   repo-root `scripts/make_frontend_constants.py`, moves beside the arrays
   it produces into the frontend crate's `scripts/` directory, its default
   output and docstring invocation re-pointed to their new home, as the
   golden generator moves with its fixtures and the staying second-config
   generator's output is re-pointed at the harness move. The two moving
   files cite each other, and their citations move with them in the same
   commit: the generator's docstring names its reader — the log-mel
   module — at the module's new home in the frontend crate, and the
   moving module's constant doc comments cite the generator under its new
   crate path, never the repo-root form the move retires. A source doc
   comment is a citation like any document's, and neither the spec sweep
   nor the staying documents' re-points reaches one, so the stage's gate
   proves the re-point with a tree grep matching the two paths' retired
   forms only — the generator citation with no crate path before its
   script segment, and the module's pre-move path: a re-pointed citation
   carrying the frontend crate's full path cannot match them, and a line
   carrying a retired form fails the gate whether or not it also carries
   the new path.
   No staying reader
   includes the arrays: the module's own two includes are their only ones,
   and the staying property tests consume them through the module's
   public surface. The three committed-waveform property tests
   do not move with it: they stay in the whisper crate, exercising the
   shared crate's public surface with the sibling harness fixture — a
   shared crate names no model crate's fixtures. The server keeps its
   guards and limits and
   gains its wire-field and environment-name constants (error codes
   excluded). Sweep: whisper-frontend (frontend home); the audio-serving
   check is staged — its tests live in the server crate and survive the
   move, but any requirement text naming intake as the decode home is
   rewritten after that change's archive.
3. **Shared layers crate.** The cache (with its in-place aliasing guard),
   the direct attention and layernorm kernels. The guard's device behavior
   is ASSUMED to travel with the code — the stage's device conformance run
   (including the decoder-cache identity mode) is what checks it. Sweep:
   whisper-decoder cache citations; model-configuration staged behind the
   engine-executor archive (its folded proof lines cite the cache's old
   homes).
4. **Engine stages.** The decode loop machinery and the generic long-form
   stages move into the executor crate behind the seams; the whisper crate
   keeps model policy, pieces loading and glue. Sweep: greedy-decoding and
   whisper-decoder (generate home); long-form-transcription staged behind
   the transcription-endpoint archive and rtf-measurement behind the
   bench-harness archive (both cite `long_form.rs`).
5. **Registry facade.** The `colcheia` crate with the explicit list and the
   fail-closed lookup test; the server consumes the facade and drops its
   model-crate dependency; the registration moves from the server. Sweep:
   model-configuration staged lines about the registration home.

The three names stages follow:

- **Harness names.** Flags, subcommands and result keys in the harness crate
  become constants and enums; the accepted surface is asserted unchanged
  against the pre-move help output.
- **Voice-activity names.** The tensor-name mapping literals become
  constants; the loader's host tests pin the values.
- **Whisper names.** Special-token and decode-path literals in the model
  crate become constants, read against the census at the stage's base.

Each names stage is independent of the others and runs after the move that
settled its crate's home. The staged sweeps for capabilities an active
change owns (rtf-measurement, audio-serving, long-form-transcription,
model-configuration) run when both of their gates hold: the owning change
archived, and the move that makes their citations false landed. The
close-out rehearses the archive on a scratch export, clears every
`(planned; not built)` marker this change added, and runs the store gate and
the commit-time checks.

## 9. The companion error-handling change

That change (authored in parallel) owns every crate's `error.rs` and the
wire error mapping; its leaf-crate work runs now, its whisper and server
stages after these stages land. This design defines no error type: the moves
carry error-handling code as-is, and where a moved module needs a
crate-local error before that change reaches the new crates, the module
keeps the shape it has today. The crates this change creates (layers, audio
frontend, harness, facade) join that change's stage list — its wiring
predates them; until it reaches them, their error code stays in the moved
shape. The names policy and the error boundary are stated in section 5.

## 10. Risks and what is not measured

- Build time before and after: **not measured** — the harness move records
  cold and incremental figures in its run's evidence; no claim is made here.
- Dependency cycles: the trait direction prevents them; every stage's gate
  reads the workspace edges from the build metadata and fails on an edge
  outside the layout map.
- The in-place aliasing guard that travels with the cache: its device
  behavior stays **ASSUMED** — a move does not re-prove it; the layers
  stage's device conformance run (the decoder-cache identity mode,
  bitwise) is the check.
- Harness binaries' flags unchanged: the harness move asserts the accepted
  surface against the documented invocation; the golden run uses the
  pre-move flags verbatim.
- Concurrent changes touching the same files: the bench-harness change edits
  the timing harness this change moves, and the transcription-endpoint
  change edits server files the frontend move slims. The landing order
  sequences them; each stage rebases on `main` as it stands, and the staged
  sweeps reconcile citations after the owners archive. This is a schedule
  risk, not a design risk: no stage depends on unlanded code.
- The literal census is a regex over `src` including test modules; it sizes
  the work and pins no defect. The names stages work from the offender
  table, not the raw count.
