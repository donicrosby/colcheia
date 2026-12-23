# Tasks — repository-structure

Stages land in order, one behavior-preserving step each, and none starts
before the engine-executor change has landed. Every stage's gate: the golden
conformance harness bitwise-identical on the committed fixtures through the
moved paths; the whole host suite; the device suite for the crates touched,
in the dedicated test images, runtime selected by environment variable;
`scripts/openspec-validate.sh`; the publication scan over the branch range;
and the stage's citation sweep committed with the move. Proof lines marked
`(planned; not built)` are cleared by the stage that builds them, in its own
commit. No task adds or edits a script; the mechanical rewrites a stage
needs are applied with tooling kept outside the repository.

- [x] 1. Move the harness binaries out of the model crate. Create
  `colcheia-whisper-harness` with the `conform` and `rtf` binaries moved
  verbatim, their `[[bin]]` target names `whisper-conform` and
  `whisper-rtf` preserved; flags, subcommands and output formats unchanged;
  update the "Running on the GPU" commands where that section lives,
  keeping the section itself in place — the updated commands differ from
  the pre-move ones only in the crate selector; record cold and incremental
  build time before and after in the run's evidence. The committed `golden/` fixtures with
  their `PROVENANCE.json` — except `golden/second_config/`, which no binary
  reads — the fixture-generating scripts (`make_golden.py`, `golden_voice.py`,
  `golden_voice_restore.py`, `voice_text.py`), the records
  `results/conformance.md` and `results/rtf.md`, and, under `scripts/tests/`,
  the committed capture set (the `candidate_*.json` samples the moved `rtf.rs`
  writer tests include, the `baseline_ready_*.json` records and
  `coverage_vectors.json` the runner's contract checks consume, the
  directory's `README.md`) with the two tests whose subjects move
  (`test_golden_voice.py`, `test_decode_identity.py`) move with the binaries;
  the rest of the whisper crate (`src/`, `tests/`, `tokenizer/`, `frontend/`,
  `README.md`, `burn.toml`, `scripts/make_second_config_fixture.py`,
  `scripts/frontend_rule_derivation.py`,
  `scripts/tests/test_frontend_rule_derivation.py`, the remaining `results/`
  contents) stays. Staying consumers of moved files are served by re-pointed
  paths, never copies: `golden/second_config/` relocates within the crate to
  `tests/fixtures/second_config/`, and the ignored loader test's join in
  `tests/checkpoint.rs`, the staying generator's default output and docstring
  and the README's citation are re-pointed after it; the frontend property
  tests' `include_bytes!` of `golden/waveform_f32.npy` and the provenance
  tests' `include_str!` and manifest-dir reads of `golden/PROVENANCE.json`
  resolve against the sibling harness crate's `golden/`, as the crate's tests
  already read their siblings' golden directories; the README's citations of
  moved fixtures, scripts and records are re-pointed beside the invocation's
  crate-selector change; the staying documents' citations of moved files
  are re-pointed in the same move commit — the byte-copy provenance lines
  of the server fixtures README
  (`crates/colcheia-audio-server/tests/fixtures/README.md`) cite the
  voice fixtures under `crates/colcheia-whisper-harness/golden/`, the
  root `README.md` records line cites the run records under
  `crates/colcheia-whisper-harness/results/`, and every record citation
  in `notes/roadmap-replan.md` and `notes/m1-results.md` cites the
  harness crate's `results/` records, their citations of the model crate
  itself and of the staying `results/` contents untouched; the crate
  ignore rules serving the moved directories
  (the raw-output exclusion, the committed voice audio's exceptions) move to
  the harness crate's ignore file; `import_helpers.py` and `__init__.py` are
  committed in both crates' `scripts/tests/` directories, each test loading
  the helper beside itself. Sweep: MODIFIED blocks for the unowned
  capabilities whose proof lines cite a moved path — `src/bin/conform.rs`,
  `src/bin/rtf.rs`, `golden/`, the generating scripts (`make_golden.py`,
  `golden_voice.py`, `golden_voice_restore.py`, `voice_text.py`), the moved
  tests and their directory (`test_golden_voice.py`,
  `test_decode_identity.py`, `scripts/tests/`), the capture samples
  (`candidate_*.json`, `baseline_ready_*.json`, `coverage_vectors.json`),
  `results/conformance.md`, `results/rtf.md` and the bare
  `crates/colcheia-whisper/results/` directory form — named by this
  stage's own base grep, run first at the base as a positive control (at
  `ff0fc09`: beam-search, conformance-harness, greedy-decoding,
  model-configuration, performance-gate, voice-activity-detection,
  whisper-checkpoint-loader, whisper-decoder, whisper-encoder,
  whisper-frontend, and every stale line of the staying documents: the
  server fixtures README, the root `README.md`, `notes/roadmap-replan.md`,
  `notes/m1-results.md`); each block quoted from the main spec
  as it stands at this stage's base, only the moved paths and command
  targets changed, and a rewritten citation names the file's full path
  under its new crate so the gate tells it from a stale one, within the
  validator's requirement-text limit: OpenSpec 2.3.0 warns on a MODIFIED
  block whose requirement text (the body the validator reads up to the
  first scenario, not the whole quoted block) is over 500 characters and
  longer than the main-spec text it replaces
  (`MAX_REQUIREMENT_TEXT_LENGTH`, `core/validation/validator.js`), and
  `scripts/openspec-validate.sh` fails on any warning, so the full-path
  rule applies to every block whose rewritten text stays within 500
  characters, and a block whose rewritten text would go over 500 — the
  full-path citations grow it past the limit, or the main-spec text it
  quotes is already over it — keeps its citation tokens' length within
  the original text instead: a crate-relative path inside the harness
  crate, the same string as the file's path inside the model crate, is
  acceptable there where the surrounding text names the crate (naming
  the crate is part of the citation rewrite for such a block, not a
  prose change), and no requirement is ever shortened to fit the limit,
  because that changes it; with one
  rewrite no move commands: the voice-activity-detection block also
  carries its spec's two relative `golden/` citations (the
  release-probabilities dump, the `PROVENANCE.json` record) under the
  crate's own full staying path `crates/colcheia-voice-activity/golden/`,
  citing no moved file, and the gate's pass condition names that form;
  the capabilities an active change owns stay staged
  (task 9). The rule for a line no MODIFIED block reaches, stated once:
  a citation living only in a capability's Purpose section is not swept
  by a delta (deltas modify requirements; the CLI applies a delta's
  MODIFIED blocks under `## Requirements` only and ignores a delta's
  `## Purpose` where the capability's spec already carries one), and the
  stage that finds one records it as a residual of the sweep. The
  instance is the performance-gate spec's Purpose-section records
  citation, which the bare-directory term also prints
  (`openspec/specs/performance-gate/spec.md`, the sentence naming the
  records under `crates/colcheia-whisper/results/`); the stage records
  it as the sweep's residual and repairs it in the same move through the
  store's archived-content path: un-archive every archived change that
  shares the performance-gate capability, re-point the Purpose citation
  in the creating change's delta to the harness crate's `results/` path,
  re-archive in the original order, and prove only the intended line
  differs, the committed spec read with `git show` against the
  regenerated one. Gate: the golden conformance run through the
  moved binary is bitwise-identical; the "Running on the GPU" command diff
  is the crate selector alone, kept in the run's evidence; the citations
  of moved files in unowned specs and in the staying documents name the
  new home in full (`git grep
  'src/bin/\(conform\|rtf\).rs\|golden/\|make_golden.py\|golden_voice.py\|golden_voice_restore.py\|voice_text.py\|test_golden_voice.py\|test_decode_identity.py\|scripts/tests/\|candidate_[a-z_]*.json\|baseline_ready_[a-z_]*.json\|coverage_vectors.json\|results/conformance.md\|results/rtf.md\|crates/colcheia-whisper/results/'
  openspec/specs crates/colcheia-audio-server/tests/fixtures/README.md
  notes/roadmap-replan.md notes/m1-results.md README.md | grep -v
  colcheia-whisper-harness/` prints only lines of capabilities still
  owned by an active change and the voice-activity-detection spec's two
  rewritten citations of that crate's own staying `golden/` directory,
  which carry its full staying path and cite no moved file — a
  rewritten citation of a moved path carries the harness
  crate's full path and filters out, the re-pointed documents' citations
  among them, and the performance-gate Purpose line among them once its
  archived-content repair has re-pointed it; a stale citation of an old
  path, in a spec or a staying document, prints and fails the gate);
  whole suite;
  validate; scan.
- [x] 2. Create the audio frontend crate. Move container decode and
  resample out of the server's intake and the log-mel frontend out of the
  whisper crate into `colcheia-audio-frontend`, its feature parameters
  plain values; the module's two committed arrays
  (`frontend/hann_window_400.npy`, `frontend/mel_filterbank_128x201.npy`)
  move with it as committed bytes — byte-identical, no regeneration, no
  numerics change — into the new crate's crate-root `frontend/` data
  directory, so the module's `include_bytes!` paths resolve unchanged
  inside the crate, and their generator
  `scripts/make_frontend_constants.py` moves from the repo root beside the
  arrays into the frontend crate's `scripts/` directory, its default
  output and docstring invocation re-pointed, and the two moving files'
  citations of each other re-pointed in the same move commit — the
  generator's docstring names its reader at the module's new home and
  the moving module's constant doc comments cite the generator under its
  new crate path, never the repo-root form the move retires; the staying
  property tests
  consume the arrays through the module's public surface, never by an
  include of their own; the server keeps its guards and limits and calls
  the frontend; the server's wire field names and environment names
  become constants (error codes excluded — they ride the error-handling
  change). Sweep: whisper-frontend blocks citing the frontend's old home.
  Gate: golden frontend cases bitwise-identical; the two arrays land
  byte-identical, a rename and not a rewrite; the server's intake tests
  pass unchanged against the moved machinery; no stale citation of
  either moving file survives the move (`git grep -nE
  '(^|[^/])scripts/make_frontend_constants\.py|crates/colcheia-whisper/src/frontend\.rs'
  -- crates scripts notes README.md openspec/specs` prints nothing —
  the pattern matches the retired forms only: the generator citation
  with no crate path before its script segment, and the module's
  pre-move path. A re-pointed citation carries the frontend crate's
  full path and cannot match; a line citing a retired form prints and
  fails the gate whether or not it also carries the new path); whole
  suite; validate; scan.
- [x] 3. Create the shared layers crate. Move the key-value cache with its
  in-place aliasing guard, the direct attention and layernorm kernels into
  `colcheia-layers`; the engine-executor trait's cache association now
  names the layers type. Sweep: whisper-decoder blocks citing the cache's
  old home. Gate: the decoder-cache identity mode bitwise-identical on the
  device run; whole suite; the workspace-edge read shows layers naming no
  model; validate; scan.
- [x] 4. Move the decode loop and the long-form stages into the engine.
  The loop machinery and the generic pipeline stages (windows, encode,
  decode, segments, timing instrumentation) become modules of the executor
  crate over the transcriber and speech-activity seams, the search machinery
  used directly from the shared beam-search crate; the whisper
  crate keeps model policy, pieces loading and glue; no literal name
  crosses a seam. Sweep: greedy-decoding and whisper-decoder blocks citing
  the decode loop's old home. Gate: golden per-layer and end-to-end runs
  bitwise-identical; the long-form host tests pass from their new home;
  whole suite; the edge read shows the engine naming no model; validate;
  scan.
- [x] 5. Create the facade crate with the registry. `colcheia` holds the
  explicit architecture-name → factory list, citing each model crate's
  name constant; the registration the engine-executor change wired in the
  server moves here; the server depends on the facade and drops its model
  crate dependency; fail-closed lookup tests land. Sweep: no unowned
  citation remains from the earlier moves; the staged lines about the
  registration home wait on the engine-executor archive (the staged-sweep
  task below). Gate: registered and unknown-architecture host tests pass;
  whole suite; the edge read shows the server listing no model crate;
  validate; scan.
- [x] 6. Apply the names policy in the harness crate. Flags, subcommands
  and result keys become constants and enums; the accepted surface is
  asserted unchanged against the pre-move help output, kept in the run's
  evidence. Gate: the help-output diff is empty; the golden run is
  bitwise-identical; whole suite; validate; scan.
- [x] 7. Apply the names policy in the voice-activity crate. The
  tensor-name mapping literals become constants; the loader's host tests
  pin the values. Gate: the loader host tests pass; whole suite; validate;
  scan.
- [ ] 8. Apply the names policy in the whisper crate's remainder.
  Special-token and decode-path literals become constants, read against
  the offender table in the design. Gate: the golden run is
  bitwise-identical; whole suite; validate; scan.
- [ ] 9. Run the staged sweeps for capabilities an active change owns, each
  when its two gates hold — the owning change archived and the move that
  makes its citations false landed: `model-configuration` after the
  engine-executor archive (cache home, registration home, harness
  citations); `rtf-measurement` after the bench-harness archive (its delta
  replaces the whole spec, so the blocks are quoted from the folded spec as
  it stands then); `audio-serving` and `long-form-transcription` after the
  transcription-endpoint archive (pipeline homes, and intake text if it
  names the decode home). Gate per sweep: the pinned validate of this
  change `--strict` with no `would refuse` line in the output; every
  rewritten citation names a path that exists at HEAD.
- [ ] 10. Close out. Rehearse the archive on a scratch export of `main`:
  fold this change with the pinned CLI, sweep the folded store for
  `planned; not built` (scoped to spec files) and print nothing, read
  every proof line the fold carries for a path that exists at HEAD. Then
  run `scripts/openspec-validate.sh` and the commit-time checks
  (`uvx --from pre-commit pre-commit run --all-files`) at the final tip,
  and archive this change with the pinned CLI. Gate: the rehearsal output,
  `openspec: OK`, the checks passed, and the CLI's own archived line.
