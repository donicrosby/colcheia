# Proposal — repository-structure

## Why

The engine has outgrown the layout it started with. Read at `main` (`ff0fc09`):

- The model crate `colcheia-whisper` (18,384 src lines) holds two harness
  binaries (`src/bin/conform.rs` 4,804 lines, `src/bin/rtf.rs` 3,130), the
  decode loop (`src/decoder/generate.rs` 2,629), the long-form pipeline
  (`src/long_form.rs` 2,017), the model configuration (`src/config.rs` 1,366)
  and the audio feature frontend (`src/frontend.rs` 756) beside the model
  itself. A reader cannot tell the engine from the model.
- The serving crate decodes and resamples audio inside its intake module
  (`src/intake.rs` 858 of 2,017 lines), so a second entry point would
  reimplement them.
- Names that cross boundaries are inline string literals. A regex census over
  each crate's `src` — counting matches of `"([^""\\]|\\.)*"` (double-quoted
  string literals, escapes allowed; test modules included — the count is an
  order, not a defect list) — reads: whisper 2,298, voice-activity
  487, audio-server 163, beam-search 15, speech-windowing 8, test-backends
  34. The frequent ones are names: harness flags and keys (`pass`,
  `subcommand`, `run_id`, `device`), checkpoint tensor names (`conv1.bias`,
  `_v_142` in the voice-activity loader's mapping), wire field names and one
  error code repeated seven times in the server.

The engine-executor change is landing the startup crate (device selection,
load behind an architecture registry, cache-slot ownership, warmup) and
defers the decode-loop lift and the crates around it as follow-up. This
change is that follow-up: it gives every module one crate home before more
code lands in homes that will move, following the structure vLLM is laid out
in — engine, shared layers, one file per model architecture behind a
registry, device operations behind one interface, one serving surface, every
knob and environment name typed in one place (each claim cited at a tag in
`design.md`).

## What Changes

- The target crate tree (`design.md`): the executor crate becomes the engine
  (decode loop and long-form pipeline stages join startup there); a shared
  layers crate (key-value cache, direct attention and layernorm kernels); an audio decode crate (decode, resample, features) shared by the server and
  the models; `colcheia-whisper` keeps only the model file; a facade crate
  holds the architecture registry; the harness binaries become their own
  workspace member.
- The registry seam: one explicit compile-time list in the facade crate maps
  a checkpoint's architecture name to its model implementation and fails
  closed on an unknown name. No auto-registration, no dynamic loading.
- The names policy: every literal that is a name — environment variable,
  JSON key, wire field, header, tensor or special token, CLI flag, error
  code — becomes a typed constant or enum in the crate that owns it, spelled
  as a string exactly once, at its definition.
- Behavior-preserving migration slices, each gated by the golden conformance
  harness (bitwise identity on the committed fixtures) and the whole-suite
  gates, in the order that keeps `main` green.
- Spec citation sweeps: every proof line citing a moved path is rewritten to
  the new home. Blocks for capabilities an active change owns are staged
  behind that change's archive (Impact).

## Non-goals

- No behavior change and no timing figure: build time before and after is
  not measured — the harness move records it in its run's evidence.
- No error type is defined here. Each crate's error module and the wire
  error mapping belong to the error-handling change; this change moves error
  code as-is and types only the name literals it owns.
- No criterion bench target moves: the bench-harness change owns the
  rtf-measurement capability and the benches' home.
- No TTS seam and no NPU path; the long-form pipeline is transcribe-only.
- No rename of the settled shared crates: beam-search, speech-windowing,
  test-backends and voice-activity keep their homes.
- No auto-registration mechanism (linkme-style crates, dylibs, build-script
  side effects).

## Impact

- Capabilities: ADDED `repository-layout`. No main spec is edited by hand and
  no delta of an active change is touched.
- Staged citation sweeps, written into this change's delta by the slice
  whose move makes the old citation false, reconciled against the main spec
  as it stands then:
  - unowned capabilities ride their slice: `whisper-frontend`,
    `conformance-harness`, `whisper-encoder`, `whisper-checkpoint-loader`,
    `performance-gate`, `greedy-decoding`, `whisper-decoder`;
  - `rtf-measurement` is gated on the bench-harness change's archive (its
    delta is a whole-spec rewrite, so any block copied from today's spec
    would be stale);
  - `audio-serving` and `long-form-transcription` are gated on the
    transcription-endpoint change's archive;
  - `model-configuration` is gated on the engine-executor change's archive.
  The reason for staging rather than writing every MODIFIED block now: a
  MODIFIED block must quote the requirement as it will stand when this
  change folds, and three of the affected specs are being rewritten by
  changes still in flight.
- Crates: four new workspace members (harness, layers, colcheia-audio-decode,
  facade); the executor crate gains decode and pipeline modules; the server
  crate slims to the wire surface and stops depending on a model crate.
- The slices run only after the engine-executor change has landed; the
  error-handling change's whisper and server stages run after these slices.
