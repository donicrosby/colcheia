# Tasks — error handling

Each item is one independently verifiable stage, ending in a `Gate:` that is
a host command failing on `main` today and passing once the item is built,
or the text the record must carry for an authoring item; run it at your tip
with `HEAD` in `main`'s place. No number is a gate. Every item clears the
unbuilt-proof markers of the proofs it builds, in its own commit — the
parenthesized phrase the deltas' proof lines carry; the close-out sweeps for
it. Items run in order, and each stage is its own landing: the wire bytes of
every response are unchanged at every stage's tip. Every item that edits a
crate keeps the workspace compiling (`cargo check --workspace`) at its own
commit. Host tests run under plain `cargo test` with the backend selector
unset, which is the CPU runtime; no item here starts a container or touches
a device. A grep gate's pathspec globs are written unquoted, and a gate that
must print nothing is run once against today's `main` to prove it prints
something there first. A "family grep" is
`git grep -nE 'assert!\(|assert_eq!\(|assert_ne!\(|debug_assert!\(|panic!\(|unreachable!\(|todo!\(|\.expect\(|\.unwrap\('`
over the named crate's `src/` with `src/bin/` excluded, read with the
design census's brace-matched `#[cfg(test)]` exclusion and the two wholly
`#[cfg(test)]`-gated voice-activity files (the golden harness, the fixture
builder) excluded; every panic gate names its family grep's expected
output.

## Stage 1 — the leaf crates, now

Stage 1 touches the whisper crate only at the three leaf crates' call sites
(`long_form.rs` and the beam decode in `generate.rs`); the engine-executor
change owns that crate's decode entry points and loader, and no other whisper
edit rides this stage.

- [x] The three leaf crates gain one error module each. Add
  `thiserror = "2.0.21"` to the manifests of `colcheia-voice-activity`,
  `colcheia-speech-windowing` and `colcheia-beam-search`; create
  `src/error.rs` in each; move the existing error enums (`DetectorError`,
  `RecurrentError`, `LoadError`, beam search's `ConfigError`) into it,
  replacing the hand-written `Display` and `Error` impls with thiserror
  derives whose `#[error("…")]` strings carry the existing message texts
  verbatim, except the `Io` variant's message, which drops the filesystem
  path and keeps the io error's own text (the commit body records that no
  wire-visible text changes), and re-export from the old paths so callers
  compile unchanged.
  Gate: `cargo check --workspace` passes and
  `git grep -nE 'impl (std::)?fmt::Display for (DetectorError|RecurrentError|LoadError|ConfigError)' -- crates/colcheia-voice-activity/src crates/colcheia-beam-search/src`
  prints nothing (today it prints every hand-written impl).
- [ ] The detector's recurrent step refuses unsupported LSTM configurations
  with a typed error: the four flag asserts (batch-first, cell clip, coupled
  input-forget, reversed) become `RecurrentError` variants returned from
  `forward`, and the weights-derived forget-gate `.expect(` becomes one
  more `RecurrentError` variant beside them; host tests
  `unsupported_lstm_flags_are_typed_errors` and
  `forget_gate_layout_is_a_typed_error` prove each refusal typed and
  panic-free. Clear the markers on those proof lines. Gate:
  `cargo test -p colcheia-voice-activity unsupported_lstm_flags_are_typed_errors`
  and `cargo test -p colcheia-voice-activity forget_gate_layout_is_a_typed_error`
  pass (today neither test exists).
- [ ] The detector's loader plumbing is typed: every `, String>` result in
  the crate becomes a typed load error (new `LoadError` variants, or an
  internal parse error with a `From` conversion into `LoadError`); the
  packed-floats width keeps its explicit typed refusal and its residual
  `debug_assert!` stays with a doc comment recording why no input reaches
  it; the `#[cfg(test)]` fixture builder's panic stays untouched; host test
  `malformed_weights_are_typed_load_errors` and host test
  `packed_float_width_is_a_typed_error` prove the refusals. Clear the
  markers on those proof lines. Gate:
  `git grep -n ', *String>' -- crates/colcheia-voice-activity/src` prints
  nothing (today it prints 23 lines) and `cargo test -p colcheia-voice-activity`
  passes.
- [ ] The windowing crate refuses invalid input with a typed error: a new
  `WindowingError` in `src/error.rs`; `SilenceMap::new`, the window-cut
  collection and the speech-chunk derivation return `Result` — the
  constructor refuses zero chunks, unordered or overlapping chunks and a
  zero sampling rate typed, and the cut collection refuses an inverted
  chunk typed; the boundary derivation's guarded `.expect(` is restructured
  into its guard branch and the two-decimal rounding becomes total (a
  non-finite value passes through unchanged, documented); the whisper call
  site in `long_form.rs` adapts and no other whisper file changes; the
  crate's 9 `#[must_use]` attributes go; host tests
  `empty_silence_map_is_a_typed_error`,
  `frame_count_mismatch_is_a_typed_error`,
  `out_of_order_chunks_are_typed_errors`,
  `zero_sampling_rate_is_a_typed_error` and
  `nonfinite_values_pass_through_rounding` prove the refusals and the
  totality. Clear the markers on those proof lines. Gate: the five tests
  pass, `git grep -n '#\[must_use\]' -- crates/colcheia-speech-windowing/src`
  prints nothing (today it prints 9 lines), and `git diff --stat HEAD -- crates/colcheia-whisper`
  for this item's commit names only `long_form.rs`.
- [ ] The search's step contract is typed: a new `StepError` in `src/error.rs`
  with variants for stepping a stopped search, too few candidate lists and a
  non-finite log-probability — NaN or infinite, replacing today's
  `is_nan`-only entry check; `step()` returns `Result<StepOutcome, StepError>`;
  both sort comparators become total orders (`f32::total_cmp`), their
  `.expect(`s going; the `max_length` overrun guard becomes a `debug_assert!`
  with a doc comment recording that no legal call sequence reaches it; the
  whisper beam decode in `generate.rs` adapts and no other whisper file
  changes; the crate's 2 `#[must_use]` attributes go; host tests
  `step_contract_violations_are_typed_errors`,
  `nonfinite_candidate_is_a_typed_error`,
  `extreme_scores_order_without_panicking` and
  `stepping_after_stop_is_refused` prove the refusals and the total
  orderings. Clear the markers on those proof lines. Gate: the four tests
  pass, `git grep -n '#\[must_use\]' -- crates/colcheia-beam-search/src` prints
  nothing (today it prints 2 lines), and
  `git grep -n 'debug_assert' -- crates/colcheia-beam-search/src` prints the
  documented guard (today it prints nothing).
- [ ] The repository's rule file carries the `Error handling` section quoted
  in the proposal's Impact, verbatim, applied through the path the
  repository reserves for edits to that file; the committed text is checked
  word for word against the quote. Gate:
  `git grep -c 'expensive or unsafe to drop' AGENTS.md` prints 1 (today the
  grep exits nonzero).
- [ ] The stage's full gate at the tip: `scripts/openspec-validate.sh`
  prints `openspec: OK`, `uvx --from pre-commit pre-commit run --all-files`
  passes, `cargo test --workspace` passes on the host, and the family grep
  over the three leaf crates' library source prints exactly two sites — the
  loader's documented `debug_assert!` and the search's documented
  length-guard `debug_assert!` (today the same grep prints 18 sites:
  voice-activity detection 6, speech windowing 6, beam search 6). Gate: the
  four outputs.

## Stage 2 — the whisper crate, gated on two landings

- [ ] Entry condition: the engine-executor change and the repository-structure
  change have landed on `main`. First act: read both changes' designs at the
  tip — the engine seam (`Transcriber`, the cache-taking decode entries) and
  the crate layout — and re-read this change's design decisions on the
  seam and the amendments; where the landed layout differs from what this
  change's design assumed, amend the design in the same commit. This item
  has no device authority and starts no container. Gate:
  `git grep -n 'pub trait Transcriber' -- crates` prints the landed seam
  (today it prints nothing); if the check fails, this stage does not start.
- [ ] Author the whisper-capability deltas as an amendment of this change,
  from the intended text in this change's design, against the landed seam
  and layout: the frontend, encoder, tokenizer, decode-seam and
  string-plumbing requirements, each with its scenarios and proof lines
  carrying the unbuilt-proof markers. Gate: the amended deltas name the
  landed seam and layout, and
  `npx -y @fission-ai/openspec@2.3.0 validate error-handling --strict`
  passes on the amended change.
- [ ] The whisper crate's plumbing is typed: `thiserror = "2.0.21"` in the
  manifest; `src/error.rs` at the landed layout holds the crate's error
  enums with thiserror derives keeping every wire-visible message text
  verbatim, except the ten checkpoint-file texts that embed a host path —
  the `ProvenanceError::Io` and `::Json` and `ConfigError::Io` and
  `::Json` format arms and the six `ConfigError::Header` payloads built in
  `read_safetensors_header` — which drop the path and keep the io, json or
  header error's own text, at the moved arms and at the construction sites
  alike (none is wire-visible; the commit body records that no
  wire-visible text changes); one crate-level typed error with domain variants for frontend,
  tokenizer, cache, device and checkpoint wraps or absorbs the existing
  domain enums as the landed layout favours; all 124 `, String>` signatures
  and all 86 `.map_err(|error| error.to_string())` flattening sites go through
  `From` chains. Clear the markers on the plumbing proof lines. Gate:
  `git grep -n ', *String>' -- crates/colcheia-whisper/src` prints nothing
  (today: 124 lines),
  `git grep -nE '\.map_err\([^)]*to_string' -- crates/colcheia-whisper/src`
  prints nothing (today: 94 lines, 86 of them the exact
  `.map_err(|error| error.to_string())` form),
  `git grep -nE 'path\.display\(\)|\{path\}' -- crates/colcheia-whisper/src/error.rs crates/colcheia-whisper/src/config.rs`
  prints nothing (today `error.rs` does not exist and `config.rs` holds
  exactly eight `path.display()` sites — the six `Header` payloads this
  task scrubs and the two `ConfigError` Display arms it moves and
  scrubs — with no `{path}`-form site in the crate), and
  `cargo test -p colcheia-whisper` passes on the host.
- [ ] The decode family shares one seam: the greedy variants and the
  long-form variants become a trait and its impls, adopting the landed
  cache-taking entries and inventing no second engine-seam trait; the shared
  setup — forced-prefix resolution, validation, KV cache construction —
  stands once; entry signatures keep their behaviour. Clear the markers on
  the decode-seam proof lines. Gate: `cargo test -p colcheia-whisper` passes
  with the conformance and decode suites unchanged, and
  `git grep -c 'KVCache::new' -- crates/colcheia-whisper/src/decoder`
  counts one construction site in the decoder module (today it counts five,
  all in `generate.rs`).
- [ ] The whisper asserts and expects split by category: the frontend's 7
  asserts and its five npy-parse `.expect(`/`.unwrap(` sites become typed
  refusals — the npy helpers return a typed error their callers over the
  committed embedded bytes propagate; the encoder stem's 5 become typed
  refusals of invalid weight shapes; the tokenizer's `unreachable!` becomes
  a typed variant with a host test naming the token id; the checkpoint
  config's zero-key sliding-window `.expect(` (`attention_direct.rs`)
  becomes a typed checkpoint-domain refusal with a host test, fail-closed
  at construction; the `const fn` assert in `attention_direct.rs`
  stays with a doc comment recording that it is a compile-time
  whole-program invariant and a `Result` is impossible there; the
  construction-guarded invariants (the stored cross pair in
  `decoder/attention.rs`, the boundary-list guard in
  `decoder/generate.rs`) and the two static regex compiles (`loader.rs`,
  `loader/decoder.rs`) stay with doc comments recording why no input
  reaches them. Clear the markers on those proof lines. Gate: the family
  grep over the whisper crate's library source prints exactly those five
  documented kept sites (today it prints 24 sites), and
  `cargo test -p colcheia-whisper` passes.
- [ ] The stage's full gate at the tip: `scripts/openspec-validate.sh`
  prints `openspec: OK`, `uvx --from pre-commit pre-commit run --all-files`
  passes, and `cargo test --workspace` passes on the host. Gate: the three
  outputs.

## Stage 3 — the server, gated on one landing

- [ ] Entry condition: the transcription-endpoint change has landed on
  `main`. First act: read the `audio-serving` spec and the server's error
  module at the tip. Gate: `openspec/specs/audio-serving/spec.md` exists
  (today it does not); if the check fails, this stage does not start.
- [ ] Author the `audio-serving` delta as an amendment of this change, from
  the intended text in this change's design, against the landed capability:
  the error-code enum and intake requirements, with their scenarios and
  proof lines carrying the unbuilt-proof markers. Gate: the amended delta
  names the codes as landed, and
  `npx -y @fission-ai/openspec@2.3.0 validate error-handling --strict`
  passes on the amended change.
- [ ] The server's error codes derive from one enum: the five wire `type`
  strings, the rate-limit kind and the two repeated `code` values
  (`payload_too_large`, `unsupported_audio_format`, each occurring today in
  both the API error's builders and the intake refusal's envelope fields)
  become enum variants whose serde representation is the wire string; the
  use sites consume the enum, including the intake
  error path's status-class→type fallback; golden tests pin, per code, the
  status, the `Retry-After` presence and the body bytes across the
  conversion, identical. Clear the markers on the wire-bytes proof lines.
  Gate: the golden tests pass — asserting status and `Retry-After` per code
  beside the body bytes — and each wire literal occurs exactly once in the
  server's source, in the enum's serde attribute (today
  `invalid_request_error` occurs 7 times).
- [ ] The intake constructor is fallible and typed: `intake.rs`'s assert
  becomes a typed `Result` through `IntakeLimits`/`IntakeAdmission`
  construction, with a host test for a contradicting limits configuration;
  `anyhow = "1.0.105"` enters the binary's manifest and appears in
  `main.rs` only; the library half keeps `ApiError`; the crate's 21
  `#[must_use]` attributes go. Clear the markers on the intake proof lines.
  Gate: the intake test passes,
  `git grep -l 'anyhow' -- crates/colcheia-audio-server/src` names only
  `main.rs`,
  `git grep -n '#\[must_use\]' -- crates/colcheia-audio-server/src` prints
  nothing (today it prints 21 lines), and the family grep over the
  audio-server crate's library source prints exactly the five documented
  infallible `.expect(` sites (today it prints six, the intake assert among
  them).
- [ ] The stage's full gate at the tip: `scripts/openspec-validate.sh`
  prints `openspec: OK`, `uvx --from pre-commit pre-commit run --all-files`
  passes, and `cargo test --workspace` passes on the host. Gate: the three
  outputs.

## Close-out

- [ ] The marker sweep: every remaining `(planned; not built)` is cleared by
  the stage that built its proof, and a sweep scoped to the spec files under
  `openspec/` (the files whose names end in `spec.md`, never the whole
  store — an archived task-list preamble carries the convention's literal
  words) prints nothing. Gate: the scoped sweep prints nothing (today it
  prints this change's own markers).
- [ ] Archive and the whole-store gate: rehearse the archive on a scratch
  export of the tip, then `npx -y @fission-ai/openspec@2.3.0 archive
  error-handling --yes` on the real tree; `scripts/openspec-validate.sh`
  prints `openspec: OK`,
  `npx -y @fission-ai/openspec@2.3.0 validate --all --strict` reports zero
  failing items, and `uvx --from pre-commit pre-commit run --all-files`
  passes. Gate: those outputs.
