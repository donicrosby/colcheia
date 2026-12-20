# Design — error handling

## Context

Facts read at the base commit `ff0fc09` on the host; every count is the
output of the command beside it.

- Assert-family panic sites in non-test code, by kind: `assert!` 14,
  `assert_eq!` 9, `panic!` 3, `unreachable!` 1, `debug_assert!` 1 — 28
  (brace-matched exclusion of `#[cfg(test)]` modules, line-comment
  stripping, over `crates/*/src`), plus one `panic!` in the
  `#[cfg(test)]`-gated fixture builder (`loader/test_support.rs`) that the
  method excludes and decision 3 keeps. By crate: whisper 14 (`frontend.rs`
  7, `encoder/stem.rs` 5, `decoder/tokenizer.rs` 1 `unreachable!`,
  `attention_direct.rs` 1 inside a `const fn`), voice-activity detection 5
  in production paths (`recurrent.rs` 4, `loader/onnx.rs` 1
  `debug_assert!`), beam search 4 (`lib.rs` `step()` contracts and the
  length guard), speech windowing 2 (`map.rs` construction, `boundary.rs`
  derivation), test backends 2 (a runtime-selector's explicit refusals),
  audio server 1 (`intake.rs`). The detector's numeric golden harness
  (`golden.rs`, 36 sites) is `#[cfg(test)]`-gated and out of scope.
  VERIFIED.
- `, String>` in `Result` signatures: 147 raw occurrences (whisper 124,
  voice-activity detection 23; `git grep -c ', *String>' -- crates/<c>/src`
  per crate, zero in the other three). Of the whisper occurrences 118 are
  non-test signatures. VERIFIED.
- Typed errors flattened with `.map_err(|e| e.to_string())`: 86, all
  whisper. VERIFIED.
- `#[must_use]`: 32 — audio server 21, speech windowing 9, beam search 2. No
  clippy configuration or workspace lint in the repository asks for any of
  them. VERIFIED.
- Server error-code literals: 13 occurrences across five codes
  (`invalid_request_error` 7, `server_error` 2, `rate_limit_error` 2,
  `model_not_found` 1, `service_unavailable_error` 1) plus
  `rate_limit_exceeded` twice. VERIFIED.
- Typed-error enums already in place, each with a hand-written `Display`
  impl: `DetectorError`, `RecurrentError`, `LoadError` (voice-activity
  detection), `ConfigError` (beam search), `ApiError` (audio server), and in
  whisper `BackendError`, `FrontendError`, `LongFormLoadError`/
  `LongFormError`, `CacheError`, `ProvenanceError`, `ConfigError`. The
  pattern to extend exists; the derive and the module placement do not.
  VERIFIED.
- `rust-toolchain.toml` pins 1.98.1. `Cargo.lock` resolves `thiserror`
  2.0.21 and `anyhow` 1.0.105 transitively; no crate depends on either
  directly today. thiserror 2.0.21 declares `rust-version = "1.77"`
  (crate tarball at that version). VERIFIED.
- thiserror's derive surface, read in the 2.0.21 crate source:
  `#[derive(Error)]` implements `std::error::Error` and `Display` from the
  `#[error("…")]` format attribute; `#[from]` generates the `From` impl and
  marks the field as `source`; `#[source]` marks a source without `From`.
  anyhow 1.0.105: `anyhow!`, `Context`, and a type-erased `Error` for
  application-level composition. VERIFIED at those versions.
- The engine-executor change (active, not landed at authoring) designs the
  engine seam: a `Transcriber` trait with a blocking `transcribe` call, and
  cache-taking decode entries landing beside the three existing greedy
  entries, which keep their exact signatures. Its design.md is the source;
  the whisper stage re-reads it at the tip that stage starts from. VERIFIED
  as read pre-landing.
- The transcription-endpoint change (active) owns `audio-serving`; the
  repository-structure change had not been authored at this writing. The
  gated stages read both as landed, at their own tips.

## Decisions

1. **thiserror in every library crate; anyhow in the server binary only.**
   thiserror 2.0.21 and anyhow 1.0.105, both already resolved in the
   lockfile, so no new resolution enters the tree and both compile under the
   pinned toolchain (1.77 ≤ 1.98.1). A library boundary must let the server
   match on failures to map them to response codes; a type-erased error
   cannot do that without downcasts, so anyhow stays inside `main.rs`, where
   composition, not matching, is the job. The server's library half keeps
   `ApiError`.

2. **One `error.rs` per crate; existing enums move, derive, and keep their
   text.** Each leaf crate gains `src/error.rs` holding its error enums; the
   existing enums move there with their variants and re-export from their
   old paths so callers compile unchanged. The hand-written `Display` and
   `Error` impls are replaced by thiserror derives whose `#[error("…")]`
   strings carry the existing message texts verbatim — wherever a message
   can reach a response body, its bytes do not change. New variants are
   added for the sites this change converts. The whisper stage follows the
   same shape at the layout the repository-structure change leaves.

3. **Per-site panic dispositions for the leaf crates and the test-runtime
   selector.** Input validation becomes a typed `Result`; a caller contract
   becomes a typed `Result` where the violating state arrives from runtime
   data, and a documented `debug_assert!` where a legal call sequence
   cannot reach it:
   - `recurrent.rs`, four flag asserts (batch-first, cell clip, coupled
     input-forget, reversed): typed `RecurrentError` variants returned from
     `forward`, which already returns `Result`. The flags describe a module
     the caller loaded — recoverable data, not a program fault.
   - `loader/onnx.rs`, the packed-floats `debug_assert!`: stays, documented.
     The line above already refuses a width that is not a multiple of four
     with a typed error; after the chunk split the assertion cannot fail on
     any input, so it guards the check itself, in debug builds only.
   - `loader/test_support.rs`, the fixture builder's `panic!`: stays,
     documented. `#[cfg(test)]`-gated; an unsupported dtype in a synthetic
     fixture is a test-authoring fault that should stop the test run — the
     whole-program case, at the scale of the program that contains it.
   - `map.rs`, `SilenceMap::new` on zero chunks: typed `Result`. The chunks
     come from runtime detection data; a recording with no detected speech
     is an input state the caller must be able to answer.
   - `boundary.rs`, the probabilities/frames mismatch: typed `Result`. Both
     arrays are caller-supplied runtime data.
   - beam-search `step()`, three contract asserts (stepping a stopped
     search, too few candidate lists, a NaN log-probability): `step()`
     returns `Result<StepOutcome, StepError>` with one variant each. All
     three states arise from runtime data inside a served decode loop; one
     bad request must fail that request, not the process. The existing stop
     requirement's "a step taken after the search has stopped leaves the
     search unchanged" stays true: the refusal mutates nothing.
   - beam-search, the `max_length` overrun assert: documented `debug_assert!`.
     Once stepping a stopped search is a typed refusal, no legal call
     sequence reaches the overrun — the search marks every beam finished at
     the cap — so the guard only catches internal count corruption.
   - test-backends `lib.rs:107,118`, the runtime selector's two explicit
     refusal `panic!`s (`Backend::selected`, `Backend::device`): stay,
     documented. Each turns an already-typed `BackendError` into a panic so
     that a run with an unusable backend selection fails every test with
     that one message instead of reporting a result from a fallback — a
     whole-program fault at the scale of the test run, and the crate's doc
     comments already record it. No stage edits this crate; the census
     counts the sites and this line is their recorded decision.

4. **`#[must_use]` is narrowed, not deleted, and the census keeps none.**
   The rule: it marks a result expensive or unsafe to drop, and nothing
   else. `Result` and `Option` already carry the standard library's own
   attribute, so a fallible signature needs no help. None of the 32 sites
   marks a value that is expensive or unsafe to drop once the returning
   functions are fallible; all 11 leaf-crate sites go at the leaf stage, the
   21 server sites at the server stage, each stage's removal recorded in its
   commit.

5. **The whisper stage adopts the landed engine seam and traits the decode
   family.** The engine-executor change lands `Transcriber` and the
   cache-taking decode entries; this change invents no second seam trait.
   The decode family — the greedy variants and the eight long-form variants,
   each of which today re-does forced-prefix resolution, validation and KV
   cache construction — becomes a trait and its impls so the shared setup
   exists once, its method surface aligned with the cache-taking entries as
   landed. The 124 string-typed results become one crate-level typed error
   with domain variants for frontend, tokenizer, cache, device and
   checkpoint, wrapping or absorbing the crate's existing domain enums as
   the landed layout favours; the 86 flattening sites go through `From`
   chains. Asserts split by the same rule as decision 3: `frontend.rs` (7)
   and `encoder/stem.rs` (5) validate caller-supplied frames, rates and
   weight shapes — typed errors; `tokenizer.rs`'s `unreachable!` becomes a
   typed variant; `attention_direct.rs`'s assert sits in a `const fn`, where
   a `Result` is impossible — it stays, documented as a compile-time
   whole-program invariant.

6. **The server stage derives its wire strings from one enum.** The five
   error codes (and the rate-limit kind literal) become one enum whose serde
   representation is the wire string, so the bytes of every response are
   unchanged by construction; a golden test pins each code's response bytes
   across the conversion. `intake.rs`'s constructor assert becomes a typed
   `Result` through `IntakeLimits`/`IntakeAdmission` construction — the
   limits are configuration input. `anyhow` appears in `main.rs` only.

7. **The gated deltas ride amendments of this change.** The whisper
   capabilities and `audio-serving` are owned by active changes or reshaped
   by the landings the stages wait for, so their delta text is authored as
   an amendment of this change at the stage's own tip, from the intended
   text below, diffed against what actually landed. Two active changes never
   edit one capability's spec.

8. **The rule text lands with the leaf-crate stage.** The `Error handling`
   section quoted in the proposal's Impact lands verbatim in the
   repository's rule file, applied through the path the repository reserves
   for edits to that file, before or with the leaf-crate stage's commits;
   the stage verifies the committed text matches the quote word for word.

## Intended delta text for the gated stages

The blocks below are the intended text of later amendments, not live
requirements of this change; the amendment that folds each in is the delta,
authored against the tip its stage starts from. Requirement blocks stay in
deltas — these are quoted here because the stages that build them are gated
on landings this change does not control.

Stage 2, the whisper capabilities (one ADDED requirement per capability it
touches, sketched):

```markdown
### Requirement: Frontend failures are typed errors
The frontend SHALL refuse invalid feature configuration and malformed frame
input with a typed error from the crate's error module instead of asserting.
#### Scenario: Invalid mel configuration is a typed refusal
- **WHEN** the feature extractor is built or called with a configuration or
  frame layout it cannot serve
- **THEN** it returns a typed error naming the violation and does not panic
- Proved by: host tests in `crates/colcheia-whisper` (planned; not built)

### Requirement: Encoder construction failures are typed errors
The encoder stem SHALL refuse malformed weight shapes with a typed error
instead of asserting at construction or first call.
#### Scenario: A malformed stem is a typed refusal
- **WHEN** encoder weights violate the shapes the stem requires
- **THEN** construction returns a typed error naming the shape it found
- Proved by: host tests in `crates/colcheia-whisper` (planned; not built)

### Requirement: Tokenizer failures are typed errors
Byte-level token-to-text SHALL return a typed error for a token the
vocabulary cannot represent instead of an unreachable branch.
#### Scenario: An unrepresentable token is a typed refusal
- **WHEN** decoding meets a token outside the vocabulary's byte coverage
- **THEN** it returns a typed error naming the token id
- Proved by: host test in `crates/colcheia-whisper` (planned; not built)

### Requirement: The decode family shares one seam
The greedy and long-form decode entries SHALL be methods of one trait and
its impls, sharing forced-prefix resolution, validation and KV cache
construction, aligned with the landed cache-taking entries; no entry SHALL
re-do the shared setup, and no second engine-seam trait SHALL exist.
#### Scenario: The entries route through the trait
- **WHEN** any decode entry point is called
- **THEN** it runs the trait's shared setup and its behaviour is unchanged
- Proved by: the conformance and decode host suites passing unchanged
  (planned; not built)

### Requirement: Decoder failures are typed errors
No signature in the whisper crate SHALL carry `Result<_, String>`, and no
site SHALL flatten a typed error into a string; failures SHALL carry the
crate-level typed error with domain variants for frontend, tokenizer, cache,
device and checkpoint.
#### Scenario: String plumbing is gone
- **WHEN** the crate's signatures are read at the stage's tip
- **THEN** `, String>` occurs in none of them and no `.map_err(|e|
  e.to_string())` site remains
- Proved by: `git grep ', *String>' -- crates/colcheia-whisper/src` and
  `git grep -E '\.map_err\([^)]*to_string' -- crates/colcheia-whisper/src`
  printing nothing (planned; not built)
```

Stage 3, `audio-serving` (amending the capability as the
transcription-endpoint change leaves it):

```markdown
### Requirement: Error codes derive from one enum
The server SHALL carry its response error codes as one enum whose serde
representation is the wire string; a code SHALL NOT exist as an inline
string literal at its use sites, and the bytes of every error response SHALL
be unchanged by the conversion.
#### Scenario: The wire bytes survive the conversion
- **WHEN** a response for each error code is rendered before and after the
  conversion
- **THEN** the bodies are byte-identical
- Proved by: golden response-bytes tests in `crates/colcheia-audio-server`
  (planned; not built)

### Requirement: Intake construction is fallible and typed
The admission constructor SHALL return a typed error for a limits
configuration it cannot serve instead of asserting.
#### Scenario: Invalid limits are a typed refusal
- **WHEN** the intake limits contradict the admission rules
- **THEN** construction returns a typed error naming the limit
- Proved by: host test in `crates/colcheia-audio-server` (planned; not built)
```

## Discarded alternatives

- **anyhow in the library crates.** One-line plumbing, but a type-erased
  error cannot be matched at the server boundary without downcasts, and the
  codes would drift back to string comparisons. Rejected.
- **Documented `Result<_, String>`.** Keeps 147 signatures and 86
  flattening sites unmatchable; documentation does not make a string a type.
  Rejected.
- **Deleting the `#[must_use]` rule outright.** The attribute is right for a
  result expensive or unsafe to drop; the defect is its 32 unasked-for
  sites, not the concept. Narrowed instead.
- **One workspace-shared error crate.** Couples the leaf crates to a shared
  dependency and to each other's variants; a crate's failure belongs in the
  crate that fails. Rejected.
- **One stage over the whole workspace.** The whisper crate and the server
  are being reshaped by active changes; editing them now collides with both
  and gates nothing. Staged instead.
- **Converting the test-support panics.** A broken fixture should stop the
  test run; converting them to `Result` buys nothing and dilutes the rule.
  Rejected.

## Open questions

None. The repository-structure layout and the landed engine seam are not
open questions but gated reads: the whisper stage takes both from `main` at
its own tip, and its amendment is authored against what it finds.
