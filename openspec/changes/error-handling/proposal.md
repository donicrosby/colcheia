# Proposal

## Why

The engine's failures are expressed in three shapes a served process cannot
afford. Asserts sit in the middle of functions that could return an error:
28 assert-family panic sites stand in non-test code (`assert!` 14,
`assert_eq!` 9, `panic!` 3, `unreachable!` 1, `debug_assert!` 1) — a 29th,
the fixture builder's `panic!`, is `#[cfg(test)]`-gated and stays — and the
three leaf crates carry 11 of the non-test sites as input-validation or
caller-contract checks that stop the whole process over one bad request.
The same method counts 22 `.expect(`/`.unwrap(` sites in non-test library
code (whisper 10, audio server 5, speech windowing 4, beam search 2,
voice-activity detection 1), and reachable ones sit in served paths: a
beam-search sort comparator whose entry check admits infinities, windowing
derivations over runtime detection data, and a weights-derived LSTM gate
layout.
Results are string-typed: `, String>`
stands in 147 `Result` signatures (whisper 124, voice-activity detection 23),
and 86 sites flatten an already-typed error into a string with
`.map_err(|error| error.to_string())`, so no caller can match on a failure. Names are
inline strings: the server repeats its error-code literals at each of 13 use
sites (plus a rate-limit-kind literal twice) instead of deriving the wire
strings from one enum, and `#[must_use]` stands at 32 sites (audio server 21,
speech windowing 9, beam search 2) that no lint configuration in the
repository asks for. This change specifies the typed error contract for every
crate, staged so that crates under active redesign are edited only after the
redesign lands. It builds nothing; implementation follows as stages cut from
the task list.

## What Changes

- Every library crate carries its failures as `thiserror`-derived enums in
  the crate's own error module; `Result<_, String>` disappears from library
  signatures; panicking remains only for a fault that means the whole program
  must stop. The server binary composes errors with `anyhow` in `main.rs`
  alone; its library half keeps the existing typed API error.
- Leaf crates now: voice-activity detection, speech windowing and beam search
  each gain one `error.rs`; their 18 non-test panic-family sites (11
  assert-family, 7 `.expect(`) become typed `Result`s where they validate
  input, total or restructured comparisons where a sort or derivation must
  not fail, and documented debug-only invariants where they are a caller
  contract, decided per site with the reason recorded; their 11
  `#[must_use]` attributes go. The whisper crate is touched only at these
  crates' call sites.
- The whisper crate after the engine-executor and repository-structure
  changes land: the decode family becomes a trait and its impls, adopting the
  landed engine seam instead of inventing a second one; the 124 string-typed
  results become one typed error with domain variants; the 86 flattening sites
  go; the asserts split by category; the tokenizer's `unreachable!` becomes a
  typed error.
- The server after the transcription-endpoint change lands: the error codes
  become one enum that serde derives the wire strings from, byte-identical;
  the intake-construction assert becomes a `Result`; the 21 `#[must_use]`
  attributes go; `anyhow` appears in `main.rs` only.
- The repository's rule file gains the `Error handling` section quoted under
  Impact, landing with the leaf-crate stage.
- The wire bytes of every response are unchanged at every stage: a converted
  error keeps the `Display` text it had wherever that text can reach a
  response.

## Impact

- Capabilities with deltas in this change, built by the leaf-crate stage:
  `voice-activity-detection`, `speech-windowing`, `beam-search`.
- Capabilities whose deltas ride later amendments of this change, gated on
  the landings their stage names: the whisper capabilities (`whisper-frontend`,
  `whisper-encoder`, `whisper-checkpoint-loader`, `whisper-decoder`,
  `greedy-decoding`, `long-form-transcription`) and `audio-serving`. Their
  intended text is in the design.
- Manifests: the three leaf crates and, at its stage, the whisper crate gain
  `thiserror = "2.0.21"`; the server binary gains `anyhow = "1.0.105"`. Both
  versions are already resolved in the lockfile, transitively; no new
  resolution enters the tree.
- The repository's rule file gains exactly this section:

  ```markdown
  ## Error handling

  - A library crate's failure is a typed error: an enum in the crate's own
    error module, every variant named for the failure it carries, derived
    with thiserror. A public signature never carries `Result<_, String>`.
  - Panicking is only for a fault that means the whole program must stop. An
    assert in the middle of a function that can return an error is a bug: the
    function returns the error. A caller-contract violation is a typed error
    or a documented `debug_assert!`, decided per site with the reason
    recorded.
  - `#[must_use]` marks a result that is expensive or unsafe to drop, and
    nothing else.
  - Names are typed: error codes, kinds and categories are constants or enums
    that serialization derives from, never inline string literals repeated at
    their uses.
  ```

- Non-goals: no behaviour change to any transcription, detection, windowing
  or search output, and no change to the wire bytes of any response; the
  `#[cfg(test)]`-gated support modules (the detector's numeric golden
  harness, the loader's fixture builder) keep their panics, since a broken
  fixture should stop the test run; the compile-time assert inside the
  whisper attention module's `const fn` stays documented, as a `Result` is
  impossible there; the two harness binaries under the whisper crate's
  `src/bin/` keep their panic-family sites — they are the developer-run
  measurement and conformance tools, whose failures stop the tool's own run
  — while their string-typed plumbing still converts at the whisper stage;
  the executor's engine seam is not redesigned here; the
  `#[must_use]` rule is narrowed, never deleted.
