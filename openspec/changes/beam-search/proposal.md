# Proposal: `beam-search`

## Why

The decoder landed with greedy decoding only. Greedy picks the locally best
token at every step and cannot recover from an early mistake; beam search keeps
several hypotheses alive and returns the sequence with the best cumulative
log-probability, which is what the reference's transcription quality at
`num_beams=5` rests on. The design was written with the decoder and never
built; this change carries it as active work so its obligations are cited by
name when the loop is implemented.

## What Changes

- `beam-search`: the search algorithm moves to its own workspace crate,
  `crates/colcheia-beam-search`, under the project's code-layout rule that an
  algorithm not specific to one model lives in its own crate so every model can
  reuse it. The crate is std-only, depends on no tensor library and names no
  model; it carries candidate expansion (the global top `2 * num_beams` pool),
  cumulative raw log-softmax scoring, the length penalty, finished-hypothesis
  bookkeeping that keeps the best `num_beams` by normalized score (duplicate
  sequences included, as the reference does), the `early_stopping=False` stop
  rule and the final ranking, working on the per-beam candidate scores its
  caller hands it each step.
- `colcheia-whisper` keeps `beam_decode` as the crate's first consumer: it runs
  one decoder step for the batch of beams, applies the greedy loop's per-token
  suppressions, reduces each beam's vocabulary to its best `2 * num_beams`
  candidates on the device, owns the compact read-back, and reorders the
  incremental cache by the mapping the crate returns. The end token, the
  padding token and the length bound are handed to the crate as configuration
  values.
- The beam width is a caller argument at every layer — the crate, `beam_decode`,
  the conformance sub-test and the golden generator. Conformance runs at width
  5 and at width 2 (the smallest non-degenerate width) on the golden mel and
  both voice fixtures: exact token identity of the top beam against the torch
  reference at the same width, normalized-score agreement within 1e-3 per
  token, and the degenerate width-1 case equal to greedy.
- Golden generator and conformance harness extensions to produce and check the
  beam reference at each committed width on each input.

## Impact

- Adds the workspace crate `crates/colcheia-beam-search` (a second member in the
  root `Cargo.toml`); `colcheia-whisper` depends on it.
- Adds `beam_decode` beside `greedy_decode` in
  `crates/colcheia-whisper/src/decoder/generate.rs` as the crate's consumer; the
  KV cache gains a beam batch and a reorder with `Tensor::select` in
  `src/decoder/cache.rs`.
- Extends `crates/colcheia-whisper/scripts/make_golden.py` (a width argument),
  `src/bin/conform.rs` (the `decoder-beam <width>` sub-test) and
  `golden/PROVENANCE.json`, and commits the per-width beam arrays
  `golden/decoder_beam_w5_fp32.npy`, `golden/decoder_beam_w5_score_fp32.npy`,
  `golden/decoder_beam_w2_fp32.npy`, `golden/decoder_beam_w2_score_fp32.npy`
  and the same four names under each voice fixture.
- Rests on the capabilities `whisper-decoder`, `greedy-decoding` and
  `conformance-harness` as the main specs under `openspec/specs/` record them
  (their design record is the archived change
  `openspec/changes/archive/2026-12-05-whisper-decoder/`); this change modifies
  none of them.
- No timing record: the decoder-line RTF stays a greedy measurement until beam
  decoding conforms.

## Non-goals

- Sampling, diverse beam search, or any change to the greedy loop's behaviour.
- A beam-search RTF measurement or a serving path.
- Reading `num_beams` from the checkpoint: the reference default is greedy
  (`num_beams=1`), so 5 is the project's chosen production width and 2 the
  second conformance width; both stay caller arguments, never checkpoint facts.
