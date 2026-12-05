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

- `beam-search`: a `beam_decode` loop over the existing decoder and KV cache —
  forced prefix, expansion to the top `num_beams × 2` candidates per beam,
  cumulative raw log-softmax scoring with length-penalty normalization at
  finalization, pruning to `num_beams`, completion tracking with
  deduplication, cache reordering by gather, the greedy loop's per-token
  suppressions, and the stop rule.
- Conformance for beam search: exact token identity of the top beam against
  the torch reference's beam-5 output, normalized-score agreement within 1e-3
  per token, and the degenerate `num_beams=1` case equal to greedy.
- Golden generator and conformance harness extensions to produce and check
  the beam reference.

## Impact

- Adds `beam_decode` beside `greedy_decode` in
  `crates/colcheia-whisper/src/decoder/generate.rs`; the KV cache gains a beam
  batch and a gather-based reorder in `src/decoder/cache.rs`.
- Extends `crates/colcheia-whisper/scripts/make_golden.py`,
  `src/bin/conform.rs` and `golden/PROVENANCE.json`.
- Rests on the capabilities `whisper-decoder`, `greedy-decoding` and
  `conformance-harness` recorded by the `whisper-decoder` backfill; this change
  modifies none of them.
- No timing record: the decoder-line RTF stays a greedy measurement until beam
  decoding conforms.

## Non-goals

- Sampling, diverse beam search, or any change to the greedy loop's behaviour.
- A beam-search RTF measurement or a serving path.
- Reading `num_beams` from the checkpoint: the reference default is greedy
  (`num_beams=1`), so 5 is the project's chosen width and stays a caller
  argument.
