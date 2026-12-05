# Tasks

The work this backfill records landed before the spec store existed; every box
is ticked because each gate below was met and its evidence is in the records
named.

## Decoder module

- [x] Implement `WhisperDecoder`, `WhisperDecoderBlock`, `MultiHeadAttention`
  and `KVCache` in `crates/colcheia-whisper/src/decoder.rs` and its
  sub-modules: token and learned position embeddings, pre-LN self- and
  cross-attention with the query scaled before the head split and the routine's
  scale set to one, the bias-free key projections, the pre-allocated
  self-attention cache with explicit `advance`, the once-per-layer
  cross-attention pair, and the tied logits projection. Gate: unit tests
  `cache_writes_at_len_and_narrow_includes_the_new_position`,
  `cache_write_rejects_multi_position_incremental_input`,
  `cache_advance_refuses_to_exceed_capacity` and
  `production_decoder_constants_match_checkpoint_dimensions` pass under
  `cargo test -p colcheia-whisper --lib`.

## Loader extension

- [x] Add the decoder pass `load_decoder` / `load_decoder_report` in
  `crates/colcheia-whisper/src/loader/decoder.rs`: strip `model.decoder.`,
  rename the four LayerNorm names to `gamma`/`beta`, build `k_proj` with
  `bias: false`, and fail unless 100 tensors applied, none missing, 487 unused
  all `model.encoder.*`. Gate: the decoder sub-tests load through it on the
  device.

- [x] Implement the bidirectional key proof with its three mutations in
  `crates/colcheia-whisper/tests/checkpoint.rs`
  (`checkpoint_header_and_flex_load_cover_every_module_path`) and the GPU-free
  path-list test in `src/decoder.rs`
  (`decoder_state_paths_match_every_checkpoint_key_once`). Gate: 100 source
  keys ↔ 100 module paths; a renamed source key, a renamed module path and a
  synthetic `k_proj.bias` path each fail the proof.

- [x] Add `loader --check-all-keys` to `whisper-conform`, running both passes
  and deriving the cross-pass unused count. Gate: the command exits zero with
  applied 587, unused 0, missing 0.

## Conformance harness

- [x] Extend `crates/colcheia-whisper/scripts/make_golden.py` with
  `decoder_input_ids.npy`, `decoder_logits_fp32.npy`, `decoder_logits_f16.npy`,
  `decoder_greedy_fp32.npy`, `decoder_greedy_f16.npy` and the decoder block of
  `golden/PROVENANCE.json` (prefix, suppression lists, greedy lengths,
  `generate_matches_manual_prefix`, `f16_matches_fp32`). Gate: regeneration
  reproduces every committed array byte-identically.

- [x] Add the `decoder-golden` sub-test with the `--layers` per-layer table,
  the `decoder-golden-incremental` sub-test, the `decoder-cache-identity`
  sub-test (poison protocol, one-position query, one-ulp bound) and the
  `decoder-batch-invariance` sub-test to
  `crates/colcheia-whisper/src/bin/conform.rs`. Gate: each prints its JSON
  summary and exits zero on the device; the record is
  `crates/colcheia-whisper/results/conformance.md`.

- [x] Add `KVCache::fill_unfilled_self_slots` and
  `WhisperDecoder::forward_with_layer_observer` for the property tests. Gate:
  `cache_length_invariant_bitwise: true` under a 1.0 fill.

## Greedy decoding

- [x] Implement `greedy_decode` in
  `crates/colcheia-whisper/src/decoder/generate.rs`: the forced prefix primed
  one token at a time, one incremental forward, one cache advance and one
  readback per step, `suppress_tokens` every step and `begin_suppress_tokens`
  at the first, lowest-ID ties, the end-of-sequence and length stops, and
  request validation. Gate: unit tests
  `greedy_generation_breaks_ties_by_lowest_token_id_and_stops_on_eos`,
  `greedy_generation_stops_at_total_sequence_length` and
  `greedy_generation_rejects_empty_prefix_and_unusable_logits`.

- [x] Add the byte-level tokenizer in
  `crates/colcheia-whisper/src/decoder/tokenizer.rs` over the committed
  `tokenizer/tokenizer.json`, parsed with `serde_json`, special and timestamp
  tokens dropped. Gate: unit tests
  `tokenizer_skips_special_tokens_and_decodes_byte_level_text`,
  `tokenizer_reconstructs_multibyte_unicode_split_across_tokens` and
  `tokenizer_rejects_invalid_ids_and_malformed_vocabularies`.

- [x] Add the `decoder-greedy` sub-test running the production loop and
  comparing with `decoder_greedy_fp32.npy`, writing `tokens.npy` and
  `transcript.txt`. Gate: 444 of 444 tokens, `stop: "max_length"`, transcript
  byte-identical to the reference decode.

## Decoder-line RTF

- [x] Add the `decode` and `decode-serve` modes to
  `crates/colcheia-whisper/src/bin/rtf.rs` with `--checkpoint`, `--clips`,
  `--steps` and `--launch-count`, timing the encoder and the decode loop
  apart between sync brackets, and counting kernel dispatches through
  `burn::cubecl::logging`. Gate: the sample and `launch_count` JSON records.

- [x] Add the `--decode greedy` arm to
  `crates/colcheia-whisper/scripts/rtf_baseline.py` (`beam_size=1`,
  `max_length=448`, `return_scores=False`, the candidate's prefix as
  `prompts`). Gate: the service reports `decode: "greedy"` and the runner
  refuses any other contract.

- [x] Add the decode line to
  `crates/colcheia-whisper/scripts/run_rtf_measurement.py`: interleaved arms,
  ten-call warm-up, five timed reps, per-rep co-tenant snapshot, the launch
  count after the reps, min and median. Gate: `decode-timing-summary.json`
  under `results/raw/rtf-host/` and the "Decoder line (greedy, autotune off)"
  section of `crates/colcheia-whisper/results/rtf.md`.

- [x] Measure the cold and warm standalone-conform pair and record the two
  warm step-time conditions with the unmeasured residue. Gate: the "The step
  against the conformance record" section of `results/rtf.md`.

## Spec store

- [x] Write this change's deltas for `whisper-decoder`,
  `whisper-checkpoint-loader`, `greedy-decoding`, `conformance-harness` and
  `rtf-measurement`, with the narrative moved into `design.md`. Gate:
  `npx -y @fission-ai/openspec@2.2.0 validate whisper-decoder --strict` exits
  zero with no warning.

- [x] Run `scripts/openspec-validate.sh` and the commit-time checks
  (`uvx --from pre-commit pre-commit run --all-files`). Gate: `openspec: OK`
  and every commit-time check passes.
