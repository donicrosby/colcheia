# Tasks

Beam search is unbuilt; every box is open. Tasks run in order, each gated on
the one before it, and the loop work is gated on the greedy loop's passing
conformance record.

## Reference facts

- [ ] Read `BeamSearchScorer.process`, `BeamSearchScorer.is_done`,
  `BeamHypotheses.add` and `WhisperForConditionalGeneration.generate` at
  transformers 4.57.3 in the pinned reference image; record the effective
  `length_penalty`, `early_stopping`, `do_sample`, the `num_beams` default, the
  candidate-pool width and the suppression behaviour under beam search in this
  change's `design.md`, and amend the delta if any differs from the recorded
  defaults. Gate: every finding names its source, and
  `npx -y @fission-ai/openspec@2.2.0 validate beam-search --strict` still
  passes.

## Golden fixture

- [ ] Extend `crates/colcheia-whisper/scripts/make_golden.py` with a beam
  reference: run `generate(num_beams=5, language="en", task="transcribe",
  return_timestamps=False, output_scores=True, return_dict_in_generate=True)`
  on the golden mel at fp32, commit the top beam's post-prefix tokens and its
  normalized score with their sha256, and record `num_beams`, `length_penalty`
  and the top beam's length in `golden/PROVENANCE.json`. Gate: a re-run
  reproduces every previously committed array byte-identically and the two new
  arrays hash to the recorded values.

## Beam decode loop

- [ ] Implement `beam_decode(decoder, encoder_hidden_states, forced_prefix,
  num_beams, max_length, length_penalty)` in
  `crates/colcheia-whisper/src/decoder/generate.rs`: prime the cache with the
  prefix as one beam, expand each step to the top `num_beams × 2` candidates
  per beam, score with cumulative raw log-softmax sums, prune to `num_beams`,
  apply the greedy loop's per-token suppressions, and stop when all beams have
  completed or the total length reaches `max_length`. Gate: a host-side unit
  test with a stubbed scorer, in the style of the greedy tests, pins expansion
  width, pruning, both stop conditions, and that `cargo test -p colcheia-whisper
  --lib generate` passes.

- [ ] Move a completed beam (end-of-sequence emitted) to the finished set,
  deduplicate finished beams with the same token sequence, refill the active
  set from the remaining candidates, and normalize each finished score at
  finalization as `sum_logprobs / generated_len ** length_penalty` with
  `length_penalty` defaulting to 1.0, choosing the top beam by that score. Gate:
  the unit test pins completion, deduplication and the normalization on a
  two-hypothesis example (raw sums −10 over 4 generated tokens and −9 over 6
  give −2.5 and −1.5).

- [ ] Give the cache a beam batch in `crates/colcheia-whisper/src/decoder/cache.rs`:
  allocate the self-attention buffers at batch `num_beams`, share or broadcast
  the cross-attention tensors across beams, and add a reorder that permutes the
  self-attention buffers along dim 0 with `Tensor::gather` from a beam mapping
  after each pruning. Gate: a host-side cache test shows the identity mapping
  is a no-op, a rotation moves the rows, the committed length is unchanged and
  the cross tensors are untouched; `cargo check --package colcheia-whisper`
  passes on the HIP backend.

- [ ] Run one batched forward over the beams, one cache advance, one
  log-softmax over the `(num_beams, vocabulary)` scores and one readback per
  beam step, with scoring, suppression and top-k on the host and no per-beam
  synchronization. Gate: code reading recorded in this change; the launch
  accounting of a beam step is recorded beside the greedy step's 380 per
  forward once the loop runs on the device.

## Conformance

- [ ] Add the `decoder-beam` sub-test to `crates/colcheia-whisper/src/bin/conform.rs`:
  run `beam_decode` with `num_beams=5` on the golden mel and require exact
  token identity of the top beam with the committed beam-5 reference, reporting
  the first differing position, the finished set's size, the stop reason and
  the top beam's normalized score. Gate: `whisper-conform decoder-beam` passes
  on the device under the crate README's invocation, with the four landed cache
  assertions still passing in the same session.

- [ ] Require the top beam's normalized score to agree with the reference within
  1e-3 per token. Gate: the same sub-test prints both normalized scores and the
  per-token difference and exits nonzero above 1e-3.

- [ ] Add the degenerate case: `beam_decode` with `num_beams=1` must produce a
  token sequence identical to `greedy_decode` on the same encoder output, prefix
  and `max_length`. Gate: the sub-test's `num_beams=1` run passes with
  `matches_greedy: true`.

- [ ] Record the beam conformance run in
  `crates/colcheia-whisper/results/conformance.md` with the co-tenant snapshot,
  the top beam's length and stop reason, the finished set's size and the
  transcript hash beside the reference's decode, and the whole-run memory peak.
  Gate: the record names the run id under `results/raw/decoder-beam/`.

## Close-out

- [ ] Run `scripts/openspec-validate.sh` and the commit-time checks
  (`uvx --from pre-commit pre-commit run --all-files`), then
  `tools/check-public-surface.sh repo` over the range. Gate: `openspec: OK`,
  every commit-time check passes and the public-surface check is clean.
