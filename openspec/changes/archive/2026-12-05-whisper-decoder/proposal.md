# Proposal: `whisper-decoder`

## Why

The engine had a conformant F16 encoder and no way to turn its output into
text. This backfill records the decoder that landed: the four-block pre-LN
cross-attention decoder in Burn, its checkpoint loader extension, the production
greedy loop over an incremental KV cache, the decoder-side conformance harness
that proves it against the torch reference, and the decoder-line real-time
factor. The design lived in `spec/m2.1-whisper-decoder.md`; its obligations move
here so a later change can cite each one by name.

## What Changes

- `whisper-decoder`: the module tree, self- and cross-attention, the incremental
  KV cache, the tied logits projection, the dtype policy and the constants of
  the built decoder.
- `whisper-checkpoint-loader`: the decoder key remap, the bidirectional key
  proof over the 100 decoder tensors, and the two-pass full-checkpoint load that
  leaves nothing unused or missing.
- `greedy-decoding`: the production loop — forced prefix, one incremental
  forward and one device readback per step, token suppression, tie and stop
  rules — and token-ID-to-text decoding with the committed tokenizer.
- `conformance-harness`: the decoder sub-tests — the teacher-forced logits
  golden with per-layer tracing, the four restated cache assertions with their
  measured per-layer bounds, greedy token identity and batch invariance.
- `rtf-measurement`: the decoder-line protocol — encoder plus greedy decoder
  against the CTranslate2 greedy baseline in one interleaved session — the
  per-step and per-dispatch figures, and the warm conditions every step time
  names.

## Impact

- Five capabilities are added under `openspec/specs/`; no main spec exists
  yet, so archive creates them.
- Code described: `crates/colcheia-whisper/src/decoder.rs`,
  `src/decoder/{attention,block,cache,generate,tokenizer}.rs`,
  `src/loader/decoder.rs`, `src/bin/conform.rs`, `src/bin/rtf.rs`,
  `tests/checkpoint.rs`, `scripts/make_golden.py`, `scripts/rtf_baseline.py`,
  `scripts/run_rtf_measurement.py`.
- Records: `crates/colcheia-whisper/results/conformance.md` and
  `crates/colcheia-whisper/results/rtf.md`.

## Non-goals

- Beam search: designed in the same prose, never built; it is its own active
  change, `beam-search`.
- Long-form VAD-chunked streaming, the OpenAI-compatible audio API server,
  INT8 quantization, any hand-written kernel (the decoder is launch-bound, not
  FLOP-bound, and stays on stock Burn ops), and real-time streaming decode.
- The encoder line's protocol, the frontend and the encoder loader; only the
  decoder side of each is recorded here.
