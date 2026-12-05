# Proposal: whisper-encoder

## Why

The Whisper-large-v3-turbo encoder, its checkpoint loader, its log-mel
frontend, the conformance harness and the encoder-line timing measurement are
landed in `crates/colcheia-whisper` and were designed in prose at
`spec/m1-whisper-encoder.md`. No OpenSpec requirement records what that code
does, so a later change has nothing to cite when it modifies the loader's
accounting, the stem's arithmetic, the attention layout, a tolerance rule or
the timing protocol. This change backfills the contract for the code as it
stands today.

## What Changes

- Adds five new capabilities under `openspec/specs/`, each as an ADDED delta:
  `whisper-checkpoint-loader`, `whisper-encoder`, `whisper-frontend`,
  `conformance-harness` and `rtf-measurement`.
- Moves the prose's narrative into `design.md`: the facts with their sources
  at the pinned burn, cubecl and cubek commits, the decisions with their
  reasons, the measured records with their conditions, the history, the risks,
  the known gaps and what was not built.
- Records where the landed code differs from the prose; the requirements
  follow the code.
- Changes no code. Every task in `tasks.md` is work that already landed, with
  the gate that proved it.

## Impact

- Capabilities: `whisper-checkpoint-loader`, `whisper-encoder`,
  `whisper-frontend`, `conformance-harness`, `rtf-measurement` (all new).
- Code: none.
- Documents: the prose spec stays where it is; `design.md` points at the
  deltas for requirements and scenarios.

## Non-goals

- The decoder module, its loader half, its conformance sub-tests and the
  decoder timing line: they belong to the decoder change, not this one.
- The bf16 comparison arm, the frontend's share of the 30-second window, the
  baseline's batch-16 time and the autotune-on figures: none was measured.
- A configuration surface for the checkpoint's constants: the encoder and
  loader are sized to one checkpoint, as the prose specified.
- The fallback transform the prose kept for a failing native STFT: the native
  path passed, so the fallback was never built.
