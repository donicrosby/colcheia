# Proposal: performance-gate

## Why

The performance gate, its measurement protocol and the lines it decides were
written as prose in `spec/perf-gate.md` before the OpenSpec store existed. Its
rules bind every later performance measurement and its records decided the
roadmap twice, yet nothing in the store names a rule a later change could
modify or remove. Backfilling the prose as the `performance-gate` capability
puts each standing rule under its behavioural name and moves the measurements
into a design record that carries their conditions.

## What Changes

- Adds the capability `performance-gate` with requirements on the GEMM gate's
  shapes, sides, arithmetic and what a closed gate stops; on the measurement
  protocol (one timing method, ten warm-ups and five repetitions, records that
  name their conditions and co-tenant state, an fp32 baseline-relative
  numerics rule, raw records before any verdict, throwaway containers); on the
  kernel comparisons that run without a threshold; and on the encoder line's
  baseline, candidate, real-time factor and decision.
- Adds `design.md` with the facts and their sources, the decisions and their
  reasons, every measured record with its conditions and what it decided, the
  history, the risks and the known gaps.
- Changes no code, no threshold and no shape; the prose stays as the
  historical document.

## Impact

- Capabilities under `openspec/specs/`: `performance-gate` (new). Archiving
  this change creates `openspec/specs/performance-gate/spec.md`.
- Files: `openspec/changes/performance-gate/proposal.md`, `design.md`,
  `tasks.md` and `specs/performance-gate/spec.md`.
- Later performance work cites these requirement names under MODIFIED or
  REMOVED instead of the prose's section numbers.

## Non-goals

- No measurement is re-run, and no threshold, shape or decision rule changes.
- The encoder module's conformance, the frontend and the kernel work the
  records motivated belong to their own capabilities and changes.
- No gate-computation code moves into this repository; the GEMM gate's
  harness stays in the evidence repository.
- The other prose specs are not converted by this change.
