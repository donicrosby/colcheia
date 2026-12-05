# Proposal: `self-contained-records`

## Why

This repository is published, and it cites what its readers cannot reach. The
README's gate paragraph sends the reader to a second, unpublished repository
for the measurement protocol and its thresholds, at a pinned commit, and
defines a citation convention — a path written `spikes/<rest>` — that resolves
to nothing a reader can open. The same convention runs through the rules file,
the performance gate's requirements (every "Proved by" line), a roadmap note,
the timing and conformance records and two code comments, and the archived
changes repeat it. A reference nobody can follow is not evidence. The
repository's standing rule is that a published repository cites nothing its
readers cannot reach, so every reference that leaves this repository is
rewritten: the fact the sentence needs is written here, with its conditions
and its date, and the pointer goes.

## What Changes

The performance gate's, the timing record's and the conformance harness's
requirements carry their evidence in their own words: each "Proved by" line
that named a file in the second repository states what was measured, the
figures, the machine and software versions and the date, and each scenario
that offered a raw run file as the proof of a figure says what the raw data
showed and that the raw is not published. Functional mentions of the raw
directory — the code that writes there, the ignore rule, an instruction
telling a reader where a run they make leaves its output — are unchanged.

Outside the store, the same rule is applied to the README, the rules file,
the roadmap and research notes, the timing and conformance records, two code
comments and the archived changes: a spike stays named in words where a
sentence needs it, its path, the second repository's name and the pinned
commit go, and the README's stale "stays local-only" sentence is corrected.

Affected capabilities: `performance-gate`, `rtf-measurement`,
`conformance-harness`.

## Non-goals

- No figure, threshold, verdict or decision changes. A fact that cannot be
  found at the source stays as the sentence already has it.
- The raw captures stay unpublished; nothing here commits one.
- No requirement is added or removed; every delta is a MODIFIED requirement
  with its scenarios intact.

## Impact

- Modifies `openspec/specs/performance-gate/spec.md` (fifteen requirements),
  `openspec/specs/rtf-measurement/spec.md` (three) and
  `openspec/specs/conformance-harness/spec.md` (two).
- Edits `README.md`, `AGENTS.md`, `notes/roadmap-replan.md`,
  `notes/2026-11-27-npu-research.md`,
  `crates/colcheia-whisper/results/rtf.md`,
  `crates/colcheia-whisper/results/conformance.md`,
  `crates/colcheia-whisper/src/frontend.rs` and
  `crates/colcheia-whisper/src/encoder/block.rs` (comments only), and the
  archived changes under `openspec/changes/archive/`.
- No code behaviour changes; nothing is built and no device run is taken.
