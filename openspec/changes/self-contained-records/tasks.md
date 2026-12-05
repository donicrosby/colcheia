# Tasks

One task per document group, in order; each ends in the gate that proves it.
The rule applied everywhere: a sentence that needs a fact from the second
repository gets the fact written here — the figure with its conditions and its
date — and then the pointer goes (the path, the repository's name, the pinned
commit). No figure, threshold, verdict or decision changes.

## The README and the rules

- [x] Rewrite the README's gate paragraph and Layout bullet so the protocol,
  its thresholds and the measurement discipline point at what this repository
  holds (the performance gate's requirements and figures under
  `openspec/specs/performance-gate/spec.md`, the measurement rules under
  `Benchmarks` in `AGENTS.md`); correct the sentence the repository's
  published state contradicts; verify every backticked path that names a file
  or directory of this repository resolves. Gate: `git grep -n -E
  'spikes/[0-9]' -- README.md` prints nothing, the second repository's name
  and the pinned commit appear nowhere in it, and `git cat-file -e
  HEAD:<path>` succeeds for every backticked repository path.

- [x] Rewrite the rules file: the Stack bullet's pointer to pin evidence names
  this repository's own evidence (the pin-bump spike's parity and gate figures
  as the performance gate's requirements record them), and the Spikes section
  keeps how a spike is laid out and written while losing the citation
  convention and the sentence that sends documents to the second repository.
  Gate: the same greps print nothing for `AGENTS.md`, and every backticked
  repository path in it resolves.

## The store

- [x] Author this change with the MODIFIED requirements of
  `performance-gate`, `rtf-measurement` and `conformance-harness`: every
  "Proved by" line that named a file in the second repository states what was
  measured, the figures, the machine and software versions and the date in the
  requirement's own words, and every scenario that offered a raw run file as
  the proof of a figure says what the raw data showed and that the raw is not
  published. Gate: `bash scripts/openspec-validate.sh` prints `openspec: OK`.

## The notes

- [x] Rewrite `notes/roadmap-replan.md` citation by citation: a spike stays
  named in words (the GEMM parity spike, INVALIDATED) where the sentence needs
  it; its path goes; the Sources cited list keeps each spike's verdict and
  figures without a path. Gate: `git grep -n -E 'spikes/[0-9]' --
  notes/roadmap-replan.md` prints nothing and the second repository's name
  appears nowhere in it.

- [x] Rewrite `notes/2026-11-27-npu-research.md` the same way (three
  citations). Gate: the same greps print nothing for the file.

## The records

- [x] Rewrite `crates/colcheia-whisper/results/rtf.md`: "The step against the
  conformance record" carries the measured attribution of the warm step-time
  gap in place of the polling explanation, every figure checked against the
  step-time-attribution spike's record (measured 2026-12-05 in one session and
  one build), and each raw-file citation says what the raw data showed and
  that the raw is not published. Gate: the record no longer names the polling
  as the candidate explanation; every figure it gained equals the attribution
  spike's record; `git grep -n 'results/raw/' --
  crates/colcheia-whisper/results/rtf.md` leaves only functional mentions.

- [x] Rewrite `crates/colcheia-whisper/results/conformance.md` the same way:
  the frontend section's context sentence carries the Bluestein spike's
  STFT-only figures in words, and each probe-record, run-summary, token-array
  and cache-log citation says what the raw data showed and that the raw is not
  published. Gate: `git grep -n -E 'spikes/[0-9]' --
  crates/colcheia-whisper/results/conformance.md` prints nothing and its
  `results/raw/` mentions are functional only.

## The comments

- [x] Rewrite the two code comments (`crates/colcheia-whisper/src/frontend.rs`,
  `crates/colcheia-whisper/src/encoder/block.rs`): the path goes; the fact the
  comment needs — which cell of the pin-bump harness a behaviour was measured
  against, and its date — stays in words. Gate: `git grep -n -E 'spikes/[0-9]'
  -- crates/colcheia-whisper/src` prints nothing and the commit-time checks
  pass.

## The archived changes

- [x] Rewrite the citations in the archived changes under
  `openspec/changes/archive/` (the performance gate's design and delta, the
  encoder's design, the configuration-driven construction's delta): they stay
  the record of what was proposed on their dates — the date, the verdict,
  every figure, every decision — and stop citing what a reader cannot reach.
  Gate: `git grep -n -E 'spikes/[0-9]' -- openspec/changes/archive` prints
  nothing and the second repository's name appears nowhere under it.

## The whole tree

- [x] Sweep for raw-run-file citations anywhere in prose: a document that
  offers a raw run file as the proof of a figure stops pointing and says what
  the raw data showed — how many runs, what each recorded, the figures as
  their min and median where they are — and that the raw is not published;
  functional mentions (the code that writes there, the ignore rule, an
  instruction telling a reader where a run they make leaves its output) stay.
  Gate: `git grep -n 'results/raw/' -- '*.md'` leaves only functional
  mentions, each named in the completion.

- [x] Run the full gate set. Gate: `bash scripts/openspec-validate.sh` prints
  `openspec: OK` over the whole store; `uvx --from pre-commit pre-commit run
  --all-files` passes; `bash tools/check-public-surface.sh repo main` and
  `bash tools/check-public-surface.sh repo ROOT` exit 0; the change is
  archived with the CLI and the whole-store gate passes again.
