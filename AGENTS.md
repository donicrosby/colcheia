# Colcheia: project rules for workers and agents

## Where you work

- Work only in the worktree you were assigned. The shared checkout at
  `/work/workspace/colcheia` is where reviewed branches land on `main`;
  never commit, rebase or change branches there.
- Run git as the repository owner (uid 1000), never as root. If you edited files
  as root, run `chown -R 1000:1000 .` in your worktree before `git add`.
- Conventional commits.

## Public surfaces

- How the work is tracked stays out of everything that can be published: no task
  ids, board names, ticket numbers, review passes, numbered slices or waves, or
  their findings ("required", "round 2", "slice 3"), agent role names, or "the
  owner ruled" phrasing in commit subjects
  or bodies, pull request titles, bodies or comments, code, comments, test names,
  log lines or docs. A commit message describes the change; a commit fixing a
  review finding names the defect, never the round that found it.
- Work headed to another repository (a fork, an upstream pull request) carries
  no trace of this project either: no project name, spike numbers or directories,
  milestone tags, or local machine paths. It reads as work written for that
  repository. A public fork publishes every pushed commit at push time.
- `tools/check-public-surface.sh` is the gate: `repo` for this repository's
  history, `external` for forks and anything headed upstream, `external --files`
  for pull request drafts, `refs` for branch names. Run it over your range before
  every push; the pre-push hook (`tools/hooks/pre-push`, symlinked into
  `.git/hooks`) runs it again and refuses the push. `git push --no-verify` is the
  repository owner's override, and the owner owns what it publishes.

## Stack

- Pins: cubecl 0.12.0-pre.2 (`1f933c32852973c052e2eac3ae08eb62235aa725`), cubek 0.4.0-pre.2 (`736edc96064e5a5e8ac3cd19d47dd41dfef842dd`), burn 0.23.0-pre.3 (`b4c723732f2819c5952df1a54b9f587b6a3e477a`). The parity and gate evidence at these pins is this repository's own: `openspec/specs/performance-gate/spec.md` (the pin-bump spike's record, measured 2026-12-01 — gate open at 0.903 at batch 4 and 0.903 at batch 16, 21/21 numerics cases passing).
- Cite the exact upstream tag or commit for every API you rely on. "Latest" is
  not a source.
- Mark every external-behaviour claim in a spec or a result as VERIFIED (source
  named, read at a tag) or ASSUMED (needs a run to confirm).

## Code layout

- An algorithm that is not specific to one model lives in its own crate or in a
  shared utility, never inside a model's crate, so every model can reuse it. A
  model's crate keeps only what is specific to that model.
- A shared crate or utility names no model and depends on no model's crate.

## Benchmarks

- Benchmarks run on the local Strix Halo inside a ROCm container, started through
  the host docker socket. Never run anything on a billable resource.
- The GPU is shared with live services (a CTranslate2 ROCm server, a PyTorch
  ROCm whisper server, an LLM server resident in GTT). Never stop, restart or
  reconfigure a live container. Record co-tenant state with every number:
  `docker stats --no-stream` for the GPU-using containers, plus
  `mem_info_vram_used`, `mem_info_gtt_used` and `gpu_busy_percent` from the
  amdgpu sysfs directory, and the ROCm or bundled-HIP version of the container
  you ran in.
- Repeat every measurement at least five times after one warm-up. Report min and
  median, never a single run. Report the ratio against the baseline measured in
  the same session on the same GPU, not a number from the internet.
- A baseline and its candidate measured in different containers are comparable
  only because they share one kernel driver and one GPU. Say so in the result,
  and name both userspace versions.

## Spikes

Spikes run in a repository of their own, one directory per spike at its root.
Documents in this repository cite nothing outside it: a figure a document
needs is written into the document, with its conditions and its date.

- One directory per spike, named by number and topic. Code is throwaway; do not
  clean it up for production.
- Each spike directory ends with a README carrying `Verdict: VALIDATED | PARTIAL
  | INVALIDATED`, then what worked, what did not, surprises, and the
  recommendation for the real build. INVALIDATED with evidence is a success.
- Record what you did not observe. A number you did not measure is written as not
  measured, never backfilled.

## Completion

- End every completion with its declared deviations: anything not implemented,
  approximated or deferred, each with its reason.
