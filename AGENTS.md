# Colcheia: project rules for workers and agents

## Where you work

- Work only in the worktree the scheduler gave you. The shared checkout at
  `/work/workspace/colcheia` belongs to the coordinator, who lands reviewed
  branches onto `main` from it. Never commit, rebase or change branches there.
- Run git as the repository owner (uid 1000), never as root. If you edited files
  as root, run `chown -R 1000:1000 .` in your worktree before `git add`.
- Conventional commits. Never mention task ids, board names or ticket numbers in
  commits, code, comments, test names, log lines or docs.

## Stack

- Pins: cubecl 0.11.x, cubek 0.3.x, burn 0.22.x. Do not bump without a ruling
  on your card.
- Cite the exact upstream tag or commit for every API you rely on. "Latest" is
  not a source.
- Mark every external-behaviour claim in a spec or a result as VERIFIED (source
  named, read at a tag) or ASSUMED (needs a run to confirm).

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

- One directory per spike under `spikes/NNN-topic/`. Code is throwaway; do not
  clean it up for production.
- Each spike directory ends with a README carrying `Verdict: VALIDATED | PARTIAL
  | INVALIDATED`, then what worked, what did not, surprises, and the
  recommendation for the real build. INVALIDATED with evidence is a success.
- Record what you did not observe. A number you did not measure is written as not
  measured, never backfilled.

## Completion

- End every completion with its declared deviations: anything not implemented,
  approximated or deferred, each with its reason.
