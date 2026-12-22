# Colcheia: project rules for workers and agents

## Where you work

- Work only in the worktree you were assigned. The shared checkout is where
  reviewed branches land on `main`; never commit, rebase or change branches
  there.
- Run git as the repository owner (uid 1000), never as root. If you edited files
  as root, run `chown -R 1000:1000 .` in your worktree before `git add`.
- Conventional commits.

## Public surfaces

- How the work is tracked stays out of everything that can be published: no
  tracking identifiers, review bookkeeping, numbered work slices, agent role
  names or authority phrasing in commit subjects or bodies, pull request
  titles, bodies or comments, code, comments, test names, log lines or docs.
  A commit message describes the change; a commit fixing a review finding
  names the defect, never the round that found it.
- Work headed to another repository (a fork, an upstream pull request) carries
  no trace of this project either: no project name, spike numbers or directories,
  milestone tags, or local machine paths. It reads as work written for that
  repository. A public fork publishes every pushed commit at push time.
- A publication scan, kept outside this repository, enforces both rules before
  every push and refuses a push that breaks them. It is the publisher's
  tooling: nothing of it lives in this repository. `git push --no-verify` is
  the repository owner's override, and the owner owns what it publishes.

## Stack

- Pins: cubecl 0.12.0-pre.2 (`1f933c32852973c052e2eac3ae08eb62235aa725`), cubek 0.4.0-pre.2 (`736edc96064e5a5e8ac3cd19d47dd41dfef842dd`), burn 0.23.0-pre.3 (`b4c723732f2819c5952df1a54b9f587b6a3e477a`). The parity and gate evidence at these pins is this repository's own: `openspec/specs/performance-gate/spec.md` (the pin-bump spike's record — gate open at 0.903 at batch 4 and 0.903 at batch 16, 21/21 numerics cases passing).
- Cite the exact upstream tag or commit for every API you rely on. "Latest" is
  not a source.
- Mark every external-behaviour claim in a spec or a result as VERIFIED (source
  named, read at a tag) or ASSUMED (needs a run to confirm).

## Dependencies

- A need that a standard crate meets is met by that crate, never by code written for it.
  Argument parsing is `clap` (the derive API); errors are `thiserror` in library crates and
  `anyhow` in a binary, as the error-handling rule above says; the same holds for every other
  well-known need (serialization, time, logging, regular expressions, random numbers) — name the
  standard crate in the change that introduces it rather than writing an equivalent.
- A dependency is pinned at an exact tag and recorded in the README of the crate that first
  depends on it: what it is, what this repository uses it for, and the tag. "Latest" is not a
  pin.
- A test never asserts a dependency's internals (the Tests section); the repository's code
  depends on the dependency through its public API only.

## Code layout

- An algorithm that is not specific to one model lives in its own crate or in a
  shared utility, never inside a model's crate, so every model can reuse it. A
  model's crate keeps only what is specific to that model.
- A shared crate or utility names no model and depends on no model's crate.

## Error handling

- A library crate's failure is a typed error: an enum in the crate's own
  error module, every variant named for the failure it carries, derived
  with thiserror. A public signature never carries `Result<_, String>`.
- Panicking is only for a fault that means the whole program must stop. An
  assert in the middle of a function that can return an error is a bug: the
  function returns the error. A caller-contract violation is a typed error
  or a documented `debug_assert!`, decided per site with the reason
  recorded.
- `#[must_use]` marks a result that is expensive or unsafe to drop, and
  nothing else.
- Names are typed: error codes, kinds and categories are constants or enums
  that serialization derives from, never inline string literals repeated at
  their uses.

## Scripts

- A script is committed only when a person would run it on their own system to
  build, test or regenerate part of the repository. A script written to drive
  one machine stays out: a machine's paths and accounts, container names and
  image references, device nodes, container orchestration, memory floors and
  device neighbours belong to that machine, and such a script lives with that
  machine's own tooling.
- A change that adds or edits a script justifies each one in its commit body:
  who runs it, on which system, and what in the repository needs it. A script
  without that justification, or one that reads as written for one machine,
  is returned to its author, and lands only once it is justified, changed or
  removed.

## Backends

- Unless someone working on the project asks for a specific backend, code is
  agnostic: it names no backend, matches on no runtime, and never excludes
  another backend. A runtime the code has not been measured on is recorded
  as not measured, never excluded.

## Images

- An image the repository builds is a multi-stage build: its build stage
  carries the toolchain, the sources and the build tree; its final stage
  carries only what the run needs — the runtime userspace the binaries link
  against, the non-root user, the binaries.
- A toolchain, source tree, build directory or package cache never ships in a
  final image.
- Each image's size is recorded beside its base's size, in the build's
  evidence, never in a document.

## Documentation

- Every document is evergreen: a README, a spec, a record, a doc comment.
  It carries what a reader needs — what the thing is, how to build, run and
  test it, the results as they stand, and the conditions a reader needs to
  read a number (model, batch, precision, window). It carries nothing that
  changes with the next build or the next day — no dates, no image digests
  or sizes, no driver, userspace or co-tenant state, no build details. Those
  are captured once, in the run's or build's evidence, and never written
  into a document.

## Tests

- A test proves this repository's own behavior, never a dependency's internals: no test
  asserts a dependency's feature set, version, dependency tree, cache layout, internal
  paths or request headers. A dependency's facts are recorded, at the tag, in the document
  that decided to depend on it — never in a test.
- Code that depends on such a library depends on an abstraction this repository owns, so
  the library can be swapped without rewriting the code or its tests. Every proof runs
  against a fake of the abstraction; at most one integration test drives the real library,
  and it asserts the abstraction's contract only.

## Benchmarks

- Benchmarks run on the local Strix Halo inside a ROCm container, started through
  the host docker socket. Never run anything on a billable resource.
- The GPU is shared with live services (a CTranslate2 ROCm server, a PyTorch
  ROCm whisper server, an LLM server resident in GTT). Never stop, restart or
  reconfigure a live container. Co-tenant state is captured once per run,
  in the run's evidence (`docker stats --no-stream` for the GPU-using
  containers, `mem_info_vram_used`, `mem_info_gtt_used` and
  `gpu_busy_percent` from the amdgpu sysfs directory, the container's ROCm
  or bundled-HIP version), and never written into a document.
- Repeat every measurement at least five times after one warm-up. Report min and
  median, never a single run. Report the ratio against the baseline measured in
  the same session on the same GPU, not a number from the internet.
- A baseline and its candidate measured in different containers are comparable
  only because they share one kernel driver and one GPU. Say so in the result;
  the userspace versions stay in the evidence.

## Spikes

Spikes run in a repository of their own, one directory per spike at its root.
- Documents in this repository cite nothing outside it: a figure a document
  needs is written into the document, with its conditions — never its date,
  digests or co-tenant state; those stay in the spike's own logs.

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
