# Tasks

This change has no implementation: its delta is the whole of it, and the first
record to satisfy it — the fused-LayerNorm decoder-line paragraph of 2026-12-08
in `crates/colcheia-whisper/results/rtf.md` — is already on `main`. No item is cut
for work already on `main`, and no number is a gate. The one forward item is the
archive, which folds the ADDED requirement into the main spec. Its `Gate:` is a
host command that fails on `main` today.

## Close-out

- [ ] Archive the change through the pinned CLI
  (`npx -y @fission-ai/openspec@2.2.0 archive decoder-line-generated-tokens --yes`),
  folding the ADDED requirement into `openspec/specs/rtf-measurement/spec.md` with
  every other requirement byte-identical; then run `scripts/openspec-validate.sh`
  (it prints `openspec: OK`), the commit-time checks
  (`uvx --from pre-commit pre-commit run --all-files`) and
  `tools/check-public-surface.sh repo` over the range, and validate the merged
  main specs `--strict`. Gate:
  `test -n "$(git ls-tree --name-only main openspec/changes/archive/ | grep decoder-line-generated-tokens)" && test -z "$(git ls-tree --name-only main openspec/changes/ | grep decoder-line-generated-tokens)"`
  — the change listed under `openspec/changes/archive/` and not under
  `openspec/changes/`.
