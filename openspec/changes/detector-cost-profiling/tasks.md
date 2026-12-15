# Tasks: detector-cost-profiling

Every item ends in a `Gate:` — a host command that fails on `main` today and
passes once the item is built; run it at your tip with `HEAD` in `main`'s
place. No timing figure is a gate; a record item's gate names the text the
record must carry. A device run is never a gate. Each item clears the
`(planned; not built)` markers of the proofs it builds, in its own commit; the
close-out gates on no marker remaining under `openspec/specs` or
`openspec/changes`.

The record section this change writes is headed `## Detector cost profile
(<date>)` in `crates/colcheia-whisper/results/rtf.md`. Its attribution table
carries one row per fixture, columns in this order: fixture, frames, kernels,
launches per frame, mean launch (us), p50 launch (us), GPU-busy fraction, HIP
launches, HIP memcopies, bytes copied per frame. Beside the table: the
per-fixture kernel names, the ten largest kernels by total time per fixture,
the sub-stage medians (min and median) named by stage — feature extraction,
convolutional stack, recurrence, head — and the session's conditions: the
pinned image by digest, the co-tenant state, the watchdog interval beside
every peak, the container's ROCm version, the warm-up count and the tracer
overhead caveat. The gates below read that section with this extractor:

```
awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md
```

## 1. Profile and record

- [x] 1.1 The device profiling session (cap 7200 s). Build the throwaway
  detector-only harness of design section 2 in the measurement tooling's
  scratch area — spike code, never landed — from an export of the engine
  crates at a commit named by date and subject: the uninstrumented trace
  build and the sub-stage instrumented twin. Run one warm-up pass and one
  traced pass per fixture under `rocprofv3 --hip-trace --kernel-trace
  --memory-copy-trace` (the flags and the output-format fallback are design
  section 3), and the sub-stage passes under the precision rule (at least
  five measured passes after one warm-up, min and median). The session runs
  under design section 5's discipline: one container with the GPU at a time,
  nothing live touched, the quiet-window predicate and the memory watchdog,
  autotune off, co-tenant state with every number; the worker carries the
  blast radius and the GO for the session before its first device container.
  The optional host-side perf flamegraph runs when
  `linux-tools-7.3.0-1007-oem` is present on the host (`--cap-add PERFMON`,
  the host's `perf` bind-mounted read-only) and is recorded as not run
  otherwise; the optional gdb session runs only on design section 3's
  trigger. The reduced summaries and the attribution table are committed
  as the dated record section, byte-identical to the reduction outputs,
  with the session metadata kept in the session's evidence directory. On
  2026-12-15, after the reduction produced byte-identical JSON summaries,
  the 1.3 GB of uncommitted raw traces and copy logs and the throwaway
  harness were deleted to reclaim scratch space rather than attached to
  the completion, so an independent re-reduction from raw traces is not
  possible; the record's Retained source line discloses this. This item
  clears the profile-record proof's marker. Gate:
  `grep -c '^## Detector cost profile' crates/colcheia-whisper/results/rtf.md`
  prints 1;
  `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -c -E '^\| (librispeech-scarlet-letter|kokoro-pride-and-prejudice|librispeech-scarlet-letter-window) \|'`
  prints 3;
  `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -o -E 'launches per frame|p50 launch|GPU-busy fraction|bytes copied per frame|ten largest kernels|kernel names' | sort -u | wc -l`
  prints 6;
  `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -o -E 'feature extraction|convolutional stack|recurrence|head' | sort -u | wc -l`
  prints 4.
- [ ] 1.2 A review of the record (under an hour). Every figure in the
  attribution table traces to a committed JSON summary reduced from the
  session's traces (the raw traces themselves were deleted on 2026-12-15
  after the reduction); the per-frame arithmetic recomputes; the
  conditions are complete (image digest, co-tenant state, watchdog
  interval beside every peak, ROCm version, warm-up count, tracer
  overhead); the sub-stage medians carry their pass count;
  what is not observable is written as not measured, never backfilled. Gate:
  the arithmetic recompute prints `attribution arithmetic OK`:
  ```
  python3 - <<'PY'
  import re
  text = open('crates/colcheia-whisper/results/rtf.md').read()
  sec = text.split('## Detector cost profile', 1)[1].split('\n## ', 1)[0]
  rows = [l for l in sec.splitlines()
          if re.match(r'^\| (librispeech-scarlet-letter|kokoro-pride-and-prejudice|librispeech-scarlet-letter-window) \|', l)]
  assert len(rows) == 3, f'expected 3 fixture rows, got {len(rows)}'
  for l in rows:
      c = [x.strip() for x in l.strip().strip('|').split('|')]
      frames, kernels, lpf, busy = int(c[1]), int(c[2]), float(c[3]), float(c[6])
      assert abs(lpf * frames - kernels) <= max(1.0, 0.01 * kernels), l
      assert 0.0 <= busy <= 1.0, l
  print('attribution arithmetic OK')
  PY
  ```
  `bash scripts/openspec-validate.sh` prints `openspec: OK`;
  `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -o -E 'digest|co-tenant|watchdog|ROCm|tracer overhead|warm-up' | sort -u | wc -l`
  prints 6.

## 2. Attribute and decide

- [ ] 2.1 The analysis (under an hour). Apply design section 4's decision
  rule to the attribution table: write the verdict line
  `Verdict: <dispatch-bound|compute-bound|copy-bound>` (a mixed picture is
  named in the prose beside it, with each condition's figures), and the lever
  options as lines `- Lever option: <name> — expected <number with unit>`,
  each option's expected number taken from the profile's figures (the trace's
  launches and kernel time, the copy log's bytes it would stop moving). The
  verdict and the options are raised as a decision; the decision is recorded
  before any implementation item runs. This item clears the verdict proof's
  marker. Gate:
  `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -E '^Verdict: (dispatch-bound|compute-bound|copy-bound)'`
  prints exactly one line;
  `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -c '^- Lever option:'`
  prints at least 1;
  `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep '^- Lever option:' | grep -vc -E '[0-9]'`
  prints 0 (every option line carries its number).
- [ ] 2.2 The decision gate (under an hour). The lever decision is recorded
  before any implementation item runs; its outcome is written into the record
  section as a line
  `Lever decision (<YYYY-MM-DD>): <chosen lever>; <the figures that chose it>`,
  the chosen lever one of: fewer, fused launches per step; a cheaper
  recurrence; removing the per-frame copy. An option beyond the stock levers
  is recorded with its go and the profile's numbers before it is queued.
  Nothing after this item runs until the decision is recorded. This item
  clears the decision proof's marker. Gate:
  `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -c -E '^Lever decision \([0-9]{4}-[0-9]{2}-[0-9]{2}\):'`
  prints 1;
  `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -E '^Lever decision' | grep -c -E 'fused launches|cheaper recurrence|per-frame copy'`
  prints 1.

## 3. The chosen lever — placeholders the decision fills

Each item below is a placeholder: the recorded decision fills its scope,
files, acceptance and gate (or strikes it), and no placeholder is wired until
the decision has done so. The decision may split the chosen lever into several
items; the placeholders are its to fill, strike or split. Any implementation
preserves the detector's numeric contract (the frame-by-frame equality and the
window-set conformance) and re-measures the long-form line in the same session
as its baseline.

- [ ] 3.1 (placeholder) Fewer, fused launches per detector step — the
  dispatch-bound lever. Gate:
  `grep -c 'placeholde[r]' openspec/changes/detector-cost-profiling/tasks.md`
  prints 0;
  `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -c -E '^Lever decision \([0-9]{4}-[0-9]{2}-[0-9]{2}\):'`
  prints 1.
- [ ] 3.2 (placeholder) A cheaper recurrence — the compute-bound lever. An
  option beyond the stock levers waits for its recorded go (design section
  4). Gate:
  `grep -c 'placeholde[r]' openspec/changes/detector-cost-profiling/tasks.md`
  prints 0;
  `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -c -E '^Lever decision \([0-9]{4}-[0-9]{2}-[0-9]{2}\):'`
  prints 1.
- [ ] 3.3 (placeholder) Removing the per-frame copy — the copy-bound lever.
  Gate:
  `grep -c 'placeholde[r]' openspec/changes/detector-cost-profiling/tasks.md`
  prints 0;
  `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -c -E '^Lever decision \([0-9]{4}-[0-9]{2}-[0-9]{2}\):'`
  prints 1.

## 4. Close-out

- [ ] 4.1 The change archives through the CLI once its implementation lands
  (`openspec archive detector-cost-profiling --yes`, the pinned release the
  gate script names), the proof lines' markers cleared by the items that
  built them, the store swept for the marker. Gate:
  `bash scripts/openspec-validate.sh` prints `openspec: OK`;
  `grep -rn 'planned; not built' openspec/specs openspec/changes --include='spec.md'`
  prints nothing (the sweep is scoped to spec files: proof lines live there,
  while a task list's preamble may name the convention);
  `git ls-tree -d --name-only HEAD openspec/changes/` prints `archive` only.

## Ordering and dependencies

- 1.1 runs under the device discipline alone: one container with the GPU at
  a time, nothing live touched. A worker that finds another of this board's
  items building or measuring on the device when it would build waits on it
  by dependency, after re-checking that it is still running; a completed
  item is no reason to wait. A read-only or documents-only item never waits.
- 1.2 waits on 1.1: the record exists before it is examined.
- 2.1 waits on 1.2: the analysis reads the examined record, never a draft.
- 2.2 waits on the decision being recorded; nothing after 2.2 runs until
  then.
- The items of section 3 wait on 2.2 and are wired only as the decision
  fills them; they run in parallel where their files are disjoint, each
  under an hour except a device re-measure, which carries its own cap.
- 4.1 runs last, after the implementation lands.
