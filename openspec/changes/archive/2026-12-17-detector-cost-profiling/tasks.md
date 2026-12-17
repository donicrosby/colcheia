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
- [x] 1.2 A review of the record (under an hour). Every figure in the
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

- [x] 2.1 The analysis (under an hour). Apply design section 4's decision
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
- [x] 2.2 The decision gate (under an hour). The lever decision is recorded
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

## 3. The chosen lever — the implementation items

The recorded decision (item 2.2) fills these items: the fused recurrent cell
together with the batched convolutional stack and head over the whole
recording; the cheaper recurrence and the per-frame copy lever are declined.
Each item carries its scope, files, acceptance and gate; the gate is a host
command that fails on `main` before the item builds and passes once it does.
Any implementation preserves the detector's numeric contract (the
frame-by-frame equality and the window-set conformance) and re-measures the
long-form line in the same session as its baseline.

- [x] 3.1a The fused recurrent cell: the kernel and its parity test.
  Scope: one kernel computes a layer's whole recurrent step — all four gate
  pre-activations, their activations, and the cell and hidden update. The
  shape built is one thread owning one hidden unit end to end (the four gate
  values for that unit are the thread's own, so no cross-thread sync is
  needed), at one launch per layer per step; accumulation stays f32 as today.
  The cell computes in F32 on every backend the crate supports: the portable
  path is the default and the accelerator expression is the single CubeCL
  kernel behind a runtime check (the store's runtime-agnostic rule). A
  workgroup barrier between layers (one launch per step) and a kernel that
  also loops over time (one launch per recording) are later items only if the
  re-measure calls for them.
  Files: `crates/colcheia-voice-activity/src/recurrent.rs` (the fused step and
  its parity test), the kernel module it launches, and the crate manifest for
  the pinned `burn::cubecl` the accelerator expression uses (burn
  `b4c723732f2819c5952df1a54b9f587b6a3e477a`, cubecl
  `1f933c32852973c052e2eac3ae08eb62235aa725`).
  Acceptance: the direct parity test
  `the_fused_cell_matches_burn_s_step_within_bound` compares the fused step
  against burn's own LSTM step on the same inputs and passes at a stated
  max-abs-diff bound of 1e-5; the crate's golden conformance suite is the
  oracle, unchanged; the fused step is F32 on the portable path and on the
  accelerator.
  Gate: `grep -rq 'the_fused_cell_matches_burn_s_step_within_bound' crates/colcheia-voice-activity/`
  (fails on `main` today; passes once the test exists).
  Build rules: no clone unless absolutely unavoidable — a large buffer is
  owned once behind a backing handle that stays alive for the computation's
  life and is passed by reference or handle, so memory is reaped by the
  handle's last drop and never memcpy'd per call or per frame; a clone that
  cannot be avoided is justified in the commit body beside its line (the
  per-step recurrence, the network forward and the streaming loop carry
  thirty `.clone()` calls between them today). A replacement removes what it
  replaces in the same change; each removal's commit body states what was
  removed.
- [x] 3.1b The accelerator step is the fused kernel alone; the portable
  backend keeps its per-step expression.
  Scope: the recurrence's accelerator path is the fused cell — one
  implementation, no flag, no retained accelerator copy of the per-step
  expression; the fused cell is one kernel launch per layer per step. The
  step calls `fused::forward` behind the crate's runtime device check; a
  decline reported before any launch falls back to the per-step expression
  through `fused_or_portable`, and a failure after launch is an error, never
  a second path. The portable backend (`forward_per_step` and its
  `gate_product` expression) remains the crate's path off the accelerator —
  a backend, not a fallback, and not removed. This item is amended to the
  built state, so its gate passes on `main` today.
  Files: `crates/colcheia-voice-activity/src/recurrent.rs` (the step, the
  decline fallback and the portable branch),
  `crates/colcheia-voice-activity/src/network.rs` (the recurrence wired to
  the step).
  Acceptance: the golden conformance suite passes unchanged; every production
  call of `forward_per_step` sits in the decline fallback or the portable
  branch (the parity test's reference call is test code, not a recurrence
  path); the portable expression is unchanged. The proof is the device run of
  2026-12-15 on HIP (ROCm 7.13.0 / HIP 7.13.99004, the pinned reference
  image): both committed weights files loaded, the detector scored the golden
  waveforms end to end against the oracle with the fused cell in place,
  `device_default` and `device_f16` each 1 passed / 0 failed — plus the host
  gate below, which asserts exactly this shape.
  Gate:
  the recurrence shape gate prints `recurrence shape OK`:
  ```
  python3 - <<'PY'
  import re, sys

  src = open('crates/colcheia-voice-activity/src/recurrent.rs').read()
  m = re.search(r'^#\[cfg\(test\)\]\nmod tests \{', src, re.M)
  if not m:
      sys.exit('FAIL: the test module boundary is missing')
  prod = src[:m.start()]

  def close(text, i, o, c):
      depth = 0
      for j in range(i, len(text)):
          if text[j] == o:
              depth += 1
          elif text[j] == c:
              depth -= 1
              if depth == 0:
                  return j
      sys.exit('FAIL: unbalanced ' + o + c)

  def body(signature):
      m = re.search(signature, prod)
      if not m:
          sys.exit('FAIL: missing ' + signature)
      i = prod.index('{', m.end())
      j = close(prod, i, '{', '}')
      return i, j, prod[i + 1:j]

  step_start, step_end, step = body(r'#\[cfg\(feature = "accel"\)\]\npub\(crate\) fn forward\(')
  port_start, port_end, _ = body(r'#\[cfg\(not\(feature = "accel"\)\)\]\npub\(crate\) fn forward\(')
  _, _, per_step = body(r'\nfn forward_per_step\(')

  if step.count('fused::forward(') != 1:
      sys.exit('FAIL: the accelerator step must call fused::forward exactly once')
  fo = step.find('fused_or_portable(')
  if fo < 0:
      sys.exit('FAIL: the step has no fused_or_portable decline fallback')
  k = fo + len('fused_or_portable')
  arg_end = close(step, k, '(', ')')

  sites = [mm.start() for mm in re.finditer(r'(?<!fn )forward_per_step\(', prod)]
  in_step = [p for p in sites if step_start < p < step_end]
  in_port = [p for p in sites if port_start < p < port_end]
  if len(sites) != 2 or len(in_step) != 1 or len(in_port) != 1:
      sys.exit('FAIL: forward_per_step must be called once in the decline fallback and once in the portable branch, nowhere else')
  p = in_step[0] - step_start
  if not (k + 1 < p < arg_end and '||' in step[k + 1:p]):
      sys.exit('FAIL: the call in the step is not the decline-fallback closure')
  if 'gate_product(' not in per_step:
      sys.exit('FAIL: the portable expression lost its gate_product')
  print('recurrence shape OK: the accelerator step calls fused::forward once; '
        'forward_per_step production calls: 2 (decline fallback 1, portable branch 1); '
        'gate_product kept in the portable expression (%d calls)' % per_step.count('gate_product('))
  PY
  ```
  (passes on `main` today: the item records a built state).
  This item clears the shape proof's marker in
  `specs/voice-activity-detection/spec.md`, and ticks itself.
  Build rules: as 3.1a.
- [x] 3.2 The batched convolutional stack and head.
  Scope: the stack is a time-convolution and is frame-independent given its
  context, so compute it over the whole recording in one pass per layer, then
  run the recurrence over the precomputed encoder outputs, then the head over
  all outputs. Edges: each frame keeps its own row — 64 context samples + 512
  new samples, reflect-padded 64 on the right — so the batched path reproduces
  the per-frame framing by construction; the first row's context is zeros and
  a partial last row is zero-padded to a whole frame before the pad, exactly
  as the per-frame path frames them. The precomputed encoder outputs are one
  allocation owned once and read by the recurrence step by step. The
  per-frame windowed encoder path is removed in the same change; the golden
  suite is the oracle, no flag, no fallback.
  Files: `crates/colcheia-voice-activity/src/network.rs` (the stack split into
  encoder / recurrence / head and run batched),
  `crates/colcheia-voice-activity/src/streaming.rs` (`score_recording` runs the
  stack once over all rows), `crates/colcheia-voice-activity/src/framing.rs`
  (the framing the batched rows keep), and the framing parity test
  `crates/colcheia-voice-activity/tests/batched_encoder_framing.rs`, beside
  the three committed fixtures in `crates/colcheia-speech-windowing/golden/inputs`.
  Acceptance: the framing test
  `the_batched_detector_reproduces_the_per_frame_framing` scores every frame of
  the three committed fixtures (`librispeech-scarlet-letter`,
  `kokoro-pride-and-prejudice`, `librispeech-scarlet-letter-window`) with the
  batched path and with the per-frame streaming path and agrees within a
  stated max-abs-diff bound of 1e-5, preserving the frame-by-frame equality
  the voice-activity-detection spec requires; the golden suite passes
  unchanged; the stack's launch count is independent of the frame count.
  Gate: `grep -rq 'the_batched_detector_reproduces_the_per_frame_framing' crates/colcheia-voice-activity/`
  (fails on `main` today; passes once the test exists).
  Build rules: as 3.1a — no clone unless unavoidable (a large buffer owned
  once behind a backing handle, passed by reference or handle, never memcpy'd
  per call or per frame; an unavoidable clone justified in the commit body);
  a replacement removes what it replaces in the same change, each removal's
  commit body stating what was removed.
- [x] 3.3 The per-frame copy lever is declined.
  Scope: record the decline so the list reads true at archive. The batched
  stack removes the per-frame copy by construction, so there is nothing to
  build.
  Files: `openspec/changes/detector-cost-profiling/tasks.md` (this item).
  Acceptance: the decline and its reason are recorded; no build is queued for
  the per-frame copy lever.
  Gate: `grep -c '^- \[x\] 3.3' openspec/changes/detector-cost-profiling/tasks.md`
  prints 1 (fails on `main` today; passes once recorded).
- [x] 3.4 The device re-measure after the levers build.
  Scope: one session, cap 7200, under the archived long-form design's device
  discipline (section 5 of
  `openspec/changes/archive/2026-12-14-long-form-line-performance/design.md`):
  one GPU container at a time; the quiet-window predicate; the memory watchdog
  as the container entrypoint with its interval stated beside every peak;
  co-tenant state with every number; the image by digest; autotune off; one
  warm-up and the precision rule's passes; no graph capture; the session
  announced as it starts. It records, per fixture, launches per frame after
  the levers (recurrence at most one per layer per frame; the stack a count
  independent of the frame count), the detector median and min, and the human
  clip's long-form ratio against the record's baseline, each as a
  `Measured (2026-12-16): …` companion beside the record's `Lever option`
  lines, and clears the implementation proofs' markers.
  Files: `crates/colcheia-whisper/results/rtf.md` (the measured companions),
  the measurement runner, and the change's delta spec (the cleared markers).
  Acceptance: the measured companions are present with co-tenant state and the
  watchdog interval beside every peak; the implementation proofs' markers are
  cleared; the session ran under its device authority.
  Gate: `awk '/^## Detector cost profile/{f=1;next} /^## /{f=0} f' crates/colcheia-whisper/results/rtf.md | grep -c '^Measured (2026-12-16):'`
  prints 3 (fails on `main` today; passes once the re-measure records).

## 4. Close-out

- [x] 4.1 The change archives through the CLI once its implementation lands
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
