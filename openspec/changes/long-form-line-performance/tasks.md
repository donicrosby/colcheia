# Tasks — long-form line performance

Each item is one independently verifiable stage, ending in a `Gate:` that is a
host command failing on `main` today and passing once the item is built, or the
text the record must carry for a record item; run it at your tip with `HEAD` in
`main`'s place. No number is a gate; a device run is never a gate (a device
item's gate is its record's text). Every item clears the unbuilt-proof markers
of the proofs it builds, in its own commit — the parenthesized phrase the deltas'
proof lines carry; the close-out sweeps for it. The fix stages are not written
here: they enter by the amendment (item 5).

## 1. The breakdown instrument, the runner's operation and the contract pins — host

- [x] Build the additive observer seam in the composition
  (`crates/colcheia-whisper/src/long_form.rs`) and the timestamped loop
  (`crates/colcheia-whisper/src/decoder/generate.rs`): the production entry
  points keep their signatures and pass a no-op observer; new observed entry
  points run the same bodies with the observer installed. The observed decode
  closure tells the encoder from the loop; the loop's spans reach the cache, the
  prefix prefill, each step's device work and each step's host work. Add the
  `breakdown` operation to the long-form service
  (`crates/colcheia-whisper/src/bin/rtf.rs`) mirroring the encoder's
  `time_breakdown` (ten instrumented warm-ups, five repetitions, `client.sync()`
  at every boundary, each stage's min/median/share, the instrumented total
  marked `instrumented: true`), and the runner's breakdown operation for the
  long-form line (`crates/colcheia-whisper/scripts/run_rtf_measurement.py`). Pin
  the new reply at the writer (a committed sample under `scripts/tests/`) and at
  the reader (`test_long_form_line.py`); keep the uninstrumented `measure` reply
  and its committed sample byte-identical
  (`long_form_sample_pins_its_committed_wire_line` stays green). Add the host
  boundary test `the_instrumented_path_pins_its_boundaries`: it drives the
  instrumented composition on the host backend with a stubbed detector and
  pieces constructed without checkpoint weights, pins every boundary's count
  and order, and fails when a boundary event is dropped. Carried correction (the
  carried corrections' first entry, comment-only in `rtf.rs`): replace the
  diagnostic guard comment's third and fourth lines (`// would otherwise ride
  the line as a null the runner reads as a` / `// number. Refuse the line and
  emit the error event instead.`) with `// would otherwise ride the line as a
  null and, the runner copying` / `// each step into its record unread, into the
  record. Refuse the` / `// line and emit the error event instead.`; and replace
  the shape test's fallback comment (`// A step whose gap is not a finite number
  makes serde refuse the` / `// value; the serializer then emits the error
  event, never a` / `// truncated line.`) with `// A step whose gap is not a
  finite number is refused before` / `// serialization — the serializer would
  write a null for it — and` / `// the result is the error event, never a line
  carrying a null.`. The first two lines of the guard comment stay. No code or
  test behaviour changes. Clears the unbuilt-proof markers of the breakdown's
  "The boundaries are the composition's own" and "The boundary count and order
  are pinned on the host". Gate:
  `git grep -n -F 'transcribe_long_form_windows_observed' main -- crates/colcheia-whisper/src/long_form.rs`
  prints nothing today (exit 1), at the tip at least one line;
  `git grep -n -F 'LongFormBreakdown' main -- crates/colcheia-whisper/src/bin/rtf.rs`
  prints nothing today, at the tip at least one line;
  `git grep -n -F 'the_instrumented_path_pins_its_boundaries' main -- crates/colcheia-whisper/src/long_form.rs`
  prints nothing today, at the tip at least one line;
  `git grep -n -F 'null the runner reads as a' main -- crates/colcheia-whisper/src/bin/rtf.rs`
  prints 1 line today, with HEAD at the tip nothing (the same for
  `makes serde refuse the`);
  `cargo test -p colcheia-whisper --no-default-features long_form_sample_pins_its_committed_wire_line`
  passes at the tip.

## 2. The pre-tune tool's long-form drive — host

- [x] Add the long-form drive to `crates/colcheia-whisper/scripts/pretune.py`: it
  starts the autotune-on `whisper-rtf` in `long-form-serve` mode with the
  fixture's waveform and detector weights mounted, sends
  `{"operation":"warmup"}` (no batch), and waits for the long-form warmed reply,
  one session per committed fixture under the tool's existing bounds (5400 s
  wall cap, 10 GiB RSS abort, 6 GiB GTT-delta abort, 40 GiB host floor, 12 GiB
  cgroup), recording cache size before and after, kernels compiled, peaks and
  where the log stopped. Document the drive in the crate README's pre-tune
  section. Host only: no device run, no measurement. Clears the unbuilt-proof
  marker of the autotune requirement's "The pre-tune drives the long-form
  warm-up under its bounds". Gate:
  `git grep -n -F 'long-form-serve' main -- crates/colcheia-whisper/scripts/pretune.py`
  prints nothing today (exit 1); at the tip at least one line.

## 3. The device measurement — DEVICE

- [x] DEVICE. Waits for items 1 and 2 to land and for the device to be free (one
  container on the GPU at a time), under the design's device discipline: the
  harness's protocol, the probe inside the container, the co-tenant snapshot
  before every repetition, the quiet window, both images by digest and both
  userspace versions, the watcher inside the bracket recorded, nothing live
  touched, a run announced as it starts, a run repeated after a failure waiting
  for its own ask, a device fault stopping the lane, graph capture and replay
  nowhere. Run the breakdown on each committed voice fixture; the autotune-off
  whole line against the standard in the same session; and the autotune-on line
  for each fixture whose pre-tune completed (a fixture whose pre-tune did not
  complete is listed as not measured with the pre-tune's stop record). Append the
  dated breakdown section to `crates/colcheia-whisper/results/rtf.md` with each
  stage's min/median/share per fixture, the per-window overhead, the autotune-off
  line against the standard, and the autotune-on outcome. The instrumented total
  is reported beside the uninstrumented median; the RTF figures stay the
  uninstrumented ones. Clears the unbuilt-proof markers of the breakdown's "The
  per-window overhead is reported and the multiplication is not measured" and the
  autotune requirement's "Both pre-tune outcomes are written". Gate (the record's
  text, not a run):
  `git grep -n 'Long-form breakdown on the voice fixtures' main -- crates/colcheia-whisper/results/rtf.md`
  prints nothing today (exit 1); at the tip it prints the section heading.

## 4. The dated record section: what the breakdown found and what it orders — host

- [ ] Append to the breakdown section the analysis the amendment reads: what the
  breakdown found (the shares, largest first) and what it orders by the design's
  fix rule — the defects and levers the shares name, each with its measured cost
  and its line, and what lies beyond the stock levers with its number. This is
  the rule applied to the numbers, not the chosen fix stages (those enter by the
  amendment). Pay the owed correction to the first-attempt stop section by dated
  append: the session log holds two lines — the service's exit with code 137 and
  the wrapper's own `rc=0` marker — not one; the marker carries no cause, and the
  cause of the stop remains not recorded. Append after the existing stop section;
  never edit it. Gate:
  `git grep -n 'What the breakdown orders' main -- crates/colcheia-whisper/results/rtf.md`
  prints nothing today (exit 1), at the tip the analysis heading;
  `git grep -n -F 'rc=0' main -- crates/colcheia-whisper/results/rtf.md` prints
  nothing today, at the tip the appended correction;
  `git diff --numstat main..HEAD -- crates/colcheia-whisper/results/rtf.md` shows
  zero deletions (the record is appended, never written over).

## 5. The amendment point — host, documents-only

- [ ] Amend this change with the fix stages the breakdown orders. A
  documents-only amendment of this change, reviewed as documents and landed
  before any fix stage is cut: re-read the whole change against `main` phrase by
  phrase, and write each fix stage's files, host proof, guard, measurement and
  gate under the design's fix rule (one build package per fix, ordered by the
  breakdown's shares, largest first, cut only where the share says it can move
  the ratio; a defect named by its measured cost and its line, or a lever the
  pins carry un-ruled on this line). The amendment writes a
  `## Fix stages the breakdown orders` section in `design.md` and the fix-stage
  items in this file, between this item and the re-measure. No fix is chosen
  before its number; no conditional item. Gate:
  `git grep -n 'Fix stages the breakdown orders' main -- openspec/changes/long-form-line-performance/design.md`
  prints nothing today (exit 1); at the tip (after the amendment) it prints the
  heading.

## The quiet window's tenant in the runner — host

- [x] Build the quiet window's tenant into the runner
  (`crates/colcheia-whisper/scripts/run_rtf_measurement.py`): `agent_sandbox_names`
  reads the image of the container the runner runs in and names the containers
  of that image, an empty set when it cannot be read; `_snapshot_once` counts a
  co-tenant CPU violation only for a device-holding container that is neither
  the arm's own nor an agent sandbox, and records every sandbox's CPU under
  `agent_sandbox_cpu`; the wait, the retry and the refusal are unchanged. Prove
  it with `crates/colcheia-whisper/scripts/tests/test_quiet_window_gate.py`,
  one test per scenario of the amended requirement, and clear that
  requirement's unbuilt-proof markers. Gate:
  `git grep -n -F 'agent_sandbox_names' main -- crates/colcheia-whisper/scripts/run_rtf_measurement.py`
  prints nothing today (exit 1), at the tip at least one line;
  `git cat-file -e main:crates/colcheia-whisper/scripts/tests/test_quiet_window_gate.py`
  fails today, at the tip exits 0.

## 6. The re-measure — DEVICE

- [ ] DEVICE. Under the same device discipline as item 3, after the fix stages
  the amendment added have landed. Re-time the whole line on each committed voice
  fixture against the standard in one session. Append the dated re-measure
  section to `crates/colcheia-whisper/results/rtf.md`: per fixture the ratio and
  the seconds remaining to parity, and the list of what lies beyond the stock
  levers, each with its number (measured, or labelled arithmetic). The lane ends
  whatever the ratio is; nothing here waits for parity, queues an item from that
  list, or decides a gate's token. Clears the unbuilt-proof markers of the
  long-form-transcription speed requirement's "Parity is every ratio at or below
  1.0" and the rtf-measurement parity-remainder requirement's "The remainder is
  stated per fixture" and "The beyond-stock list carries numbers". Gate (the
  record's text, not a run):
  `git grep -n 'Long-form re-measure' main -- crates/colcheia-whisper/results/rtf.md`
  prints nothing today (exit 1); at the tip it prints the section heading.

## 7. The close-out — host

- [ ] Sweep the unbuilt-proof markers, validate, run the commit-time checks and
  archive through the CLI. Every preceding item clears its own markers; this
  item verifies none remains on any proof line, runs the store gate and the
  commit-time checks, archives the change
  (with the CLI release `scripts/openspec-validate.sh` pins, in the form `npx -y @fission-ai/openspec@RELEASE archive long-form-line-performance --yes` with RELEASE that release, its result read with `--json`),
  and re-runs the store gate on the archived store. The sweep is written with a
  character-class space so its own text does not match it. Gate:
  `git grep -n -i -E 'planned; not[ ]built' HEAD -- openspec/specs 'openspec/changes/*/specs' 'openspec/changes/archive/*/specs'`
  prints nothing (no proof line holds the marker, in any wording);
  `bash scripts/openspec-validate.sh` prints `openspec: OK`;
  `uvx --from pre-commit pre-commit run --all-files` passes;
  `git ls-tree -d --name-only HEAD openspec/changes/` prints
  `openspec/changes/archive` and nothing else (the change is archived).
