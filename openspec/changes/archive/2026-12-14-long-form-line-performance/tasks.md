# Tasks — long-form line performance

Each item is one independently verifiable stage, ending in a `Gate:` that is a
host command failing on `main` today and passing once the item is built, or the
text the record must carry for a record item; run it at your tip with `HEAD` in
`main`'s place. No number is a gate; a device run is never a gate (a device
item's gate is its record's text). Every item clears the unbuilt-proof markers
of the proofs it builds, in its own commit — the parenthesized phrase the deltas'
proof lines carry; the close-out sweeps for it. The fix stages enter by the
amendment (item 5) and are written between the amendment point and the
re-measure.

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

- [x] Append to the breakdown section the analysis the amendment reads: what the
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

- [x] Amend this change with the fix stages the breakdown orders. A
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

## The detector scores the whole recording in one upload — host and DEVICE

- [x] Fix the detector's per-frame device round trip, the breakdown's largest
  share (0.434606 s and 0.4813 of the human clip, 0.381433 s and 0.4506 of the
  passage, 0.108359 s and 0.2773 of the window cut; its bound is under 1.0 on
  every fixture — the design's amendment). Files:
  `crates/colcheia-voice-activity/src/streaming.rs`. `score_recording` keeps its
  signature and its contract (reset, one probability per padded frame, the
  trailing context left, the partial tail zero-padded); its body frames the
  whole recording on the host through a private `framed_recording` helper (row
  i is the trailing 64 context samples of frame i−1 plus its 512 new samples,
  zeros for the first context, the partial tail zero-padded), uploads the framed
  inputs as one tensor, steps the network once per frame on the device with the
  recurrent state carried on the device, accumulates the probabilities on the
  device and reads them back once. The frames are stepped, never batched: the
  rows of `VoiceActivityNetwork::forward` are parallel streams under one state,
  the recording a sequence under carried state. `score_frame` is unchanged; the
  composition and the instrument's detector span are untouched. Host proof that
  fails without it: the new test
  `the_whole_recording_framing_matches_frame_by_frame` pins the helper's rows
  against the per-frame inputs constructed from the samples (it fails on `main`,
  where the helper is absent); `context_and_state_carry_across_frames` (bitwise
  stepping equality), `a_new_recording_starts_from_zero_state`,
  `a_partial_last_frame_is_zero_padded_to_a_whole_frame` and
  `a_frame_count_follows_whole_frames_and_a_partial_tail` stay green. The
  crossing count is not host-observable on the flex backend; the body's one
  upload and one readback are the review's target and the device measurement
  shows the cost removed. Guard (the detector crate is touched): host —
  `cargo test -p colcheia-voice-activity` (the streaming tests and, with the
  weights mounted, the golden tests) and `cargo test -p colcheia-speech-windowing`
  (the windowing machine's goldens); device — the crate README's conformance
  invocation, the autotune-off build, each run alone on the GPU under the memory
  watchdog: `whisper-conform detector` (both weight files against their oracle
  dumps) and `whisper-conform long-form` on each of the three fixture sets, the
  ids, segments, texts and restored times equal to the base build's under
  `decoder_timestamped_windows.json` and `decoder_timestamped_windows_restored.json`,
  and the detector sub-test's probability arrays bitwise equal between the base
  and fixed builds (a bitwise failure is a finding that stops the stage).
  Measurement (the design's stated alternative): per fixture, the base build and
  the fixed build each against the standard in their own session via
  `scripts/run_rtf_measurement.py --line long-form --fixture <set>` with the
  baseline service `scripts/rtf_baseline.py` as they stand on `main`, the
  candidate the autotune-off release build; the record carries both sessions'
  ids, both userspace versions, the watcher inside the bracket, the before and
  after ratios against the standard and the `detector` span's median before and
  after from the breakdown pass. Append the dated record section "The detector
  scores the whole recording in one upload" to
  `crates/colcheia-whisper/results/rtf.md`. Clears the beside-the-build
  requirement's two unbuilt-proof markers ("the fix stage's dated record
  section", "the fix stage's conformance guard") in this stage's record commit.
  After the fix each fixture's ids, segments, texts and restored times equal
  what the path returned before it under its oracles.
  - Seam 1 (host): the `framed_recording` helper and its pinning test in
    `streaming.rs`.
  - Seam 2 (host): `score_recording`'s one-upload, one-readback body in
    `streaming.rs`; the identity, state and padding tests stay green. Seams 1
    and 2 touch one file, chained by branch.
  - Seam 3 (DEVICE): the conformance guard — `detector` and `long-form` on the
    three fixture sets and the bitwise probability comparison — after the host
    seams land and the device is free, under the design's device discipline.
  - Seam 4 (DEVICE): the base and fixed measurement sessions per fixture, the
    dated record section appended and the two markers cleared in the record
    commit. Follows seam 3.
  Gate:
  `git grep -n -F 'framed_recording' main -- crates/colcheia-voice-activity/src/streaming.rs`
  prints nothing today (exit 1); at the tip at least one line;
  `git grep -n -F 'the_whole_recording_framing_matches_frame_by_frame' main -- crates/colcheia-voice-activity/src/streaming.rs`
  prints nothing today; at the tip at least one line;
  `git grep -n 'The detector scores the whole recording in one upload' main -- crates/colcheia-whisper/results/rtf.md`
  prints nothing today; at the tip the section heading.

## The tokenizer is parsed once per process — host and DEVICE

- [x] Fix the per-call tokenizer rebuild, the `call_setup` stage (0.024404 s
  and 0.0270 of the human clip, 0.019247 s and 0.0227 of the passage, 0.020320 s
  and 0.0520 of the window cut; its bound stays above 1.0 but moves the ratio by
  0.039539, 0.027543 and 0.056503 — the design's amendment). Files:
  `crates/colcheia-whisper/src/decoder/tokenizer.rs` and
  `crates/colcheia-whisper/src/long_form.rs`. Add
  `WhisperTokenizer::from_config_shared`: it parses the committed JSON once per
  process and returns a shared reference, running the same vocabulary-size
  cross-check against the caller's config on every call, with the same error
  text as `from_config`; `from_config` keeps its signature and behaviour for its
  other callers. The composition's call site (`long_form.rs:696`) takes the
  shared reference; the segment builder already borrows the tokenizer. Host
  proof that fails without it: the new test
  `the_committed_tokenizer_is_parsed_once` — two calls return pointer-equal
  references, a config whose vocabulary size mismatches still errors after a
  successful call (the check is per call, not cached away), and the decode
  output equals `from_config`'s on the committed ids (it fails on `main`, where
  the constructor is absent). The composition's
  `the_instrumented_path_pins_its_boundaries` and
  `long_form_sample_pins_its_committed_wire_line` stay green. Guard (the whisper
  crate is touched; the detector and windowing crates are not): host —
  `cargo test -p colcheia-whisper --no-default-features` (the tokenizer tests
  and the composition's pins); device — the crate README's conformance
  invocation, the autotune-off build, each run alone on the GPU under the memory
  watchdog: `whisper-conform long-form` on each of the three fixture sets, the
  ids, segments, texts and restored times equal to the base build's. Measurement
  (the design's stated alternative): per fixture, the base build and the fixed
  build each against the standard in their own session via
  `scripts/run_rtf_measurement.py --line long-form --fixture <set>` with the
  baseline service `scripts/rtf_baseline.py` as they stand on `main`, the
  candidate the autotune-off release build; the record carries both sessions'
  ids, both userspace versions, the watcher inside the bracket, the before and
  after ratios against the standard and the `call_setup` span's median before
  and after from the breakdown pass. Append the dated record section "The
  tokenizer is parsed once per process" to
  `crates/colcheia-whisper/results/rtf.md`. The beside-the-build requirement's
  two markers are cleared by the detector stage's record commit; this stage
  clears no marker, none remaining, and its record section and conformance guard
  are its own proof of the same requirement. After the fix each fixture's ids,
  segments, texts and restored times equal what the path returned before it
  under its oracles.
  - Seam 1 (host): `from_config_shared` and its pinning test in `tokenizer.rs`.
  - Seam 2 (host): the composition's call site in `long_form.rs`; the boundary
    test and the sample pin stay green. Disjoint files, but seam 2 needs seam
    1's symbol, chained by branch.
  - Seam 3 (DEVICE): the conformance guard — `long-form` on the three fixture
    sets — after the host seams land and the device is free, under the design's
    device discipline.
  - Seam 4 (DEVICE): the base and fixed measurement sessions per fixture and the
    dated record section appended. Follows seam 3.
  Gate:
  `git grep -n -F 'from_config_shared' main -- crates/colcheia-whisper/src/decoder/tokenizer.rs`
  prints nothing today (exit 1); at the tip at least one line;
  `git grep -n -F 'from_config_shared' main -- crates/colcheia-whisper/src/long_form.rs`
  prints nothing today; at the tip at least one line;
  `git grep -n -F 'the_committed_tokenizer_is_parsed_once' main -- crates/colcheia-whisper/src/decoder/tokenizer.rs`
  prints nothing today; at the tip at least one line;
  `git grep -n 'The tokenizer is parsed once per process' main -- crates/colcheia-whisper/results/rtf.md`
  prints nothing today; at the tip the section heading.

## 6. The re-measure — DEVICE

- [x] DEVICE. Under the same device discipline as item 3, after the fix stages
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

- [x] Sweep the unbuilt-proof markers, validate, run the commit-time checks and
  archive through the CLI. Every preceding item clears its own markers; this
  item verifies none remains on any proof line, runs the store gate and the
  commit-time checks, archives the change
  (with the CLI release `scripts/openspec-validate.sh` pins, in the form `npx -y @fission-ai/openspec@RELEASE archive long-form-line-performance --yes` with RELEASE that release, its result read with `--json`),
  and re-runs the store gate on the archived store. The sweep is written with a
  character-class space so its own text does not match it. Gate:
  `git grep -n -i -E 'planned; not[ ]built' HEAD -- openspec/specs openspec/changes/*/specs openspec/changes/archive/*/specs`
  prints nothing (no proof line holds the marker, in any wording);
  `bash scripts/openspec-validate.sh` prints `openspec: OK`;
  `uvx --from pre-commit pre-commit run --all-files` passes;
  `git ls-tree -d --name-only HEAD openspec/changes/` prints
  `openspec/changes/archive`, and `openspec/changes/measurement-automation-to-host-tooling`
  while that change is open, and nothing else (this change is archived; the
  automation exit's host half archives after it).
