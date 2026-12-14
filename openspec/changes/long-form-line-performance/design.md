# Design — long-form line performance

Base: `main` at `f51e18c9bdc70b13045e9f435fcc29640b110817` (the long-form
close-out's archive). Every line number below is at that base, read on
2026-12-12. Every external-behaviour claim is marked VERIFIED (source named,
read at the base or at the pin) or ASSUMED (the read or run that would settle
it). No requirement or scenario block lives here; they live in the deltas.

## 1. The measured state, and why no fix is chosen yet

VERIFIED — `crates/colcheia-whisper/results/rtf.md`, "Long-form line on the
voice fixtures (2026-12-12)" (heading at :1350). Recomputed from the section's
tables on 2026-12-12:

| fixture | engine median (s) | standard median (s) | ratio (medians) | ratio (minima) |
|---|---|---|---|---|
| human clip | 0.809280 | 0.597332 | 1.3548 | 1.3458 |
| synthesized passage | 0.762565 | 0.659511 | 1.1563 | 1.1511 |
| six-second window cut | 0.355200 | 0.343210 | 1.0349 | 1.0237 |

Each ratio is the engine's time over the standard's, above 1.0 — the speed
multiple by which the line is slower. The engine generated 87 ids on the human
clip and the passage, 25 on the window cut, each in one window, stop `eos`; the
standard returned 2, 5 and 1 segments, its token count not measured (the reply
carries segments only). RTF is elapsed over the recording's audio seconds
(24.85, 21.54, 6.0): the engine's medians give 0.032567, 0.035398, 0.059200 —
all under 1.0, so the floor is met; the open condition is the ratio.

VERIFIED — the record's "Not measured (long-form line)" (:1537-1549) names the
gap: the candidate's encoder time and decoder time separately inside the
composition, the detector's device cost inside it, and the autotune-on line.
The line times the whole call (VERIFIED — `rtf.rs:1637-1650`, the `measure`
reply brackets `transcribe_long_form_windows` between two syncs). A fix chosen
before the breakdown is a guess; this change measures first.

A pointer, and only a pointer (VERIFIED — `rtf.md`, "Decoder line on the voice
fixtures (2026-12-09)", :1203-1213 and :1344-1348): the decoder line on the same
human clip measured the engine's encoder plus decoder at 0.428367 s (a later
review session 0.418756 s) against the standard's 0.510763 s (0.506703 s). The
long-form median exceeds the decoder-line median by 0.380913 s (0.390524 s
against the later session) where the standard's two lines differ by 0.086569 s.
This crosses two sessions, two engine commits and two different calls on both
sides — the decoder line decodes the committed mel without timestamps against
`Whisper.generate` with a forced prompt; the long-form line runs the detector,
the windowing, the frontend and the timestamped loop against
`WhisperModel.transcribe` with the voice-activity filter — so it is not a
measurement of any stage. It is carried to show the gap is worth breaking down,
never to size a stage.

## 2. The composition's boundaries and the instrument's placement

VERIFIED — the boundaries at the base, each named with file and line:

- Per-call setup — `long_form.rs:428-445`: the timestamped prefix, the timestamp
  range, the length bound and its check, and the tokenizer built from the
  committed JSON on every call (`WhisperTokenizer::from_config` at :445 →
  `from_json(TOKENIZER_JSON)`, `tokenizer.rs:108-118`; `TOKENIZER_JSON` is
  `include_str!` of the committed `tokenizer/tokenizer.json`, `tokenizer.rs:7`,
  2 710 337 bytes — `git cat-file -s`).
- Detector — `long_form.rs:447` (`score_recording`); one upload, one forward and
  one readback a frame (`colcheia-voice-activity/src/streaming.rs:144-158`).
- Windowing — `long_form.rs:448-454` (`speech_chunks` + `collect_window_cuts`);
  host-only: `boundary.rs`, `collector.rs`, `map.rs` carry no `Tensor`, `Device`
  or `burn` (grep count 0 each).
- Per window: cut and upload — `long_form.rs:466-471` (concatenate + the F32
  tensor upload); frontend — `long_form.rs:476-478` (`frontend.forward`, with a
  readback of the log-mel's maximum inside it, `frontend.rs:256`); encoder —
  `long_form.rs:365` (`encoder.forward(mel.clone())`); timestamped decode —
  `long_form.rs:366` (`greedy_decode_timestamped_with_length`); segment pairing
  and text — `long_form.rs:490-504`; silence map — `long_form.rs:506-514`
  (`SilenceMap::new` + `original_time`, host-only).
- The encoder and the loop are one closure today — `long_form.rs:364-368`.
- Inside the loop (VERIFIED — `generate.rs:218-279`, :425-490): the cache
  (`KVCache::new`, :238), the prefix prefill (the first `score_next` call,
  :251-263), each step's forward with its one readback (:264-276 — the blocking
  readback is the step's one device synchronization boundary, :273), and the
  host's suppression, timestamp rules and argmax between one readback and the
  next forward (:460-473).

Decision — the instrument is an additive observer seam in the library, not in
the harness. The composition's internal function and the timestamped loop's
internal function take an observer; the production entry points
(`transcribe_long_form`, `transcribe_long_form_windows`,
`greedy_decode_timestamped_with_length`) keep their signatures and pass a no-op
observer; new additive observed entry points run the same bodies with the
observer installed. The measured call stays the one public composition; the
harness re-implements none of it — it calls the library's observed entry point
and supplies the observer callback, as the encoder breakdown supplies its
callback (VERIFIED — `rtf.rs:296-301`, the callback syncs the client and records
`(Instant, event)`).

Decision — how the encoder and the loop are told apart: the observed path's
decode closure emits an encoder span around `encoder.forward` (:365) and a
decode span around the loop (:366); the composition emits the window-level spans
around them. How far inside the loop the instrument reaches: the cache
construction, the prefix prefill, each step's device work (forward + logits +
readback) and each step's host work (suppression + timestamp rules + argmax) are
separate spans. The loop already synchronizes once per step at its readback; the
instrument's boundary syncs (at every span start and end) add overhead the
production path does not have, carried by the instrumented total and reported
beside the uninstrumented median so it is visible; the RTF figures stay the
uninstrumented ones (the standing requirement "The uninstrumented timings remain
the RTF figures"). The instrumented pass adds no readback: each step keeps its
one readback, the production loop's own synchronization discipline.

Decision — the breakdown pass mirrors the encoder's (VERIFIED — `rtf.rs:226-230`
the operation, :277-387 `time_breakdown`): `client.sync()` at every boundary, ten
instrumented warm-ups and five repetitions, each stage's minimum and median with
its share of the instrumented total, the instrumented total marked
`instrumented: true`. An unexpected boundary count is an error (the encoder's
check at :365-370 is the model). The framework call the observer names is
`cubecl::client::Client::sync` — VERIFIED at the cubecl pin
`1f933c32852973c052e2eac3ae08eb62235aa725`,
`crates/cubecl-runtime/src/client.rs:2006`: `pub fn sync(&self) -> DynFut<Result<(), ServerError>>`
(a future of a `Result`, which the harness's `sync` helper block-ons,
`rtf.rs:389-391`).

Decision — the per-window overhead. Each committed fixture yields one window
(VERIFIED — the record on each). The window-independent part of the per-window
stages (the frontend pads to the sample window and the encoder runs the padded
positions whatever the window's length) is reported as the per-window overhead;
the six-second cut shows the fixed part against the near-thirty-second clip. The
multiplication across windows is not measured on any committed fixture. The
instrument does not time a constructed multi-window recording: such an input
would be the instrument's alone (never a golden, never a fixture), its decode
lengths uncontrolled and its standard comparison undefined; the multiplication
is written as not measured, and the beyond-stock batch-decoding entry carries
the measured per-window overhead with the multiplication labelled arithmetic
(overhead × (N−1) for N windows). Discarded alternative below.

Decision — the inert seam. The instrument does nothing when it is not installed:
the uninstrumented `measure` reply and its committed sample line are
byte-identical before and after. VERIFIED — the writer pin
`long_form_sample_pins_its_committed_wire_line` (`rtf.rs:2316`) asserts
`LongFormSample::json` against `scripts/tests/candidate_long_form_sample.json`;
the serve-loop tests (`rtf.rs:2391`, :2414) pin the current operations. The
instrument keeps these green and extends the loop with the `breakdown`
operation; a contract test pins the new reply (the standing requirement "Every
reply field the runner reads is pinned by a contract test").

Decision — the host proof before the first device run. One host test drives the
instrumented composition on the host backend with a stubbed detector (fixed
probabilities) and pieces constructed on the host device (the encoder and
decoder built from the committed configuration without checkpoint weights,
`WhisperEncoder::new` / `WhisperDecoder::new`; the frontend from the committed
preprocessor record), pinning every boundary's count and order for a one-window
recording with a known decode length. A mutation that drops a boundary event
fails the test. The whole instrumented path is read on paper and pinned on the
host so one device run proves the path instead of several enumerating it.

Decision — the blast radius, and the instrument is reviewed code. The
instrumented pass launches the same kernels as the production composition; the
observer adds host-side event logging and syncs, no new device allocation beyond
the event log. A fault in it is a fault in the production composition: on this
device the driver's recovery can fail and take the box's GPU contexts, the host
included. The instrument is reviewed code landed before the run, built into the
same release binary — not throwaway code on the hot path — so the run is the
production path's own risk, bounded by the cgroup and the memory watchdog. A
device fault stops the lane (the discipline below).

## 3. The pre-tune's drive and cap, both outcomes written

VERIFIED — the committed pre-tune tool drives the encoder line's `serve`
warm-up and nothing else (`pretune.py:170` starts `{BINARY} serve`, :243 sends
`{"operation":"warmup","batch":batch}`), bounded by a wall cap (5400 s default,
:65), a 10 GiB RSS abort (:67), a 6 GiB GTT-delta abort (:66) and a 40 GiB host
floor (:68), in a 12 GiB cgroup (:64).

VERIFIED — the two facts the design carries. (1) The earlier pre-tune's binding
cost was the attention autotune's candidate kernels (`rtf.md`, "Pre-tune (autotune
on)": the first attention candidate held ~16.5 minutes, 37 compiled in 90 minutes
without a decision). (2) On the current build the attention call launches the
routine directly without the tuner (`attention_direct.rs:201-243`, :351-360 —
`select(AttentionOpStrategy::Heuristic(Tile), …)` then `plan.launch`), reaching
burn's attention — and so its tune — only when a routine declines (:243,
`burn::tensor::module::attention` on the decline path, counted). So the
long-form pre-tune may not hit the attention wall at all.

ASSUMED — whether a pre-tune completes for the long-form line's shapes (the
detector's, the frontend's, the encoder's, and a decoder whose step shapes change
with the cache length). Not measured; the pre-tune run settles it.

Decision — the tool gains a long-form drive: it starts the autotune-on
`whisper-rtf` in `long-form-serve` mode with the fixture's waveform and detector
weights mounted, sends `{"operation":"warmup"}` (no batch — the long-form loop's
warm-up takes none, `rtf.rs:1526-1532`), and waits for the long-form warmed reply
(`{"event":"warmed","calls":10}`). One session per committed fixture: the
decoder's step shapes change with the cache length and each fixture's decode
reaches its own length; whether one fixture's warmed cache serves another is not
measured, so each fixture is warmed on its own. Each session is bounded by the
tool's existing caps — 5400 s wall, 10 GiB RSS abort, 6 GiB GTT-delta abort,
40 GiB host floor, 12 GiB cgroup — and records cache size before and after,
kernels compiled, peaks, co-tenant samples and where the log stopped.

Decision — both outcomes are written. A fixture whose pre-tune completed is
timed autotune on; a fixture whose pre-tune did not complete is listed as not
measured with the pre-tune's own record of where it stopped. The autotune-off
line is the measured one regardless (the standing decoder-line rule, "The
decoder line runs autotune off and records its memory peaks", is the model). The
pre-tune is a bounded, reviewed-code run under the lane's device discipline; it
is not a driver-level run, throwaway code on the hot path, or graph capture.

## 4. The fix-stage rule and the amendment point

Decision — the rule the amendment chooses by (no fix is written here). A fix
stage is one build package, cut only for:
- (a) a defect — work the composition does that the reference's path does not
  need (a device↔host round trip, a recomputation per call or per step, or a
  wait) — named by its measured cost and its line in the code; or
- (b) a lever the pins carry that is un-ruled on this line, read from source at
  the pin and named by its mechanism. The one lever of the stack not yet
  measured on this line is the crate's `autotune` feature; graph capture and
  replay are banned on this device, the fusion feature measured and lost, the
  fused attention routine landed as the direct launch.

Stages are ordered by the breakdown's shares, the largest first, and a stage is
cut only where its share says it can move the ratio. Beyond the stock levers — a
kernel written by hand, a mechanism the pins do not carry, graph capture or
replay — is not built: it is written on the list with the number that sizes it.

Each fix stage carries: its files; a host proof that fails without it; its guard
— every oracle the piece it touches names, on the device when the piece runs
there, and the detector's and the windowing machine's goldens when either crate
is touched; its measurement — the stage's base build, the fixed build and the
standard in one session so drift hits all three, or the stated alternative
carrying both sessions' ids and both userspace versions; a dated record section,
appended, with its finding on the record; and the proof markers it clears, in its
own commit. After every fix each fixture's ids, segments, texts and restored
times equal what the path returned before it under its oracles: a fix that would
change an output is not a fix.

Decision — the amendment point. The fix stages enter the change by a
documents-only amendment of this change, reviewed as documents and landed before
any fix stage is cut. The amendment re-reads the whole change against `main`
phrase by phrase and writes each fix stage's files, host proof, guard,
measurement and gate under the rule above. Why an amendment and not items written
now: an item names its files and ends in a gate that proves it, and a fix not yet
chosen has neither; a conditional item ("fix the largest stage if …") can be
ticked against nothing and reviewed as nothing; and where an open question
decides what gets built, the stage after the measurement is a documents-only
re-grounding of the change with its review, never a build cut from text written
before the answer. `tasks.md` carries the amendment as one item ending in a gate
that greps the heading the amendment writes; it carries no fix item now and no
conditional item.

## 5. The device discipline every device item carries

- The harness's own protocol: ten warm-ups per arm, five interleaved timed
  repetitions, the quiet-window predicate, the co-tenant snapshot before every
  repetition, the memory watchdog on every candidate call (the measurement
  spec's standing requirements; the long-form runner already runs them,
  VERIFIED — `run_rtf_measurement.py:1247-1281`).
- One container working on the GPU at a time; a device item waits for the host
  items it depends on to land and for the device to be free.
- The memory watchdog with its probe inside the container: the process-tree
  probe runs as the container's entry point around the run, so the tree it
  samples is the run's and its abort stops the run; a host-side probe around
  `docker run` samples the client and is never the guard. Where the host PID is
  invisible the runner's watchdog falls back to `docker stats` polling; which
  memory watcher ran inside the timed bracket is recorded,
  and a figure is compared only with figures taken under the same watcher
  (VERIFIED — the record's long-form section names the `docker stats` fallback
  and its zero peak cells, :1384-1391, :1530-1535).
- The co-tenant snapshot before every repetition: `docker stats --no-stream` for
  every GPU-holding container plus the named tenants, the amdgpu sysfs
  `mem_info_vram_used`, `mem_info_gtt_used`, `gpu_busy_percent`, the active clock
  level, the host load and `MemAvailable`, and the DRM fdinfo GTT of each
  GPU-holding container. `gpu_busy_percent` is recorded, never gated.
- The quiet window: every GPU-using container other than the arm's own at or
  below 10 % CPU and no concurrent bench or build; nothing live stopped,
  restarted or reconfigured.
- Both images by digest and both userspace versions named: the candidate's
  loader-path HIP read inside its container, the baseline's CTranslate2 /
  faster-whisper / torch / HIP versions; the two arms comparable only because
  they share one kernel driver and one GPU.
- A run is announced as it starts. A run whose fault can take the host down — a driver-level run, throwaway code on the hot path, graph capture or replay — is asked for first.
  A run repeated after a failure is a new run with its own ask. A device fault
  stops the lane for the word.
- A device fault: read-only evidence (the kernel log, sysfs reads that do not
  query the hardware, container states), stop own processes and report; the run
  does not resume on its own — no recovery attempted, and a reboot, unbind, bind,
  driver reload or reset is never attempted within the run.
- Graph capture and replay nowhere in this change.
- A stop's cause is written only from the runner's own reason line; where it
  prints none, "cause not recorded" (the record's first-attempt stop section is
  the model, VERIFIED — `rtf.md:1570-1583`).

## 6. The stage list, as the tasks cut them

1. The breakdown instrument, the runner's operation for it and the contract
   pins — host only, with the host test that pins the boundaries. Carries the
   owed comment corrections to the measurement binary (the carried corrections'
   first entry).
2. The pre-tune tool's long-form drive — host only.
3. The device measurement — DEVICE: the breakdown on each committed fixture, the
   autotune-off whole line against the standard in the same session, and the
   autotune-on line conditional on the pre-tune. It waits for items 1 and 2 to
   land and for the device to be free, under the discipline above; its gate is
   its record's text, never the run.
4. The dated record section, appended — what the breakdown found and what it
   orders by the fix rule. The first record edit pays the owed correction to the
   first-attempt stop section by dated append (the close-out review's nit: the
   session log holds the exit line and the wrapper's own `rc=0` marker, two
   lines, not one; the marker carries no cause).
5. The amendment point — a documents-only amendment of this change with the fix
   stages the breakdown orders, reviewed as documents and landed before any fix
   stage is cut. Its gate greps the heading the amendment writes.
6. The re-measure — DEVICE: the whole line on each committed fixture against the
   standard in one session; its record states what remains to parity per fixture
   (the ratio and the seconds) and lists what lies beyond the stock levers, each
   with its number. The fix stages the amendment adds are built between items 5
   and 6, each its own landing.
7. The close-out — the marker sweep, the store gate, the commit-time checks, the
   archive through the CLI. The lane ends whatever the ratio is; nothing here
   waits for parity, queues an item from the beyond-stock list, or decides a
   gate's token.

## 7. Discarded alternatives

- Fix before measure: a guess; the record's "Not measured" list is the gap.
- The instrument in the harness re-implementing the composition: breaks the one
  public composition the measured call must stay; the seam is additive library
  code instead.
- A constructed multi-window recording to measure the per-window overhead's
  multiplication: a new input the golden discipline does not cover, its decode
  lengths uncontrolled and its standard comparison undefined; the multiplication
  is written as not measured and the beyond-stock batch entry labelled arithmetic.
- One pre-tune session for all fixtures: the decoder's step shapes change with
  the cache length and whether one fixture's cache serves another is not
  measured; per-fixture sessions avoid the question.
- Graph capture and replay, the fusion feature, a hand-written kernel: banned on
  this device, measured and lost, or beyond the stock levers — listed with
  numbers, not built.
- MODIFIED blocks for the new behaviours: ADDED avoids the block-replacement and
  scenario-dropping traps; the one MODIFIED is the probe requirement whose proof
  lines must change.
- A promise of parity: it would put the close-out in debt to a number the lane
  does not control; the speed requirement states the judgment rule, not a
  promise, and the lane ends after one re-measure whatever the ratio is.

## 8. Open questions

- Whether the long-form pre-tune completes for the line's shapes — not measured;
  the bounded pre-tune run settles it (item 3), both outcomes written.
- Whether the autotune-on line moves the ratio — not measured; the conditional
  timed line settles it (item 3).
- The breakdown's shares, and which defects or levers they order — not measured;
  the device breakdown settles them (item 3) and the amendment reads them
  (item 5).
- Whether one fixture's warmed cache serves another's step shapes — not measured;
  the per-fixture pre-tune avoids relying on it.

## 9. The deltas, and why these shapes

- `long-form-transcription`: one ADDED requirement, the rule the path's speed is
  judged by. The store's three requirements carry none about time (VERIFIED —
  the spec read at the base); the serving stage's faster-than-real-time
  requirement is not pre-empted. Its scenarios are decided on the record's text,
  so it fails by an overclaim or an omitted ratio; the existing record already
  states each multiple and never claims parity, so the rule is true today and the
  re-measure's parity branch is the one unbuilt proof.
- `rtf-measurement`: five ADDED requirements (the RTF definition and same-session
  ratio; the separate instrumented breakdown; the autotune-off line and bounded
  pre-tune; the beside-the-build measurement; the parity-remainder and
  beyond-stock record) and one MODIFIED (the probe requirement's two proof lines).
  The beside-the-build rule is ADDED, not a citation of the standing same-session
  rules: those name candidate-versus-baseline in one session (the encoder's "Arms
  interleave within one session", the decoder's "The decoder line interleaves …
  in one session"), not base-build versus fixed-build versus standard, which is
  the new three-arm behaviour. The autotune-off and pre-tune behaviours share one
  requirement because they are one posture (the line is timed autotune off, and
  autotune on only after the pre-tune); the 500-character rule allows it.
- The MODIFIED carries the header character for character, the requirement text
  and every scenario title and WHEN/THEN bullet unchanged, and corrects only the
  two proof lines to name what the repository holds: the committed probe
  (`scripts/ready_probe.py`), its documented invocation (the crate README's
  ready-probe paragraph) and the probe-captured committed samples
  (`baseline_ready_decode.json`, `baseline_ready_encoder.json`) with the host
  tests that feed them to the runner's contract checks. VERIFIED — those samples
  exist under `scripts/tests/`; no committed record names the probe's result, so
  the second proof line keeps the honest "nothing pins the ordering until a
  session runs it".
- Every other requirement is byte-identical; the fold proves it (the scratch
  archive of a copy of `openspec/`, the folded main specs diffed against the
  committed ones).

## Amendment — the quiet window's tenant

2026-12-13.

**The cause.** An agent sandbox — a container running the image of the shell the
runner itself runs in — is granted the GPU's device nodes by default, and its
load is processor work, not a use of the accelerator: a sandbox reading
100–200 % CPU is compiling or building, not running kernels. The landed rule
gates on every GPU-device-holding container other than the arm's own above
10 % CPU, so on a host where other agents work it refused a session in which
every GPU-using container idled — the runner's predicate, read as the runner
computes it on every poll across an hour, never held, and the measurement could
not start.

**The decision.** The quiet window names its tenant. The gate counts a
co-tenant CPU violation only for a GPU-device-holding container that is neither
the arm's own nor an agent sandbox; an agent sandbox is recorded in every
snapshot under `agent_sandbox_cpu` and never gates; when the image of the
container the runner runs in cannot be read, no container is an agent sandbox
and the gate stands as it was. The wait (every 2 s), the retry budget (180 s)
and the refusal are unchanged, and `gpu_busy_percent` stays recorded and never
gated. The rtf-measurement delta gains a second MODIFIED block under the
standing requirement's exact header, carrying its standing scenario and two new
ones; the rule's build in the runner, with one host test per scenario, is the
item added beside the amendment point.

**The alternatives, not taken.** A configured list of sandbox names: a list
that goes stale as containers come and go. A probe of whether a process inside
each holder has the device open: a call into every holder at every snapshot,
and a probe that hangs or is refused must count as use, so the gate would
inherit the probe's failure modes. The landed rule itself: unrunnable where
agents hold the device by default.

**The consequence left open.** A sandbox that runs GPU work directly is
recorded — its DRM memory under `device_gtt_by_container`, its CPU under
`docker_stats` — and is not gated. The record carries it; nothing refuses a
session for it.

## Amendment — Fix stages the breakdown orders

2026-12-13.

**The cause.** The breakdown is measured and on the record:
`crates/colcheia-whisper/results/rtf.md`, "Long-form breakdown on the voice
fixtures (2026-12-13)" (the three fixture sections, run ids
`run-1797140855-7603`, `run-1797141072-36318`, `run-1797141337-69293`) and
"What the breakdown orders (2026-12-13)" (the fix rule applied to the record's
own numbers). Section 4's rule now has shares to choose by, and item 5 orders
this amendment. Every figure below is the record's own or arithmetic on it,
labelled where it is arithmetic; every engine line cited is opened at `main`
`fdc04d6`, whose code is the record's build commit `f0a3ad4`'s unchanged (the
diff between them is documents only — no source line moves). The reference's
lines are the record's own citations, named where they are used.

**The decision.** Two fix stages are cut, in the breakdown's share order,
largest first; both are defects under (a) — work the composition does that the
reference's path does not need. The autotune lever is measured, not un-ruled,
on this line, and its adoption is the repository owner's question, written
below. Nothing beyond the stock levers is built; the record's beyond-stock
list stands with its numbers.

The bound a stage's share puts on the ratio is the engine's uninstrumented
median less the stage's instrumented median, over the standard's median — the
ratio the fixture would carry if the stage's whole measured cost vanished. It
is an upper bound: a fixed stage still does its work, and the residual is
measured, never promised. Arithmetic on the record's tables (the engine and
standard medians from each fixture's Times table, the stage medians from its
breakdown table):

| fixture | detector bound | call_setup bound |
|---|---|---|
| human clip | (0.886504994 − 0.434606) / 0.617206693 = 0.732168 | (0.886504994 − 0.024404) / 0.617206693 = 1.396778 |
| synthesized passage | (0.850501237 − 0.381433) / 0.698810793 = 0.671238 | (0.850501237 − 0.019247) / 0.698810793 = 1.189527 |
| six-second window cut | (0.388153987 − 0.108359) / 0.359627596 = 0.778013 | (0.388153987 − 0.020320) / 0.359627596 = 1.022819 |

- The detector's per-frame device round trip (0.434606 s and 0.4813 of the
  human clip, 0.381433 s and 0.4506 of the passage, 0.108359 s and 0.2773 of
  the window cut) is cut: its bound is under 1.0 on every fixture, so removing
  its cost alone could bring every fixture to parity.
- The per-call tokenizer rebuild (the `call_setup` stage: 0.024404 s and
  0.0270, 0.019247 s and 0.0227, 0.020320 s and 0.0520) is cut: its bound stays
  above 1.0 on every fixture — it cannot reach parity alone — but it moves the
  ratio by 0.039539, 0.027543 and 0.056503 (arithmetic: the stage's median over
  the standard's median), and the rule cuts where the share moves the ratio,
  not where it reaches parity.

Not cut, each with its number and reason: the encoder (0.166589 / 0.171233 /
0.170649 s) and the decode step's device span (0.228915 / 0.229411 / 0.068456 s)
are not defects — each does the work the reference's path also does, an encoder
pass a window and a forward a token — and their numbers size the beyond-stock
list. The decode step's host span (0.024441 / 0.023480 / 0.007043 s) is the
reference's own host work (the suppression lists, the timestamp rules, the
argmax over the read-back logits); moving it on device is a mechanism the pins
do not carry, on the beyond-stock list. The frontend (0.009143 / 0.009202 /
0.009089 s) and the window-level host stages (`window_audio`, `segments`,
`silence_map`, `windowing`, each at most 0.000223 s) are the reference's
equivalent work — the mel computation, the chunking, the segment pairing, the
time restoration — not defects. The beyond-stock list stands as the record
carries it: a hand-written kernel sized by the decode step's device share; an
on-device logits filter and selection sized by its host share; graph capture
and replay, banned on this device, no figure on this line measured; batch
decoding across windows sized by (W − 1) × 0.179738 s (labelled arithmetic on
the measured per-window overhead, the multiplication itself not measured).

**The first stage — the detector scores the whole recording in one upload.**
The defect: `score_recording` scores the recording one frame at a time
(`crates/colcheia-voice-activity/src/streaming.rs:183-186`), and each
`score_frame` (:135) uploads a 64-context-sample plus 512-new-sample input
(:147-150), runs the forward (:151) and reads one probability back through a
blocking readback (:152-158), at the framing's 64 + 512 samples
(`crates/colcheia-voice-activity/src/framing.rs:168-171`). The record's
arithmetic: 777, 674 and 188 frames over the three fixtures, 0.56, 0.57 and
0.58 ms a frame. The reference's path does not make that round trip: it hands
the padded audio to the model once and scores the frames in batched session
calls on the CPU execution provider (the record cites
`faster_whisper/vad.py:89`, :295, :312, :339-345).

The fix: `score_recording` keeps its signature and its contract (reset, one
probability per padded frame, the trailing context left, the partial tail
zero-padded) and its body frames the whole recording on the host — the context
of frame i is the trailing 64 new samples of frame i−1, zeros for the first,
all known from the recording before any forward — uploads the framed inputs as
one tensor, steps the network once per frame on the device with the recurrent
state carried on the device, accumulates the probabilities on the device and
reads them back once. `score_frame` stays the per-frame streaming entry,
unchanged. The recurrence is stepped, never batched: the rows of
`VoiceActivityNetwork::forward` are parallel streams under one state
(`crates/colcheia-voice-activity/src/network.rs:148-152`), while the recording
is a sequence under carried state — the detector's own test pins that the
second frame's probability depends on the first frame's state
(`streaming.rs:271-291`). Each step keeps the same one-row input shape
`score_frame` uploads, so the probabilities are bitwise identical and bitwise
identity is a valid oracle (the same-shape rule the stack's pitfalls carry).
The composition is untouched: its scoring closure already calls
`score_recording` (`crates/colcheia-whisper/src/long_form.rs:564`), and the
instrument's detector span stays one span around it.

**The second stage — the tokenizer is parsed once per process.** The defect:
every transcription call parses the committed tokenizer —
`WhisperTokenizer::from_config` inside the composition
(`crates/colcheia-whisper/src/long_form.rs:696`) runs `from_json` on the
2 710 337-byte committed JSON
(`crates/colcheia-whisper/src/decoder/tokenizer.rs:108` → :17 and :19, the
`include_str!` at :7) into the id table and the special-token set on every
call; the `call_setup` stage's remaining work is the prefix and the length
bound (`long_form.rs:679-695`). The reference does not re-read a vocabulary per
call: it loads the tokenizer once with the model and a call wraps the loaded
object (the record cites `faster_whisper/transcribe.py:702-706`, :507).

The fix: a borrowing constructor `WhisperTokenizer::from_config_shared`
parses the committed JSON once per process and returns a shared reference,
running the same vocabulary-size cross-check against the caller's config on
every call (the check is config-dependent and cheap; the parse is not).
`from_config` keeps its signature and behaviour for its other callers. The
composition's call site (`long_form.rs:696`) takes the shared reference; the
segment builder already borrows the tokenizer (`long_form.rs:757`). The
tokenizer's contents are the same parse, so the segment texts are unchanged.

**The measurement form both stages carry.** The rule's stated alternative:
the stage's base build and its fixed build are each timed against the standard
in their own session per fixture, and the record carries both sessions' ids
and both userspace versions. The runner as landed is two-arm — one candidate
service beside the baseline (`main_long_form` in
`crates/colcheia-whisper/scripts/run_rtf_measurement.py`); a three-arm session
would extend the measurement automation that the change archiving after this
one moves out of the repository, so the stages keep it untouched and name the
runner and the baseline service script
(`crates/colcheia-whisper/scripts/rtf_baseline.py`) as they stand on `main`.
The candidate is the autotune-off release build the measurement spec requires;
the crate README's long-form section is the invocation's source of truth. When
the remaining measurement stages resume after the move has landed, they drive
the automation from its new home as the crate README then documents, and their
record cites the invocation it ran. Each stage's fixed build runs the breakdown
pass too, so its own span — `detector`
for the first stage, `call_setup` for the second — is reported beside the base
build's, and the record states the before and after ratios against the
standard per fixture. The base build is the commit the stage cuts from; the
fixed build is the stage's tip.

**The markers, and their order.** The beside-the-build requirement's two
unbuilt proofs — "the fix stage's dated record section" and "the fix stage's
conformance guard" — are settled by a fix stage's device record and guard, not
by its host seams. The first stage (the detector, the larger share) clears
both markers in its own record commit; the second stage extends the same
proofs to its own fix and clears no marker, none remaining. Each stage's record
section and conformance guard are its own proof of the standing requirement.
After every fix each fixture's ids, segments, texts and restored times equal
what the path returned before it under its oracles: a fix that would change an
output is not a fix. The first stage additionally demands the detector
oracle's probability arrays bitwise equal between its base and fixed builds
(the same-shape forwards make bitwise the valid oracle); a bitwise failure is
a finding that stops the stage, never a tolerance to widen.

**The autotune lever — an open question for the repository owner.** The one
lever section 4 names is now measured on this line: the autotune-on sessions
moved the median ratio from 1.436318 to 1.348612 on the human clip, from
1.217069 to 1.144630 on the passage and from 1.079322 to 0.996942 on the window
cut — 0.087706, 0.072439 and 0.082380 less, 6.1, 6.0 and 7.6 % of the
autotune-off ratio (the record's arithmetic). The window cut's median ratio
falls below 1.0; the other two stay above. It is therefore measured, not
un-ruled, and (b) names no fix stage from it. Whether to adopt autotune on as
the long-form line's posture is the repository owner's to decide, not this
change's: it would alter the measured build the measurement spec requires
(every timed repetition runs autotune off, the path every conformance number
uses) and what a user of the engine gets as the validated default path. The
question, with its numbers: keep the measured autotune-off posture, or adopt
autotune on for the long-form line with its bounded pre-tune (88.0, 55.3 and
14.4 s a fixture, on the record)? What is not measured and would have to be
settled before an adoption: the autotune-on line's numerics (it was timed,
never judged against the reference; no token identity is claimed), and the
pre-tunes' kernel selection in a quiet window (all three ran `quiet: false`,
and the difference from a quiet-window selection is not measured). The fix
stages proceed on the autotune-off build whatever the answer; an adoption would
be its own change restating the measurement requirement, never a fix stage cut
from this amendment.

**The alternatives, not taken.** Batching the detector's frames as parallel
rows through the network: the rows share one state, so every frame after the
first would be scored from the wrong state and the probabilities would change
— a fix that changes an output is not a fix. A three-arm runner session: it
edits the measurement automation the next change moves out of the repository;
the stated alternative carries both sessions' ids and both userspace versions
instead. Cutting the tokenizer stage only where its bound reaches parity: the
rule cuts where the share moves the ratio, and its bound moves the ratio on
every fixture. Ruling the autotune lever into a stage: it is measured, and its
adoption alters the default posture, which is the owner's. A per-call clone of
a cached tokenizer instead of a borrow: the reference wraps a loaded object,
and a borrow removes the per-call work rather than cheapening it.

**The consequence left open.** The detector's residual cost after the fix —
the N on-device forwards remain — is measured by the stage's breakdown pass,
not promised here. The multiplication of the per-window overhead across
windows stays not measured, as the record carries it. The autotune adoption
question stays open until the owner answers it; nothing in this amendment
decides it.
