# Design: detector-cost-profiling

## 1. Context

The detector is `colcheia-voice-activity`'s streaming port of Silero VAD. The
facts this design rests on, each marked as the repository's rules require:

- The forward's stages (VERIFIED: code reading of
  `crates/colcheia-voice-activity/src/network.rs` at main `b9a99eb`,
  `forward` lines 163–206): reflect padding and the STFT convolution (feature
  extraction), the magnitude step, four ReLU convolutions (the convolutional
  stack), the recurrent cell with carried state (two LSTM layers), then the
  head — ReLU, the final convolution, sigmoid, mean over the frame axis.
- `score_recording` (VERIFIED: `crates/colcheia-voice-activity/src/streaming.rs`
  lines 206–243 at main `b9a99eb`): the recording is framed on the host,
  uploaded once as a `(frames, frame_samples)` tensor, each frame is one
  `narrow` plus one forward with the state carried on the device, and the
  probabilities are concatenated and read back once. There is no per-frame
  upload or readback in the fixed path.
- The cost being attributed (VERIFIED: `crates/colcheia-whisper/results/rtf.md`,
  "Long-form re-measure (2026-12-14)", read at main `b9a99eb`): detector
  medians 0.090064559 s over 188 frames (window cut), 0.407756445 s over 674
  frames (passage), 0.508000643 s over 777 frames (human clip); per-frame
  0.479067, 0.604980, 0.653797 ms — rising with recording length. The human
  clip's detector share is 53.2% of the candidate's wall clock; the gap to
  parity is 0.321607597 s.
- What the host cannot observe (VERIFIED: the same file, "The detector scores
  the whole recording in one upload (2026-12-13)", "Not measured (detector
  fix)"): "The host-to-device crossings inside the fixed `score_recording`:
  not host-observable on this backend, and no figure for them is written." A
  device-side API trace is exactly the instrument that observes them.
- The trace method already proved on this box (VERIFIED: the same file,
  "Decoder line with the fused LayerNorm (2026-12-08)", "The per-step upload
  count from a trace"): `rocprofv3 --hip-trace --kernel-trace -f csv -P
  <delay>:<seconds>:0` over the release binary under the crate's process-tree
  probe; the tracer added 7–8% to the traced decodes there (14–21% in the
  earlier decode-step profile), so absolute times come from untraced runs and
  the traced run supplies structure. The runtime config is found by walking up
  from the process's working directory (VERIFIED:
  `cubecl-environment/src/config/mod.rs`, `get`/`from_current_dir`, at the
  cubecl pin the rule file names), so the run's working directory must hold
  `burn.toml` or sit under the directory that does.

The question this change answers: inside the detector's span, is the per-frame
cost dispatch (many small launches, the GPU idle between them), compute (a few
kernels doing real work), or copies (bytes moving per frame)? The answer picks
the lever; nothing is built before it is recorded.

## 2. The profiling vehicle

Decision — a throwaway detector-only harness in the measurement tooling's
scratch area (spike code, never landed), consuming an export of the engine
crates at a commit named by date and subject, mounted read-only in the build
container and depended on by that container path with
`default-features = false`. The harness loads the detector exactly as the
engine does — `VOICE_ACTIVITY_BASELINE_WEIGHTS` pointing at the baseline ONNX
asset `silero_vad_v6.onnx`, sha256
`4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2` (VERIFIED:
the record's "Decoder line on the voice fixtures (2026-12-09)" and "The
golden's f16 reference is generated at the runtime dtype (2026-12-10)"
sections both name this file and digest as the candidate's detector weights).
That the long-form sessions pointed the variable at exactly this file is
ASSUMED — the re-measure section names no weights file — so the session's
first step hashes whatever the variable names, records the digest in the
profile's conditions, and stops before tracing if it differs from the
baseline asset's digest: the frame-count assertion cannot catch wrong
weights, because frames depend on the audio, not the weights. The harness
uses the same `DetectorConfig::for_file`, `Device::rocm(0)`, autotune off —
and calls
`score_recording`, the production path, unchanged, on each fixture's input
as the record's sessions used it. The window cut
(`librispeech-scarlet-letter-window`) carries a committed `waveform_f32.npy`
the sessions assert byte-for-byte (sha256
`5b03945edc7711d1630c2443d359578022d4e2e95a85af32ccef5d8eb0118592` — the
long-form re-measure's fixture conditions, and the committed file hashes to
it). The human clip (`librispeech-scarlet-letter`) and the synthesized
passage (`kokoro-pride-and-prejudice`) carry no committed waveform — the
record's fixture conditions name the passage's `committed_waveform_sha256:
null` and the human clip's missing byte assertion — so the harness decodes
each one's committed audio through the engine's frontend and records the
decoded waveform's sha256 in the profile's conditions beside the digest the
record's sessions recorded
(`9fafbf7b5b19e4b4b1737db6f1cfa39b7bc1499c9bf150b330a0f988c082fd39` human
clip, `75759610cc1db2508dd577d47db1eb7536b0a72705d4643238e30c0c8f67dca7`
passage); a mismatch stops the session before tracing. Every input is the
same `(1, N)` little-endian f32 array the long-form line reads. Before any
trace is reduced the harness asserts the probability count equals the record's
frame count — 777, 674, 188 — so the traced pass is the same computation the
record measured.

Why not the production long-form line under the tracer: its trace mixes
loader, detector, encoder and decode work, and cutting the detector's span out
of a mixed trace needs boundary markers the production path does not emit. The
detector-only harness makes the whole traced window the detector's span. The
harness is a spike: it measures and carries no change to the production path.

Two builds from the one export:

- The trace build is uninstrumented — no added syncs, so the dispatch behaviour
  the trace records is the production path's. One warm-up pass, then one
  traced pass per fixture.
- The sub-stage build inserts a device sync at each stage boundary — feature
  extraction, the convolutional stack, the recurrence, the head — and times
  each stage per pass: at least five measured passes after one warm-up, min
  and median reported (the record's precision rule). It also logs every copy
  it issues across the host–device boundary — direction, byte count, and the
  frame it belongs to — because the documented memory-copy trace output
  carries no size column (VERIFIED: the AMD ROCprofiler-SDK "Application
  tracing and profiling using rocprofv3" memory-copy fields, read
  2026-12-15); that copy log is the profile's source for bytes copied per
  frame. The syncs serialize what the production path overlaps, so the
  sub-stage medians are attribution, not the production wall clock; the trace
  is the primary evidence, and the record reconciles the two.

## 3. The trace, and what the profile yields

Primary, GPU side: `rocprofv3`, present in the pinned candidate image at
`/usr/local/bin/rocprofv3` (ASSUMED: the session's first step runs the binary
and confirms a trace before any fixture is scored; the image carries no `perf`
and no `gdb` — ASSUMED likewise, confirmed by the same step). The flags this
box's record proved: `--hip-trace --kernel-trace -f csv -P
<delay>:<seconds>:0`; the memory-copy trace is `--memory-copy-trace`
(VERIFIED: AMD ROCprofiler-SDK documentation, "rocprofv3 command-line options"
and "Application tracing and profiling using rocprofv3", read 2026-12-15 —
`--hip-trace` alone enables neither kernel nor copy tracing in rocprofv3, so
all three flags are explicit). The image's own version is confirmed by
`rocprofv3 --help` at the session's first step; where its CSV output is
deprecated (the documentation warns newer releases may omit data in CSV), the
default `rocpd` output is collected and converted with `rocpd convert`. The
run's working directory is a writable session directory holding a copy of
the exported crate's `burn.toml`, and the tracer's output directory is set
explicitly to that same directory (`-d`, VERIFIED: the AMD ROCprofiler-SDK
"rocprofv3 command-line options" page, read 2026-12-15). The config loader
walks up from the working directory, so a run started at the export root
would find no config — the committed file sits in the crate directory, a
child of the root. The crate README's documented invocation starts the
container in the crate directory, where the committed file sits; the session
directory reproduces that placement with a copy.

Per fixture the profile yields — the reduced trace for every family except
the bytes, which come from the instrumented build's copy log:

- kernel count and names (the dispatch trace's distinct kernels);
- launches per frame (kernel dispatches over the frame count);
- mean and p50 launch duration (from the dispatch timestamps);
- GPU-busy fraction over the detector's span — the union of dispatch intervals
  over the traced window, not the sum of durations;
- HIP API call counts (launches, memcopies) from the API and memory-copy
  traces, and bytes copied per frame, split by direction, from the
  instrumented build's copy log — the documented memory-copy CSV carries no
  size column (VERIFIED: the AMD ROCprofiler-SDK "Application tracing and
  profiling using rocprofv3" memory-copy fields, read 2026-12-15), so the
  trace supplies the counts and the copy log the sizes;
- the ten largest kernels by total time.

Tracer overhead: the 2026-12-08 record measured 7–8% on the decode line; the
traced pass's absolute durations carry that caveat, and the detector's
wall-clock cost stays the untraced re-measure figure. The trace supplies
structure; the untraced record supplies the clock.

Secondary, the port's own sub-stages: the instrumented build's per-stage
medians (section 2), per fixture, beside the trace's attribution.

Optional, host side: a perf flamegraph of the detector pass, only when the
host has `linux-tools-7.3.0-1007-oem` installed. The box runs kernel
`7.3.0-1007-oem` (VERIFIED: `uname -r` in the measurement sandbox, which shares
the host kernel, read 2026-12-15) and `kernel.perf_event_paranoid` is 4
(VERIFIED: `/proc/sys/kernel/perf_event_paranoid`, read 2026-12-15), so the
profiling container is started with `--cap-add PERFMON` and the host's `perf`
bind-mounted read-only. The package's presence is checked on the host at
session time (ASSUMED until checked); the item runs when the package is
present and is recorded as not run otherwise. It is never a precondition.

Optional: `gdb` in a derived image, only when a trace shows behaviour a trace
cannot explain. The trigger: a dispatch or copy pattern whose cause the
kernel, HIP and copy traces cannot identify — a sync whose caller the API
trace does not name, or a span the dispatch timeline cannot account for. The
derived image adds `gdb` to the pinned candidate image; it is a diagnosis
tool, not a measurement arm, and its session runs under the same discipline.

## 4. The decision rule, written before the data

Read per fixture, then across fixtures. The thresholds are this design's own,
fixed before any trace exists:

- **dispatch-bound**: launches per frame exceed a few (more than 4) and the
  GPU-busy fraction over the detector's span is low (under 0.5). The lever it
  implies: fewer, fused launches per step.
- **compute-bound**: the GPU-busy fraction is high (0.5 or above) and a few
  kernels dominate (the largest three hold more than half the total kernel
  time). The lever it implies: a cheaper recurrence — or the dominant kernel
  the trace names.
- **copy-bound**: bytes copied per frame grow with recording length (the
  per-frame bytes on the 777-frame clip exceed those on the 188-frame cut;
  the copy log's byte counts are exact, so no tolerance applies). The lever
  it implies: removing the per-frame copy.

A mixed picture is named as such — the conditions are reported per fixture
with their figures, and a verdict may carry more than one condition (a
dispatch-bound span with a compute-heavy recurrence, for instance). The
analysis writes the verdict and the lever options, each option with its
expected number from the profile's figures (the trace's launches and kernel
time, the copy log's bytes it would stop moving).

The lever is chosen through a decision recorded before any implementation item
runs; the decision carries the profile's figures and the option it selects,
and its outcome — the chosen lever, its date, the figures that chose it — is
written into the record section. An option beyond the stock levers — a
hand-written recurrent kernel, or scoring on the processor as the reference
does, both named as beyond the stock levers by the long-form re-measure
(VERIFIED: its "The stock levers and what lies beyond them" subsection at
main `b9a99eb`) — is queued only on a recorded go that carries the profile's
numbers. The implementation
items are placeholders the decision fills; nothing after the decision gate
runs until the decision is recorded.

## 5. Device discipline

The session runs under section 5 of the archived long-form change's design
(`openspec/changes/archive/2026-12-14-long-form-line-performance/design.md`),
read whole: one container with the GPU at a time, nothing live touched; the
quiet-window predicate and the memory watchdog as the harness runs them (the
watchdog is the measurement tooling's process-tree memory probe, run as the
container's entry point around the session — the crate README's "Running on
the GPU" names its invocation — its interval stated beside every peak);
autotune off (`--no-default-features`); co-tenant state
recorded with every number (`docker stats --no-stream` for the GPU-using
containers, `mem_info_vram_used`, `mem_info_gtt_used`, `gpu_busy_percent` from
the amdgpu sysfs directory, and the container's ROCm version); the pinned
candidate image by digest. The runner's interleaved protocol is not needed
here: one warm-up and one traced pass per fixture, the sub-stage passes under
the precision rule.

The session's blast radius is written on the item that runs it: the harness is
throwaway code driving the GPU through the same runtime the co-tenant services
use, so a fault can wedge the device and take the services down with it; the
host itself is untouched by anything the session runs (no driver-level
operation, no graph capture — capture and replay are banned on this device).
The session waits for its GO before its first device container, is announced
as it starts, and is watched to its cap.

The fault rule: a device fault ends the device phase with read-only evidence
(the kernel log, sysfs reads that do not query the hardware, container
states), the session's own processes stopped, block, report. No recovery
action — a reboot, a reset, a driver reload, a touch on another service's
container — is an agent's act. A probe that passes once does not settle a
fault's cause; nothing of the faulting path relaunches on a worker's own
inference.

Raw rocprofv3 traces and copy logs are not committed. The reduced
per-fixture JSON summaries are kept in the session's evidence directory
and committed byte-identical to the reduction outputs under
`crates/colcheia-whisper/results/detector-profile-2026-12-15/`, together
with the session metadata. On 2026-12-15, after the reduction produced
byte-identical JSON summaries, the 1.3 GB of uncommitted raw traces and
the throwaway harness were deleted to reclaim scratch space, so an
independent re-reduction from raw traces is not possible; the record's
Retained source line states this.

## 6. Risks / trade-offs

- [`rocprofv3` on this GPU may omit an activity class] → the session's first
  step is a smoke trace on one fixture; a trace that omits kernel or copy rows
  is a finding, recorded, and the attribution says what is not observable
  rather than backfilling it.
- [tracer overhead distorts durations] → structure from the trace, the clock
  from the untraced re-measure; the overhead is stated beside every traced
  duration.
- [the sub-stage syncs change the behaviour they time] → named in section 2;
  the instrumented medians are attribution, reconciled against the trace, and
  never quoted as the production wall clock.
- [the harness drifts from the production configuration] → the export at a
  named commit, the same weights, config and device, the weights digest check
  at session start, and the frame-count assertion before any reduction — the
  assertion alone cannot catch a wrong weights file, since frames depend on
  the audio, not the weights.
- [a mixed verdict] → the rule's conditions are reported per fixture with
  their figures; the decision selects among the levers the figures support,
  and an option beyond the stock levers waits for its recorded go.

## 7. Ordering

The profiling session runs under the device discipline alone; the analysis
waits on the record's examination; the implementation waits on the decision.
The task list's "Ordering and dependencies" section carries the dependencies.

## 8. Open questions

None blocking. The decision rule is written before the data; the lever
decision is the recorded gate, and the placeholders it fills are the change's
own implementation items.
