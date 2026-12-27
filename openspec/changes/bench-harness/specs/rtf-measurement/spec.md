# rtf-measurement delta: bench-harness

## REMOVED Requirements

### Requirement: The timing protocol is ten warm-ups, five timed repetitions, min and median

**Reason:** The hand-written warm-up and repetition counts and the hand-written
min/median reduction are replaced by the benchmark harness's warm-up, sample
count and distribution statistics. The requirement is restated under a new
name because its header fixes counts and a statistic the harness changes.

## ADDED Requirements

### Requirement: The timing protocol is the benchmark harness's warm-up, samples and statistics

The timing harness SHALL run a warm-up phase and collect at least ten timed
repetitions within a bounded measurement time, and SHALL report the harness's
distribution statistics. Each timed region SHALL be bracketed by device
synchronization. The record SHALL carry the minimum and the median from the
harness's samples.

Proved by: the bench target's custom measurement loop and the record's harness
section (crates/colcheia-whisper/benches/rtf.rs) (planned; not built).

#### Scenario: Warm-up then a bounded sample

- **WHEN** the timing harness measures a line
- **THEN** it runs the harness's warm-up phase before the timed repetitions, collects a sample of at least ten timed repetitions, and bounds the session by the harness's configured measurement time

#### Scenario: The timed region is bracketed by device synchronization

- **WHEN** the timing harness times one repetition
- **THEN** a device synchronization drains prior work before the clock starts, and a device synchronization completes the forward before the clock stops, so the figure is the device's elapsed time and not the host's enqueue time

#### Scenario: The distribution statistics are reported

- **WHEN** the timing harness finishes a sample
- **THEN** it reports the median, the median absolute deviation, the outlier classification and a bootstrap confidence interval, and the record carries the minimum and the median from the harness's samples beside those statistics

### Requirement: Timing runs under a pinned benchmark harness

Timing SHALL be measured by a benchmark harness pinned at an exact version and
run under `cargo bench` from a bench target, not by a one-off timing binary.
The harness SHALL be a stable-Rust harness whose custom measurement facility
allows a per-repetition loop with host-side hooks between repetitions. The
harness SHALL name no backend.

Proved by: the dev-dependency pin and the bench target
(crates/colcheia-whisper/Cargo.toml, crates/colcheia-whisper/benches/rtf.rs)
(planned; not built).

#### Scenario: The bench target runs under cargo bench

- **WHEN** a timing line is measured
- **THEN** it runs as a bench target under `cargo bench` with the harness's flags, and the harness is the pinned stable-Rust harness the design selects

#### Scenario: The one-off timing binary is gone

- **WHEN** every line the one-off timing binary timed is on the harness
- **THEN** the one-off timing binary is removed from the crate, and the correctness binary remains

#### Scenario: The harness names no backend

- **WHEN** the bench target is read
- **THEN** it names no backend and matches on no runtime; it reads the shared backend-selector variable and measures the runtime that variable selects

### Requirement: A measured figure is validated against a saved baseline

The timing harness SHALL compare a measured figure against a saved baseline
through the harness's baseline facility with a stated threshold, and SHALL
report the estimated change with a confidence interval and a verdict. The
record SHALL paste its figures from the harness's output file, cited as the
committed summary.

Proved by: the bench target's baseline comparison
(crates/colcheia-whisper/benches/rtf.rs) (planned; not built).

#### Scenario: A baseline is saved and compared

- **WHEN** a validation run measures a line against a saved baseline
- **THEN** the harness compares the two samples, reports the estimated change with a confidence interval, and states whether the change is a regression, an improvement, or within the stated threshold

#### Scenario: A change inside the threshold is noise

- **WHEN** the estimated change between a run and its saved baseline is inside the harness's configured noise threshold
- **THEN** the harness reports the change as noise rather than a regression

#### Scenario: The record pastes figures from the harness output file

- **WHEN** the record states a harness figure
- **THEN** it cites the harness's output file copied into the evidence directory as the committed summary, and the figure is pasted from that file, not typed

### Requirement: Harness figures are re-baselined and marked by method

A harness figure SHALL NOT be compared with a hand-written figure. A baseline
and its candidate SHALL be measured in one session on the harness on the same
GPU. The record SHALL mark the method beside every harness figure, and SHALL
re-baseline its current lines on the harness in one session before retiring the
hand-written figures.

Proved by: the record's re-baseline session and method markers
(crates/colcheia-whisper/results/rtf.md) (planned; not built).

#### Scenario: A baseline and its candidate share one harness session

- **WHEN** a ratio is reported from the harness
- **THEN** the baseline and the candidate were measured in one session on the harness on the same GPU, and the ratio is not formed across a harness figure and a hand-written figure

#### Scenario: The method is marked beside every harness figure

- **WHEN** the record states a figure measured on the harness
- **THEN** it marks the method beside the figure, naming the harness and version and the `cargo bench` invocation, so a reader can tell it from a hand-written figure

### Requirement: The benchmark backend is one environment variable shared with the tests

The benchmark SHALL select its backend through the environment variable
`COLCHEIA_BACKEND`, the same variable the integration tests read. An unset or
empty value SHALL select the CPU runtime. A named runtime SHALL be required by
name: the benchmark SHALL NOT skip it and SHALL NOT fall back to CPU.

Proved by: the backend-selector tests over unset/empty, known-and-present, unknown name, driver-absent and device-absent (planned; not built).

#### Scenario: Unset or empty selects CPU

- **WHEN** the variable is unset or empty
- **THEN** the benchmark measures the CPU runtime, which needs no SDK and is present on every machine

#### Scenario: A known runtime that is present runs and is recorded

- **WHEN** the variable names a known runtime whose device is present
- **THEN** the benchmark runs on it and records the selected runtime beside every figure it reports

#### Scenario: A value that is not a known runtime name fails

- **WHEN** the variable's value is not a known runtime name
- **THEN** the benchmark fails with one message listing the known names, and does not run on CPU

#### Scenario: A known runtime whose driver or library cannot load fails

- **WHEN** the variable names a known runtime whose driver or library cannot be loaded
- **THEN** the benchmark fails naming the runtime and what to install or which path variable to set, and does not fall back to CPU

#### Scenario: A known runtime whose device is absent fails

- **WHEN** the variable names a known runtime whose driver loads but whose device is absent
- **THEN** the benchmark fails naming the runtime and the absence, and does not fall back to CPU

### Requirement: The bench build compiles the CPU, HIP and CUDA runtimes without their SDKs

The bench and test build SHALL compile the CPU, HIP and CUDA runtimes
unconditionally. Because both GPU runtimes resolve their libraries at run time,
the build SHALL need no SDK and no developer build flag; the backend-selector
variable alone SHALL select the runtime.

Proved by: the no-GPU, no-SDK container's `cargo check --tests` compiling the three runtimes (planned; not built).

#### Scenario: A no-GPU, no-SDK container compiles the three runtimes

- **WHEN** a host container with no GPU and no ROCm or CUDA installed runs `cargo check --tests`
- **THEN** the build compiles the CPU, HIP and CUDA runtimes and the check succeeds

#### Scenario: The developer flow is the command and the variable

- **WHEN** a developer on another runtime runs the tests or the bench
- **THEN** the flow is `cargo test` (or `cargo bench`) and the variable, with no `--features` step for the runtimes that load their libraries at run time, and the repository's test instructions show it

### Requirement: The timed region ends with the selected runtime's synchronization

The timed region SHALL end with the selected runtime's own synchronization,
reached through the runtime-agnostic barrier `cubecl::client::Client::sync()`.
The harness SHALL match on no runtime; the barrier SHALL dispatch to the
selected runtime's synchronize.

Proved by: the bench's timed-region sync on each compiled-in runtime and the record's per-runtime figures (planned; not built).

#### Scenario: The barrier dispatches to the selected runtime

- **WHEN** the timed region ends
- **THEN** the synchronization is the one the selected runtime requires — CUDA `cuStreamSynchronize`, HIP `hipStreamSynchronize`, the CPU thread-pool drain, wgpu's submitted-work await — named at the cubecl pin, reached through the one barrier

### Requirement: A saved baseline is compared only on the runtime it was saved on

A saved baseline SHALL be compared only against a run on the runtime it was
saved on. The baseline SHALL record the runtime it was saved on; a comparison
whose run selects a different runtime SHALL refuse with a message naming both
runtimes, and SHALL NOT report a cross-runtime ratio.

Proved by: the baseline-comparison refusal test across two runtimes (planned; not built).

#### Scenario: A cross-runtime comparison is refused

- **WHEN** a run selects a runtime different from the one the baseline was saved on
- **THEN** the comparison refuses with a message naming both runtimes and reports no ratio

### Requirement: The runner passes the backend selector into the container

The measurement runner SHALL pass `COLCHEIA_BACKEND` into the container so the
bench selects the runtime the session intends, and SHALL record the selected
runtime in the session summary beside the co-tenant state.

Proved by: the runner's container invocation and session summary recording the selected runtime (planned; not built).

#### Scenario: The runner passes the variable and records it

- **WHEN** the runner drives the bench inside the container
- **THEN** it passes `COLCHEIA_BACKEND` into the container and records the selected runtime in the session summary

## MODIFIED Requirements
### Requirement: Raw evidence is kept apart from the measured record

The runner SHALL write each run's raw per-rep evidence to its own
run-id-named file under `crates/colcheia-whisper/results/raw/rtf-host/`, never
appending across runs, beside its timing summaries; the directory is
git-ignored and never committed. The harness's summaries go under
`results/raw/rtf/<run-id>/`. The measured record SHALL be markdown at
`crates/colcheia-whisper/results/rtf.md` carrying min and median, every
repetition, both arms' versions, the build profile and the co-tenant ranges.

#### Scenario: The raw directory is ignored and the record is committed
- **WHEN** the runner finishes
- **THEN** the raw files exist under `results/raw/rtf-host/` and the crate's
  `.gitignore` excludes `results/raw/`, while `results/rtf.md` is tracked
- Proved by: `RAW = CRATE / "results" / "raw" / "rtf-host"` in the interleaved measurement runner
  (the measurement host's own tooling), `crates/colcheia-whisper/.gitignore`, and
  `crates/colcheia-whisper/results/rtf.md`

#### Scenario: Each run's raw file is its own
- **WHEN** two runs execute in one tree
- **THEN** each writes its own run-id-named file holding only its own records, nothing is appended across runs, and a reused run id refuses rather than appends
- Proved by: the host test driving two run starts and the append path in one tree; the crate's `.gitignore` unchanged

#### Scenario: Each call's result carries its recorded memory peaks
- **WHEN** a candidate call completes
- **THEN** its result carries `watchdog_peak` with the RSS and GTT-delta peaks the call recorded
- Proved by: `Service.call` and `_watch_memory` (the interleaved measurement runner in the measurement host's own tooling); the batch-16
  run's 0.467 GB per-rep RSS peak in `crates/colcheia-whisper/results/rtf.md`,
  "Peaks"

#### Scenario: The harness output file is the committed summary

- **WHEN** a harness figure is recorded
- **THEN** the harness's output file is copied into the evidence directory and cited as the committed summary, and the record's figures are pasted from it

### Requirement: The breakdown is a separate instrumented pass

The harness SHALL measure the breakdown in its own pass with `client.sync()`
at every observer boundary, ten instrumented warm-ups and five repetitions,
reporting the instrumented total beside the stem plus positional embedding,
the block loop, the final LayerNorm, each of `config.encoder_layers` blocks
with the slowest by median, the block-loop sync overhead and one observed
block's attention and MLP split. The instrumented total SHALL be marked
`instrumented: true`.

#### Scenario: The breakdown reports stages, blocks and one block's split
- **WHEN** `breakdown` runs at batch 1 with the unfold + GEMM stem
- **THEN** the instrumented total is 0.348891 s median against the
  uninstrumented 0.326819 s (6.8 % sync overhead); stem plus positional
  0.011649 s (3.34 %), block loop 0.336018 s (96.31 %), final norm 0.000380 s
  (0.11 %); block 0 attention 81.4 % and MLP 18.6 % of the sampled block
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Breakdown", and the
  unit test `breakdown_records_the_instrumented_full_forward_separately`

#### Scenario: An unexpected boundary count is an error
- **WHEN** an instrumented repetition yields other than three stage spans,
  two branch spans and 32 non-zero block spans with block 0 first
- **THEN** the harness returns an error instead of a breakdown
- Proved by: the checks in `time_breakdown`
  (`crates/colcheia-whisper/benches/rtf.rs`) (planned; not built)

### Requirement: Decoder-line RTF is the encoder plus decoder wall clock over the 30-second window

The decoder line MUST report `RTF = (encoder_time + decoder_time) / 30.0`,
where the encoder time is the full encoder forward and the decoder time the
production greedy loop's wall clock, each bracketed by a device sync inside
one rep, on the committed golden mel at batch 1 with the production prefix and
`max_length` from `config.max_length` (generation config).

#### Scenario: End-to-end RTF
- **WHEN** the interleaved decoder-line session runs its five timed reps per arm
- **THEN** the candidate's end-to-end median is 5.993635 s (min 5.822075), RTF 0.199788, over the fixture's 444 generated tokens
- Proved by: the interleaved measurement runner's `--line decode` drive (the measurement host's own tooling) of the timing harness decoder line (record: `crates/colcheia-whisper/results/rtf.md`, "Decoder line (greedy, autotune off)")

### Requirement: The encoder and decoder are timed apart inside one rep

Each candidate rep MUST time the encoder forward and the decode loop
separately between sync brackets and report both, the generated token count,
the per-step mean (decoder time over generated tokens) and tokens per second;
the encoder re-measure MUST be compared with the encoder line's recorded median
from the same build and binary.

#### Scenario: Breakdown
- **WHEN** the five candidate reps are summarized
- **THEN** the encoder median is 0.342473 s (min 0.336733; 1.048× the encoder line's 0.326819 s), the decoder median 5.655289 s (min 5.455924) over 444 generated tokens, the per-step mean 12.737 ms and the rate 78.51 tokens per second; the decoder is 94.4 % and the encoder 5.7 % of the end-to-end median
- Proved by: the timing harness decoder line's sample JSON (`encoder_seconds`, `decoder_seconds`, `per_step_seconds`, `tokens_per_second`); record: `results/rtf.md`, "Breakdown"

### Requirement: Kernel launches per step are counted through the runtime's execution observer outside the timed reps

Launch counts MUST come from one production decode observed through
`burn::cubecl::logging` (`ExecutionKind::Kernel`) after the warm-up and outside
the timed reps, reported as total dispatches over the prefix-prefill plus
generated forwards and as the per-forward mean; the per-launch cost MUST be
labelled arithmetic (step time over launch count), never a timed figure, and
the debug log MUST NOT be the source because it sets compilation and autotune
levels only.

#### Scenario: Launch accounting
- **WHEN** one production decode runs with the observer installed
- **THEN** 447 forwards (3 prefix-prefill plus 444 generated) issue 169 877 kernel dispatches, 380.0 per forward, and the 12.737 ms step is 33.5 µs per launch (arithmetic); by op family: elemwise binary 54 538; cast 23 244; matmul 21 908; reduce 18 774; elemwise-scalar 14 751; unary-float 11 175; comparison 8 940; mask-fill 8 940; slice-assign 3 576; copy 3 576; select 447; fill 8
- Proved by: the timing harness decoder line's launch-count mode or the runner's `launchcount` operation (record: `results/rtf.md`, "Launch accounting")

### Requirement: Every measurement summary names its build and attention path and carries the decline count

Every timing-harness summary and every `whisper-conform` sub-test summary SHALL
name its build and its attention path — the direct launch or the fallback —
and carry the process-wide decline count read from the attention module. Each
timed repetition SHALL carry its own decline count, the difference of the
process-wide count across the repetition.

#### Scenario: The timing summary carries the path and the count
- **WHEN** the timing harness completes on the direct-launch build
- **THEN** `summary.json` carries `candidate_build`, the attention path and the decline count
- Proved by: `Summary::json` (`crates/colcheia-whisper/benches/rtf.rs`) and its unit tests (planned; not built)

#### Scenario: The conformance summary carries the count
- **WHEN** a `whisper-conform` sub-test writes its summary
- **THEN** the JSON carries the decline count read at summary time
- Proved by: the sub-test summaries (`crates/colcheia-whisper/src/bin/conform.rs`, planned)

#### Scenario: Each repetition carries its own count
- **WHEN** a timed repetition runs
- **THEN** its sample records the difference of the process-wide decline count across the repetition
- Proved by: the decode sample JSON (`crates/colcheia-whisper/benches/rtf.rs`) (planned; not built)

### Requirement: The direct-launch record carries zero-decline repetitions and the routine's launch count

The routine's timing figures SHALL come only from repetitions whose recorded
decline count is zero; a repetition with a decline SHALL be recorded with its
count and excluded from those figures. The launch accounting SHALL record the
routine's dispatch count per forward beside the fallback's, through the
execution observer outside the timed reps.

#### Scenario: Zero declines in every timed repetition
- **WHEN** the direct-launch session runs its five timed repetitions per arm
- **THEN** each repetition's recorded decline count is zero and the record states it
- Proved by: `crates/colcheia-whisper/results/rtf.md`, the direct-launch section (planned)

#### Scenario: A repetition with a decline is not a routine figure
- **WHEN** a timed repetition records a nonzero decline count
- **THEN** its time is recorded with the count and excluded from the routine's min and median
- Proved by: the runner's summary logic (planned); nothing pins the branch until a run exercises it

#### Scenario: The routine's launch count
- **WHEN** one production decode runs with the execution observer installed on the direct-launch build, after the warm-up and outside the timed reps
- **THEN** the record carries the total dispatches and the per-forward mean beside the fallback's 169 877 and 380.0, the per-launch cost labelled arithmetic
- Proved by: the timing harness decoder line's launch-count mode (record: `crates/colcheia-whisper/results/rtf.md`) (planned; not built)

### Requirement: Every summary names the LayerNorm path and carries its decline count

Every timing-harness summary and every `whisper-conform` sub-test summary SHALL name
the LayerNorm path — the engine kernel or the composed fallback — and carry the
process-wide LayerNorm decline count beside the attention decline count. Each timed
repetition SHALL carry its own LayerNorm decline count, the difference of the
process-wide count across the repetition.

#### Scenario: The timing summary carries the path and the count
- **WHEN** the timing harness completes on the fused-kernel build
- **THEN** `summary.json` carries the LayerNorm path and the LayerNorm decline count beside the attention path and count
- Proved by: `Summary::json` (`crates/colcheia-whisper/benches/rtf.rs`) and its unit tests (planned; not built)

#### Scenario: The conformance summary carries the count
- **WHEN** a `whisper-conform` sub-test writes its summary
- **THEN** the JSON carries the LayerNorm decline count read at summary time
- Proved by: the sub-test summaries (`crates/colcheia-whisper/src/bin/conform.rs`, planned)

#### Scenario: Each repetition carries its own count
- **WHEN** a timed repetition runs
- **THEN** its sample records the difference of the process-wide LayerNorm decline count across the repetition
- Proved by: the decode sample JSON (`crates/colcheia-whisper/benches/rtf.rs`) (planned; not built)

### Requirement: The fewer-launch record carries the step's launch and upload counts and zero-decline repetitions

The record SHALL carry the per-step kernel-launch count through the runtime's
execution observer and the host-to-device upload count through a trace, outside the
timed reps, beside the landed 288 launches and 35 uploads. The kernel's timing figures
SHALL come only from repetitions whose LayerNorm and attention decline counts are zero;
a repetition with a decline SHALL be recorded with its count and excluded from those
figures.

#### Scenario: Launch and upload accounting
- **WHEN** one production decode runs with the execution observer and a trace, after the warm-up and outside the timed reps
- **THEN** the record carries the new per-forward launch count and the per-step upload count beside the landed 288 and 35, the per-launch cost labelled arithmetic
- Proved by: the timing harness decoder line's launch-count mode and the trace (record: `crates/colcheia-whisper/results/rtf.md`) (planned; not built)

#### Scenario: Zero declines in every timed repetition
- **WHEN** the session runs its five timed repetitions per arm
- **THEN** each repetition's recorded LayerNorm and attention decline counts are zero and the record states it
- Proved by: the record's fewer-launch section (planned)

#### Scenario: A repetition with a decline is not a kernel figure
- **WHEN** a timed repetition records a nonzero decline count
- **THEN** its time is recorded with the count and excluded from the kernel's min and median
- Proved by: the runner's summary logic (planned); nothing pins the branch until a run exercises it

### Requirement: The decoder line records each arm's token ids per repetition

The decoder line's raw SHALL record, per repetition and per arm, the generated
token ids after the forced prefix, their count, the last token id and the stop
reason (end token or length cap). The candidate's ids come from its decode
sample; the baseline's from its returned sequence, which carries the post-prefix
generated ids only.

#### Scenario: The raw carries the ids, not only the count
- **WHEN** a decoder-line repetition completes on either arm
- **THEN** its raw timing record carries `token_ids` (the post-prefix generated
  ids), `generated`, `last_token_id` and `stop`, beside the elapsed time
- Proved by: the baseline sample in the CTranslate2 baseline service script (`serve_decode`),
  the decode sample in `benches/rtf.rs`, and the timing records in
  the interleaved measurement runner (`main_decode`), the service scripts in the measurement host's own tooling; a host test there pins the field set (planned; not built)

#### Scenario: The baseline's returned sequence is the post-prefix generated ids
- **WHEN** the baseline's `sequences_ids[0]` is recorded
- **THEN** the raw carries it verbatim and the runner takes it as the post-prefix
  generated ids — nothing is stripped — and asserts the pinned layout: a sequence
  that begins with the prompt, or with the start token alone, is a different
  layout, and the runner refuses the session and names the first eight ids. The
  end token is already excluded by the library (`include_eos_in_hypotheses=false`,
  CTranslate2 v4.8.2 `src/models/whisper.cc:309`)
- Proved by: the layout assertion (`assert_baseline_layout`) and its host test in
  the interleaved measurement runner (the measurement host's own tooling); the layout observed on the synthetic fixture
  (the returned sequence carried the generated ids only, neither the prompt nor
  the start token leading it) before the identity function is written

### Requirement: The decoder line reads its fixture as an argument both arms consume

The runner SHALL take the fixture as an argument and pass the same mel path to
both arms; the conformance binary SHALL read the same fixture set from its
golden-directory variable. The default fixture SHALL remain the synthetic set at
the golden root.

#### Scenario: One mel feeds both arms
- **WHEN** the runner is given a voice fixture
- **THEN** it sets the candidate's and the baseline's mel input to that fixture's
  `mel_input_f16.npy` (the same path through `WHISPER_GOLDEN_INPUT`), and the
  conformance binary reads the same set through `COLCHEIA_GOLDEN_DIR`
- Proved by: the `--fixture` argument in the interleaved measurement runner
  (`container_command`, the measurement host's own tooling), `golden_path` in `benches/rtf.rs` and `golden_dir` in
  `src/bin/conform.rs`; a host test there pins the resolved path for each fixture (planned; not built)

#### Scenario: The default is unchanged
- **WHEN** no fixture argument is given
- **THEN** both arms read the synthetic `golden/mel_input_f16.npy` and every
  existing encoder-line and decoder-line behaviour is unchanged
- Proved by: the default branch of the fixture resolution and its host test

### Requirement: The decoder line records token identity between the arms

The record SHALL state identity, common leading count, first difference/ids
(null for a proper prefix), and each stop. Compare `transcription_ids`: candidate
post-prefix `token_ids` without trailing EOS when present; baseline aligned ids omit
EOS (VERIFIED: candidate `benches/rtf.rs`; CTranslate2 v4.8.2
`src/models/whisper.cc:309`). For proper prefixes, common length is
`identical_leading`, `first_difference` null, `identical` false. Cap stop SHALL not
imply disagreement.
#### Scenario: The end-token tail is not compared as transcription
- **WHEN** the candidate's sample `token_ids` ends with an end token and the
  baseline's aligned `token_ids` contain the same transcription tokens without it
- **THEN** `token_identity` derives the candidate's `transcription_ids` by
  stripping the trailing end token, reports the transcriptions identical, and
  preserves each arm's stop reason
- Proved by: the end-token-tail host test and the record's identity sentence

#### Scenario: Identity is computed from transcription tokens
- **WHEN** the runner has both arms' aligned post-prefix `token_ids` for a repetition
- **THEN** a pure function returns `identical`, `identical_leading`, the
  `first_difference` index and both ids (or null for a prefix pair), and each
  arm's `stop` from `transcription_ids` (candidate tail stripped, baseline ids
  already exclude it); the record's dated subsection states the result in one sentence
- Proved by: `token_identity` and its host test in
  the interleaved measurement runner (the measurement host's own tooling); the record's voice-fixture subsection

#### Scenario: One transcription is a proper prefix of the other
- **WHEN** the shorter transcription agrees with the corresponding prefix of the longer sequence
- **THEN** `identical_leading` is the common length, `first_difference` is null,
  and `identical` is false
- Proved by: the unequal-length prefix-pair host test

#### Scenario: A cap-cut decode is not a transcription disagreement
- **WHEN** one arm ends at its length cap and the other at the end token
- **THEN** the record reports each arm's stop reason and the identical leading
  count, and does not call the length difference a disagreement of transcription
- Proved by: the host test's cap-cut case and the record's stop-reason sentence

#### Scenario: The result on natural speech is stated
- **WHEN** the decoder line runs on a voice fixture
- **THEN** the record states whether the two implementations agree token for token
  on that speech, with the identical leading count and the first difference if any
- Proved by: the record's voice-fixture subsection; nothing pins the result until
  a device run produces it

### Requirement: An untimed diagnostic records the leading candidates at the first difference

After timed reps, the harness SHALL make one untimed call per arm to record
leading candidates and their gap around the first difference: engine read-back
logits; baseline post-suppression, pre-log-softmax per-step logits (VERIFIED:
CTranslate2 v4.8.2 `src/decoding.cc:866–877`, `:907`, the greedy search's step). Log-softmax subtracts one scalar
per step, preserving rankings and top-two gaps. The diagnostic SHALL NOT enter
timed reps or change engine suppression, cap or numerics.

#### Scenario: The diagnostic runs after the timed reps
- **WHEN** the arms' first differing index is known
- **THEN** one untimed call per arm records the top candidates and their gap at
  that index (and neighbours); the baseline uses `return_logits_vocab=True` and
  its raw, post-suppression, pre-log-softmax logits (`src/decoding.cc:866–877`, `:907`,
  CTranslate2 v4.8.2), while the engine uses its read-back logits. The per-step
  log-softmax shift preserves rankings and top-two gaps
- Proved by: the diagnostic mode in `benches/rtf.rs` and the baseline diagnostic
  call in the CTranslate2 baseline service script (the measurement host's own tooling); the record's first-difference diagnostic (planned; not built)

#### Scenario: The diagnostic never enters a timed window
- **WHEN** a timed repetition runs
- **THEN** no logits-vocab capture or diagnostic call is inside its sync brackets,
  and the timed arm's settings are unchanged
- Proved by: the runner's separation of the timed reps from the diagnostic call;
  a host test pins that the diagnostic is a distinct operation

### Requirement: Every reply field the runner reads is pinned by a contract test

Every field the runner reads from a service reply SHALL be pinned by a
contract test: the writer's serialization asserted against a committed sample
the reader's test also consumes, or the harness's own emit code driven into
its own read code. A new reply field SHALL arrive with its pin.

#### Scenario: The candidate's replies are pinned at the writer
- **WHEN** the bench target's writer unit tests run
- **THEN** the encoder measure sample, the breakdown reply, the ready line and the diagnostic each serialize byte-identical to their committed sample under `scripts/tests/`, and the diagnostic's serialization-failure fallback is asserted
- Proved by: the writer tests in `benches/rtf.rs` and the committed samples (`candidate_encoder_sample.json`, `candidate_breakdown_reply.json`, `candidate_ready.json`, `candidate_diagnostic.json`), beside the existing `candidate_decode_sample.json` (planned; not built)

#### Scenario: The runner's reads are pinned at the reader
- **WHEN** the host tests run
- **THEN** each committed candidate sample fed to the runner's read produces the recorded fields — including the decode sample's `encoder_seconds`, `decoder_seconds` and `total_seconds` — and the baseline's real serve code, driven with the suite's fake library objects, emits every field the runner reads from its measure and `not_measured` replies, the owed key set asserted
- Proved by: the runner-reader host tests in the measurement host's own tooling

#### Scenario: The baseline's real-library ready shape is pinned
- **WHEN** the probe captures the baseline's ready records on both lines
- **THEN** the committed CPU-captured samples carry every field the runner reads, and the host tests feed them to the runner's contract checks — the input shape and dtype, the decode line, the suppression parity against `golden/PROVENANCE.json`, the effective bound
- Proved by: the probe-captured samples (`baseline_ready_decode.json`, `baseline_ready_encoder.json`, committed under `scripts/tests/`) and their host tests in the measurement host's own tooling; the CPU-only ready probe's owed-key-set check there is the writer-side pin at session time

### Requirement: The long-form breakdown is a separate instrumented pass at the composition's boundaries

The long-form breakdown SHALL be measured in its own pass with `client.sync()`
at every boundary, ten instrumented warm-ups and five repetitions, reporting
each stage's minimum and median with its share of the instrumented total. The
instrumented total SHALL be marked `instrumented: true` and reported beside the
uninstrumented median; the RTF figures SHALL stay the uninstrumented ones. The
instrument SHALL be a seam that does nothing when it is not installed.

#### Scenario: The boundaries are the composition's own
- **WHEN** the instrumented pass runs
- **THEN** it spans the per-call setup, the detector, the windowing, and per window the cut and upload, the frontend, the encoder, the timestamped decode (the cache, the prefix prefill, each step's forward with its readback, and the host's suppression, timestamp rules and argmax), the segment pairing and text, and the silence map; the encoder and the decode loop are told apart inside the one closure
- Proved by: the instrumented composition (`crates/colcheia-whisper/src/long_form.rs`) and the host boundary test `long_form::tests::the_instrumented_path_pins_its_boundaries`

#### Scenario: The boundary count and order are pinned on the host
- **WHEN** the host boundary test runs the instrumented composition with stubbed pieces
- **THEN** it pins every boundary's count and order, and an unexpected count is an error; a mutation that drops a boundary event fails the test
- Proved by: the host boundary test `long_form::tests::the_instrumented_path_pins_its_boundaries`, whose expected sequence covers every boundary and fails when one step span's emission is dropped

#### Scenario: The uninstrumented reply is byte-identical
- **WHEN** the instrument lands
- **THEN** the uninstrumented `measure` reply and its committed sample line are byte-identical before and after
- Proved by: `long_form_sample_pins_its_committed_wire_line` in `crates/colcheia-whisper/benches/rtf.rs` and `crates/colcheia-whisper/scripts/tests/candidate_long_form_sample.json` (planned; not built)

#### Scenario: The per-window overhead is reported and the multiplication is not measured
- **WHEN** the breakdown is recorded on the committed fixtures
- **THEN** the window-independent part of the per-window stages is reported as the per-window overhead, the six-second cut showing the fixed part against the near-thirty-second clip, and the multiplication across windows is written as not measured
- Proved by: the breakdown record (record: `crates/colcheia-whisper/results/rtf.md`, "Long-form breakdown on the voice fixtures (2026-12-13)")
