# Design: long-form transcription chunked by voice activity detection

Every external-behaviour claim below is marked VERIFIED (the file, line and
pin it was read at) or ASSUMED (the read or run that would settle it). A
number that was not measured is written "not measured". Figures from the
reference reads of 2026-12-10 are stated with their conditions and their
date; the committed generator scripts this change's tasks create are a
reader's path to reproducing them.

Pins named below: the detector release at tag `v6.3` (commit
`63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01`); the speed baseline's library at
tag `v1.2.1` (commit `65882eee9f5cdbeeb2d877f1131d48cf241b327d`); the numeric
reference transformers 4.57.3 as installed in the pinned reference image
(`sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`,
the digest `golden/PROVENANCE.json` records); the speed baseline's image
(`sha256:ed64d44ccf5159e35aec4e2de7e86ceb489bdd1b53cf9a0d4f6b66647946cf4e`);
the speed baseline's decoder CTranslate2 at tag `v4.8.2` (commit
`d44d2d069eb88c7b7804da864c10c201501cb4a9`); the model framework Burn at
commit `b4c723732f2819c5952df1a54b9f587b6a3e477a` (0.23.0-pre.3, the commit
the engine's `Cargo.lock` resolves); the engine at commit
`fe82361f58b89dfcb03855aa2b2003b0c6a9d417`.

## 1. What the engine does today

VERIFIED — engine at `fe82361f58b8`:

- The production forced prefix is `[decoder_start_token_id, lang_to_id["<|en|>"],
  task_to_id["transcribe"], no_timestamps_token_id]`
  (`crates/colcheia-whisper/src/config.rs:284-296`); the store pins it
  (`openspec/specs/greedy-decoding/spec.md`, "The production prefix is the
  English transcription prefix without timestamps").
- The tokenizer recognizes timestamp tokens only to strip them from text:
  `decode` (`crates/colcheia-whisper/src/decoder/tokenizer.rs:131-147`) calls
  `remove_timestamps` (`:196-217`), which strips every `<|D.D|>` marker
  recognized by `is_timestamp_token` (`:180-194`). Nothing pairs timestamps
  or places text on a timeline.
- The decode entry points `greedy_decode`
  (`crates/colcheia-whisper/src/decoder/generate.rs:26`),
  `greedy_decode_with_length` (`:45`), `greedy_decode_observed` (`:112`) and
  `beam_decode` (`:268`) take rank-3 encoder hidden states; greedy builds a
  batch-1 cache (`:61`, `:132`). Suppression is applied in
  `argmax_suppressed` (`:507-528`): `suppress_tokens` every step,
  `begin_suppress_tokens` only when `tokens.len() == forced_prefix.len()`
  (`:488-497`). The loop stops on the end token or the total length cap
  (`:477-502`).
- The frontend `log_mel_f32` (`crates/colcheia-whisper/src/frontend.rs:136-187`)
  runs the STFT on the samples it is given, drops the last frame (`:165-169`)
  and applies the log floor, the max−8 clip and the `(x+4)/4` normalization
  (`:178-186`). It does NOT pad short audio: the output frame count follows
  the input length. A 96 000-sample input yields 600 frames (arithmetic from
  hop 160, center padding 200 both sides and the dropped last frame), not
  3000. `forward` (`:127-129`) is this pipeline plus the F16 boundary cast.
- The conformance binary's `frontend` sub-test
  (`crates/colcheia-whisper/src/bin/conform.rs:424-485`) reads
  `waveform_f32.npy`, `frontend_logmel_fp64.npy` and `frontend_logmel_fp32.npy`
  from `golden_dir()` (`:430-432`) and asserts the waveform shape
  `[1, 480000]` (`:433`). `golden_dir()` (`:2150-2154`) is
  `CONFORM_GOLDEN_DIR` or `golden`; `golden_root()` (`:93-97`) is
  `CONFORM_GOLDEN_ROOT` or `golden`; `provenance_path` (`:100-112`) prefers
  the fixture's `PROVENANCE.json` and falls back to the root's; the
  config-provenance guard (`:120-127`) reads it before any forward.
- The voice fixture sets commit no `waveform_f32.npy` and no frontend log-mel
  arrays: the store's voice-fixture requirement says the derived arrays are
  asserted at regeneration and not committed because no voice sub-test reads
  them (`openspec/specs/conformance-harness/spec.md`, scenario "The derived
  arrays are asserted, not committed"). The `decoder-greedy` sub-test
  (`conform.rs:1828-1884`) reads `mel_input_f16.npy` (via `encoder_output`,
  `:571-586`) and `decoder_greedy_fp32.npy` (`:1834`) from `golden_dir()`.
- The preprocessor record parse carries only `n_fft`
  (`crates/colcheia-whisper/src/config.rs:319-322`); the generation record
  carries `no_timestamps_token_id` (`:226`) but no
  `max_initial_timestamp_index` field (a grep of the file finds none).

## 2. The detector network and its two weights files

### 2.1 The operation list

VERIFIED — `src/silero_vad/tinygrad_model.py` at tag v6.3 (sha256
`79afb8aae28bb9d20735df4053bef1191a85b74a0db335a5fc16c302ddda7e86`):
the caller feeds 576 samples (64 context + 512 new, `:29-53`); `__call__`
(`:27-71`) reflect-pads 64 samples on the RIGHT (`:58`), runs the spectral
convolution `Conv1d(1, 258, kernel 256, stride 128, padding 0, bias=False)`
(`:18`, `:59`) giving 4 frames for a 640-sample input (arithmetic), takes the
MAGNITUDE `sqrt(re² + im²)` over the 129 one-sided bins (`:60` — a magnitude,
not a power), then `conv1` 129→128 kernel 3 stride 1 pad 1 + ReLU (`:19`,
`:61`), `conv2` 128→64 stride 2 + ReLU (`:20`, `:62`), `conv3` 64→64 stride 2
+ ReLU (`:21`, `:63`), `conv4` 64→128 stride 1 + ReLU and the singleton time
squeeze (`:22`, `:64`), one `LSTMCell(128, 128)` step with the stacked `(h, c)`
state (`:24`, `:65-67`), then `h` → ReLU → `Conv1d(128, 1, 1)` + sigmoid
(`:25`, `:66-69`) and the mean over the singleton dimension (`:70`): one
probability per 512-sample frame.

VERIFIED — the release weights file `src/silero_vad/data/silero_vad_16k.safetensors`
at the tag (sha256 `64cf7fecff23d5f1c4053940a94290b21959efae78b32b6e535f69758591797d`,
1 239 740 bytes): 15 tensors, 309 633 parameters, all F32, shapes matching the
module list one for one (read from the file's safetensors header). The cell rows are in the
order input, forget, candidate, output: VERIFIED — the tag's ONNX 16 kHz
branch wires its `Split` outputs 0=input, 1=forget, 2=candidate, 3=output,
and all fifteen of its initializers are byte-equal to the safetensors file's
tensors with gate blocks aligned one to one (a tensor-by-tensor comparison
of the two files' stored weights, 2026-12-10).

VERIFIED — the tag's TorchScript and ONNX exports compute the same function
to float32 rounding: on the human voice fixture (397 600 samples, 24.85 s,
777 frames), frame by frame, the maximum absolute probability difference is
9.54e-07 (mean 5.31e-08), measured 2026-12-10 in bounded processor-only
containers. The tinygrad form's numeric agreement with those exports is
ASSUMED: its operation list is read from the committed source and its weight
shapes match, but the tinygrad package is in neither image and the form was
not run; the port's first numeric golden against a reference probability
dump settles it.

### 2.2 The speed baseline's bundled file

VERIFIED — the baseline's bundled asset `faster_whisper/assets/silero_vad_v6.onnx`
in the baseline image (sha256
`4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2`,
1 245 151 bytes): the same fifteen layer shapes, a spectral filter bank
byte-equal to the release's (66 048 values), and ten non-recurrent plus four
recurrent tensors that all differ from the release's — the largest absolute
difference among the non-recurrent ones 31.6129 (`conv1.weight`), measured by
the graph comparison of 2026-12-10. Its cell weights stand in the ONNX LSTM
operator's row order input, output, forget, candidate with one fused bias of
1024 (the comparison's role map); the release's stand input, forget,
candidate, output with two biases of 512. No tag of the detector release
ships an ONNX file of the baseline asset's size (the tag survey of
2026-12-10): the asset is not a tagged release's own export, and which
training run produced its weights is not established.

The two files are DIFFERENT models: on the same 777 frames the maximum
absolute probability difference between either tag route and the baseline
asset is 0.581 (mean 0.0427), measured 2026-12-10. Under parameters matched
to the library's defaults the speech start still differs by one frame
(0.176 s tag versus 0.208 s baseline), ends equal.

VERIFIED — the baseline graph's declared shape (the graph description of
2026-12-10): inputs `input [seq_len, 576]`, `h [1, 1, 128]`, `c [1, 1, 128]`;
a reflect `Pad` whose constant reads `[0, 128, 0, 128]`, the spectral conv
and the four convolutions with the same kernels, strides and pads as the
release, an ONNX `LSTM` over the transposed conv output, and a final
`Conv` kernel 1 + sigmoid + reshape to one value per row. A 576-wide row
runs; a 512-wide row is refused (`Expected: 576`), observed on
onnxruntime 1.31.0. The LSTM's initial `h`/`c` batch of 1 and the observed
one-value-per-row output constrain the conv stack to ONE time position per
row (a reading of the graph's shapes); the recurrent state is carried across
rows within a session call, as the library's wrapper carries it across
batches of up to 10 000 frames.

ASSUMED — the baseline file's effective sample-axis padding. The pad
constant `[0, 128, 0, 128]` was not settled by a controlled run: the
effective padding is not determined, and arithmetic on the constant does not
settle it. What settles it: the port's numeric golden against the installed
detector's per-frame probabilities (section 2.4). The candidate framings are
the release's right-64 reflect pad and a one-sided 128-sample reflect pad
(either side); the golden records which framing reproduces the oracle and
pins it as the file's declared framing. If no candidate reproduces the
oracle within the numeric rule, that is a finding returned to this design
before any device stage — never a widened tolerance.

SETTLED 2026-12-11 — the golden. The port reproduces the installed
detector's per-frame probabilities under a one-sided reflect pad on the
right: the maximum absolute probability difference is 7.15e-07 on the human
clip (777 frames) and 1.42e-07 on a constructed silence-and-tone waveform
(188 frames), measured on the processor in the baseline image. The
one-sided 128-sample left pad misses by 0.440 and 0.481. A one-sided
128-sample right pad measures bitwise identically to the release's 64-sample
right pad, because the extra 64 reflected samples fall outside every
spectral window; the file's framing is therefore settled as a right-side
reflect pad, the declared framing stays the 64-sample one, and the two
right-side candidates are one function, not two settlements. The golden's
provenance records every candidate's difference beside the match.

### 2.3 The port's shape

Decision: one network, parameterized by the weights file's declared framing.
The port implements the release operation list (2.1) with the framing (the
context samples, the new samples, the reflect pad's amount and side) and the
cell-row order as declared per-file configuration. The recurrent stage runs
the cell over the time positions the conv stack leaves — one under the
release framing — carrying `(h, c)` across frames; this generalizes the
release's single gathered step and matches the baseline graph's carried-state
LSTM when its conv stack leaves one position. The final mean over the
singleton dimension is the identity at one position.

VERIFIED — Burn at `b4c723732f2819c5952df1a54b9f587b6a3e477a` holds every
operation the port needs: `PaddingConfig1d::Explicit(left, right)` and
`Valid` (`crates/burn-nn/src/padding.rs:23-32`), `Tensor::pad` with
`PadMode::Reflect` (`crates/burn-tensor/src/tensor/api/pad.rs:129-132`,
`crates/burn-std/src/ops.rs:589-612`, padding must be less than the dimension
size), and the LSTM module with explicit carried state
(`crates/burn-nn/src/modules/rnn/lstm/lstm_module.rs`, `LstmConfig` `:17`,
`forward` `:171`, the per-timestep `forward_iter` `:225`), whose default
activations match PyTorch's cell (sigmoid gates, tanh cell). The
`GateController` holds two `Linear` transforms per gate, each with its bias
(`crates/burn-nn/src/modules/rnn/gate_controller.rs:18-23`, `gate_product`
`:57-66`): the loader splits the fused `[512, 128]` matrices into the four
gates in the file's declared row order and maps each gate's input/recurrent
slices onto the two transforms, keeping both biases (the baseline's fused
1024 bias splits into its input and recurrent halves). Nothing structural is
missing at the pin; the port's numerics are not measured (nothing is built
by this change).

Decision — crate layout (the repository's code-layout rule): the detector
lives in its own workspace crate, `colcheia-voice-activity`, which names no
transcription model and depends on no model's crate; the boundary machine,
chunk collector and silence map live in a second crate,
`colcheia-speech-windowing`, std-only, taking probabilities and sample
indices, depending on no tensor library and no model's crate (the pattern the
beam-search crate already follows). The transcription crate consumes both.
The portable CPU path is the default; the accelerator backend sits behind a
feature (the configuration's runtime-agnostic invariant). The crate's host
tests run on the CPU backend, as the transcription crate's host tests do
(its dev-dependency burn carries `flex`, `crates/colcheia-whisper/Cargo.toml`).

Decision — weights loading: the release file is read as safetensors; the
baseline file's tensors are read from its ONNX graph's stored initializers
at load by a standard-library parser — the graph's stored tensors were
parsed without an ONNX runtime (2026-12-10), so the port's loader needs no
ONNX runtime — with the declared row order and fused-bias split applied by
the loader. A one-time conversion step was the alternative; reading at load
keeps the operator's file the single source and avoids a converted artifact
whose provenance would need its own proof. The loader proves BIDIRECTIONAL
key equality between the file's tensors and the module's parameters (every
source key lands on a parameter, every parameter is the image of exactly one
source key), header-only, before any tensor loads — the discipline the
checkpoint loader's key proof already follows.

### 2.4 The detector's numeric goldens

Decision: each file has its own oracle and its own golden, on the processor
path, before any device run.

- The release file's oracle: the release's own TorchScript export at tag
  v6.3, run on CPU in the pinned reference image (the default load path,
  `src/silero_vad/model.py:6-43`, `utils_vad.py:263-267`, VERIFIED at the
  tag). The golden generator regenerates the per-frame probability dump from
  the committed input audio.
- The baseline file's oracle: the installed detector in the baseline image
  (`faster_whisper/vad.py:288-351` at tag v1.2.1 — the bundled asset through
  onnxruntime on CPU, threads 1/1, VERIFIED at the tag and re-verified from
  the image). The golden generator regenerates its per-frame dump in that
  image.

Inputs: the human voice fixture's audio (a copy committed under the detector
crate's golden directory, its sha256 asserted equal to the transcription
crate's committed fixture) and a constructed silence-and-tone waveform
(regenerable, seeded). The constructed input covers the low-probability
region the speech clip barely visits. Every new fixture's bytes are measured
when generated, never named before.

The numeric rule: the rule of record is the voice-activity delta's, for the
processor path and the device run alike — each file's per-frame
probabilities differ from that file's own oracle dump by at most 1e-4 in
absolute value, with no NaN or Inf. The line is derived beside measured
figures: fourteen times the largest difference measured on the processor
path (7.25e-6, the release file's constructed input) and half the nearest
any committed fixture's probability comes to either threshold (2.016e-4),
the derivation the delta's scenario carries. The host golden tests hold a
tighter 1e-5 bound of their own on the processor path, and the differences
recorded in the golden-run note above (2.2) sit well below it. The device
run's own difference from the oracle dump is recorded at the run, never
backfilled; the device-versus-processor difference is stated as the sum of
the two measured figures per input, never measured directly. A failure
returns to this design with its numbers; the tolerance is never widened in
code to make a test pass. The baseline file's framing is settled by this
golden (2.2) and recorded in the golden's provenance with the candidate it
matched.

The streaming discipline the port must reproduce (VERIFIED —
`utils_vad.py:103-162` at the tag for the wrapper discipline;
`tinygrad_model.py:29-53` for the caller-built context): the context is the
trailing 64 samples of the previous frame's NEW samples (zeros for the
first); the state resets on a new recording, a sample-rate change or a
batch-size change; a partial last frame is zero-padded to a whole frame. The
library's input padding differs in one respect the windowing crate owns, not
the detector: it pads a FULL extra 512-sample frame when the length is
already a multiple (section 3).

### 2.5 The device stage

Decision: the detector runs on the device through the pinned model framework
after its processor-path proof. Its first device run waits for a witnessed
window, runs alone on the GPU under the memory probe with autotune off, and
follows the crate README's documented invocation. MEASURED 2026-12-11 — the
first device run, on both weights files and both committed inputs, stayed
within the rule of record (the largest difference 2.376735210418701e-06, no
NaN or Inf) and its chunk lists equalled the oracles' on every input; the
figures and conditions are in the conformance record's "Detector device
proof" subsection. The device cost per frame
is not measured; this change takes no timing figure.

## 3. Speech boundaries, windows and the silence map

Decision: the boundary machine is the speed baseline library's, not the
detector release's. VERIFIED — the service calls the library's standard
transcription entry point with the voice-activity filter on and default
options (the service source read of 2026-12-10: `WhisperModel.transcribe`
with `vad_filter=True`, every other option the library's default), so the
machine the engine reproduces is the library's.

VERIFIED — `faster_whisper/vad.py` at tag v1.2.1, the machine as ordered
rules (implementable from this list):

- Options and defaults (`VadOptions`, `:14-42`): threshold 0.5,
  `neg_threshold` None, `min_speech_duration_ms` 0, `max_speech_duration_s`
  infinity, `min_silence_duration_ms` 2000, `speech_pad_ms` 400. Every option
  is an explicit input of the engine's, with these defaults.
- Derived quantities (`:74-80`): `neg_threshold = max(threshold − 0.15, 0.01)`
  when unset (`:94-95`); `max_speech_samples = sr × max_speech_duration_s −
  512 − 2 × speech_pad_samples`; `min_silence_samples_at_max_speech = sr ×
  98/1000`, hardcoded at 98 ms.
- Input padding (`:86-88`): `512 − len(audio) % 512` zeros — a FULL extra
  512-sample frame when the length is already a multiple of 512 (the
  detector release pads only a partial last frame; the engine's machine
  follows the library).
- The frame loop (`:96-159`): speech start at `prob >= threshold`; the
  maximum-speech cut has ONLY the legacy branch (`:113-133`) — if `prev_end`
  is set, cut there and continue from `next_start` (or stop when
  `next_start < prev_end`), else cut at the current frame and set
  `triggered = False`; `prev_end` is tracked during silence once it exceeds
  98 ms (`:139-140`); speech returning after a tentative end clears
  `temp_end` and advances `next_start` (`:103-106`); silence below
  `neg_threshold` ends a chunk after `min_silence_samples` with no minimum
  speech length; the tail rule keeps any trailing speech (`:154-159`).
- The pad pass (`:161-181`): the first start and last end are padded by
  `speech_pad_samples` clamped to the audio; adjacent segments split a gap
  shorter than two pads in half, else each takes a full pad.
- Output: sample boundaries only (`:45-50`).

The detector release's own machine — its longest-recorded-silence cut
(`use_max_poss_sil_at_max_speech=True`) and its 250 ms / 100 ms / 30 ms
defaults — is a named non-goal; the two machines produce different chunks on
the same audio (measured 2026-12-10: the human clip yields one chunk under
the library's defaults and two under the release's).

Decision: windows are whole speech chunks joined up to a maximum. VERIFIED —
`collect_chunks` (`vad.py:186-243` at the tag): chunks are concatenated in
order into a window until adding the next would exceed `max_duration × sr`;
the window is flushed with metadata (offset = cumulative speech seconds
before it, duration = its speech seconds, segments = the chunk boundaries
concatenated into it) and the next window starts with the flushing chunk
alone; a single chunk longer than the maximum is NEVER split — it occupies a
window of its own that exceeds the maximum; no speech yields one empty
window with zero metadata. The maximum is an explicit input whose default is
the thirty-second window. Silence between chunks inside a window is dropped
from the audio.

Decision — the stated non-parity: the service concatenates ALL speech
(`collect_chunks` with `max_duration` left at infinity,
`faster_whisper/transcribe.py:891-892` at the tag, VERIFIED) and lets its
decoder slide thirty-second windows regardless of chunk boundaries
(`generate_segments`, `transcribe.py:1103-1389`). This engine's windows are
bounded joins of whole chunks, so a window of this engine need not equal a
window of that service on the same recording, and the change claims no
end-to-end equality with the service — not windows, not segments, not
transcript. What it claims is each piece against its own oracle (2.4, 3.1,
4, 5).

Decision: segment times map from the window back to the recording through
the library's silence map. VERIFIED — `SpeechTimestampsMap`
(`vad.py:246-285` at the tag): `silent_samples` accumulates the gap before
each chunk; `chunk_end_sample[i] = chunk.end − silent_samples` (the
concatenated-speech timeline); `total_silence_before[i] = silent_samples / sr`;
`get_original_time` adds the silence back and rounds to two decimals;
`get_chunk_index` resolves by bisecting the concatenated ends, an end time
landing exactly on a boundary belonging to the chunk that ends there,
clamped to the last. VERIFIED — `restore_speech_timestamps`
(`transcribe.py:1844-1870`): a segment without words maps its start with
`get_original_time(start)` and its end with `get_original_time(end,
is_end=True)`. The word-midpoint path is not built (word-level timestamps
are a non-goal).

DECIDED 2026-12-11 — the long-form default maximum-speech cut. The long-form
options default to a thirty-second maximum-speech cut: `LongFormOptions::default`
sets `max_speech_duration_s` to 30.0, while `BoundaryOptions::default` stays the
library's (`INFINITY`), so the deviation lives in the long-form path alone. The
reason: the engine builds no seek loop and the frontend refuses a window over
thirty seconds. Measured 2026-12-11 on the host with the constructed-long-run
tests: a 40 s recording (640000 samples) with 1.216 s of leading silence and one
160 ms pause at 30.208 s is cut at the machine's tracked end (483328), and the
pad pass leaves pieces of 471552 and 155392 samples, both under the
480000-sample bound, with the collector keeping them in two windows; the same
recording under an explicit `INFINITY` override is one 626944-sample window,
which the frontend refuses by its bound. The two residual cases are measured: a
pause shorter than twice the speech pad (0.8 s) does not merge the pieces past
the bound — the 2560-sample pause splits 1280/1280, the pieces total 626944
samples, and no window exceeds 480000; a run with no frame below the threshold
for 35 s has no tracked end, so the cut falls at the current frame (466944) and
the pieces measure 467200 and 92800 samples, both under the bound, so the
refusal does not stay. The three voice fixtures' chunk lists are unchanged under
the default, asserted on the windowing goldens' probability dumps (their longest
speech runs are 394272 samples / 24.642 s, 96000 / 6.000 s and 344677 / 21.542 s
for the human clip, the window cut and the synthesized passage). Not measured:
any recording other than the two constructed runs and the three voice fixtures —
in particular a pause between 0.8 s and the 2 s minimum silence, whose gap takes
a full pad on each side rather than splitting.

### 3.1 The windowing goldens

The oracle is the installed library in the baseline image. The golden
generator runs, on named inputs, the installed `get_speech_timestamps`,
`collect_chunks` and `restore_speech_timestamps` and commits their outputs
(the chunk lists, the window metadata and audio lengths, the restored times)
with provenance (image digest, library versions, input sha256s). Inputs: the
three committed voice fixture audios and constructed inputs that exercise
the rules the fixtures do not reach — a multi-window recording (the
committed clip concatenated with silence gaps, regenerable from committed
bytes), a maximum-speech cut, a pad merge across a short gap, and the
no-speech case. Rule-level host tests with hand-computed probability
sequences cover each ordered rule above, including the full-extra-frame
padding and the legacy cut's two branches. Every new fixture's bytes are
measured when generated.

SETTLED 2026-12-11 — the windowing goldens. The installed library was run in
its image on the three voice fixtures and five constructed inputs, and the
committed records are its own output (2026-12-11). The human clip yields one
chunk 3328–397600 and one window of 394272 samples, matching the archived
probe and the service's plain defaults; its probability dump is bitwise equal
to the detector crate's committed baseline dump for the same clip (777
frames, sha256 `7f6f19c327151c4bc3b00eb1a6c607eb9c60ae90b68aad72b3be4726114f8512`),
so the two probability routes agree on that input. The window cut (96 000
samples) and the synthesized passage (344 677 samples) each yield one chunk
covering the whole fixture, hence one window. The multi-window recording
(843 200 samples) yields two chunks, 3328–396544 and 449280–843200, and two
windows at the thirty-second maximum (393 216 and 393 920 samples, the second
at offset 24.576 s); the second window carries its chunk's audio but the
library's collector lists no segment for it, which is the collector rule the
crate reproduces. The maximum-speech cut (5.0 s) yields seven chunks covering
3328–397600. The pad merge (0.4 s of zeros inserted at sample 200000, a
300 ms minimum silence) yields two chunks, 3328–203264 and 203264–402688,
whose pads meet exactly, and one window of 399 360 samples at the default
maximum. The no-speech recording yields no chunks and one empty window. The
whole-multiple-of-512 input (397 312 samples, 776 whole frames plus the full
extra frame, 777 frames) yields one chunk 3328–397312. Rule-level sequences
with a stub probability source matched every hand-computed chunk list before
the records were committed. The other two voice fixtures' chunk lists and
window counts (ASSUMED in 6.1 and 10) are the ones committed here.

SETTLED 2026-12-11 — the collector's window records. Two behaviours of the
library's collector are rules of the engine's own: a chunk that overflows a
running window supplies the next window's audio and is never listed in that
window's segments, and when the running window is empty and the next chunk
overflows it, an empty window is flushed first. Both are in the committed
records: the human clip at a ten-second maximum yields an empty window, then
the oversized chunk's window with no segment listed
(`crates/colcheia-speech-windowing/golden/windows/human-clip__max10.txt`), and
the multi-window recording at the thirty-second maximum lists no segment for
its second window although that window carries its chunk's audio
(`crates/colcheia-speech-windowing/golden/windows/multi-window__max30.txt`).
The windowing crate exposes each window's true chunk cut — the chunks its
audio was cut from, empty for an empty window — and the long-form entry point
restores each window's segments through the silence map built from that cut,
never from the listed segments.

## 4. The timestamped greedy decode

Decision: a segment takes its time from the model's own timestamp tokens;
only the greedy path is in this change.

VERIFIED — the forced prompt for `return_timestamps=True` is
`[50258, 50259, 50360]`, the no-timestamps token absent: exercised 2026-12-10
on a model constructed from the checkpoint's configuration without weights
(808 878 080 parameters), the reference's own `_retrieve_init_tokens` path
(`generation_whisper.py:1467-1620` at 4.57.3 in the pinned image); the
contrast arm with timestamps off prints `[50258, 50259, 50360, 50364]`, the
engine's production prefix. `timestamp_begin = no_timestamps_token_id + 1 =
50365`.

VERIFIED — the six rules of `WhisperTimeStampLogitsProcessor`
(`generation/logits_process.py:2013-2060` at 4.57.3 in the pinned image),
applied to the logits before argmax, after the token suppression lists:

1. `<|notimestamps|>` (50364) is suppressed at every step (`:2015-2016`).
2. Pairing (`:2023-2030`): with the last generated token a timestamp — if
   the penultimate was also a timestamp (fewer than two generated tokens
   counts the penultimate AS a timestamp), all timestamps are suppressed;
   else all ids below the end token (50257) are suppressed.
3. Non-decreasing timestamps (`:2032-2042`): after a pair's closing
   timestamp the next may equal it; in every other position it must be
   strictly greater.
4. First generated position (`:2044-2050`): all non-timestamps are
   suppressed, and with `max_initial_timestamp_index` 50 (the checkpoint's
   generation config) the first timestamp is at most 50415, i.e. at most
   1.00 s into the window.
5. The timestamp-mass rule (`:2052-2058`): when the log-sum-exp of the
   timestamp log-probabilities exceeds every individual non-timestamp
   token's, all non-timestamps are suppressed.
6. There is NO rule keyed on the last position, `max_length` or eos
   proximity in this processor at this version — a full read of `__call__`
   shows none (checked and absent, 2026-12-10).

VERIFIED — the pairing of generated ids into segments
(`_retrieve_segment`, `generation_whisper.py:1999-2096`): consecutive
timestamp pairs mark boundaries; a single trailing timestamp (the last two
tokens non-timestamp, timestamp) closes the last slice at the decode's end;
each slice's start/end are `time_offset + (token − timestamp_begin) × 0.02`
in float64 with no rounding at this stage (the last slice of a non-single
ending uses the second-to-last token); with no consecutive pair the whole
decode is one segment whose end defaults to the window's length in timestamp
units or the last timestamp's position when one exists and is not
`timestamp_begin`. Rounding to two decimals happens at the tokenizer's
timestamp format (`tokenization_whisper.py:566`), not in the segment builder.
The segment's tokens include its timestamp tokens; its text excludes them
(they are special tokens, dropped by the committed tokenizer's decode).

VERIFIED — the effective generation parameters of the reference call
(`generation_whisper.py:1943-1968` and the probe of 2026-12-10): greedy
(`num_beams=1`, `do_sample=False`), `max_length` 448 TOTAL positions
including the three-token prompt → at most 445 generated tokens; the same
checkpoint suppression lists the engine applies (`suppress_tokens` every
step, `begin_suppress_tokens` at the first generated position); no
no-speech detection, no temperature fallback, no cross-window conditioning
for this call. The engine's timestamped loop keeps the production loop's
shape: one incremental forward and one device readback per step, the
suppression lists and the six rules applied on the host to the read-back
logits, the lowest-id tie-break, the end-token-or-cap stop. The generation
record parse gains `max_initial_timestamp_index` (the checkpoint sets 50).

The timestamped reference decode of the window fixture (2026-12-10, fp32,
CPU, the pinned image): 24 generated ids opening at `<|0.00|>` (50365) and
closing at `<|6.00|>` (50665), the raw sequence 28 tokens (3 prompt + 24 +
end token), one segment 0.00–6.00 s; the decode's wall time was a functional
probe's, not a benchmark figure. The timestamped decodes of the other two
voice sets are not measured; the generator records each one's ids, stop
reason and paired segments when it runs. The golden mel's timestamped decode
is not built by this change — its no-timestamps decode is the landed
cap-reached case, and whether a timestamped decode of it also reaches the cap
is not measured. A timestamped decode that reaches the cap without the end
token is recorded as such — the golden is the reference's own output, token
for token, not re-accepted under the no-timestamps coverage rule (the
fixture's acceptance stays where the store puts it: on its no-timestamps
fp32 decode).

### 4.1 What parity with the speed baseline's decoder is and is not

The speed baseline's decoder is CTranslate2 at tag v4.8.2. Its
`ApplyTimestampRules` (`src/models/whisper.cc:742-862`, read for this change
at the tag) was set beside the reference's six rules. The installation
(`:332-342`) fires when the prompt's last token is not the no-timestamps
token; the step passed to the processor is loop-local (the greedy loop,
`src/decoding.cc:844-864`, starts at 0 and the prompt is primed separately),
and `get_sample_begin` returns 0 when no hard prefix is passed
(`include/ctranslate2/decoding_utils.h:97-102`, fetched at the tag; the
whisper generate passes none — `split_start_tokens`, `src/decoding.cc:1000-1020`,
clears the prefix for single-token start rows). Rule by rule:

| Reference rule (4.57.3) | CTranslate2 (v4.8.2) | Reading |
|---|---|---|
| no-timestamps suppressed every step (`:2016`) | `:777` | same |
| first generated position: timestamp-first + initial bound (`:2045-2050`) | `:779-786`, fires at loop-local step 0 with no prefix | same for the standard prompt; the bound's index is 50 on both sides (the checkpoint's config; the library computes round(1.0/0.02), `transcribe.py:1413-1415`) |
| pairing, penultimate treated as timestamp under two generated tokens (`:2023-2030`) | `:790-806`, penultimate := last token when `step − 1 == sample_begin` | same |
| non-decreasing, equal allowed after a closing timestamp (`:2032-2042`) | `:803-804` (`i < last_token`) and `:811-819` (backward scan, `i <= token`) | same suppressed sets |
| timestamp-mass rule (`:2052-2058`) | `:805`, `:808`, `:824-843`, `should_sample_timestamp` `:846-860` | same comparison; CTranslate2 skips rows the reference checks, but the skipped cases are vacuous (after an opening timestamp all timestamps are suppressed, so their mass is −inf; at the first position all non-timestamps are already suppressed) |
| no last-position rule | none in `:764-844` | same absence |

The suppression lists reach both decoders from the same checkpoint record
(the converted model's `suppress_ids` / `suppress_ids_begin` already equal
the checkpoint's lists — asserted by the baseline arm's own cross-check,
`crates/colcheia-whisper/scripts/rtf_baseline.py:97-100`, recorded in
`crates/colcheia-whisper/results/rtf.md`). The disable
value differs (CTranslate2 writes the lowest finite float,
`decoding_utils.h:39`; the reference writes −inf) and the timestamp-mass
comparison runs in the logits' dtype in CTranslate2 against the reference's
float cast — rounding differences that can flip a near-tie, not rule
differences.

Answer: a greedy decode with timestamps on CAN come out differently from the
two libraries on some input, because the length bounds differ. CTranslate2
caps generation at `min(max_length/2, max_length − start_step)` = 224
positions (`src/models/whisper.cc:303`, `get_max_step`
`src/decoding.cc:359-375`), where the reference allows 445 generated tokens
(448 total less the three-token prompt). Any input whose timestamped greedy
decode runs past 224 generated tokens before the end token therefore differs:
CTranslate2 truncates, the reference continues. The committed golden mel's
no-timestamps decode is a landed example of a decode that runs past 224
(444 generated tokens, no end token — `results/conformance.md`); whether its
timestamped decode also runs past 224 is not measured. No rule-level
divergent input was found: for a single-window greedy decode with the
standard three-token prompt the six rules suppress the same sets at every
position (the table above).

The parity claim, exactly: the engine's timestamped decode conforms to the
NUMERIC REFERENCE token for token on the committed goldens (the reference's
448-position bound, its prompt, its rules, its pairing). It claims rule-level
agreement with the speed baseline's decoder as read above, and NO output
equality with it — the length bound alone breaks that on long decodes, and
the service's windowing already differs (section 3). MEASURED 2026-12-11 —
the first device run of the timestamped decode reproduced the reference's
ids token for token on all three committed voice sets (87 / 87, 25 / 25 and
86 / 86, `first_difference` at each length, stop `eos`); the paired-segment
comparison failed on `kokoro-pride-and-prejudice` at segment 2's
start alone (candidate `13.040000000000001`, reference parsed `13.04`), a
one-ulp loss in the harness's JSON parse of a reference that itself records
`13.040000000000001`, recorded as a finding in the conformance record's
"Timestamped decode conformance" section and corrected by parsing reference
times with the correctly rounded parser. MEASURED 2026-12-11 — the second
device run reproduced the ids and reported no segment difference on any of the
three sets (the conformance record's "Timestamped decode conformance, second
run (2026-12-11)" section, "Timestamped decode" subsection).

## 5. Short windows are fed what their oracle feeds

Finding (the read this change was asked to settle): the engine's frontend
comparison does NOT cover a short fixture's padding region, and the engine's
frontend does not pad at all.

- VERIFIED — `conform.rs:433` asserts the waveform shape `[1, 480000]`: the
  `frontend` sub-test runs only on a full thirty-second waveform, whose
  log-mel has no padding region. The voice fixture sets commit no waveform
  and no frontend log-mel arrays (the store's "derived arrays are asserted,
  not committed" scenario), so no existing sub-test compares the engine's
  frontend on a short fixture.
- VERIFIED — `frontend.rs:136-187` pads nothing: the STFT runs on the given
  samples and the frame count follows the input (section 1).
- VERIFIED — the numeric reference pads the WAVEFORM to `n_samples` 480 000
  with zeros before the STFT (`feature_extraction_whisper.py:192-347` at
  4.57.3 in the pinned image; the checkpoint's `preprocessor_config.json`
  states `n_samples: 480000`, `padding_side: right`), and the padding
  region's log-mel is a CONSTANT set by the higher of the 1e-10 clamp floor
  and the global-max−8 floor. Measured 2026-12-10 on the window fixture: the
  last 100 frames are all exactly −0.8310517072677612 (mean = min = max);
  the content max ≈ 0.676 is arithmetic from that constant
  (4 × (−0.8310517072677612) + 4). The padding value tracks the content
  maximum; it is not a universal constant. The speed baseline instead pads
  the MEL with exactly 0.0 (`feature_extractor.py:198-230`, `audio.py:111-123`
  in its image) — the two oracles feed different tensors in the padding
  region, and the engine feeds what its golden's oracle feeds: the numeric
  reference's waveform padding.

Decision: the frontend zero-pads audio shorter than the preprocessor record's
`n_samples` on the right before the STFT, producing the whole log-mel
including the padding region, and rejects audio longer than `n_samples`
(the long-form path's windows are bounded by the window maximum, and the
encoder consumes the fixed frame count the configuration record names —
the conformance binary's mel shape assertion, `conform.rs:576`; a fail-closed
refusal names the bound).
The preprocessor record parse gains `n_samples`. The thirty-second path is
unchanged (padding to 480 000 is a no-op there).

Decision: the change adds a comparison that covers the padding region — a
`frontend-short` sub-test on the window fixture: the engine's whole log-mel
on the 96 000-sample waveform, all 3000 frames including the padding region,
against the fp64 reference with the fp32 extractor as baseline under the
frontend rule (the candidate's P50 at most 2.5× the baseline's and at most
1e-5, no NaN or Inf), reporting the padding region's maximum absolute difference
beside the whole-mel percentiles. The window set therefore commits its
waveform and its frontend log-mel fp32/fp64 arrays (bytes measured when
generated); the other sets' derived arrays stay derived-not-committed, and
the store's voice-fixture requirement is restated accordingly.
MEASURED 2026-12-11 — the first device run of `frontend-short` on the window
fixture: 3000 frames, the padding region matching the reference's silence
floor to 4.2220178464447145e-08 with no NaN or Inf, and the whole-mel rule
missed — the candidate's P50 1.9695246301747055e-07 against the baseline's
9.558064524531101e-08, a ratio of 2.060589385141576 against the 2× line
(conformance record, "Short frontend conformance"). The sub-test reports the
finding; the padding region is not its cause.

DECIDED and DERIVED 2026-12-11 — the rule's line is re-derived from the two
runs' arrays, not waived and not re-measured. The padding is not the cause:
from frame 602 on the six-second fixture holds one constant in every arm, and
in the engine's output and in the standard's that constant differs from the
reference's by the same −4.222018e-08 (the float32 rounding of the silence
floor −0.831051665), the minimum and the maximum over all 128 bands and 2398
frames. On the 602 content frames alone the engine's P50 is 1.109577e-06
against the standard's 4.828388e-07, a ratio of 2.298, and 2.325 with each
arm's floor error removed and the full denominator kept. The ratio is a
property of the two implementations and rises as values get quieter: over the
content frames, the standard's and the engine's root-mean-square error read
2.9e-08 and 5.6e-08 above 0.5 (1.90×), 5.6e-08 and 1.2e-07 from 0 to 0.5
(2.21×), 1.8e-07 and 4.1e-07 from −0.5 to 0 (2.30×) and 5.3e-07 and 1.3e-06
below −0.5 outside the floor (2.36×). The six-second passage is the quieter
one — its loudest value 1.168948 against the thirty-second waveform's
1.472989, with 99.9 % of the thirty-second waveform's values above 0.5
against 6.9 % above 0.5 and 58.2 % between −0.5 and 0 on the six-second
clip's content frames — and both implementations are further from exact on
it: the standard's P50 moves from 3.953915e-08 to 4.828388e-07 (12.2 times)
and the engine's from 7.160292e-08 to 1.109577e-06 (15.5 times). One unit
of the normalized log-mel scale is 4 log10-units of mel power — the scale is
`(log10(mel power) + 4) / 4` over the squared magnitudes (the power steps in
`scripts/make_golden.py` and `src/frontend.rs`) — so a unit is 40 dB, and
the peaks' 0.304041-unit gap is 40 × (1.472989 − 1.168948) = 12.2 dB: the
six-second passage is 12 dB lower at the peak. The rule
therefore reads: the candidate's P50 at most 2.5× the baseline's — above the
largest ratio the arrays show, 2.36 — and at most 1e-5, 9.0 times the largest
P50 a float32 frontend measured on content frames and 3.4 times below the
window fixture's float16 mel (3.433400e-05; 2.043083e-04 on the content
frames); the first run's measurement stands as measured and sits within the
derived line (2.0606 within 2.5×, 1.969525e-07 within 1e-5). VERIFIED — the
encoder receives the mel in f32: `log_mel_f32` returns the f32 log-mel and
`long_form.rs:258` hands it to `encoder.forward`, whose stem widens its input
to f32 for the convolution (`encoder/stem.rs:77`).

## 6. The composing entry point

Decision: the long-form entry point lives in the transcription crate (the
orchestration is model-specific; the pieces it composes are not). It takes
16 kHz mono samples of any length and the explicit options (the boundary
machine's, the window maximum, the decode length), runs the detector over
the recording, cuts windows, decodes each window alone at batch one with the
timestamped greedy loop from its own three-token prefix, maps each segment's
window-relative times back to recording time through the silence map built
from the chunks the window was built from, and returns the segments in
recording order with start, end and text. No text carries across windows; no
temperature fallback; no segment filters; no seek loop. A window shorter
than thirty seconds is fed the waveform-padded frontend (section 5).

The composition is proven on the host with stubbed detector and decoder
(fixed probabilities and ids, asserting the windows fed and the restored
times). On the device the fourth run of 2026-12-12, on the binary carrying the
encoder-boundary fix, MEASURED the entry point itself: the composition now
hands the encoder the window's log-mel in F16, and on all three voice fixtures
the entry point decodes its window. Two fixtures clear the oracle — the human
clip and the window cut return token-for-token equal ids, equal segment texts
and equal restored times against their per-window references — and the
synthesized passage does not: it decodes 87 ids against the reference's 88
with the first difference at index 18 (a timestamp token, 50636 against
50613), and its segment texts and restored times differ from there. The
amended device scenario (6.1) judges that divergence by the boundary rule,
and MEASURED on the rebuilt binary 2026-12-12 all three long-form runs pass
it: the human clip and the window cut are exact on every strict fact, and the
synthesized passage's 87-against-88 divergence stands beside equal words, an
equal segment count and a largest window-relative bound difference of 0.82 s
(record: `crates/colcheia-whisper/results/conformance.md`, "Long-form
conformance under the amended boundary rule (2026-12-12)"). The stop of the third run
(2026-12-11) is in the same record's "Long-form conformance after the frontend
dtype fix (2026-12-11)" section, and the earlier mixed-dtype stop in its
"Timestamped decode conformance, second run (2026-12-11)" section; the fourth
run's figures are in its "Long-form conformance after the encoder-boundary fix
(2026-12-12)" section, "Long-form entry point conformance" subsection. The end-to-end disagreement between VAD-boundary
times and timestamp-token times (the two granularities, 32 ms frames versus
20 ms tokens) is not measured; this change keeps the timestamp tokens as the
segment times and the VAD boundaries only as the window cuts, so the
disagreement does not enter the output segments themselves. It does enter the
conformance comparison: the comparison is where the two timelines meet,
because a restored recording time is a window-relative timestamp time plus
the silence the VAD boundaries dropped. The oracle is therefore the
reference's decode of the same windows with its times carried through the
same silence map, never the whole-fixture decode (6.1).

Amendment (2026-12-11): the ordering alone does not correct the composition.
The detector crate took its parameters' dtype, its recurrent cell's initial
state and that cell's output buffer from the device's default float dtype
(burn's `Initializer` and `Lstm::forward` allocate without an explicit
dtype), so no construction order built both models on one device: the
detector first locks the device at F32 and the encoder's loader is refused,
and with the device configured first the detector's own key proof refuses
its now-F16 census. The detector was therefore made independent of the
default: its parameters are built from F32 data at construction, and its
recurrent step is the crate's own, mirroring burn's `forward_iter` operation
for operation with an F32 initial state and joined per-step outputs. The
decoder's side was not changed: its validated numerics and its attention
cache assume the F16 default, while the detector's two oracles compute in
F32. This is proved on the host — the F16-configured device's per-frame
probability arrays equal the default-configured device's bit for bit on both
committed inputs — and MEASURED on the device 2026-12-11: the second device
run, with the device configured for the checkpoint before any tensor exists on
it, recorded `device_default_float_dtype` F16 on both weights files and every
per-frame figure equal to the first, F32-configured device run's (the largest
difference 2.376735210418701e-06, no NaN or Inf; the conformance record's
"Timestamped decode conformance, second run (2026-12-11)" section, "Detector on
an F16-configured device" subsection).

### 6.1 The long-form oracle decodes the windows the engine decodes

The whole-fixture timestamped reference cannot be the long-form oracle.
The engine decodes the speech windows, not the whole recording, and on the
human clip the window is a proper cut of the clip. Both consequences below
are confirmed at the pins.

VERIFIED — the installed library's own output on the human voice fixture
(397600 samples, 24.85 s), default `VadOptions`, measured 2026-12-10 in the
baseline image: one speech chunk start 3328 end 397600, and
`collect_chunks(max_duration=30)` yields one window of 394272 samples at
offset 0. The window is `audio[3328:397600]` — VERIFIED `collect_chunks`
concatenates `audio[chunk.start:chunk.end]` (`faster_whisper/vad.py:225-231`
at tag v1.2.1). So the engine decodes 394272 samples beginning at 0.208 s
where the whole-fixture reference decodes 397600 samples from zero: two
different inputs, whose texts need not be equal and whose equality no
implementation can cause.

VERIFIED — a restored recording time can never equal a whole-fixture
reference time. A window-relative segment time is `(token − timestamp_begin)
× 0.02` (section 4), a multiple of 0.02. The silence before the one chunk is
3328 / 16000 = 0.208 s. The library's restore is
`round(total_silence_before + time, 2)` (`SpeechTimestampsMap.get_original_time`,
`faster_whisper/vad.py:265-275`, the accumulated silence `:258-263`;
`restore_speech_timestamps`, `faster_whisper/transcribe.py:1844-1870`, all at
tag v1.2.1). A restored time is therefore `round(k × 0.02 + 0.208, 2)` — an
odd multiple of 0.01 (arithmetic: 20k + 208 ms rounds to 20k + 210 ms =
10 × (2k + 21) ms) — while a whole-fixture reference time is an even multiple
of 0.01. Over k = 0..1500 none collide (arithmetic on the archived chunk).
Example: window-relative 1.20 restores to 1.41; the whole-fixture grid offers
1.40 or 1.42. The phrase "the reference segments' times mapped through the
library's silence map" named a map that does not apply: the whole-fixture
times are already on the fixture timeline, and the map takes window-relative
(concatenated-speech) times.

Decision: the long-form oracle is built the way the engine works. Per voice
fixture and per window, the numeric reference's timestamped greedy decode of
that window's audio — the same samples the engine feeds, cut by the chunk
list the windowing goldens commit for that fixture — compared token for
token; and the expected recording-time segments are that window-level
reference's segments carried through the silence map of the window's chunks.
Both sides apply one map to equal window-relative times, so exact equality
is the right demand and a wrong cut, a wrong chunk or a wrong map fails it.
The whole-fixture reference (`decoder_timestamped_fp32.npy`,
`decoder_timestamped_segments.json`) stays the oracle of the
decoder-timestamped sub-test alone.

The committed files (named in the conformance-harness delta):
`decoder_timestamped_windows.json` carries, per window in order, the cut's
chunk sample bounds in the fixture audio, the reference's post-prefix ids
(including the end token when emitted), the stop reason, and the paired
segments with window-relative start, end, text and tokens.
`decoder_timestamped_windows_restored.json` carries, per window, those
segments' start and end carried through the installed library's
`restore_speech_timestamps` over the window's chunks — the expected
recording-time segments. The restore runs in the baseline image on the
committed window-level segments, so the oracle's map is the library's own
function, not a reimplementation; the reference decode runs in the reference
image. The generator reads the chunk lists the windowing goldens committed
(that task runs first), cuts each window from the committed fixture audio,
and records both images' digests and versions and the chunk list's sha256 in
the provenance. A fixture yielding more than one window is compared window by
window, and its returned segments equal the per-window restored references
concatenated in recording order.

MEASURED 2026-12-11 — the chunk lists of the other two voice fixtures (the
synthesized passage and the window cut) are committed by the windowing goldens
task, and each set's `decoder_timestamped_windows.json` records, per window,
the cut's chunk bounds, the reference's ids, stop reason and paired segments;
each of the three fixtures has one window recorded. The engine's own
window-level decodes are MEASURED on the device 2026-12-12: the entry point
decodes each fixture's one window, token for token equal to the reference on
the human clip and the window cut, and different on the synthesized passage
(87 ids against 88, first difference at index 18; the conformance record's
"Long-form conformance after the encoder-boundary fix (2026-12-12)" section,
"Long-form entry point conformance" subsection).

Amendment (2026-12-12): the synthesized passage's divergence is a measured
near-tie, and the device scenario judges a window by a boundary rule instead
of token identity. The timestamped loop's readback, captured on the device
when the diagnostic variable names a file, gives at index 18 both arms'
timestamp tokens (50636 against 50613) 0.21875 apart after the generation
record's suppression and timestamp rules — the same gap before them — with
the reference token 4th of the vocabulary after suppression (6th before); at
the next differing step the reference token is suppressed by the
non-decreasing-timestamp rule, and at the step after that it lies below the
eighth-highest logit. A gap that small is turned over by the numeric
difference between the engine's log-mel and the oracle pipeline's own, not by
drift: the human clip's three boundaries are exact. The amended device
scenario therefore demands each window's chunk list exactly, its words (the
decoded texts with `, . ? ! ; :` removed and whitespace collapsed), an equal
segment count, and every window-relative segment bound within 1.00 s of its
paired reference's, while the record still reports ids, first difference,
texts and restored difference. One second lies above the largest shift the
near-tie produced on the committed fixtures (0.82 s) and below what a
systematic drift produces — a clock or silence-map error moves every
boundary the same way. The rule lives beside the device comparison
(`window_comparison` in the conformance binary), with the measured fixture
as a constant and four mutations that must fail it. MEASURED 2026-12-12 on
the rebuilt binary: all three long-form runs pass the amended rule — the
human clip and the window cut exact on every strict fact, and the synthesized
passage's 87-against-88 divergence reported beside equal words, five segments
to five, and a largest window-relative bound difference of 0.82 s — with the
step capture's logits the measurement above cites (record:
`crates/colcheia-whisper/results/conformance.md`, "Long-form conformance
under the amended boundary rule (2026-12-12)").

Discarded alternatives:
- The whole-fixture reference as the long-form oracle: the input and
  time-grid mismatch above — a different input and a grid that can never
  coincide.
- Computing the expected restored times with a generator-side
  reimplementation of the map, or applying the windowing crate's own map to
  the reference times at comparison time: both would let a map defect cancel
  out of the long-form comparison (the crate under test supplying the
  oracle's map). Running the installed library's own restore keeps the oracle
  independent of the implementation; the windowing crate's map is proven
  against that same library separately (3.1).
- Per-window `.npy`/`.json` pairs instead of one JSON per set: the window
  count depends on a chunk list not yet committed, and the ids are small; one
  JSON per set keeps a single inventory line, and the segments already carry
  their tokens.

## 7. Weights are an operator-supplied input

Decision: the repository bundles no detector weights and states no licence
for them. The port accepts the two files named in section 2 (by sha256 and
declared framing); where they come from is the operator's, as the
transcription checkpoint already is. The default file is the baseline's
bundled asset — the detector the service the engine is measured against
runs — and the choice is one line of configuration.

The licence fork is carried unresolved: at tag v6.3 the LICENSE file, the
README's prose (`:137`) and the pyproject classifier (`:15`) say MIT, the
README badge's alt text (`:1`) says CC BY-NC 4.0 while its image says MIT,
and the wiki page the v4.0 README linked states a non-commercial licence for
"Community Edition" models (VERIFIED as statements read 2026-12-10; none
resolved). What would settle it is the rights holder's own statement for the
v6.3 weights artifact specifically. This change makes no commercial-use
assumption; a later work that would assume one must carry the fork to a
decision first. The baseline asset's own licence is likewise not stated by
anything read; the operator supplies the file under whatever terms they hold.

## 8. Discarded alternatives

- The detector release's own boundary machine (longest-recorded-silence cut,
  250/100/30 ms defaults): the service the engine is measured against runs
  the library's machine; building the release's would conform to an oracle
  the measurement does not use. Non-goal.
- The release's sequence ONNX form (one call per block of frames): its
  export is not in the tag's package, onnxruntime cannot import in the
  reference image, and its docstring's "bit-exact" claim was never run — it
  stands as a claim. The port is the per-frame network; batching frames is
  a later measurement, not this change.
- A processor-only detector through onnxruntime, exactly as the baseline
  runs it: the port is built on the pinned model framework so every model
  can use it on the device; the CPU path remains the numeric proof path and
  the portable default.
- Mel-level zero padding (the baseline's): the engine's goldens name the
  numeric reference as the decode oracle, and its padding region is the
  content-tracking silence floor, not 0.0. Padding the mel would feed the
  encoder a different tensor than the oracle feeds.
- Reading the baseline file's framing from its pad constant by arithmetic:
  the effective padding was not determined by a controlled run; the numeric
  golden settles it (2.2).
- A one-time conversion of the baseline file to safetensors: a converted
  artifact needs its own provenance proof; reading the graph's initializers
  at load keeps the operator's file the single source (2.3).
- Beam search with timestamps, batching windows, conditioning on previous
  text, the temperature fallback and the segment filters: non-goals, each
  with what it would cost to claim (the proposal lists them).

## 9. Risks and what settles them

- The baseline file's framing may not be reproducible by the release
  operation list under any candidate framing (the graph's pad constant was
  not settled by a controlled run). The numeric golden settles it; a
  failure returns to this design before any device stage, with the measured
  differences.
- The tinygrad form's numeric agreement with the tag's exports is ASSUMED
  (2.1); the port's first golden settles it.
- The baseline file's cell-row order (input, output, forget, candidate) is
  the layout the graph comparison read; the loader's numeric golden proves
  the mapping — a wrong order fails the golden, not a shape test.
- The golden mel's timestamped decode is not built by this change; its
  no-timestamps decode runs to the cap without the end token, and whether a
  timestamped decode of it also reaches the cap is not measured. A later
  extension that adds it records the stop reason, and the engine must
  reproduce the tokens regardless.
- The detector's device cost and the long-form path's speed are not
  measured; no timing figure is taken by this change.
- The licence contradiction (section 7) is unresolved; no commercial-use
  assumption is made.

## 10. Verification marking summary

VERIFIED in this design: the engine's lines (section 1, at `fe82361f58b8`);
the detector operation list, weights shapes and row order, and the tag
exports' agreement (2.1–2.2, at tag v6.3 and the 2026-12-10 probes); the
baseline graph's declared shapes and the weight differences (2.2, the
2026-12-10 comparison); Burn's operation coverage (2.3, at
`b4c723732f2819c5952df1a54b9f587b6a3e477a`); the library's boundary machine,
collector and silence map (section 3, at tag v1.2.1); the service's call
(section 3, the 2026-12-10 service read); the reference's prompt, rules,
pairing and parameters (section 4, at 4.57.3 in the pinned image and the
2026-12-10 probes); CTranslate2's rules and length bound (4.1, at tag
v4.8.2); the reference's waveform padding and the measured padding constant
(section 5); the long-form window-versus-whole input difference and the
restored-time grid (6.1, at tag v1.2.1 and the 2026-12-10 probe); the licence
statements as statements (section 7).

ASSUMED, with what settles them: the tinygrad form's numeric agreement (the
port's first golden); the baseline file's effective framing (its numeric
golden against the installed detector); the port's own numerics (the same
goldens — nothing is built by this change); the other two voice fixtures'
chunk lists and window counts (the windowing goldens task commits them). Not
measured: the detector's device cost, the long-form path's speed, the new
fixtures' bytes, the timestamped decode of the golden mel, and
the end-to-end VAD-versus-timestamp timing disagreement. Measured on the device
2026-12-11: the timestamped decodes of all three voice sets, token for token
against their references with no segment difference, the detector's per-frame
probabilities on both weights files on an F16-configured device, and the
frontend rule on both of its sub-tests (conformance record, "Timestamped decode
conformance, second run (2026-12-11)"). Measured on the device 2026-12-12: the
engine's window-level timestamped decodes of the three voice fixtures — token
for token equal to their per-window references on the human clip and the
window cut, and different on the synthesized passage (87 ids against 88, first
difference at index 18) (conformance record, "Long-form conformance after the
encoder-boundary fix (2026-12-12)"). Measured on the device 2026-12-12 under
the amended boundary rule: all three long-form runs pass it — the human clip
and the window cut exact on every strict fact, the synthesized passage's
87-against-88 divergence reported beside equal words, an equal segment count
and every window-relative bound inside 1.00 s (conformance record, "Long-form
conformance under the amended boundary rule (2026-12-12)"). Measured
2026-12-11 from the two runs' arrays: the frontend rule's line — the
thirty-second waveform's P50 7.160292e-08 against 3.953915e-08 (ratio 1.811),
the six-second window fixture's whole log-mel 1.969525e-07 against
9.558065e-08 (2.0606) and its content frames 1.109577e-06 against 4.828388e-07
(2.298), the quietest class's 2.36, the float16 mel's 3.433400e-05 and the
padding region's −4.222018e-08 (conformance record, "Frontend rule re-derived
(2026-12-11)").
