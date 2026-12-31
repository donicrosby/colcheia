# Fixed-shape inference design

## Context

VERIFIED - `openspec/specs/speech-windowing/spec.md` sets no minimum speech
length. Its collector defaults to a 30-second maximum but intentionally leaves
a single oversized chunk unsplit. The long-form pipeline defaults the speech
cut to 30 seconds; an overridden cut can still yield an oversized window.
`crates/colcheia-executor/src/pipeline.rs` creates a `[1, actual_samples]`
device tensor before calling the frontend and skips empty windows.

VERIFIED - `WhisperFrontend::log_mel_f32` in
`crates/colcheia-whisper/src/frontend.rs` pads on the device to the checkpoint's
`n_samples` before the STFT. `WhisperEncoder::forward_observed` consumes the
resulting mel and narrows its position table to the stem output length. The
encoder attention in `encoder/block.rs` and cross-attention in
`decoder/attention.rs` pass no padding mask. The pinned numeric reference
Transformers v4.57.3, `models/whisper/feature_extraction_whisper.py`, pads the
waveform to the configured sample window before the STFT; its attention
primitive accepts a mask, but that does not establish that this model's
encoder and cross-attention apply a speech-padding mask or that changing the
mask preserves the reference output. A mask is not implemented in these
encoder and cross-attention entry points.

VERIFIED - `VoiceActivityDetector::score_recording` in
`crates/colcheia-voice-activity/src/streaming.rs` constructs one
`[frame_count, frame_samples]` tensor, encodes all rows at once, iterates
recurrence over them and concatenates the outputs for the head. A fixed
512-sample advance therefore does not make the current detector's device
tensors fixed-shape. The decoder receives a single token at batch one;
`KVCache::write_self` in `crates/colcheia-layers/src/cache.rs` narrows the
key and value to the current filled length. Its attention extent grows on
every step. `WhisperArchitecture::warmup` warms the frontend, encoder and one
cached decoder forward separately; it neither scores a recording nor runs the
full generation path.

VERIFIED - `colcheia_layers::attention_direct::attention` declines an
explicit mask and falls back to Burn's attention. A design that merely assumes
that masking is free, or that one early-EOS inference exercises a complete
cache, does not establish the desired property.

## Goals and non-goals

The served timestamped greedy path must use a finite set of device shapes
and warm every reachable one before readiness. Request count, waveform
length, token count and recording duration may remain dynamic on the host.
The device path stays backend-agnostic; no runtime is named or excluded.
Existing frontend, speech-windowing and long-form conformance remain binding.

Smaller waveform or encoder buckets are not introduced at the cost of the
existing reference. Full-window silent mel participates in the currently
specified model computation. Masking it, or shortening the input, changes
self-attention and cross-attention semantics; equivalence is ASSUMED, not
proved. No shorter encoder bucket is served by this change. Beam decoding,
new models and batching are outside the served contract here.

## Decisions

### Encoder and waveform bucket

Use one encoder-input bucket: `2 * max_source_positions` mel frames and the
checkpoint's `n_samples` waveform samples. For the existing 16 kHz Whisper
configuration these are 3,000 frames and 480,000 samples, covering 30 seconds;
the stride-two stem produces 1,500 encoder positions. This is the sole bucket,
never larger than the default 30-second window. It retains the content-tracking
silence floor and all 3,000 mel frames the existing reference requires.

For a nonempty window of `n` samples in `1..=n_samples`, concatenate its
speech chunks on the host and zero-pad the waveform to `n_samples` before
creating any device tensor. Carry `n` and the original chunk map on the host.
Run the existing full-window frontend and encoder, without masking silence
that the reference model attends to. Preserve generated tokens, segment
construction and timestamp restoration as currently specified; do not fabricate
text by clipping it at the artificial padding boundary. A short window uses
this same bucket. No-speech/empty windows produce no decode. A window above
`n_samples` receives the existing typed frontend refusal before any upload;
the collector's unsplit-oversize behavior is unchanged. A caller-selected
window maximum smaller than the bucket is a collector setting, not a new
model tensor size; the model window remains 30 seconds.

At one-sample granularity the maximum right padding is 479,999 samples,
29.9999375 seconds; this is the cost of preserving the existing full-context
reference. The request's actual duration is not inferred from the padded
tensor. All supported checkpoint limits are read from checkpoint records; a
checkpoint for which the waveform, mel, stem and position-table limits do not
agree fails startup with a typed configuration error. The stated frame and
sample numbers illustrate the existing checkpoint, not a requirement on every
architecture.

### Decoder position buckets and masks

Decode one token at a time at batch one. Derive the cache bucket ends by
retaining 16, 32, 64, 128 and 256 strictly below the configured target-position
capacity, then append that capacity. Deduplicate and sort. The existing
448-position configuration therefore serves 16, 32, 64, 128, 256 and 448
positions. A cache of length `L`, including the newly written token, uses
the smallest bucket at least `L`. The largest unused tail there is 191
positions, for `L = 257`. The generation cap still counts the forced prompt;
it is not rounded up, and EOS and timestamp suppression rules are unchanged.

Each self-attention layer has fixed full-capacity storage, but the view handed
to attention is bucket-sized, not `L`-sized. Maintain a bucket-sized boolean
mask that excludes every position `i >= L`, including uninitialized tail
values. A mask value is data, never a tensor extent or a compile-time shape.
The query remains `[1, heads, 1, head_dim]`, cross-attention receives the
full encoder positions, and position lookup, cache updates, logits projection,
initial cross-cache population and reuse have fixed-size tensor operands.
Offset and `L` are scalar data; use fixed-size indexed reads/writes rather
than creating a variable-width slice or a shape-varying scalar tensor. Never
publish tokens after EOS or the requested cap. Warm up the actual masked
attention path, whether it uses a fused routine or the portable Burn fallback.
Cache reset clears logical state between windows, including cross-attention;
previous window data must never influence a later decode.

ASSUMED - masked bucket attention and fixed-size indexed cache operations
match the existing incremental decoder's tokens and numeric contract. The
implementation must prove this at each bucket transition and the final
position, including same-length adversarial padded values and cache reuse,
against the unbucketed decoder and existing conformance oracle. Failure
returns to the design, not a widened tolerance. Correct token-dependent
branch paths and actual kernel identifiers must be inventoried on the device;
finite high-level shapes alone do not prove finite kernel specialization.

### Detector rows

Retain the detector's 512-new-sample cadence and declared context and padding.
Use exactly one row per device invocation: construct its `[1, frame_samples]`
input on the host, encode, run one recurrent step carrying F32 state, apply
the head, and collect the one probability on the host. A final partial row
is zero-padded; empty input invokes no detector kernel. Preserve the existing
boundary machine's input framing and extra-frame rule. Do not concatenate a
request-sized tensor or upload a request-sized row count. A new recording
resets state; within a recording state and context survive each row. The
number of invocations is dynamic, not any invocation's shape.

ASSUMED - row-at-a-time scoring preserves the existing oracle tolerance,
chunk boundaries and state reset, and its throughput is acceptable. Prove
both against the current detector and long-form conformance before enabling
the serving change. The final row, a multi-row recording, empty input and
back-to-back recordings are separate proofs. The host-only audio decoder,
windowing, text processing, segment reporting and response formatting may
scale with request length; they must not create device tensors.

### Complete warm-up and readiness

After configuration and bind, load the model and allocate a fresh slot. Run a
full production-path warm-up for the one encoder bucket with a synthetic
fixed-length waveform and detector input, then drive the real incremental
loop through every position up to `max_target_positions` rather than relying
on synthetic audio to avoid EOS. Exercise production token selection,
suppression, logits readback, first cross-cache creation, subsequent reuse,
all decoder buckets, cache reset and the final partial detector row. Forced
warm-up continuation is test input to the real per-step path, not an
alternative no-op decoder. Synchronize completion, reset all state, and only
then mark the process ready. Log one metadata-only completion and duration for
each bucket, plus kernel compile events when compilation logging is enabled;
no waveform, transcript, prompt, access credential or token value is logged.
Warm-up failure ends startup with its typed cause; do not serve a partially
warmed engine. The host-test skip is excluded from this production guarantee.

The `probes` contract applies: `/health` remains 200 `healthy`, `/ready`
answers 503 `starting` throughout loading and warm-up, and transcription
requests receive 503 with `Retry-After`. Once all work completes, `/ready`
answers 200 `ready`. The listener-only build retains its existing contract.
Startup's blocking work must not prevent the listener or probe handlers from
running. This order supersedes the `engine-executor` design's older
bind-after-warm-up text, without changing probe response bodies.

ASSUMED - this exhaustive warm-up compiles the complete served kernel set on
a given device and no admitted request generates a new specialization. It is
not a fact until the device proof records the actual compile events in a cold
process and then observes none for unseen request lengths and every reachable
branch. Count distinct kernel identifiers and metadata per bucket, not one
compile event per bucket: many kernels can belong to a bucket and a shared
kernel can serve several buckets. Warm-cache startup may emit no compile
lines, but must execute the same coverage. The compile inventory is
session-local; no kernel identifier or raw recording is a metric label.

### Measurements and acceptance

The new complete warm-up duration on Strix Halo is **not measured**; neither
its cold nor warm value can be inferred from a single request. The existing
`crates/colcheia-whisper/results/startup-measurement-2026-12-24/README.md`
reports, for Whisper large-v3-turbo at batch one and F16 with autotune off,
old incomplete startup cold minimum/median 1.232/1.383 s and warm
1.076/1.128 s. The same record reports cold first-request minimum/median
172.4/179.2 s and warm 38.4/40.3 s for an approximately 3.7-second clip;
that time includes work not attributed per kernel. These are context, not an
estimate or upper bound for the proposed exhaustive warm-up. The startup
measurement had a pre-refactor baseline that could not serve requests.

Measure complete startup on the local shared device under the repository's
benchmark protocol: cold and warm cache, one warm-up and at least five
measured repetitions, minimum and median, with the same-session baseline,
checkpoint, precision and co-tenant state captured in run evidence. Record
first and repeated request latency for each detector and decoder boundary and
an unseen length. Compare equal workloads; no absolute latency can be
inferred just from their common bucket. Runtime compilation diagnostics must
be enabled and validated with a cold-start positive control; a zero file-count
delta is not evidence that no compilation happened. Capture bucket, operation,
shape, dtype, device specialization and compile events without input data.

## Risks and migration

- **Decoder masking and reference parity:** masked unused cache is not the
  same as masking actual waveform silence. Exercise every transition and the
  final position against the existing oracle; stop on a mismatch.
- **Detector throughput:** row-at-a-time processing may be slower than the
  present all-row path. Measure its cost and the end-to-end same-session
  performance gate; a regression is a finding, not a reason to reintroduce
  request-sized tensors.
- **Incomplete compilation logging:** a runtime may compile without the
  chosen log line. Cross-check the positive control, compile hook and kernel
  identities. If the backend cannot expose compilation, this guarantee is not
  verified there; do not report a pass from file counts.
- **Startup duration and failure:** exhaustive warm-up may take substantially
  longer than the old three-operation run. Configure probe budgets from the
  actual measurement. A failure keeps the server unready and ends startup.
- **Deployment:** land the device proof with the implementation. Existing
  request and output contracts remain; no compatibility flag selects a
  partially warmed production path. Rolling back the deployment rolls back
  the whole change rather than leaving a mixed mask/cache contract.
