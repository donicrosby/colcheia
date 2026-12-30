## Purpose

Bound the device tensor shapes used by served long-form transcription and
warm every reachable operation before the server declares itself ready, so a
request does not trigger kernel compilation.

## ADDED Requirements

### Requirement: Speech windows use a fixed full-context input

The served long-form path SHALL pad each nonempty model window on the host to
the checkpoint's configured sample window before creating a device tensor,
SHALL use the full reference-compatible encoder context at batch one, and
SHALL preserve the unpadded window metadata for output.

#### Scenario: A short window enters the smallest bucket

- **WHEN** a nonempty Whisper window is shorter than 30 seconds
- **THEN** it is zero-padded on the host to 480,000 samples and produces 3,000 mel frames; the complete log-mel including the content-dependent silence floor enters the encoder, while the original length and chunk map remain unchanged
- Proved by: nothing pins it until the host shape and frontend-short conformance tests run.

#### Scenario: A full window and an empty window

- **WHEN** the window has exactly the configured sample count, or is empty
- **THEN** the full window is not shortened and the empty window invokes no frontend or decoder
- Proved by: nothing pins host-side preparation until the full-window and no-speech composition tests run.

#### Scenario: An oversized unsplit chunk is refused

- **WHEN** the collector supplies a nonempty window longer than the model's configured sample window
- **THEN** the pipeline returns the existing typed frontend bound refusal before creating a window device tensor; it does not split or silently truncate the chunk
- Proved by: nothing pins the pre-upload refusal until the long-form boundary test runs.

#### Scenario: Output is not fabricated from padding

- **WHEN** a short window is decoded and its segments are restored to recording time
- **THEN** token selection, segment building and silence-map restoration follow the existing long-form contract, with no transcript emitted from artificial padding or silently truncated by guessed timestamp clipping
- Proved by: nothing pins the new path until the long-form conformance suite compares words, segment counts and times against the reference for short and full windows.

### Requirement: Decoder attention uses bounded position buckets

The incremental decoder SHALL select a finite cache-attention extent from the
checkpoint's target-position capacity and SHALL exclude all unfilled cache
positions with a data mask while preserving the original decoder's results.

#### Scenario: Every cache length maps to a bounded extent

- **WHEN** the target-position capacity is 448 and the filled length includes the current token
- **THEN** attention uses the smallest of 16, 32, 64, 128, 256 and 448 positions that holds the filled length, with batch one and one query token; the maximum unused tail is 191 positions
- Proved by: nothing pins the bucket mapping until host tests cover every boundary and length through capacity.

#### Scenario: Padding cannot affect a token

- **WHEN** unused cache slots contain different finite adversarial values at a bucket boundary
- **THEN** masked attention and generated tokens match the unbucketed decoder within its existing numeric rule, before and after each transition and at capacity
- Proved by: nothing pins masked cache behavior until decoder comparison and conformance tests run.

#### Scenario: Generation and reset retain their contracts

- **WHEN** generation reaches EOS or its configured total length, or a slot is reused for another window
- **THEN** no token beyond the original stop is emitted, prefix and timestamp rules are unchanged, and prior-window self- and cross-attention state cannot influence the next window
- Proved by: nothing pins the new cache path until host reset, EOS, length and window-isolation tests run.

### Requirement: Detector operations use a fixed row extent

The served detector SHALL score fixed-size framed rows in order with carried
context and recurrent state, and SHALL keep recording-length collections on
the host without creating recording-length device tensors.

#### Scenario: A recording has multiple rows and a partial final row

- **WHEN** a recording has multiple 512-new-sample frames with a partial last frame
- **THEN** each device input has one fixed frame and its declared context, the partial row is zero-padded, state is carried in order, and the returned probabilities and speech boundaries satisfy the existing detector and windowing oracle
- Proved by: nothing pins the changed serving path until host and device detector golden comparisons run.

#### Scenario: Empty input and the next recording

- **WHEN** the detector receives empty audio, then scores a new nonempty recording after a prior recording
- **THEN** empty input runs no detector kernel and the new recording starts with reset context and state
- Proved by: nothing pins the changed serving path until empty and repeated-recording tests run.

### Requirement: Readiness follows complete served-path warm-up

A production server SHALL execute every reachable fixed-shape served-path
operation before it reports readiness, and SHALL fail startup rather than
serve after a failed or incomplete warm-up.

#### Scenario: A probe arrives during warm-up

- **WHEN** configuration is accepted and model loading or warm-up is in progress
- **THEN** the bound listener answers `GET /ready` with 503 `starting` and `GET /health` with 200 `healthy`; transcription is refused 503 with `Retry-After`
- Proved by: nothing pins the complete warm-up transition until the probe and startup host tests run.

#### Scenario: Every decoder bucket is actually visited

- **WHEN** a cold-cache production startup warms the served model
- **THEN** it scores a fixed detector row, runs the complete waveform and encoder path, executes cross-cache creation and reuse, visits every decoder bucket through the configured position cap despite EOS, resets its state, and emits one metadata-only completion line per bucket
- Proved by: nothing pins complete coverage until the startup observer test and cold device compile inventory run.

#### Scenario: A startup failure never serves

- **WHEN** model loading, an operation or synchronization in warm-up fails
- **THEN** readiness never becomes 200, no transcription is admitted, and the process exits with its typed startup error
- Proved by: nothing pins the expanded failure path until the startup and probe tests run.

### Requirement: Warm requests perform no kernel compilation

After a complete production warm-up, an admitted request SHALL not compile a
kernel on a backend whose compile events are observable; compile coverage and
unmeasured backends SHALL be recorded without inferring success from cache
file counts.

#### Scenario: A previously unseen request length

- **WHEN** a cold process has completed warm-up and accepts a legal recording length not used in warm-up or earlier requests
- **THEN** the runtime compile-event log has no request-time compile event, and its same-workload first and repeated latencies are recorded without the startup compile cost
- Proved by: nothing pins this until the device compile-event and first-versus-repeat measurement runs.

#### Scenario: Bucket and kernel counts are auditable

- **WHEN** cold startup and requests covering every decoder boundary are captured with a validated compile-event source
- **THEN** the record lists each reachable bucket, distinct kernel identifier, operation, shape and dtype, reconciles startup events with the inventory, and contains zero request-time compile events; it does not assume one kernel per bucket
- Proved by: nothing pins the complete inventory until the cold device coverage run.

#### Scenario: Compilation observation is unavailable

- **WHEN** a backend does not expose a validated compile event source
- **THEN** its no-compilation property is recorded as not measured, not inferred from an unchanged persistent-cache file count
- Proved by: nothing pins the measurement report until backend coverage is reviewed.
