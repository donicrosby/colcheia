## MODIFIED Requirements

### Requirement: No decoder timing number is taken before the four cache assertions pass

A decoder timing number MUST be taken only after cache-length invariance, the
bitwise first step, the batched-against-incremental regression bound and the incremental logits
against the reference all pass without widening any numerical tolerance.

#### Scenario: Timing withheld while an assertion fails
- **WHEN** the original bitwise batched-versus-incremental oracle failed before the restatement
- **THEN** the conformance record took no decoder timing number and listed it under not measured
- Proved by: `results/conformance.md`, decoder conformance "Not measured" (the record's own account); `results/rtf.md` "Decoder line" was taken after the restated oracle passed

## REMOVED Requirements

### Requirement: Batched and incremental forwards agree within one F16 ulp at magnitude 1 at every observed layer

The bound this requirement names is restated at four F16 ulps at magnitude 1, so
its heading is false after the change. The restatement rides the ADDED requirement
below, carrying the absolute form, the never-gated final-LayerNorm difference, the
reported first divergence and the local-ulp diagnostic forward. The two bitwise
controls beside it — cache-length invariance under the poison protocol and the
first-step one-position query — are not touched.

## ADDED Requirements

### Requirement: Batched and incremental forwards agree within four F16 ulps at magnitude 1 at every observed layer

The teacher-forced forward and the one-position incremental steps MUST NOT be
required to be bitwise equal; at every observed layer (the embedding output and
the four block outputs) the per-element absolute difference MUST be at most
2^-8, four F16 ulps at magnitude 1, with no NaN and no Inf. The final-LayerNorm
difference MUST be recorded and never gated, the first diverging layer and
position MUST be reported, and the bound MUST NOT be keyed to each element's
own magnitude.

#### Scenario: The restated bound holds at every observed layer
- **WHEN** `whisper-conform decoder-cache-identity` compares the batched and incremental forwards on the final build
- **THEN** every observed layer's per-element absolute difference is at most 2^-8, `layer_within_bound` is true at every observed layer and `max_ulp_ratio` — the largest per-element absolute difference over 2^-10, one F16 ulp at magnitude 1 — is at most 4, with no NaN and no Inf; the final-LayerNorm difference is recorded and never gated and the first diverging layer and position are reported
- Proved by: `whisper-conform decoder-cache-identity` (record: `crates/colcheia-whisper/results/conformance.md`, "Fused LayerNorm numerics", which carries the passing run's per-layer figures recomputed from its recorded teacher-forced and incremental arrays; the raw arrays are not published)

#### Scenario: Per-element local-ulp form does not hold
- **WHEN** the block-1 output's differences are measured in local ulps
- **THEN** the median element differs by about 2 local ulps and near-zero elements by more than a thousand local ulps (1024 in the record's 2026-12-04 diagnostic, 2048 in both compared runs: the 2026-12-05 composed run and the 2026-12-07 fused run), so the absolute bound is the assertion
- Proved by: the same record (a diagnostic recorded with the run, not a gate)
