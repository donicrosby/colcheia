## MODIFIED Requirements

### Requirement: The probe aborts a run that breaches its budgets
The probe SHALL abort the run with SIGTERM and exit code 124 when the RSS
exceeds its budget (default 3 GiB), the GTT delta exceeds 6 GiB or
`MemAvailable` falls below 40 GiB. The GTT counter is box-wide, so a
co-tenant's own swing can abort a run that is nowhere near its budget.

#### Scenario: A budget breach aborts the run
- **WHEN** a single batch-16 forward ran under the 6 GiB GTT-delta budget, and
  again with the limit raised to 18 GB
- **THEN** the probe aborted at a GTT delta of 6.875 GB and again at 18.758 GB
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Peaks" (two probe runs, each recording its abort point and its budget; the raw probe records are not published)

### Requirement: Batched and incremental forwards agree within one F16 ulp at magnitude 1 at every observed layer

The teacher-forced forward and the one-position incremental steps MUST NOT be
required to be bitwise equal; at every observed layer (the embedding output and
the four block outputs) the per-element absolute difference MUST be at most
2^-10, one F16 ulp at magnitude 1, with no NaN and no Inf. The final-LayerNorm
difference MUST be recorded and never gated, the first diverging layer and
position MUST be reported, and the bound MUST NOT be keyed to each element's
own magnitude.

#### Scenario: Measured regression bound
- **WHEN** `whisper-conform decoder-cache-identity` compares the batched and incremental forwards
- **THEN** `layer_within_one_ulp` is `[true, true, true, true, true]` with `max_ulp_ratio` 1; the per-layer maxima are 0, 0.000244140625 (2^-12), 0.0009765625 (2^-10), 0.0009765625 (2^-10) and 0.000732421875 (3·2^-12); the first divergence is block 0 / position 0; the final-LayerNorm maximum is 0.0625 (2^-4); NaN 0, Inf 0
- Proved by: `whisper-conform decoder-cache-identity` (record: `results/conformance.md`, "Decoder cache-oracle restatement", recomputed from the run's recorded per-layer teacher-forced and incremental arrays; the raw arrays are not published)

#### Scenario: Per-element local-ulp form does not hold
- **WHEN** the block-1 output's differences are measured in local ulps
- **THEN** the median element differs by about 2 local ulps and near-zero elements by up to 1024 local ulps, so the absolute bound is the assertion
- Proved by: the same record (a diagnostic recorded with the run, not a gate)
