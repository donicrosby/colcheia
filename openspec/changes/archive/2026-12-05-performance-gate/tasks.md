# Tasks

## 1. The delta

- [x] 1.1 Write the gate requirements: the three encoder shapes timed one GEMM at a time, rocBLAS against the CubeCL HIP matmul, the worst-shape ratio of medians at batch 4 and batch 16, and what a closed gate stops — Gate: `npx -y @fission-ai/openspec@2.2.0 validate performance-gate --strict` exits 0 and prints no warning, and every scenario names the record or harness that proves it.
- [x] 1.2 Write the measurement-protocol requirements: one timing method, ten warm-ups and five repetitions, records that name their conditions, co-tenant state, the fp32 reference and the baseline-relative numerics rule, raw records before a verdict, throwaway containers — Gate: the same strict validation passes.
- [x] 1.3 Write the comparison, encoder-line and consolidated-verdict requirements — Gate: the same strict validation passes.
- [x] 1.4 Read `spec/perf-gate.md` section by section against the delta and `design.md` so that every obligation is a requirement and every measurement is narrative — Gate: each section of the prose maps to a named requirement or to a part of the design, and the design's "Known gaps" names what the records left unmeasured.

## 2. The narrative

- [x] 2.1 Move the architecture, pin, container and entry-point facts into `design.md` with their sources — Gate: every external-behaviour claim in `design.md` is marked VERIFIED or ASSUMED and carries a tag, a commit or a record path.
- [x] 2.2 Record each measurement with its conditions and what it decided — Gate: every figure in `design.md` is the figure in `spec/perf-gate.md`, `crates/colcheia-whisper/results/rtf.md` or the evidence repository's records at the pin.
- [x] 2.3 Carry the risks and list the known gaps — Gate: each gap names the record that states it, and nothing unmeasured is written as built.

## 3. The change documents and the store gate

- [x] 3.1 Write `proposal.md` with Why, What Changes, Impact and Non-goals, naming the capability — Gate: `npx -y @fission-ai/openspec@2.2.0 validate performance-gate --strict` exits 0 with no warning.
- [x] 3.2 Run the spec gate and the commit-time checks — Gate: `scripts/openspec-validate.sh` prints `openspec: OK`; `uvx --from pre-commit pre-commit run --all-files` passes.
