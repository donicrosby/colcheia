# conformance-harness delta

## MODIFIED Requirements

### Requirement: Device runs execute under the memory probe
Each device run SHALL execute under the external memory probe in the measurement host's own tooling inside a
throwaway container with a memory limit and no swap. The probe SHALL sample the
process tree's RSS, the GTT delta against its start and the host
`MemAvailable` every 0.25 s and record every sample and a summary as JSONL
under `/tmp`, never committed.

#### Scenario: The guarded runs stayed inside their budgets
- **WHEN** the golden, frontend and property runs executed with the 12 GiB
  limit and the 3 GiB / 6 GiB budgets
- **THEN** they peaked at 1.70–1.79 GB RSS and 1.56–1.80 GB GTT delta and
  completed; the frontend at 0.46 GB / 0.29 GB
- Proved by: the run table in `crates/colcheia-whisper/results/conformance.md`,
  "Memory and run evidence"
