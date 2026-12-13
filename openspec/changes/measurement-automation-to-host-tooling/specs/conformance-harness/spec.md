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
  limit
- **THEN** they peaked at 1.70–1.79 GB RSS and 1.56–1.80 GB GTT delta and
  completed; the frontend at 0.46 GB / 0.29 GB
- Proved by: the run table in `crates/colcheia-whisper/results/conformance.md`,
  "Memory and run evidence"

## REMOVED Requirements

### Requirement: The probe aborts a run that breaches its budgets

**Reason and migration**: the probe's RSS, GTT-delta and host-memory budgets are
the measurement host's own operational guard, not a requirement of the engine's
repository: it trips only when the memory in use on that host exceeds nine
tenths of the system's, and everything else it reads it records. The rule lives
where the tooling lives. The records keep the peaks they recorded
(`watchdog_peak`, `system_mem_used_fraction`), and the abort points the recorded
runs reached stay in the measured record.
