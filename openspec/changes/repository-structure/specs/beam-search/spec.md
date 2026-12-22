## MODIFIED Requirements

### Requirement: Each beam step synchronizes with the device exactly once

A beam step MUST run one batched forward over the beams, advance the cache
once, compute the log-softmax, the suppressions and each beam's top
`2 * num_beams` candidates on the device, and perform one readback of the
compact candidate lists; the search's selection, scoring, bookkeeping and stop
rule MUST run on the host, and the loop MUST NOT synchronize per beam.

#### Scenario: One readback per beam step
- **WHEN** a beam step runs
- **THEN** exactly one readback of the compact candidate lists follows the forward and the cache advance, the vocabulary-wide log-softmax, suppression and per-beam top-k having run on the device
- Proved by: code reading of `crates/colcheia-executor/src/decode.rs` (`beam_decode_with` and `beam_candidates`, driven from the whisper crate's `beam_decode` entry point) and the beam step's launch accounting in the conformance record (record: crates/colcheia-whisper-harness/results/conformance.md, "Beam conformance")
