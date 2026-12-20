# speech-windowing Delta

## ADDED Requirements

### Requirement: Windowing refuses invalid input with typed errors

The speech-windowing crate SHALL return a typed error from its own error
module when the input it is given cannot produce a silence map or speech
chunks, instead of panicking: constructing the silence map and deriving the
speech chunks SHALL each be fallible and typed.

#### Scenario: An empty recording is a typed refusal

- **WHEN** the silence map is constructed from zero speech chunks
- **THEN** construction returns a typed error and does not panic
- Proved by: host test `empty_silence_map_is_a_typed_error` in
  `crates/colcheia-speech-windowing` (planned; not built)

#### Scenario: Mismatched probabilities and frames are a typed refusal

- **WHEN** the speech chunks are derived from per-frame probabilities whose
  count differs from the frame count
- **THEN** the derivation returns a typed error and does not panic
- Proved by: host test `frame_count_mismatch_is_a_typed_error` in
  `crates/colcheia-speech-windowing` (planned; not built)
