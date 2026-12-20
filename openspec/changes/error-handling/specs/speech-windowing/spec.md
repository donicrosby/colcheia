# speech-windowing Delta

## ADDED Requirements

### Requirement: Windowing refuses invalid input with typed errors

The speech-windowing crate SHALL return a typed error from its own error
module when the input it is given cannot produce a silence map or speech
chunks, instead of panicking: constructing the silence map, collecting the
window cuts and deriving the speech chunks SHALL each be fallible and typed,
and no windowing derivation SHALL panic on a non-finite intermediate value.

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

#### Scenario: Out-of-order, overlapping or inverted chunks are typed refusals

- **WHEN** the silence map or the window cuts are derived from chunks that
  are out of order, overlapping, or inverted
- **THEN** the derivation returns a typed error and does not panic
- Proved by: host test `out_of_order_chunks_are_typed_errors` in
  `crates/colcheia-speech-windowing` (planned; not built)

#### Scenario: A zero sampling rate is a typed refusal

- **WHEN** the silence map is constructed with a sampling rate of zero
- **THEN** construction returns a typed error and does not panic
- Proved by: host test `zero_sampling_rate_is_a_typed_error` in
  `crates/colcheia-speech-windowing` (planned; not built)

#### Scenario: A non-finite intermediate never panics a derivation

- **WHEN** a value reaching the two-decimal rounding is non-finite
- **THEN** the rounding passes it through unchanged instead of panicking
- Proved by: host test `nonfinite_values_pass_through_rounding` in
  `crates/colcheia-speech-windowing` (planned; not built)
