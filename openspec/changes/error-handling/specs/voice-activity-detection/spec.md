# voice-activity-detection Delta

## ADDED Requirements

### Requirement: Detector failures are typed errors

The voice-activity crate SHALL carry every failure it can meet as a typed
error from its own error module and SHALL refuse invalid input with that
error instead of panicking. No signature in the crate SHALL carry
`Result<_, String>`.

#### Scenario: An unsupported LSTM configuration is a typed refusal

- **WHEN** the recurrent step receives an LSTM module that is batch-first,
  carries a cell clip, couples the input-forget gate, or reverses the
  sequence
- **THEN** the step returns a typed error naming the unsupported
  configuration and does not panic
- Proved by: host test `unsupported_lstm_flags_are_typed_errors` in
  `crates/colcheia-voice-activity` (planned; not built)

#### Scenario: A weights-derived gate layout violation is a typed refusal

- **WHEN** the recurrent step receives an uncoupled LSTM whose weights
  declare no forget gate
- **THEN** the step returns a typed error naming the missing gate and does
  not panic
- Proved by: host test `forget_gate_layout_is_a_typed_error` in
  `crates/colcheia-voice-activity` (planned; not built)

#### Scenario: A malformed weights file or graph is a typed load failure

- **WHEN** a weights file or ONNX graph violates the layout tables — a
  partial or renamed key set, a packed payload whose width is not a multiple
  of four, or a dimension that does not fit
- **THEN** the loader returns a typed load error naming the violation, its
  message carries no filesystem path, and no loader path returns a
  string-typed result
- Proved by: host test `malformed_weights_are_typed_load_errors` in
  `crates/colcheia-voice-activity`, and
  `git grep ', *String>' -- crates/colcheia-voice-activity/src` printing
  nothing (planned; not built)

#### Scenario: A guarded arithmetic invariant stays debug-only

- **WHEN** an internal invariant is already enforced by an explicit check
  that refuses the violating input with a typed error
- **THEN** the residual guard is a documented debug assertion, and no input
  reaches a release-mode panic
- Proved by: host test `packed_float_width_is_a_typed_error` in
  `crates/colcheia-voice-activity` and the guard's doc comment
  (planned; not built)
