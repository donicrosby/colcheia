# beam-search Delta

## ADDED Requirements

### Requirement: Search contract violations are typed errors

A beam step SHALL return a typed error from the crate's error module instead
of panicking when the step violates the search's contract, its internal
score orderings SHALL be total over every float value, and the length guard
SHALL be a documented debug assertion that no legal call sequence can
reach.

#### Scenario: A stopped or under-supplied step is a typed refusal

- **WHEN** a step is taken after the search has stopped, or with fewer
  candidate lists than active beams
- **THEN** the step returns a typed error naming the violation and leaves
  the search unchanged
- Proved by: host test `step_contract_violations_are_typed_errors` in
  `crates/colcheia-beam-search` (planned; not built)

#### Scenario: A non-finite candidate score is a typed refusal

- **WHEN** a consulted candidate's log-probability is NaN or infinite
- **THEN** the step returns a typed error and does not panic
- Proved by: host test `nonfinite_candidate_is_a_typed_error` in
  `crates/colcheia-beam-search` (planned; not built)

#### Scenario: Extreme scores order without panicking

- **WHEN** accumulated sums or normalized scores become non-finite through
  extreme finite inputs
- **THEN** both score orderings stay total and deterministic and no step
  panics
- Proved by: host test `extreme_scores_order_without_panicking` in
  `crates/colcheia-beam-search` (planned; not built)

#### Scenario: The length guard is unreachable by a legal sequence

- **WHEN** the caller honours the stop flag
- **THEN** the search never steps past its length cap, and the internal
  length guard is a debug assertion documented as such
- Proved by: host test `stepping_after_stop_is_refused` in
  `crates/colcheia-beam-search` and the guard's doc comment
  (planned; not built)
