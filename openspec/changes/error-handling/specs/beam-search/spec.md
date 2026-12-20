# beam-search Delta

## ADDED Requirements

### Requirement: Search contract violations are typed errors

A beam step SHALL return a typed error from the crate's error module instead
of panicking when the step violates the search's contract, and the length
guard SHALL be a documented debug assertion that no legal call sequence can
reach.

#### Scenario: A stopped or under-supplied step is a typed refusal

- **WHEN** a step is taken after the search has stopped, or with fewer
  candidate lists than active beams
- **THEN** the step returns a typed error naming the violation and leaves
  the search unchanged
- Proved by: host test `step_contract_violations_are_typed_errors` in
  `crates/colcheia-beam-search` (planned; not built)

#### Scenario: A NaN candidate score is a typed refusal

- **WHEN** a consulted candidate's log-probability is NaN
- **THEN** the step returns a typed error and does not panic
- Proved by: host test `nan_candidate_is_a_typed_error` in
  `crates/colcheia-beam-search` (planned; not built)

#### Scenario: The length guard is unreachable by a legal sequence

- **WHEN** the caller honours the stop flag
- **THEN** the search never steps past its length cap, and the internal
  length guard is a debug assertion documented as such
- Proved by: host test `stepping_after_stop_is_refused` in
  `crates/colcheia-beam-search` and the guard's doc comment
  (planned; not built)
