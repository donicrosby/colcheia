# long-form-transcription Delta

## ADDED Requirements

### Requirement: The composition reports each window's segments as it completes

The library SHALL offer an additive entry point,
`transcribe_long_form_reporting`, that composes exactly as
`transcribe_long_form` and calls a segment sink once per window, in window
order, with that window's recording-relative segments after its silence-map
restoration; the sink SHALL add no device work and no synchronization, and
the production entry points and the timing observer seam SHALL be unchanged.

#### Scenario: A no-op sink composes byte-identical output
- **WHEN** the reporting entry point runs with a no-op sink on the same recording, detector and options as the production call
- **THEN** the returned recording — segments, times and text — is byte-identical to the production call's, and the timing observer seam's events are unchanged
- Proved by: host tests `reporting_entry_point_matches_production_output` and `the_instrumented_path_pins_its_boundaries` in `crates/colcheia-whisper/src/long_form.rs`

#### Scenario: The sink receives each window's segments exactly once, in order
- **WHEN** the reporting entry point composes a multi-window recording
- **THEN** the sink is called once per window in window order, each call carrying that window's recording-relative segments after its silence-map restoration and before the next window begins, and the concatenation of the calls equals the returned recording's segments
- Proved by: host test `reporting_sink_receives_each_window_once` in `crates/colcheia-whisper/src/long_form.rs`
