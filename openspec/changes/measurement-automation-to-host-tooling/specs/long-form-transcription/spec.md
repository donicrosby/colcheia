# long-form-transcription delta

## MODIFIED Requirements

### Requirement: The long-form path's speed is judged by its same-session ratio to the standard

The long-form path SHALL be judged only by its same-session ratio to the
standard's own chunked transcription on each committed voice fixture. It meets
the standard's speed when every ratio is at or below 1.0; faster than real time
(RTF under 1.0) is the floor. While a ratio is above 1.0 the record SHALL state
the multiple and what remains to parity, and nothing SHALL describe the path as
meeting the standard's speed.

#### Scenario: The record states the multiple while a ratio is above 1.0
- **WHEN** the long-form timing record states a fixture's same-session ratio above 1.0
- **THEN** it states the multiple and what remains to parity, and no sentence describes the path as meeting the standard's speed
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Long-form line on the voice fixtures (2026-12-12)" — each fixture's ratio and its "slower than the standard" statement

#### Scenario: The floor is faster than real time
- **WHEN** the long-form line's real-time factor is read
- **THEN** RTF is elapsed time over the recording's audio seconds and the floor is RTF under 1.0; a ratio of the engine's time to the standard's above 1.0 is the speed multiple by which the line is slower
- Proved by: the runner's factor computation (`main_long_form` in the interleaved measurement runner, the measurement host's own tooling; RTF over `audio_seconds`) and the record's RTF columns

#### Scenario: Parity is every ratio at or below 1.0
- **WHEN** every committed fixture's same-session ratio is at or below 1.0
- **THEN** the path meets the standard's speed; while any ratio is above 1.0 it does not, and the record states the multiple and the remainder
- Proved by: the dated section "Long-form re-measure" of `crates/colcheia-whisper/results/rtf.md` (2026-12-14) — no recorded session has every ratio at or below 1.0
