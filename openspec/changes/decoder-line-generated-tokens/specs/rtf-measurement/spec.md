## ADDED Requirements

### Requirement: Every decoder-line record states each arm's generated token count

Every decoder-line record SHALL state, per repetition, each arm's generated token count as its raw records it. When the arms decode different lengths, the record SHALL say the line compares two transcriptions of the same audio, not the same decode. Any per-step figure derived for an arm whose timed call brackets encoder and decode together SHALL be labelled an estimate.

#### Scenario: Arms that end at different lengths
- **WHEN** a decoder-line session's arms generate different token counts in a repetition
- **THEN** the record's dated subsection states both arms' generated counts for that repetition from the raw's `generated` field and says the line compares two transcriptions of the same audio, not the same decode; in the session of 2026-12-08 the candidate generated 444 in every repetition and the baseline 221 in its first repetition and 224 in each of the other four
- Proved by: `crates/colcheia-whisper/results/rtf.md`, "Decoder line with the fused LayerNorm (2026-12-08)", the paragraph stating each arm's generated tokens; the session's raw JSONL is not published

#### Scenario: Equal counts are still stated
- **WHEN** a decoder-line session's arms generate equal token counts in every repetition
- **THEN** the record's dated subsection still states both arms' generated counts per repetition
- Proved by: the record's dated decoder-line subsection; no recorded session has equal counts, so nothing pins this branch until one runs

#### Scenario: A per-step figure on a bracketed arm is an estimate
- **WHEN** a per-step figure is derived for an arm whose timed call brackets encoder and decode together
- **THEN** the record labels it an estimate — arithmetic over an estimated decode time — distinct from the candidate's per-step figure, which is a division of its separately timed decode
- Proved by: the baseline's single sync bracket around `Whisper.generate` (`crates/colcheia-whisper/scripts/rtf_baseline.py`, `serve_decode`) and the runner's separate candidate decode timing (`crates/colcheia-whisper/scripts/run_rtf_measurement.py`, `main_decode`); record: `crates/colcheia-whisper/results/rtf.md`, the fused-LayerNorm paragraph labelling the baseline per-step an estimate
