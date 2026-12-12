# speech-windowing Specification

## Purpose

The model-independent speech-windowing machine: the speed baseline
library's speech-boundary rules turn per-frame probabilities into speech
chunks, whole chunks join into windows of at most a caller-supplied maximum,
and a silence map restores a window-relative segment time to recording time.
Every option is an explicit input; the crate takes probabilities and sample
indices and depends on no tensor library and no model's crate.

## Requirements

### Requirement: Speech boundaries follow the baseline library's machine

The boundary machine SHALL reproduce the speed baseline library's
speech-timestamp rules with every option an explicit input: threshold 0.5,
negative threshold max(threshold − 0.15, 0.01) when unset, no minimum speech
length, 2000 ms minimum silence, 400 ms speech pad, the legacy
maximum-speech cut, and input padding to a whole number of frames plus one
full frame.

#### Scenario: Chunks match the installed library on the named inputs
- **WHEN** the machine runs on the committed probability dumps of the named inputs (the three voice fixture audios and the constructed inputs)
- **THEN** its speech chunks equal the installed library's recorded chunks sample for sample, including the full extra 512-sample frame when the input length is already a multiple of 512
- Proved by: the host golden test `chunks_match_installed_library` in
  `crates/colcheia-speech-windowing/tests/golden.rs`, against the records the
  committed generator regenerates in the baseline image.

#### Scenario: Each ordered rule is exercised on constructed probabilities
- **WHEN** hand-computed probability sequences drive the machine: a speech start, a tentative end cleared by returning speech, the 98 ms prev_end tracking, the legacy cut with and without a tracked prev_end, a silence shorter and longer than the minimum, the tail rule, and the pad pass's split and full-pad branches
- **THEN** each produces the boundaries the library's ordered rules give (faster-whisper v1.2.1, commit 65882eee9f5cdbeeb2d877f1131d48cf241b327d, `faster_whisper/vad.py:45-183`), and the negative threshold defaults to max(threshold − 0.15, 0.01)
- Proved by: the per-rule host tests in
  `crates/colcheia-speech-windowing/src/boundary.rs` —
  `speech_start_and_tail_rule`, `returning_speech_clears_a_tentative_end`,
  `silence_shorter_than_the_minimum_does_not_end_the_chunk`,
  `silence_past_the_minimum_ends_the_chunk_and_full_pads_apply`,
  `legacy_cut_lands_at_a_tracked_prev_end`,
  `legacy_cut_trims_at_the_current_frame_without_prev_end`,
  `splits_a_gap_shorter_than_two_pads`,
  `already_framed_audio_takes_a_full_extra_frame`,
  `negative_threshold_defaults_to_the_rule` — and the golden test
  `rule_sequences_match_installed_library`.

#### Scenario: An option override changes the boundaries
- **WHEN** the minimum silence, the speech pad or the threshold is overridden from its default
- **THEN** the boundaries follow the override, with no option read from a hidden constant
- Proved by: `minimum_silence_override_moves_the_boundaries`,
  `speech_pad_override_moves_the_boundaries` and
  `threshold_override_moves_the_boundaries` in the crate's host tests.

### Requirement: Windows join whole speech chunks up to a maximum

The chunk collector SHALL join whole speech chunks in order into windows of
at most a caller-supplied maximum (default thirty seconds), never split a
chunk longer than the maximum, drop the silence between chunks inside a
window, and return one empty window when no speech is found.

#### Scenario: Windows match the installed library's collector
- **WHEN** the collector runs on the committed chunk lists of the named inputs at the default maximum and at an overridden maximum
- **THEN** each window's audio length, offset, duration and segment list equal the installed library's recorded `collect_chunks` output (faster-whisper v1.2.1, `faster_whisper/vad.py:186-243`), a chunk longer than the maximum occupies a window of its own unsplit, and the no-speech input yields one empty window with zero offset, duration and segments
- Proved by: the host golden test `windows_match_installed_library`, the
  constructed test `a_chunk_longer_than_the_maximum_is_never_split` and
  `no_speech_input_yields_one_empty_window`.

### Requirement: Segment times map from the window back to the recording

The silence map SHALL accumulate the dropped silence before each speech
chunk and map a window-relative segment time back to recording time by
adding the silence before its chunk, resolving the chunk by bisecting the
concatenated chunk ends (an end time on a boundary belongs to the chunk
that ends there), rounded to two decimals.

#### Scenario: Restored times match the installed library
- **WHEN** segment times in the concatenated-speech timeline are restored through the map built from the committed chunk lists
- **THEN** each restored start and end equals the installed library's `restore_speech_timestamps` output (faster-whisper v1.2.1, `faster_whisper/transcribe.py:1844-1870`, `faster_whisper/vad.py:246-285`), an end time landing exactly on a chunk boundary maps through the chunk that ends there, and the times are rounded to two decimals
- Proved by: the host golden test `restored_times_match_installed_library`,
  and `boundary_exact_end_belongs_to_the_chunk_that_ends_there` for the
  boundary rule.

### Requirement: The windowing crate is model-independent

The boundary machine, chunk collector and silence map MUST live in their
own workspace crate that takes probabilities and sample indices, names no
model, and depends on no tensor library and no model's crate.

#### Scenario: Host tests run with no model and no tensor library
- **WHEN** the crate's host tests run on constructed probabilities and chunk lists
- **THEN** they pass with no model and no device, `cargo tree -p colcheia-speech-windowing` lists no tensor library, and a source scan of the crate names no model
- Proved by: `cargo test -p colcheia-speech-windowing`, `cargo tree -p
  colcheia-speech-windowing` (the package and nothing beneath it) and the host
  test `source_names_no_model`, run in the pinned build image.
