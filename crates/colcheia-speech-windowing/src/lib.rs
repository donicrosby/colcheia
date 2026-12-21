//! Model-independent speech windowing over per-frame speech probabilities.
//!
//! Three stages, in order:
//!
//! * [`boundary`] turns per-frame speech probabilities into speech chunks by
//!   the ordered rules of the speed baseline library's speech-timestamp
//!   machine (v1.2.1, commit
//!   `65882eee9f5cdbeeb2d877f1131d48cf241b327d`, `vad.py:45-183`), with
//!   every option an explicit input;
//! * [`collector`] joins whole chunks into windows of at most a caller's
//!   maximum, one empty window when there is no speech (`vad.py:186-243`);
//! * [`map`] restores a window-relative segment time to recording time by
//!   adding back the silence the collector dropped (`vad.py:246-285`).
//!
//! The crate takes probabilities and sample indices. It depends on no tensor
//! library and no model's crate — `thiserror`, for its own typed error, is its
//! only dependency — and no model is named anywhere in it.

#![forbid(unsafe_code)]

pub mod boundary;
pub mod collector;
pub mod error;
pub mod map;

pub use boundary::{frame_count, padded_length, speech_chunks, BoundaryOptions, FRAME_SAMPLES};
pub use collector::{collect_window_cuts, collect_windows, Window, DEFAULT_MAX_WINDOW_SECONDS};
pub use error::WindowingError;
pub use map::SilenceMap;

/// One speech chunk: half-open sample bounds in the recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpeechChunk {
    /// First sample of the chunk.
    pub start: usize,
    /// Sample one past the last sample of the chunk.
    pub end: usize,
}
