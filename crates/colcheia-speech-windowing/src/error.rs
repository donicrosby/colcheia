//! Typed errors produced by speech windowing.

use thiserror::Error;

/// Why the speech-windowing crate refused its input.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WindowingError {
    /// The silence map was constructed from zero speech chunks.
    #[error("the silence map needs at least one speech chunk")]
    EmptyChunks,
    /// A speech chunk started before the previous chunk ended: the chunks
    /// were out of order or overlapping.
    #[error("speech chunks are in order and do not overlap")]
    UnorderedChunks,
    /// A speech chunk's end was before its start.
    #[error("a speech chunk's end is not before its start")]
    InvertedChunk,
    /// The sampling rate was zero, so no sample count names a time.
    #[error("the sampling rate must be at least one sample per second")]
    ZeroSamplingRate,
    /// The probability count did not match the frame count of the recording.
    #[error("the machine takes one probability per padded frame ({frames} for {audio_length_samples} samples)")]
    FrameCountMismatch {
        /// The padded frame count the machine takes.
        frames: usize,
        /// The recording length in samples.
        audio_length_samples: usize,
    },
}
