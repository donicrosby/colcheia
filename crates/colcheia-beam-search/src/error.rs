use thiserror::Error;

/// Why a [`BeamSearchConfig`] was rejected.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ConfigError {
    /// `num_beams` was zero.
    #[error("num_beams must be at least 1")]
    ZeroWidth,
    /// `length_penalty` was not finite, or was negative.
    #[error("length_penalty must be finite and non-negative")]
    InvalidLengthPenalty,
    /// `max_length` did not leave room for at least one generated token
    /// beyond the prefix.
    #[error("max_length {max_length} leaves no generated token beyond the prefix of {prefix_len}")]
    LengthBoundNotBeyondPrefix {
        /// The configured total length bound.
        max_length: usize,
        /// The forced prefix's length.
        prefix_len: usize,
    },
}
