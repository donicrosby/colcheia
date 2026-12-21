//! Errors returned by beam search.

use thiserror::Error;

/// Why a beam search step was refused.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StepError {
    /// The search had already stopped.
    #[error("step called after the search stopped")]
    SearchStopped,
    /// Fewer candidate lists were supplied than there are active beams.
    #[error("step {step} expects at least {needed} candidate lists, got {actual}")]
    TooFewCandidateLists {
        /// The current step number.
        step: usize,
        /// The number of candidate lists required.
        needed: usize,
        /// The number of candidate lists supplied.
        actual: usize,
    },
    /// A consulted candidate's log-probability was NaN or infinite.
    #[error("candidate log-probabilities must be finite")]
    NonFiniteLogProbability,
}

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
