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

/// Configuration errors returned by beam-search construction.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ConfigError {
    /// The beam count must be positive.
    #[error("num_beams must be positive")]
    ZeroWidth,
    /// The length penalty must be finite and nonnegative.
    #[error("length_penalty must be finite and nonnegative")]
    InvalidLengthPenalty,
    /// The maximum length must exceed the prefix length.
    #[error("max_length must exceed the prefix length")]
    LengthBoundNotBeyondPrefix {
        /// The configured maximum total sequence length.
        max_length: usize,
        /// The number of tokens in the decoder prefix.
        prefix_len: usize,
    },
}
