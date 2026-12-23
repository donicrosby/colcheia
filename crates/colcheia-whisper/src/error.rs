//! Decode refusals for the cache-taking decode entry.

use thiserror::Error;

use crate::config::ConfigError;

/// What a decode through [`crate::decoder::DecodeWithSlot`] can refuse.
#[derive(Debug, Error)]
pub enum DecodeError {
    /// The checkpoint record cannot resolve the timestamped prefix or the
    /// timestamp range.
    #[error("the checkpoint record cannot resolve the decode's prefix")]
    Config {
        /// The model crate's configuration error.
        #[source]
        source: ConfigError,
    },
    /// The request is refused: an empty or out-of-vocabulary prefix, or a
    /// length bound outside the positional table.
    #[error("the decode request is refused: {0}")]
    Request(String),
    /// The timestamped loop refused the step's logits, or the step's logits
    /// could not be read back.
    #[error("the decode failed: {0}")]
    Decode(String),
    /// The optional logit-margin capture could not be opened or written.
    #[error("the logit-margin capture failed: {0}")]
    Capture(String),
}
