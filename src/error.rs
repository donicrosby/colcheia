//! Facade refusals:
//! - UnknownArchitecture refuses a lookup whose name carries no entry in the
//!   compile-time architecture list, naming the unknown name and the
//!   registered set.

use thiserror::Error;

/// Refusal to resolve an entry of the compile-time architecture list.
#[derive(Debug, Error)]
pub enum FacadeError {
    /// The looked-up name carries no entry in the compile-time list.
    #[error("unknown architecture `{name}`; registered architectures: {registered}")]
    UnknownArchitecture {
        /// The name that was looked up.
        name: String,
        /// The registered set, rendered for the refusal.
        registered: String,
    },
}
