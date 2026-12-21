use std::path::PathBuf;

/// How an architecture obtains its checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckpointSource {
    /// Load a checkpoint already present on disk.
    Local { path: PathBuf },
    /// Resolve a checkpoint reference through the selected loader.
    Remote {
        reference: String,
        revision: Revision,
    },
}

/// Revision selection for a remote checkpoint reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Revision {
    /// Resolve the latest revision available for the reference.
    Latest,
    /// Resolve the exact commit or tag supplied by the caller.
    Pinned(String),
}
