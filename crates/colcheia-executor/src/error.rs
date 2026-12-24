//! Executor refusals:
//! - DuplicateArchitecture refuses a second registration.
//! - ArchitectureMismatch refuses lookup with another engine type.
//! - UnknownArchitecture refuses an unregistered identifier.
//! - ArchitectureNotLoaded refuses engine access before loading.
//! - CacheNotAllocated refuses cache access before the slot's allocation.
//! - CacheAllocation carries the slot allocation's typed refusal.
//! - CacheReset carries the slot reset's typed refusal.
//! - ArchitectureLoad carries the loader's typed refusal.
//! - InvalidCommitRecord refuses a ref record or hub-reported commit that is
//!   not a full 40-hex sha.
//! - RefSymlink refuses a ref path that is a symlink.
//! - ModelHomeUnset refuses a resolution with no resolvable model home.

use burn::cubecl::RuntimeId;
use thiserror::Error;

/// Refusal to access an executor resource.
#[derive(Debug, Error)]
pub enum ExecutorError {
    /// The identifier is already registered.
    #[error("architecture `{id}` is already registered")]
    DuplicateArchitecture { id: crate::ArchitectureId },
    /// The identifier is registered to a different engine type.
    #[error("architecture `{id}` is registered with another engine type")]
    ArchitectureMismatch { id: crate::ArchitectureId },
    /// No architecture is registered under this identifier.
    #[error("unknown architecture `{id}`")]
    UnknownArchitecture { id: crate::ArchitectureId },
    /// The architecture has not loaded its engine yet.
    #[error("architecture `{id}` has not been loaded")]
    ArchitectureNotLoaded { id: crate::ArchitectureId },
    /// No cache slot has been allocated for this architecture.
    #[error("architecture `{id}` has no cache slot allocated")]
    CacheNotAllocated { id: crate::ArchitectureId },
    /// The registered architecture refused to allocate its cache slot.
    #[error("failed to allocate architecture `{id}` cache")]
    CacheAllocation {
        id: crate::ArchitectureId,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The registered architecture refused to reset its cache slot.
    #[error("failed to reset architecture `{id}` cache")]
    CacheReset {
        id: crate::ArchitectureId,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The registered architecture refused to load its engine.
    #[error("failed to load architecture `{id}`")]
    ArchitectureLoad {
        id: crate::ArchitectureId,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The name is already carried by a registered checkpoint loader.
    #[error("checkpoint loader `{name}` is already registered")]
    DuplicateLoader { name: String },
    /// No checkpoint loader is registered under this name.
    #[error("unknown checkpoint loader `{name}`")]
    UnknownLoader { name: String },
    /// The checkpoint loader refused to resolve the source before any load.
    #[error("checkpoint resolution refused")]
    CheckpointResolve {
        #[source]
        source: CheckpointResolveError,
    },
}

/// What refused a checkpoint resolution, named for the failure it carries.
#[derive(Debug, Error)]
pub enum CheckpointResolveError {
    /// The local checkpoint path does not exist or is not a directory.
    #[error("local checkpoint path `{path}` does not exist or is not a directory")]
    LocalUnavailable { path: std::path::PathBuf },
    /// A file the architecture names is absent from the local checkpoint.
    #[error("local checkpoint path `{path}` lacks `{file}`")]
    LocalFileMissing {
        path: std::path::PathBuf,
        file: String,
    },
    /// The remote reference is not a plain `owner/name` pair.
    #[error("checkpoint reference `{reference}` is not an `owner/name` pair")]
    InvalidReference { reference: String },
    /// The remote reference carries path characters; refused, not sanitized.
    #[error("checkpoint reference `{reference}` carries path characters")]
    UnsafeReference { reference: String },
    /// The pinned revision carries path characters; refused, not sanitized.
    #[error("checkpoint revision `{revision}` carries path characters")]
    UnsafeRevision { revision: String },
    /// The pinned revision names neither a full commit sha nor a tag name;
    /// the pin contract names tags and shas only.
    #[error("checkpoint revision `{revision}` is neither a full commit sha nor a tag name")]
    InvalidRevision { revision: String },
    /// A declared checkpoint file name carries path characters.
    #[error("checkpoint file `{file}` carries path characters")]
    UnsafeFileName { file: String },
    /// The revision could not be resolved to a commit the hub names.
    #[error(
        "revision `{revision}` of `{reference}` could not be resolved under the model home `{}`",
        home.display()
    )]
    UnresolvedRevision {
        reference: String,
        revision: String,
        home: std::path::PathBuf,
    },
    /// The home's `refs` record or the hub's reported commit is not a full
    /// 40-hex sha; the record is refused, never silently re-fetched over a
    /// tree another writer laid.
    #[error(
        "the commit recorded for `{reference}` at revision `{revision}` under the model home `{}` is not a full 40-hex sha",
        home.display()
    )]
    InvalidCommitRecord {
        reference: String,
        revision: String,
        home: std::path::PathBuf,
    },
    /// The `refs` path is a symlink; the ref is refused, never written
    /// through it.
    #[error(
        "the home's ref `{}` is a symlink; refusing to write through it",
        path.display()
    )]
    RefSymlink { path: std::path::PathBuf },
    /// No model home resolved: no hub cache variable and no user home.
    #[error(
        "no model home: no hub cache variable and no user home; the loader never caches under a world-writable directory"
    )]
    ModelHomeUnset,
    /// The fetch refused or failed; the client's error is the source.
    #[error(
        "fetching `{reference}` at revision `{revision}` into the model home `{}` failed",
        home.display()
    )]
    FetchFailed {
        reference: String,
        revision: String,
        home: std::path::PathBuf,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The hub client could not be constructed.
    #[error("the checkpoint loader's hub client could not be constructed")]
    ClientUnavailable {
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// An I/O operation on the model home refused.
    #[error("an I/O operation on `{}` refused", path.display())]
    HomeIo {
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// What one probed runtime answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeProbe {
    /// The build does not compile this runtime in.
    NotLinked {
        /// The runtime that was probed.
        runtime: RuntimeId,
    },
    /// The runtime is compiled in and this machine has no device of it.
    NoDevice {
        /// The runtime that was probed.
        runtime: RuntimeId,
        /// How many devices of that kind the runtime reports it has.
        available: usize,
    },
}

/// Why no accelerator device was found at startup.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[error("{}", format_probed(.probed))]
pub struct DeviceAbsence {
    pub(super) probed: Vec<RuntimeProbe>,
}

fn format_probed(probed: &[RuntimeProbe]) -> String {
    if probed.is_empty() {
        return "no accelerator device present: no accelerator runtime is compiled in".into();
    }
    let descriptions: Vec<String> = probed
        .iter()
        .map(|probe| match probe {
            RuntimeProbe::NotLinked { runtime } => {
                format!("the {runtime:?} runtime is not linked in this build")
            }
            RuntimeProbe::NoDevice { runtime, available } => {
                format!("the {runtime:?} runtime has no device ({available} present)")
            }
        })
        .collect();
    format!("no accelerator device present: {}", descriptions.join("; "))
}

impl DeviceAbsence {
    /// What each probed runtime answered, in probe order.
    pub fn probed(&self) -> &[RuntimeProbe] {
        &self.probed
    }
}

/// What a decode through [`crate::decode::DecodeWithSlot`] can refuse.
#[derive(Debug, Error)]
pub enum DecodeError {
    /// The model's configuration record cannot resolve the timestamped
    /// prefix or the timestamp range.
    #[error("the checkpoint record cannot resolve the decode's prefix")]
    Config {
        /// The model crate's configuration error.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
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
