//! Checkpoint resolution: the shared model home, the loader trait, the
//! loader registry, the hub-backed loader, and the detector-weights source
//! grammar.
//!
//! The checkpoint resolution is model-independent and lives here, never in a
//! model crate: a loader settles a source into the checkpoint directory the
//! architecture's own loader consumes, fetching only the files the
//! architecture names. Loaders register by open name; the hub-backed loader
//! is the first registration and serves by default.

mod cache;
mod detector_weights;
mod git;
mod home;
mod hub;
mod loader;
mod registry;
mod release;
#[doc(hidden)]
pub mod test_support;

pub use cache::WeightsCacheError;
pub use detector_weights::{
    fetch_detector_weights, fetch_detector_weights_with_git, fetch_detector_weights_with_hub,
    fetch_detector_weights_with_release, parse_detector_weights_source, DetectorWeightsOrigin,
    DetectorWeightsOutcome, DetectorWeightsSource, HubFileFetch,
};
pub use git::{GitFetchFailure, GitFileError, GitFileFetch, TransientCause};
pub use home::model_home;
pub(crate) use home::valid_pin;
pub use hub::{HubCheckpointLoader, HUB_LOADER_NAME};
pub use loader::CheckpointLoader;
pub use registry::LoaderRegistry;
pub use release::{ReleaseAssetError, ReleaseHttp};
