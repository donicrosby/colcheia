//! Checkpoint resolution: the shared model home, the loader trait, the
//! loader registry, the hub-backed loader, and the detector-weights source
//! grammar.
//!
//! The checkpoint resolution is model-independent and lives here, never in a
//! model crate: a loader settles a source into the checkpoint directory the
//! architecture's own loader consumes, fetching only the files the
//! architecture names. Loaders register by open name; the hub-backed loader
//! is the first registration and serves by default.

mod detector_weights;
mod home;
mod hub;
mod loader;
mod registry;
#[doc(hidden)]
pub mod test_support;

pub use detector_weights::{
    fetch_detector_weights, fetch_detector_weights_with_git, fetch_detector_weights_with_hub,
    fetch_detector_weights_with_release, parse_detector_weights_source, DetectorWeightsOrigin,
    DetectorWeightsOutcome, DetectorWeightsSource, GitFetchFailure, GitFileFetch, HubFileFetch,
    ReleaseHttp, TransientCause,
};
pub use home::model_home;
pub(crate) use home::valid_pin;
pub use hub::{HubCheckpointLoader, HUB_LOADER_NAME};
pub use loader::CheckpointLoader;
pub use registry::LoaderRegistry;
