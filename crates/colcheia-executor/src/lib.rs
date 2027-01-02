//! Shared, model-independent engine startup and execution primitives.
//!
//! The served speech line has been measured on the HIP runtime. CUDA and the
//! portable CPU runtime are not measured for that line; other runtimes remain
//! not measured rather than excluded.

mod architecture;
mod checkpoint;
mod checkpoints;
mod device;
mod error;
mod registry;
mod startup;
mod warmup;

pub mod decode;
pub mod pipeline;

pub use architecture::{Architecture, ArchitectureId, WarmupShape};
pub use checkpoint::{CheckpointSource, Revision};
pub use checkpoints::{
    fetch_detector_weights, fetch_detector_weights_with_git, fetch_detector_weights_with_hub,
    fetch_detector_weights_with_release, model_home, parse_detector_weights_source, test_support,
    CheckpointLoader, DetectorWeightsOrigin, DetectorWeightsOutcome, DetectorWeightsSource,
    GitFetchFailure, GitFileError, GitFileFetch, HubCheckpointLoader, HubFileFetch, LoaderRegistry,
    ReleaseAssetError, ReleaseHttp, TransientCause, WeightsCacheError, HUB_LOADER_NAME,
};
pub use device::first_present_device;
pub use error::{
    CaptureError, CheckpointResolveError, DecodeError, DetectorWeightsError, DeviceAbsence,
    ExecutorError, RequestError, RuntimeProbe,
};
pub use pipeline::{
    transcribe_long_form_composed, LongFormError, LongFormOptions, LongFormTimingEvent,
    TranscribedSegment, TranscribedWindow,
};
pub use registry::ArchitectureRegistry;
pub use startup::EngineStartup;
pub use warmup::prefix_step_shapes;
