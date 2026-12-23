//! Shared, model-independent engine startup and execution primitives.
//!
//! The served speech line has been measured on the HIP runtime. CUDA and the
//! portable CPU runtime are not measured for that line; other runtimes remain
//! not measured rather than excluded.

mod architecture;
mod checkpoint;
mod device;
mod error;
mod registry;
mod startup;

pub mod decode;
pub mod pipeline;

pub use architecture::{Architecture, ArchitectureId, WarmupShape};
pub use checkpoint::{CheckpointSource, Revision};
pub use device::first_present_device;
pub use error::{DecodeError, DeviceAbsence, ExecutorError, RuntimeProbe};
pub use pipeline::{
    transcribe_long_form_composed, LongFormError, LongFormOptions, LongFormTimingEvent,
    TranscribedSegment, TranscribedWindow,
};
pub use registry::ArchitectureRegistry;
pub use startup::EngineStartup;
