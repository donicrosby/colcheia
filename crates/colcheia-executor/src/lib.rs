//! Shared, model-independent engine startup and execution primitives.
//!
//! The served speech line has been measured on the HIP runtime. CUDA and the
//! portable CPU runtime are not measured for that line; other runtimes remain
//! not measured rather than excluded.

mod device;
mod error;

pub use device::first_present_device;
pub use error::{DeviceAbsence, RuntimeProbe};
