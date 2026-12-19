//! The `colcheia-audio-server` library: the startup configuration, the device
//! the server runs on, and the served-model listing.
//!
//! The transport and the transcription routes build on these modules; the
//! engine itself stays in `colcheia-whisper`.
//!
//! The served line has been measured on the ROCm runtime only; the CUDA
//! runtime and the portable CPU runtime are not measured for this server.

pub mod config;
pub mod device;
pub mod encode;
pub mod error;
pub mod intake;
pub mod models;
pub mod validate;
