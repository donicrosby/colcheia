//! The architecture adapters: the executor's `Architecture` trait implemented
//! over each model crate's loader, decoder cache and warm-up.
//!
//! The model crate stays the only place that reads the checkpoint's records,
//! cross-checks the weight headers and loads the pieces; each module here maps
//! the executor's checkpoint source onto those calls and carries the model
//! crate's own error whole.

pub mod whisper;
