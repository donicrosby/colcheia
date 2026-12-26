//! Container audio decode and resampling to the engine rate.
//!
//! The decode path reads a container upload packet by packet, downmixing to
//! mono and resampling to the engine rate as packets arrive, so the whole
//! clip is never held at its source rate.
//!
//! The crate names no model and depends on no model crate.

pub mod decode;
pub mod resample;

pub use decode::{decode, decode_and_resample, DecodeError, DecodeOutcome, DecodedAudio};
pub use resample::{resample, ENGINE_RATE};
