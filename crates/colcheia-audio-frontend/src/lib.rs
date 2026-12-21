//! Audio frontend: container decode, resampling to the engine rate, and
//! log-mel feature extraction.
//!
//! The decode path reads a container upload packet by packet, downmixing to
//! mono and resampling to the engine rate as packets arrive, so the whole
//! clip is never held at its source rate. The features module computes the
//! log-mel spectrogram in f32 from a parameterized sample window and the
//! embedded Hann window and mel filterbank, casting to F16 at the output.
//!
//! The crate names no model and depends on no model crate; callers map their
//! configuration records to the modules' plain numeric parameters.

pub mod decode;
pub mod features;
pub mod resample;

pub use decode::{decode, decode_and_resample, DecodeError, DecodeOutcome, DecodedAudio};
pub use features::{FrontendError, WhisperFrontend};
pub use resample::{resample, ENGINE_RATE};
