//! Colcheia's Whisper encoder.
//!
//! The module tree mirrors the Whisper checkpoint's key hierarchy so the weight
//! loader is a one-to-one rename: the top-level `model.encoder.` prefix is
//! stripped and every remaining key is a module field path (spec
//! `spec/m1-whisper-encoder.md` §4, §4.6).

mod encoder;
mod frontend;
mod loader;

pub use encoder::{ConvStem, SelfAttention, WhisperEncoder, WhisperEncoderBlock};
pub use frontend::WhisperFrontend;
