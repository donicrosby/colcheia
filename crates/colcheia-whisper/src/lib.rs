//! Colcheia's Whisper encoder.
//!
//! The module tree mirrors the Whisper checkpoint's key hierarchy so the weight
//! loader is a one-to-one mapping modulo the stem rename and LayerNorm parameter
//! names: it strips `model.encoder.` and remaps these names into module paths (spec
//! `spec/m1-whisper-encoder.md` §4, §4.6).

mod encoder;
mod frontend;
mod loader;

pub use encoder::{
    ConvStem, EncoderBlockStage, EncoderStage, EncoderTimingEvent, SelfAttention, WhisperEncoder,
    WhisperEncoderBlock,
};
pub use frontend::WhisperFrontend;
pub use loader::load_encoder;
