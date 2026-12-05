//! Colcheia's Whisper encoder.
//!
//! The module tree mirrors the Whisper checkpoint's key hierarchy so the weight
//! loader is a one-to-one mapping modulo the stem rename and LayerNorm parameter
//! names: it strips `model.encoder.` and remaps these names into module paths (the
//! loader requirements in `openspec/specs/whisper-checkpoint-loader/spec.md`).

pub mod config;
pub mod decoder;
mod encoder;
mod frontend;
mod loader;

pub use config::{
    cross_check_safetensors_header, read_safetensors_header, ConfigError, WhisperCheckpointConfig,
    WhisperGenerationConfig, WhisperModelConfig, WhisperPreprocessorConfig,
};

pub use decoder::{
    greedy_decode, whisper_tokenizer, CacheError, DecoderPositions, KVCache, MultiHeadAttention,
    WhisperDecoder, WhisperDecoderBlock, WhisperTokenizer, EOS_TOKEN, MAX_TARGET_POSITIONS,
    N_DECODER_LAYERS, SOT_TOKEN, VOCAB_SIZE,
};

pub use encoder::{
    ConvStem, EncoderBlockStage, EncoderStage, EncoderTimingEvent, SelfAttention, WhisperEncoder,
    WhisperEncoderBlock,
};
pub use frontend::{FrontendError, WhisperFrontend};
pub use loader::{
    load_decoder, load_decoder_report, load_encoder, load_encoder_report, LoadCounts,
};
