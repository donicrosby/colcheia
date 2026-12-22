//! Colcheia's Whisper encoder.
//!
//! The module tree mirrors the Whisper checkpoint's key hierarchy so the weight
//! loader is a one-to-one mapping modulo the stem rename and LayerNorm parameter
//! names: it strips `model.encoder.` and remaps these names into module paths (the
//! loader requirements in `openspec/specs/whisper-checkpoint-loader/spec.md`).

pub mod attention_direct;
pub mod config;
pub mod decoder;
mod encoder;
mod error;
pub mod layernorm_direct;
mod loader;
mod long_form;
pub mod provenance;

pub use config::{
    cross_check_safetensors_header, read_safetensors_header, ConfigError, WhisperCheckpointConfig,
    WhisperGenerationConfig, WhisperModelConfig, WhisperPreprocessorConfig,
};

pub use provenance::{
    expected_config_sha256, file_sha256, guard_config_provenance, sha256_hex, ProvenanceError,
    PINNED_CONFIG_SHA256,
};

pub use error::DecodeError;

pub use decoder::{
    beam_decode, build_timestamped_segments, decode_transcript, greedy_decode,
    greedy_decode_observed, greedy_decode_timestamped, greedy_decode_timestamped_with_length,
    greedy_decode_with_length, whisper_tokenizer, CacheError, DecodeWithSlot, DecoderPositions,
    KVCache, MultiHeadAttention, TimestampedSegment, WhisperDecoder, WhisperDecoderBlock,
    WhisperTokenizer,
};

pub use colcheia_audio_frontend::{FrontendError, WhisperFrontend};
pub use encoder::{
    ConvStem, EncoderBlockStage, EncoderStage, EncoderTimingEvent, SelfAttention, WhisperEncoder,
    WhisperEncoderBlock,
};
pub use loader::{
    device_configured_for_checkpoint, load_decoder, load_decoder_report, load_encoder,
    load_encoder_report, LoadCounts,
};
pub use long_form::{
    transcribe_long_form, transcribe_long_form_observed, transcribe_long_form_reporting,
    transcribe_long_form_windows, transcribe_long_form_windows_observed, transcribe_long_form_with,
    LongFormError, LongFormLoadError, LongFormOptions, LongFormPieces, LongFormTimingEvent,
    TranscribedSegment, TranscribedWindow,
};
