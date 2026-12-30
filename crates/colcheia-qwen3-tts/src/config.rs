mod architecture;
mod files;
mod record;
mod validate;

pub use architecture::{
    ArchitectureConfig, GenerationArchitecture, MelArchitecture, SpeakerEncoderArchitecture,
};
pub use files::{CheckpointConfig, CONFIG_FILE, GENERATION_FILE, TOKENIZER_FILE};
pub use record::{
    CheckpointFields, ConfigSource, EncoderFields, GenerationFields, PredictorFields,
    PredictorSamplingConfig, Qwen3TtsConfig, RopeScalingFields, SamplingConfig,
    SpeakerEncoderFields, SpeechTokenizerFields, TalkerFields, TokenIds, VocoderFields,
};

pub use architecture::{
    MEL_F_MAX, MEL_F_MIN, MEL_HOP_LENGTH, MEL_N_BINS, MEL_N_FFT, MEL_SAMPLE_RATE, MEL_WIN_LENGTH,
    MIN_NEW_TOKENS, SPEAKER_ENCODER_ATTENTION_CHANNELS, SPEAKER_ENCODER_CHANNELS,
    SPEAKER_ENCODER_DILATIONS, SPEAKER_ENCODER_KERNELS, SPEAKER_ENCODER_MEL_DIM,
    SPEAKER_ENCODER_RES2NET_SCALE, SPEAKER_ENCODER_SE_CHANNELS, SUPPRESSED_TRAILING_TOKENS,
};
pub use validate::validate_config;
