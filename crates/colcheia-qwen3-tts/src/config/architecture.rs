#[derive(Debug, Clone, PartialEq)]
pub struct ArchitectureConfig {
    pub speaker_encoder: SpeakerEncoderArchitecture,
    pub generation: GenerationArchitecture,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeakerEncoderArchitecture {
    pub mel_dim: usize,
    pub channels: [usize; 5],
    pub kernels: [usize; 5],
    pub dilations: [usize; 5],
    pub attention_channels: usize,
    pub res2net_scale: usize,
    pub squeeze_excitation_channels: usize,
    pub mel: MelArchitecture,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MelArchitecture {
    pub n_fft: usize,
    pub n_mels: usize,
    pub sample_rate: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub f_min: usize,
    pub f_max: usize,
    pub window: String,
    pub padding: String,
    pub center: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationArchitecture {
    pub min_new_tokens: usize,
    pub suppress_last_tokens: usize,
    pub allow_codec_eos: bool,
}

pub const SPEAKER_ENCODER_MEL_DIM: usize = 128;
pub const SPEAKER_ENCODER_CHANNELS: [usize; 5] = [512, 512, 512, 512, 1536];
pub const SPEAKER_ENCODER_KERNELS: [usize; 5] = [5, 3, 3, 3, 1];
pub const SPEAKER_ENCODER_DILATIONS: [usize; 5] = [1, 2, 3, 4, 1];
pub const SPEAKER_ENCODER_ATTENTION_CHANNELS: usize = 128;
pub const SPEAKER_ENCODER_RES2NET_SCALE: usize = 8;
pub const SPEAKER_ENCODER_SE_CHANNELS: usize = 128;
pub const MEL_N_FFT: usize = 1024;
pub const MEL_N_BINS: usize = 128;
pub const MEL_SAMPLE_RATE: usize = 24_000;
pub const MEL_HOP_LENGTH: usize = 256;
pub const MEL_WIN_LENGTH: usize = 1024;
pub const MEL_F_MIN: usize = 0;
pub const MEL_F_MAX: usize = 12_000;
pub const MIN_NEW_TOKENS: usize = 2;
pub const SUPPRESSED_TRAILING_TOKENS: usize = 1024;

impl Default for ArchitectureConfig {
    fn default() -> Self {
        Self {
            speaker_encoder: SpeakerEncoderArchitecture {
                mel_dim: SPEAKER_ENCODER_MEL_DIM,
                channels: SPEAKER_ENCODER_CHANNELS,
                kernels: SPEAKER_ENCODER_KERNELS,
                dilations: SPEAKER_ENCODER_DILATIONS,
                attention_channels: SPEAKER_ENCODER_ATTENTION_CHANNELS,
                res2net_scale: SPEAKER_ENCODER_RES2NET_SCALE,
                squeeze_excitation_channels: SPEAKER_ENCODER_SE_CHANNELS,
                mel: MelArchitecture {
                    n_fft: MEL_N_FFT,
                    n_mels: MEL_N_BINS,
                    sample_rate: MEL_SAMPLE_RATE,
                    hop_length: MEL_HOP_LENGTH,
                    win_length: MEL_WIN_LENGTH,
                    f_min: MEL_F_MIN,
                    f_max: MEL_F_MAX,
                    window: "hann".into(),
                    padding: "reflect".into(),
                    center: false,
                },
            },
            generation: GenerationArchitecture {
                min_new_tokens: MIN_NEW_TOKENS,
                suppress_last_tokens: SUPPRESSED_TRAILING_TOKENS,
                allow_codec_eos: true,
            },
        }
    }
}
