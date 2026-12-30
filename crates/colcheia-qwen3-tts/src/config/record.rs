use std::collections::BTreeMap;

use super::architecture::ArchitectureConfig;
use crate::error::ConfigError;

use super::files::{
    CheckpointConfig, DecoderDocument, EncoderDocument, GenerationDocument, ModelDocument,
    SpeechTokenizerDocument,
};

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3TtsConfig {
    pub checkpoint: CheckpointFields,
    pub architecture: ArchitectureConfig,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointFields {
    pub source: ConfigSource,
    pub talker: TalkerFields,
    pub generation: GenerationFields,
    pub speech_tokenizer: SpeechTokenizerFields,
    pub speaker_encoder: Option<SpeakerEncoderFields>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigSource {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub tts_model_type: String,
    pub tts_model_size: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TalkerFields {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub num_code_groups: usize,
    pub predictor_vocab_size: usize,
    pub text_vocab_size: usize,
    pub text_hidden_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub hidden_act: String,
    pub rope_theta: f64,
    pub rope_scaling: Option<RopeScalingFields>,
    pub token_ids: TokenIds,
    pub speaker_ids: BTreeMap<String, usize>,
    pub speaker_dialects: BTreeMap<String, serde_json::Value>,
    pub language_ids: BTreeMap<String, usize>,
    pub position_id_per_seconds: Option<usize>,
    pub predictor: PredictorFields,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PredictorFields {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub num_code_groups: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub hidden_act: String,
    pub rope_theta: f64,
    pub rope_scaling: Option<serde_json::Value>,
    pub layer_types: Vec<String>,
    pub id2label: BTreeMap<String, String>,
    pub label2id: BTreeMap<String, usize>,
    pub pruned_heads: BTreeMap<String, serde_json::Value>,
    pub do_sample: bool,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub repetition_penalty: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RopeScalingFields {
    pub interleaved: bool,
    pub mrope_section: Vec<usize>,
    pub rope_type: String,
    pub legacy_type: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenIds {
    pub assistant: usize,
    pub im_start: usize,
    pub im_end: usize,
    pub tts_bos: usize,
    pub tts_eos: usize,
    pub tts_pad: usize,
    pub codec_bos: usize,
    pub codec_eos: usize,
    pub codec_pad: usize,
    pub codec_think: usize,
    pub codec_nothink: usize,
    pub codec_think_bos: usize,
    pub codec_think_eos: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerationFields {
    pub talker: SamplingConfig,
    pub predictor: PredictorSamplingConfig,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingConfig {
    pub do_sample: bool,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub repetition_penalty: f64,
    pub max_new_tokens: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PredictorSamplingConfig {
    pub do_sample: bool,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpeechTokenizerFields {
    pub input_sample_rate: usize,
    pub output_sample_rate: usize,
    pub encode_downsample_rate: usize,
    pub decode_upsample_rate: usize,
    pub encoder_valid_num_quantizers: usize,
    pub decoder: VocoderFields,
    pub encoder: EncoderFields,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VocoderFields {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub num_quantizers: usize,
    pub num_semantic_quantizers: usize,
    pub semantic_codebook_size: usize,
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub hidden_act: String,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub layer_scale_initial_scale: f64,
    pub latent_dim: usize,
    pub decoder_dim: usize,
    pub vq_hidden_dim: usize,
    pub vector_quantization_hidden_dimension: usize,
    pub upsample_rates: Vec<usize>,
    pub upsampling_ratios: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EncoderFields {
    pub frame_rate: f64,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub num_quantizers: usize,
    pub num_semantic_quantizers: usize,
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub hidden_act: String,
    pub sample_rate: usize,
    pub kernel_size: usize,
    pub last_kernel_size: usize,
    pub num_filters: usize,
    pub norm_eps: f64,
    pub audio_channels: usize,
    pub compress: usize,
    pub dilation_growth: usize,
    pub upsample_groups: usize,
    pub vq_hidden_dim: usize,
    pub use_conv_shortcut: bool,
    pub use_streaming: bool,
    pub normalize: bool,
    pub use_causal_conv: bool,
    pub upsampling_ratios: Vec<usize>,
    pub num_residual_layers: usize,
    pub pad_mode: String,
    pub residual_kernel_size: usize,
    pub trim_right_ratio: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeakerEncoderFields {
    pub enc_dim: usize,
    pub sample_rate: usize,
}

impl Qwen3TtsConfig {
    pub fn from_checkpoint_dir(path: impl AsRef<std::path::Path>) -> Result<Self, ConfigError> {
        let files = CheckpointConfig::from_checkpoint_dir(path)?;
        let result = Self::from_files(files)?;
        super::validate_config(&result)?;
        Ok(result)
    }

    pub fn from_files(files: CheckpointConfig) -> Result<Self, ConfigError> {
        let source = ConfigSource::from(&files.model);
        let model = &files.model;
        let talker = TalkerFields::from_doc(model);
        let generation = GenerationFields::from_doc(&files.generation);
        let speech_tokenizer = SpeechTokenizerFields::from_docs(&files.tokenizer);
        let speaker_encoder =
            model
                .speaker_encoder_config
                .as_ref()
                .map(|speaker| SpeakerEncoderFields {
                    enc_dim: speaker.enc_dim,
                    sample_rate: model
                        .sample_rate
                        .unwrap_or(files.tokenizer.output_sample_rate),
                });
        let checkpoint = CheckpointFields {
            source,
            talker,
            generation,
            speech_tokenizer,
            speaker_encoder,
        };
        let architecture = ArchitectureConfig::default();
        let result = Self {
            checkpoint,
            architecture,
        };
        super::validate_config(&result)?;
        Ok(result)
    }
}

impl From<&ModelDocument> for ConfigSource {
    fn from(value: &ModelDocument) -> Self {
        Self {
            architectures: value.architectures.clone(),
            model_type: value.model_type.clone(),
            tts_model_type: value.tts_model_type.clone(),
            tts_model_size: value.tts_model_size.clone(),
        }
    }
}

impl TalkerFields {
    fn from_doc(model: &ModelDocument) -> Self {
        let d = &model.talker_config;
        Self {
            num_hidden_layers: d.num_hidden_layers,
            hidden_size: d.hidden_size,
            intermediate_size: d.intermediate_size,
            num_attention_heads: d.num_attention_heads,
            num_key_value_heads: d.num_key_value_heads,
            head_dim: d.head_dim,
            vocab_size: d.vocab_size,
            num_code_groups: d.num_code_groups,
            predictor_vocab_size: d.code_predictor_config.vocab_size,
            text_vocab_size: d.text_vocab_size,
            text_hidden_size: d.text_hidden_size,
            max_position_embeddings: d.max_position_embeddings,
            rms_norm_eps: d.rms_norm_eps,
            hidden_act: d.hidden_act.clone(),
            rope_theta: d.rope_theta,
            rope_scaling: d.rope_scaling.as_ref().map(|r| RopeScalingFields {
                interleaved: r.interleaved,
                mrope_section: r.mrope_section.clone(),
                rope_type: r.rope_type.clone(),
                legacy_type: r.legacy_type.clone(),
            }),
            token_ids: TokenIds {
                assistant: model.assistant_token_id,
                im_start: model.im_start_token_id,
                im_end: model.im_end_token_id,
                tts_bos: model.tts_bos_token_id,
                tts_eos: model.tts_eos_token_id,
                tts_pad: model.tts_pad_token_id,
                codec_bos: d.codec_bos_id,
                codec_eos: d.codec_eos_token_id,
                codec_pad: d.codec_pad_id,
                codec_think: d.codec_think_id,
                codec_nothink: d.codec_nothink_id,
                codec_think_bos: d.codec_think_bos_id,
                codec_think_eos: d.codec_think_eos_id,
            },
            speaker_ids: d.spk_id.clone(),
            speaker_dialects: d.spk_is_dialect.clone(),
            language_ids: d.codec_language_id.clone(),
            position_id_per_seconds: d.position_id_per_seconds,
            predictor: PredictorFields {
                num_hidden_layers: d.code_predictor_config.num_hidden_layers,
                hidden_size: d.code_predictor_config.hidden_size,
                intermediate_size: d.code_predictor_config.intermediate_size,
                num_attention_heads: d.code_predictor_config.num_attention_heads,
                num_key_value_heads: d.code_predictor_config.num_key_value_heads,
                head_dim: d.code_predictor_config.head_dim,
                vocab_size: d.code_predictor_config.vocab_size,
                num_code_groups: d.code_predictor_config.num_code_groups,
                max_position_embeddings: d.code_predictor_config.max_position_embeddings,
                rms_norm_eps: d.code_predictor_config.rms_norm_eps,
                hidden_act: d.code_predictor_config.hidden_act.clone(),
                rope_theta: d.code_predictor_config.rope_theta,
                rope_scaling: d.code_predictor_config.rope_scaling.clone(),
                layer_types: d.code_predictor_config.layer_types.clone(),
                id2label: d.code_predictor_config.id2label.clone(),
                label2id: d.code_predictor_config.label2id.clone(),
                pruned_heads: d.code_predictor_config.pruned_heads.clone(),
                do_sample: d.code_predictor_config.do_sample,
                temperature: d.code_predictor_config.temperature,
                top_k: d.code_predictor_config.top_k,
                top_p: d.code_predictor_config.top_p,
                repetition_penalty: d.code_predictor_config.repetition_penalty,
            },
        }
    }
}

impl GenerationFields {
    fn from_doc(d: &GenerationDocument) -> Self {
        Self {
            talker: SamplingConfig {
                do_sample: d.do_sample,
                temperature: d.temperature,
                top_k: d.top_k,
                top_p: d.top_p,
                repetition_penalty: d.repetition_penalty,
                max_new_tokens: d.max_new_tokens,
            },
            predictor: PredictorSamplingConfig {
                do_sample: d.subtalker_dosample,
                temperature: d.subtalker_temperature,
                top_k: d.subtalker_top_k,
                top_p: d.subtalker_top_p,
            },
        }
    }
}

impl SpeechTokenizerFields {
    fn from_docs(d: &SpeechTokenizerDocument) -> Self {
        Self {
            input_sample_rate: d.input_sample_rate,
            output_sample_rate: d.output_sample_rate,
            encode_downsample_rate: d.encode_downsample_rate,
            decode_upsample_rate: d.decode_upsample_rate,
            encoder_valid_num_quantizers: d.encoder_valid_num_quantizers,
            decoder: VocoderFields::from(&d.decoder_config),
            encoder: EncoderFields::from(&d.encoder_config),
        }
    }
}

impl From<&DecoderDocument> for VocoderFields {
    fn from(d: &DecoderDocument) -> Self {
        Self {
            hidden_size: d.hidden_size,
            intermediate_size: d.intermediate_size,
            num_hidden_layers: d.num_hidden_layers,
            num_attention_heads: d.num_attention_heads,
            num_key_value_heads: d.num_key_value_heads,
            head_dim: d.head_dim,
            max_position_embeddings: d.max_position_embeddings,
            sliding_window: d.sliding_window,
            num_quantizers: d.num_quantizers,
            num_semantic_quantizers: d.num_semantic_quantizers,
            semantic_codebook_size: d.semantic_codebook_size,
            codebook_size: d.codebook_size,
            codebook_dim: d.codebook_dim,
            hidden_act: d.hidden_act.clone(),
            rms_norm_eps: d.rms_norm_eps,
            rope_theta: d.rope_theta,
            layer_scale_initial_scale: d.layer_scale_initial_scale,
            latent_dim: d.latent_dim,
            decoder_dim: d.decoder_dim,
            vq_hidden_dim: d.vq_hidden_dim,
            vector_quantization_hidden_dimension: d.vq_hidden_dim,
            upsample_rates: d.upsample_rates.clone(),
            upsampling_ratios: d.upsampling_ratios.clone(),
        }
    }
}

impl From<&EncoderDocument> for EncoderFields {
    fn from(d: &EncoderDocument) -> Self {
        Self {
            frame_rate: d.frame_rate,
            hidden_size: d.hidden_size,
            intermediate_size: d.intermediate_size,
            num_hidden_layers: d.num_hidden_layers,
            num_attention_heads: d.num_attention_heads,
            num_key_value_heads: d.num_key_value_heads,
            head_dim: d.head_dim,
            sliding_window: d.sliding_window,
            num_quantizers: d.num_quantizers,
            num_semantic_quantizers: d.num_semantic_quantizers,
            codebook_size: d.codebook_size,
            codebook_dim: d.codebook_dim,
            hidden_act: d.hidden_act.clone(),
            sample_rate: d.sample_rate,
            kernel_size: d.kernel_size,
            last_kernel_size: d.last_kernel_size,
            num_filters: d.num_filters,
            norm_eps: d.norm_eps,
            audio_channels: d.audio_channels,
            compress: d.compress,
            dilation_growth: d.dilation_growth,
            upsample_groups: d.upsample_groups,
            vq_hidden_dim: d.vq_hidden_dim,
            use_conv_shortcut: d.use_conv_shortcut,
            use_streaming: d.use_streaming,
            normalize: d.normalize,
            use_causal_conv: d.use_causal_conv,
            upsampling_ratios: d.upsampling_ratios.clone(),
            num_residual_layers: d.num_residual_layers,
            pad_mode: d.pad_mode.clone(),
            residual_kernel_size: d.residual_kernel_size,
            trim_right_ratio: d.trim_right_ratio,
        }
    }
}
