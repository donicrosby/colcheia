use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::error::{io_error, json_error, ConfigError};

pub const CONFIG_FILE: &str = "config.json";
pub const GENERATION_FILE: &str = "generation_config.json";
pub const TOKENIZER_FILE: &str = "speech_tokenizer/config.json";

#[derive(Debug, Deserialize)]
pub struct ModelDocument {
    #[serde(flatten)]
    pub metadata: std::collections::BTreeMap<String, serde_json::Value>,
    pub architectures: Vec<String>,
    pub model_type: String,
    pub tts_model_type: String,
    pub tts_model_size: String,
    pub tokenizer_type: String,
    pub assistant_token_id: usize,
    pub im_start_token_id: usize,
    pub im_end_token_id: usize,
    pub tts_bos_token_id: usize,
    pub tts_eos_token_id: usize,
    pub tts_pad_token_id: usize,
    pub transformers_version: Option<String>,
    pub talker_config: TalkerDocument,
    pub speaker_encoder_config: Option<SpeakerEncoderDocument>,
    pub sample_rate: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct TalkerDocument {
    #[serde(flatten)]
    pub metadata: std::collections::BTreeMap<String, serde_json::Value>,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub num_code_groups: usize,
    pub text_vocab_size: usize,
    pub text_hidden_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub hidden_act: String,
    pub rope_theta: f64,
    pub rope_scaling: Option<RopeScalingDocument>,
    pub code_predictor_config: PredictorDocument,
    pub codec_bos_id: usize,
    pub codec_eos_token_id: usize,
    pub codec_pad_id: usize,
    pub codec_think_id: usize,
    pub codec_nothink_id: usize,
    pub codec_think_bos_id: usize,
    pub codec_think_eos_id: usize,
    pub spk_id: std::collections::BTreeMap<String, usize>,
    pub spk_is_dialect: std::collections::BTreeMap<String, serde_json::Value>,
    pub codec_language_id: std::collections::BTreeMap<String, usize>,
    pub position_id_per_seconds: Option<usize>,
    pub attention_bias: bool,
    pub attention_dropout: f64,
    pub initializer_range: f64,
    pub sliding_window: Option<usize>,
    pub use_cache: bool,
    pub use_sliding_window: bool,
    pub rope_scaling_type: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct RopeScalingDocument {
    pub interleaved: bool,
    pub mrope_section: Vec<usize>,
    pub rope_type: String,
    #[serde(rename = "type")]
    pub legacy_type: String,
}

#[derive(Debug, Deserialize)]
pub struct PredictorDocument {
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
    pub id2label: std::collections::BTreeMap<String, String>,
    pub label2id: std::collections::BTreeMap<String, usize>,
    pub pruned_heads: std::collections::BTreeMap<String, serde_json::Value>,
    pub do_sample: bool,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub repetition_penalty: f64,
    pub max_length: usize,
    pub attention_bias: bool,
    pub attention_dropout: f64,
    pub initializer_range: f64,
    pub is_decoder: bool,
    pub is_encoder_decoder: bool,
    pub num_beams: usize,
    pub num_beam_groups: usize,
    pub num_return_sequences: usize,
    pub length_penalty: f64,
    pub early_stopping: serde_json::Value,
    pub remove_invalid_values: bool,
    pub use_cache: bool,
    pub use_sliding_window: bool,
    pub tie_word_embeddings: bool,
    pub add_cross_attention: bool,
    pub max_window_layers: usize,
    pub model_type: String,
    pub sliding_window: Option<usize>,
    pub output_attentions: bool,
    pub output_hidden_states: bool,
    pub return_dict: bool,
    pub tie_encoder_decoder: bool,
    pub tf_legacy_loss: bool,
    pub torchscript: bool,
    pub use_bfloat16: bool,
    pub typical_p: f64,
    pub tokenizer_class: Option<String>,
    pub dtype: Option<String>,
    pub prefix: Option<String>,
    pub problem_type: Option<String>,
    pub sep_token_id: Option<usize>,
    pub task_specific_params: Option<serde_json::Value>,
    pub output_scores: bool,
    pub return_dict_in_generate: bool,
}

#[derive(Debug, Deserialize)]
pub struct GenerationDocument {
    #[serde(flatten)]
    pub metadata: std::collections::BTreeMap<String, serde_json::Value>,
    pub do_sample: bool,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub repetition_penalty: f64,
    pub max_new_tokens: usize,
    pub subtalker_dosample: bool,
    pub subtalker_temperature: f64,
    pub subtalker_top_k: usize,
    pub subtalker_top_p: f64,
}

#[derive(Debug, Deserialize)]
pub struct SpeechTokenizerDocument {
    #[serde(flatten)]
    pub metadata: std::collections::BTreeMap<String, serde_json::Value>,
    pub input_sample_rate: usize,
    pub output_sample_rate: usize,
    pub encode_downsample_rate: usize,
    pub decode_upsample_rate: usize,
    pub encoder_valid_num_quantizers: usize,
    pub decoder_config: DecoderDocument,
    pub encoder_config: EncoderDocument,
}

#[derive(Debug, Deserialize)]
pub struct DecoderDocument {
    #[serde(flatten)]
    pub metadata: std::collections::BTreeMap<String, serde_json::Value>,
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
    #[serde(rename = "vector_quantization_hidden_dimension")]
    pub vq_hidden_dim: usize,
    pub upsample_rates: Vec<usize>,
    pub upsampling_ratios: Vec<usize>,
    pub attention_bias: bool,
    pub attention_dropout: f64,
}

#[derive(Debug, Deserialize)]
pub struct EncoderDocument {
    #[serde(flatten)]
    pub metadata: std::collections::BTreeMap<String, serde_json::Value>,
    #[serde(rename = "_frame_rate")]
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
    #[serde(rename = "sampling_rate")]
    pub sample_rate: usize,
    pub kernel_size: usize,
    pub last_kernel_size: usize,
    pub num_filters: usize,
    pub norm_eps: f64,
    pub audio_channels: usize,
    pub compress: usize,
    #[serde(rename = "dilation_growth_rate")]
    pub dilation_growth: usize,
    pub upsample_groups: usize,
    #[serde(rename = "vector_quantization_hidden_dimension")]
    pub vq_hidden_dim: usize,
    pub use_conv_shortcut: bool,
    pub use_streaming: bool,
    pub normalize: bool,
    pub use_causal_conv: bool,
    pub upsampling_ratios: Vec<usize>,
    pub attention_bias: bool,
    pub attention_dropout: f64,
    pub initializer_range: f64,
    pub layer_scale_initial_scale: f64,
    pub max_position_embeddings: usize,
    pub num_residual_layers: usize,
    pub pad_mode: String,
    pub residual_kernel_size: usize,
    pub rope_theta: f64,
    pub trim_right_ratio: f64,
    pub use_cache: bool,
    pub transformers_version: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct SpeakerEncoderDocument {
    #[serde(flatten)]
    pub metadata: std::collections::BTreeMap<String, serde_json::Value>,
    pub enc_dim: usize,
}

#[derive(Debug)]
pub struct CheckpointConfig {
    pub model: ModelDocument,
    pub generation: GenerationDocument,
    pub tokenizer: SpeechTokenizerDocument,
}

impl CheckpointConfig {
    pub fn from_checkpoint_dir(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let model = read_json::<ModelDocument>(path.join(CONFIG_FILE), CONFIG_FILE)?;
        let generation =
            read_json::<GenerationDocument>(path.join(GENERATION_FILE), GENERATION_FILE)?;
        let tokenizer =
            read_json::<SpeechTokenizerDocument>(path.join(TOKENIZER_FILE), TOKENIZER_FILE)?;
        Ok(Self {
            model,
            generation,
            tokenizer,
        })
    }
}

fn read_json<T: for<'de> Deserialize<'de>>(
    path: PathBuf,
    file: &'static str,
) -> Result<T, ConfigError> {
    let contents = std::fs::read_to_string(&path).map_err(|error| io_error(file, error))?;
    serde_json::from_str(&contents).map_err(|error| json_error(file, "", error))
}
