//! The talker's shape, read from the checkpoint's configuration record.

use crate::config::TalkerFields;
use crate::error::{ConfigError, Qwen3TtsError};

/// The dimensions one talker decoder is built from.
///
/// The record's talker section carries them. The rotary sections come from its
/// rope scaling, which fixes the interleaved multi-section layout the talker
/// applies to its queries and keys.
#[derive(Debug, Clone, PartialEq)]
pub struct TalkerShape {
    /// The model width every layer keeps.
    pub hidden_size: usize,
    /// The width of the feed-forward network's inner layer.
    pub intermediate_size: usize,
    /// The number of decoder layers.
    pub num_hidden_layers: usize,
    /// The number of query heads.
    pub num_attention_heads: usize,
    /// The number of key and value heads the query heads are grouped over.
    pub num_key_value_heads: usize,
    /// The width of one head.
    pub head_dim: usize,
    /// The codec vocabulary the head reads logits over.
    pub codec_vocab_size: usize,
    /// The text vocabulary the text track's tokens are drawn from.
    pub text_vocab_size: usize,
    /// The width the text track's tokens are embedded at, before projection.
    pub text_hidden_size: usize,
    /// The longest sequence the rotary embedding is built for.
    pub max_position_embeddings: usize,
    /// The variance epsilon every RMSNorm uses.
    pub rms_norm_eps: f64,
    /// The rotary base frequency.
    pub rope_theta: f64,
    /// The interleaved rotary's section sizes, in half-head-width units.
    pub mrope_section: [usize; 3],
    /// The number of position ids one second of audio spans.
    pub position_id_per_seconds: Option<usize>,
}

impl TalkerShape {
    /// Read the shape from the record's talker section.
    ///
    /// The rotary sections are required: the talker carries an interleaved
    /// multi-section rotary, and a record without one describes a model this
    /// crate does not build.
    pub fn from_fields(fields: &TalkerFields) -> Result<Self, Qwen3TtsError> {
        let scaling = fields
            .rope_scaling
            .as_ref()
            .ok_or_else(|| ConfigError::missing("config.json", "talker_config.rope_scaling"))?;
        if !scaling.interleaved {
            return Err(ConfigError::unsupported(
                "config.json",
                "talker_config.rope_scaling.interleaved",
                scaling.interleaved,
                "the talker applies an interleaved multi-section rotary",
            )
            .into());
        }
        let mrope_section =
            <[usize; 3]>::try_from(scaling.mrope_section.as_slice()).map_err(|_| {
                ConfigError::unsupported(
                    "config.json",
                    "talker_config.rope_scaling.mrope_section",
                    format!("{:?}", scaling.mrope_section),
                    "the interleaved rotary carries exactly three sections",
                )
            })?;
        Ok(Self {
            hidden_size: fields.hidden_size,
            intermediate_size: fields.intermediate_size,
            num_hidden_layers: fields.num_hidden_layers,
            num_attention_heads: fields.num_attention_heads,
            num_key_value_heads: fields.num_key_value_heads,
            head_dim: fields.head_dim,
            codec_vocab_size: fields.vocab_size,
            text_vocab_size: fields.text_vocab_size,
            text_hidden_size: fields.text_hidden_size,
            max_position_embeddings: fields.max_position_embeddings,
            rms_norm_eps: fields.rms_norm_eps,
            rope_theta: fields.rope_theta,
            mrope_section,
            position_id_per_seconds: fields.position_id_per_seconds,
        })
    }
}
