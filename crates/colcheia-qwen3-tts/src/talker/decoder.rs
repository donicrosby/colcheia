//! The talker's decoder: pre-norm layers, the codec head, and the cache slot.

use burn::nn::{EmbeddingConfig, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::tensor::activation::silu;
use burn::tensor::{Device, Int, Tensor};
use colcheia_layers::cache::{CacheError, KVCache};

use super::attention::TalkerAttention;
use super::embedding::TalkerTextProjection;
use super::rotary::TalkerRotary;
use super::shape::TalkerShape;

/// The feed-forward network: a SwiGLU over the layer's post-attention norm.
#[derive(burn::module::Module, Debug)]
pub struct TalkerMlp {
    /// The gate projection.
    pub gate_proj: Linear,
    /// The value projection.
    pub up_proj: Linear,
    /// The output projection.
    pub down_proj: Linear,
}

impl TalkerMlp {
    /// `down(silu(gate(x)) * up(x))`.
    pub fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        let gate = silu(self.gate_proj.forward(hidden.clone()));
        self.down_proj.forward(gate * self.up_proj.forward(hidden))
    }
}

/// One pre-norm decoder layer.
#[derive(burn::module::Module, Debug)]
pub struct TalkerDecoderLayer {
    /// Normalization before attention.
    pub input_layernorm: RmsNorm,
    /// Grouped-query self-attention.
    pub self_attn: TalkerAttention,
    /// Normalization before the feed-forward network.
    pub post_attention_layernorm: RmsNorm,
    /// The feed-forward network.
    pub mlp: TalkerMlp,
}

impl TalkerDecoderLayer {
    /// Build a decoder layer with zero-filled projections from the record.
    pub fn new(shape: &TalkerShape, device: &Device) -> Self {
        Self {
            input_layernorm: rms_norm(shape.hidden_size, shape.rms_norm_eps, device),
            self_attn: TalkerAttention::new(
                device,
                shape.hidden_size,
                shape.num_attention_heads,
                shape.num_key_value_heads,
                shape.head_dim,
                shape.rms_norm_eps,
            ),
            post_attention_layernorm: rms_norm(shape.hidden_size, shape.rms_norm_eps, device),
            mlp: TalkerMlp {
                gate_proj: linear(shape.hidden_size, shape.intermediate_size, false, device),
                up_proj: linear(shape.hidden_size, shape.intermediate_size, false, device),
                down_proj: linear(shape.intermediate_size, shape.hidden_size, false, device),
            },
        }
    }

    /// Run the layer over `[batch, seq, hidden]`.
    ///
    /// `cache` follows [`super::decoder::TalkerDecoder::forward`]: `None` runs
    /// the whole sequence, `Some` writes one position into the layer's slot.
    pub fn forward(
        &self,
        hidden: Tensor<3>,
        rotary: &TalkerRotary,
        positions: &Tensor<3, Int>,
        layer: usize,
        cache: Option<&mut KVCache>,
    ) -> Result<Tensor<3>, CacheError> {
        let attended = self.self_attn.forward(
            self.input_layernorm.forward(hidden.clone()),
            rotary,
            positions,
            layer,
            cache,
        )?;
        let hidden = hidden + attended;
        let feed_forward = self
            .mlp
            .forward(self.post_attention_layernorm.forward(hidden.clone()));
        Ok(hidden + feed_forward)
    }
}

/// The talker's decoder backbone.
#[derive(burn::module::Module, Debug)]
pub struct TalkerModel {
    /// The text track's embedding table.
    pub text_embedding: burn::nn::Embedding,
    /// The codec track's embedding table for the talker's previous pick.
    pub codec_embedding: burn::nn::Embedding,
    /// The decoder layers.
    pub layers: Vec<TalkerDecoderLayer>,
    /// The final normalization.
    pub norm: RmsNorm,
}

/// The talker's decoder block.
#[derive(burn::module::Module, Debug)]
pub struct TalkerDecoder {
    /// The backbone.
    pub model: TalkerModel,
    /// Projection of the text track into the talker width.
    pub text_projection: TalkerTextProjection,
    /// Head emitting next-frame codebook-0 logits.
    pub codec_head: Linear,
    /// Interleaved multi-section rotary parameters.
    #[module(skip)]
    pub rotary: TalkerRotary,
    /// Model width.
    pub hidden_size: usize,
    /// Query heads.
    pub heads: usize,
    /// Key and value heads.
    pub kv_heads: usize,
    /// Per-head width.
    pub head_dim: usize,
}

impl TalkerDecoder {
    /// Load the decoder from the checkpoint's record and talker weights file.
    pub fn from_checkpoint(
        checkpoint: &crate::checkpoint::Qwen3TtsCheckpoint,
        device: &Device,
    ) -> Result<Self, crate::error::Qwen3TtsError> {
        let shape = TalkerShape::from_fields(&checkpoint.config().checkpoint.talker)?;
        super::weights::load_decoder(checkpoint.talker().path(), &shape, device)
    }

    /// Build the decoder's module tree with zero-filled projections, ready for
    /// a weight store to apply the checkpoint's tensors.
    pub fn new(shape: &TalkerShape, device: &Device) -> Self {
        let layers = (0..shape.num_hidden_layers)
            .map(|_| TalkerDecoderLayer::new(shape, device))
            .collect();
        Self {
            model: TalkerModel {
                text_embedding: EmbeddingConfig::new(shape.text_vocab_size, shape.text_hidden_size)
                    .with_initializer(Initializer::Zeros)
                    .init(device),
                codec_embedding: EmbeddingConfig::new(shape.codec_vocab_size, shape.hidden_size)
                    .with_initializer(Initializer::Zeros)
                    .init(device),
                layers,
                norm: rms_norm(shape.hidden_size, shape.rms_norm_eps, device),
            },
            text_projection: TalkerTextProjection {
                linear_fc1: linear(shape.text_hidden_size, shape.text_hidden_size, true, device),
                linear_fc2: linear(shape.text_hidden_size, shape.hidden_size, true, device),
            },
            codec_head: linear(shape.hidden_size, shape.codec_vocab_size, false, device),
            rotary: TalkerRotary::new(shape, device),
            hidden_size: shape.hidden_size,
            heads: shape.num_attention_heads,
            kv_heads: shape.num_key_value_heads,
            head_dim: shape.head_dim,
        }
    }

    /// Run the decoder over `inputs`, shaped `[batch, seq, hidden]`.
    ///
    /// With no cache, the whole sequence is attended at once. With a cache,
    /// `inputs` holds one position, written at `cache.len()`; the caller
    /// advances the cache after the call succeeds. `positions` is the
    /// three-row position index, shaped `[3, batch, seq]`.
    ///
    /// # Errors
    ///
    /// `CacheError::InvalidSelfInput` when `inputs` is empty, when the
    /// position index does not match `inputs`' batch and sequence, or when the
    /// cache refuses the written position; `CacheError::CapacityExceeded` when
    /// the cache has no room for it.
    pub fn forward(
        &self,
        inputs: Tensor<3>,
        positions: &Tensor<3, Int>,
        mut cache: Option<&mut KVCache>,
    ) -> Result<Tensor<3>, CacheError> {
        let [batch, seq, hidden] = inputs.dims();
        if seq == 0
            || hidden != self.hidden_size
            || positions.dims() != [self.rotary.section_count(), batch, seq]
        {
            return Err(CacheError::InvalidSelfInput);
        }
        let mut hidden = inputs;
        for (layer, block) in self.model.layers.iter().enumerate() {
            hidden = block.forward(hidden, &self.rotary, positions, layer, cache.as_deref_mut())?;
        }
        let hidden = self.model.norm.forward(hidden);
        Ok(self.codec_head.forward(hidden))
    }
}

fn linear(input: usize, output: usize, bias: bool, device: &Device) -> Linear {
    LinearConfig::new(input, output)
        .with_bias(bias)
        .with_initializer(Initializer::Zeros)
        .init(device)
}

fn rms_norm(d_model: usize, epsilon: f64, device: &Device) -> RmsNorm {
    RmsNormConfig::new(d_model)
        .with_epsilon(epsilon)
        .init(device)
}
