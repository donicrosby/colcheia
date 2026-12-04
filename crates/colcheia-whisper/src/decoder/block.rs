//! One pre-LN decoder block with self-attention, cross-attention, and an FFN.

use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::gelu;
use burn::tensor::{Device, Tensor};

use crate::encoder::{D_MODEL, FFN_DIM};

use super::attention::MultiHeadAttention;
use super::cache::{CacheError, KVCache};

/// One Whisper decoder block in the checkpoint's field order.
#[derive(burn::module::Module, Debug)]
pub struct WhisperDecoderBlock {
    /// Pre-normalization before self-attention.
    pub self_attn_layer_norm: LayerNorm,
    /// Causal self-attention projections.
    pub self_attn: MultiHeadAttention,
    /// Pre-normalization before encoder cross-attention.
    pub encoder_attn_layer_norm: LayerNorm,
    /// Cross-attention projections over the encoder output.
    pub encoder_attn: MultiHeadAttention,
    /// Pre-normalization before the feed-forward network.
    pub final_layer_norm: LayerNorm,
    /// Feed-forward input projection.
    pub fc1: Linear,
    /// Feed-forward output projection.
    pub fc2: Linear,
}

impl WhisperDecoderBlock {
    /// Initialize a decoder block on `device` with default weights.
    pub fn new(device: &Device) -> Self {
        Self::with_dimensions(device, D_MODEL, FFN_DIM, crate::encoder::N_HEADS)
    }

    pub(super) fn with_dimensions(
        device: &Device,
        d_model: usize,
        ffn_dim: usize,
        heads: usize,
    ) -> Self {
        Self {
            self_attn_layer_norm: LayerNormConfig::new(d_model).init(device),
            self_attn: MultiHeadAttention::with_dimensions(device, d_model, heads),
            encoder_attn_layer_norm: LayerNormConfig::new(d_model).init(device),
            encoder_attn: MultiHeadAttention::with_dimensions(device, d_model, heads),
            final_layer_norm: LayerNormConfig::new(d_model).init(device),
            fc1: LinearConfig::new(d_model, ffn_dim).init(device),
            fc2: LinearConfig::new(ffn_dim, d_model).init(device),
        }
    }

    /// Apply the reference pre-LN branch order to one decoder layer.
    pub(super) fn forward(
        &self,
        input: Tensor<3>,
        encoder_hidden_states: Tensor<3>,
        mut cache: Option<&mut KVCache>,
        layer: usize,
    ) -> Result<Tensor<3>, CacheError> {
        let residual = input.clone();
        let normalized = self.self_attn_layer_norm.forward(input);
        let hidden = self
            .self_attn
            .forward(normalized, None, cache.as_deref_mut(), layer, true)?
            + residual;

        let residual = hidden.clone();
        let normalized = self.encoder_attn_layer_norm.forward(hidden);
        let hidden = self.encoder_attn.forward(
            normalized,
            Some(encoder_hidden_states),
            cache,
            layer,
            false,
        )? + residual;

        let residual = hidden.clone();
        let hidden = self.final_layer_norm.forward(hidden);
        let hidden = gelu(self.fc1.forward(hidden));
        let hidden = self.fc2.forward(hidden);
        Ok(hidden + residual)
    }
}
