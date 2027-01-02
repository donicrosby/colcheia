//! Multi-head self- and cross-attention for the decoder.
//!
//! At Burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
//! `AttentionModuleOptions.scale` is a custom QK^T multiplier (VERIFIED —
//! `crates/burn-std/src/ops.rs:626-651`); the fallback applies it in
//! `crates/burn-backend/src/backend/ops/modules/attention.rs:38-43`, and
//! CubeCL's tile path converts `Some(scale)` to `ScoreScale::Custom`
//! (`crates/burn-cubecl/src/kernel/attention/tile.rs:43-50`).
//!
//! The same pin defines `BottomRight` as offset `seq_k - seq_q`
//! (VERIFIED — `crates/burn-std/src/ops.rs:668-693`) and the fallback
//! applies that offset to the causal mask (`crates/burn-backend/src/backend/ops/modules/attention.rs:452-458`).
//! Correct logits for a one-position HIP query remain ASSUMED until the
//! decoder cache identity test compares incremental output with teacher-forced output.

use burn::nn::{Linear, LinearConfig};
use burn::tensor::ops::{AttentionModuleOptions, CausalAlignment};
use burn::tensor::{Device, Tensor};

use crate::config::WhisperModelConfig;

use colcheia_layers::cache::{CacheError, KVCache};

/// Attention projections shared by decoder self-attention and cross-attention.
#[derive(burn::module::Module, Debug)]
pub struct MultiHeadAttention {
    /// Query projection, with bias.
    pub q_proj: Linear,
    /// Key projection, without bias in the Whisper checkpoint.
    pub k_proj: Linear,
    /// Value projection, with bias.
    pub v_proj: Linear,
    /// Attention output projection, with bias.
    pub out_proj: Linear,
    heads: usize,
    head_dim: usize,
}

impl MultiHeadAttention {
    /// Initialize attention projections from the checkpoint's record.
    pub fn new(device: &Device, config: &WhisperModelConfig) -> Self {
        let d_model = config.d_model as usize;
        Self {
            q_proj: LinearConfig::new(d_model, d_model).init(device),
            k_proj: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .init(device),
            v_proj: LinearConfig::new(d_model, d_model).init(device),
            out_proj: LinearConfig::new(d_model, d_model).init(device),
            heads: config.decoder_attention_heads as usize,
            head_dim: config.decoder_head_dim(),
        }
    }

    /// Apply attention to `input`, optionally reading K/V from a separate context.
    pub(super) fn forward(
        &self,
        input: Tensor<3>,
        context: Option<Tensor<3>>,
        mut cache: Option<&mut KVCache>,
        layer: usize,
        causal: bool,
    ) -> Result<Tensor<3>, CacheError> {
        let [batch, seq_q, _] = input.dims();
        let q = self.q_proj.forward(input.clone());
        // Whisper scales Q before layout conversion; Burn's internal scale is set to 1.0 below.
        let q = q.mul_scalar(1.0 / (self.head_dim as f64).sqrt());
        let q: Tensor<4> = q
            .reshape([batch, seq_q, self.heads, self.head_dim])
            .swap_dims(1, 2);

        let (key, value, step_cache) = match context {
            Some(context) => {
                let (key, value) = match cache.as_deref_mut() {
                    Some(cache) => {
                        if cache.cross(layer)?.is_none() {
                            let (key, value) = project_key_value(self, context);
                            cache.store_cross(layer, key, value)?;
                        }
                        cache
                            .cross(layer)?
                            .expect("cross pair stored for a valid layer is present")
                    }
                    None => project_key_value(self, context),
                };
                (key, value, None)
            }
            None => {
                let (key, value) = project_key_value(self, input);
                match cache {
                    Some(cache) => {
                        let step = cache.write_self(layer, key, value)?;
                        (step.key, step.value, Some(step.cache))
                    }
                    None => (key, value, None),
                }
            }
        };

        // The attention call launches cubek's fused routine directly through
        // the selection's rule plan, no tuner; a call the routines decline runs
        // burn's attention and is counted (`colcheia_layers::attention_direct`).
        // The options carry the same unit scale, causal flag and alignment
        // burn's attention received. A cached self-attention step carries its
        // fixed-depth attention cache beside the bucket-sized key and value
        // view, so burn's fallback masks every unfilled bucket position from
        // the cache's lengths data and the routine declines the call; a
        // teacher-forced or cross-attention call carries no cache and runs the
        // direct launch.
        let output = colcheia_layers::attention_direct::attention(
            colcheia_layers::attention_direct::AttentionInputs {
                query: q,
                key,
                value,
                mask: None,
                attn_bias: None,
                cache: step_cache,
            },
            AttentionModuleOptions {
                scale: Some(1.0),
                is_causal: causal,
                causal_alignment: CausalAlignment::BottomRight,
                ..Default::default()
            },
        );
        let output: Tensor<3> =
            output
                .swap_dims(1, 2)
                .reshape([batch, seq_q, self.heads * self.head_dim]);
        Ok(self.out_proj.forward(output))
    }
}

fn project_key_value(attention: &MultiHeadAttention, input: Tensor<3>) -> (Tensor<4>, Tensor<4>) {
    let [batch, seq, _] = input.dims();
    let key = attention
        .k_proj
        .forward(input.clone())
        .reshape([batch, seq, attention.heads, attention.head_dim])
        .swap_dims(1, 2);
    let value = attention
        .v_proj
        .forward(input)
        .reshape([batch, seq, attention.heads, attention.head_dim])
        .swap_dims(1, 2);
    (key, value)
}
