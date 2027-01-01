//! The talker's grouped-query attention.

use burn::nn::{Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::tensor::ops::{AttentionModuleOptions, CausalAlignment};
use burn::tensor::{Device, Int, Tensor};
use colcheia_layers::attention_direct::{self, AttentionInputs};
use colcheia_layers::cache::{CacheError, KVCache};

use super::rotary::TalkerRotary;

/// The talker's grouped-query attention.
#[derive(burn::module::Module, Debug)]
pub struct TalkerAttention {
    /// Query projection.
    pub q_proj: Linear,
    /// Key projection.
    pub k_proj: Linear,
    /// Value projection.
    pub v_proj: Linear,
    /// Output projection.
    pub o_proj: Linear,
    /// Per-head normalization of the query.
    pub q_norm: RmsNorm,
    /// Per-head normalization of the key.
    pub k_norm: RmsNorm,
    /// The number of query heads.
    pub heads: usize,
    /// The number of key and value heads.
    pub kv_heads: usize,
    /// The width of one head.
    pub head_dim: usize,
    /// The scale applied to query-key products.
    pub scale: f64,
}

impl TalkerAttention {
    /// Initialize one grouped-query attention layer with zero-filled projections.
    pub fn new(
        device: &Device,
        hidden_size: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        epsilon: f64,
    ) -> Self {
        let query_width = heads * head_dim;
        let key_value_width = kv_heads * head_dim;
        Self {
            q_proj: LinearConfig::new(hidden_size, query_width)
                .with_bias(false)
                .with_initializer(Initializer::Zeros)
                .init(device),
            k_proj: LinearConfig::new(hidden_size, key_value_width)
                .with_bias(false)
                .with_initializer(Initializer::Zeros)
                .init(device),
            v_proj: LinearConfig::new(hidden_size, key_value_width)
                .with_bias(false)
                .with_initializer(Initializer::Zeros)
                .init(device),
            o_proj: LinearConfig::new(query_width, hidden_size)
                .with_bias(false)
                .with_initializer(Initializer::Zeros)
                .init(device),
            q_norm: RmsNormConfig::new(head_dim)
                .with_epsilon(epsilon)
                .init(device),
            k_norm: RmsNormConfig::new(head_dim)
                .with_epsilon(epsilon)
                .init(device),
            heads,
            kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        }
    }

    /// Attend `hidden` shaped `[batch, seq, hidden]`.
    ///
    /// Without a cache, the sequence is attended causally in one call. With a
    /// cache and more than one position, the prompt is written and attended
    /// through its fixed-depth prefix window. A one-position cache call writes
    /// the next decode step.
    pub fn forward(
        &self,
        hidden: Tensor<3>,
        rotary: &TalkerRotary,
        positions: &Tensor<3, Int>,
        layer: usize,
        cache: Option<&mut KVCache>,
    ) -> Result<Tensor<3>, CacheError> {
        let [batch, seq, _] = hidden.dims();
        let query = self.project(&self.q_proj, hidden.clone(), self.heads);
        let key = self.project(&self.k_proj, hidden.clone(), self.kv_heads);
        let value = self.project(&self.v_proj, hidden, self.kv_heads);
        let query = self.q_norm.forward(query);
        let key = self.k_norm.forward(key);
        let (cosine, sine) = rotary.cos_sin(positions);
        let (query, key) = rotary.apply(query, key, &cosine, &sine);

        let (key, value, fixed_cache) = match cache {
            Some(cache) if seq > 1 => {
                let written = cache.write_self_prefix(layer, key, value)?;
                (written.key, written.value, Some(written.cache))
            }
            Some(cache) => {
                let written = cache.write_self(layer, key, value)?;
                (written.key, written.value, Some(written.cache))
            }
            None => (key, value, None),
        };
        let cached = fixed_cache.is_some();
        let attended = attention_direct::attention(
            AttentionInputs {
                query,
                key,
                value,
                mask: None,
                attn_bias: None,
                cache: fixed_cache,
            },
            AttentionModuleOptions {
                scale: Some(self.scale),
                softcap: None,
                is_causal: !cached || seq > 1,
                causal_alignment: CausalAlignment::BottomRight,
                sliding_window: None,
            },
        );
        let attended = attended
            .swap_dims(1, 2)
            .reshape([batch, seq, self.heads * self.head_dim]);
        Ok(self.o_proj.forward(attended))
    }

    /// Project to `[batch, heads, seq, head_dim]`.
    fn project(&self, projection: &Linear, hidden: Tensor<3>, heads: usize) -> Tensor<4> {
        let [batch, seq, _] = hidden.dims();
        projection
            .forward(hidden)
            .reshape([batch, seq, heads, self.head_dim])
            .swap_dims(1, 2)
    }
}
