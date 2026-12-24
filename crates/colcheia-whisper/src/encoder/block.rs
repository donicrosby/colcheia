//! One pre-LN Whisper encoder block and its self-attention (spec §4.3, §4.4).

use burn::module::Module;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::gelu;
use burn::tensor::{ops::AttentionModuleOptions, Device, Tensor};

use crate::config::WhisperModelConfig;

/// Boundary in one encoder block's attention and MLP branches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderBlockStage {
    /// Immediately before the observed block starts.
    Start,
    /// After attention and its residual connection.
    Attention,
    /// After the MLP and its residual connection.
    Mlp,
}

/// Multi-head self-attention projections (spec §4.3, §4.4).
#[derive(Module, Debug)]
pub struct SelfAttention {
    pub q_proj: Linear,
    /// No bias (spec §4.5, §5.3).
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,
    heads: usize,
    head_dim: usize,
}

impl SelfAttention {
    pub fn new(device: &Device, config: &WhisperModelConfig) -> Self {
        let d_model = config.d_model as usize;
        Self {
            q_proj: LinearConfig::new(d_model, d_model).init(device),
            // Whisper's `k_proj` carries no bias: the checkpoint has no
            // `k_proj.bias` for any layer (spec §4.5, §5.3). The default
            // `LinearConfig` includes a bias (`crates/burn-nn/src/modules/linear.rs:20-21`
            // at the pin), so it is disabled explicitly.
            k_proj: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .init(device),
            v_proj: LinearConfig::new(d_model, d_model).init(device),
            out_proj: LinearConfig::new(d_model, d_model).init(device),
            heads: config.encoder_attention_heads as usize,
            head_dim: config.head_dim(),
        }
    }

    /// `(batch, seq, d_model)` -> `(batch, seq, d_model)`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [batch, seq, _] = x.dims();

        let q = self.q_proj.forward(x.clone());
        let k = self.k_proj.forward(x.clone());
        let v = self.v_proj.forward(x);

        // (batch, seq, d_model) -> (batch, heads, seq, dim), the
        // (batch, heads, seq, dim) layout the attention routine expects
        // (spec §4.4; VERIFIED — the pin-bump spike's harness ran burn's
        // attention on 4-D tensors in this layout at the bumped pins,
        // 2026-12-01, its attention cells passing parity).
        let q: Tensor<4> = q
            .reshape([batch, seq, self.heads, self.head_dim])
            .swap_dims(1, 2);
        let k: Tensor<4> = k
            .reshape([batch, seq, self.heads, self.head_dim])
            .swap_dims(1, 2);
        let v: Tensor<4> = v
            .reshape([batch, seq, self.heads, self.head_dim])
            .swap_dims(1, 2);

        // The attention call launches cubek's fused routine directly through
        // the selection's rule plan, no tuner; a call the routines decline runs
        // burn's attention and is counted (`colcheia_layers::attention_direct`). The
        // Whisper encoder is unmasked: no mask, no attention bias, no KV
        // cache (spec §4.4).
        let out = colcheia_layers::attention_direct::attention(
            colcheia_layers::attention_direct::AttentionInputs {
                query: q,
                key: k,
                value: v,
                mask: None,
                attn_bias: None,
                cache: None,
            },
            AttentionModuleOptions {
                is_causal: false,
                ..Default::default()
            },
        );

        // (batch, heads, seq, dim) -> (batch, seq, d_model).
        let out: Tensor<3> = out
            .swap_dims(1, 2)
            .reshape([batch, seq, self.heads * self.head_dim]);
        self.out_proj.forward(out)
    }
}

/// One pre-LN encoder block (spec §4.3).
#[derive(Module, Debug)]
pub struct WhisperEncoderBlock {
    pub self_attn_layer_norm: LayerNorm,
    pub self_attn: SelfAttention,
    pub final_layer_norm: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
}

impl WhisperEncoderBlock {
    pub fn new(device: &Device, config: &WhisperModelConfig) -> Self {
        let d_model = config.d_model as usize;
        let ffn_dim = config.encoder_ffn_dim as usize;
        Self {
            self_attn_layer_norm: LayerNormConfig::new(d_model).init(device),
            self_attn: SelfAttention::new(device, config),
            final_layer_norm: LayerNormConfig::new(d_model).init(device),
            fc1: LinearConfig::new(d_model, ffn_dim).init(device),
            fc2: LinearConfig::new(ffn_dim, d_model).init(device),
        }
    }

    /// Pre-LN forward, in the spec §4.3 order:
    /// LN -> attention -> residual, then LN -> fc1 -> GELU -> fc2 -> residual.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward_with_branch_observer(x, |_| {})
    }

    pub(super) fn forward_with_branch_observer(
        &self,
        x: Tensor<3>,
        mut observe_branch: impl FnMut(EncoderBlockStage),
    ) -> Tensor<3> {
        observe_branch(EncoderBlockStage::Start);
        let residual = x.clone();
        let x = self.self_attn_layer_norm.forward(x);
        let x = self.self_attn.forward(x);
        let x = x + residual;
        observe_branch(EncoderBlockStage::Attention);

        let residual = x.clone();
        let x = self.final_layer_norm.forward(x);
        // GELU runs through burn-cubecl's elementwise unary path (VERIFIED —
        // `crates/burn-cubecl/src/ops/activation.rs:11-13` at the pin).
        let x = gelu(self.fc1.forward(x));
        let x = self.fc2.forward(x);
        let x = x + residual;
        observe_branch(EncoderBlockStage::Mlp);
        x
    }
}
