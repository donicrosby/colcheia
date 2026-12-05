//! Whisper decoder modules, checkpoint state, and incremental cache.

mod attention;
mod block;
mod cache;
mod generate;
mod tokenizer;

pub use attention::MultiHeadAttention;
pub use block::WhisperDecoderBlock;
pub use cache::{CacheError, KVCache};
pub use generate::greedy_decode;
pub use tokenizer::{whisper_tokenizer, WhisperTokenizer};

use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig};
use burn::tensor::{DType, Device, DeviceError, Tensor};

/// Decoder blocks in Whisper-large-v3-turbo.
pub const N_DECODER_LAYERS: usize = 4;

/// Decoder vocabulary entries.
pub const VOCAB_SIZE: usize = 51_866;

/// Maximum decoder positions.
pub const MAX_TARGET_POSITIONS: usize = 448;

/// Start-of-transcript token.
pub const SOT_TOKEN: u32 = 50_258;

/// End-of-sequence token (also pad).
pub const EOS_TOKEN: u32 = 50_257;

/// Hidden size (`d_model`) the decoder's production modules are built to.
pub(crate) const D_MODEL: usize = 1280;

/// Attention heads.
pub(crate) const N_HEADS: usize = 20;

/// Per-head dimension, `D_MODEL / N_HEADS`.
pub(crate) const HEAD_DIM: usize = 64;

/// Feed-forward inner size.
pub(crate) const FFN_DIM: usize = 5120;

/// Whisper's token embedding, learned position table, blocks, and final normalization.
#[derive(Module, Debug)]
pub struct WhisperDecoder {
    /// Token lookup table; the output projection reuses this parameter.
    pub embed_tokens: Embedding,
    /// Learned positional table loaded from the checkpoint.
    pub embed_positions: DecoderPositions,
    /// Four pre-LN decoder blocks.
    pub layers: Vec<WhisperDecoderBlock>,
    /// Final normalization after all decoder blocks.
    pub layer_norm: LayerNorm,
}

/// Wrapped position weights so the module visitor exposes `embed_positions.weight`.
#[derive(Module, Debug)]
pub struct DecoderPositions {
    /// Learned `[448, 1280]` position table from the checkpoint.
    pub weight: Param<Tensor<2>>,
}

impl WhisperDecoder {
    /// Initialize decoder modules on `device` with F16 parameters.
    pub fn new(device: &Device) -> Result<Self, DeviceError> {
        let mut decoder_device = device.clone();
        if decoder_device.settings().float_dtype != burn::tensor::FloatDType::F16 {
            decoder_device.configure(burn::tensor::FloatDType::F16)?;
        }
        Ok(Self {
            embed_tokens: EmbeddingConfig::new(VOCAB_SIZE, D_MODEL).init(&decoder_device),
            embed_positions: DecoderPositions {
                weight: Param::from_tensor(Tensor::zeros(
                    [MAX_TARGET_POSITIONS, D_MODEL],
                    (&decoder_device, DType::F16),
                )),
            },
            layers: (0..N_DECODER_LAYERS)
                .map(|_| WhisperDecoderBlock::new(&decoder_device))
                .collect(),
            layer_norm: LayerNormConfig::new(D_MODEL).init(&decoder_device),
        })
    }

    /// Run one teacher-forced or incremental decoder forward pass.
    ///
    /// When `cache` is present, this writes the current token's self-attention K/V at `cache.len()`.
    /// Call [`KVCache::advance`] after the full decoder forward succeeds.
    pub fn forward(
        &self,
        input_ids: Tensor<2, burn::tensor::Int>,
        encoder_hidden_states: Tensor<3>,
        cache: Option<&mut KVCache>,
    ) -> Result<Tensor<3>, CacheError> {
        self.forward_observed(input_ids, encoder_hidden_states, cache, |_, _| {})
    }

    /// Run a forward pass and observe the embedding output and each block's output.
    ///
    /// Observer index 0 is the token-and-position embedding sum; indices 1 through
    /// [`N_DECODER_LAYERS`] are the outputs of blocks 0 through 3. The final `layer_norm`
    /// runs after the last observation, as in the encoder. `cache` follows [`Self::forward`]:
    /// `None` is the teacher-forced pass, `Some` the incremental step at `cache.len()`.
    pub fn forward_with_layer_observer(
        &self,
        input_ids: Tensor<2, burn::tensor::Int>,
        encoder_hidden_states: Tensor<3>,
        cache: Option<&mut KVCache>,
        observe_layer: impl FnMut(usize, &Tensor<3>),
    ) -> Result<Tensor<3>, CacheError> {
        self.forward_observed(input_ids, encoder_hidden_states, cache, observe_layer)
    }

    fn forward_observed(
        &self,
        input_ids: Tensor<2, burn::tensor::Int>,
        encoder_hidden_states: Tensor<3>,
        mut cache: Option<&mut KVCache>,
        mut observe_layer: impl FnMut(usize, &Tensor<3>),
    ) -> Result<Tensor<3>, CacheError> {
        let [_, seq] = input_ids.dims();
        if seq == 0 {
            return Err(CacheError::InvalidSelfInput);
        }
        let offset = cache.as_ref().map_or(0, |cache| cache.len());
        let capacity = cache
            .as_ref()
            .map_or(MAX_TARGET_POSITIONS, |cache| cache.capacity());
        offset
            .checked_add(seq)
            .filter(|end| *end <= capacity)
            .ok_or(CacheError::CapacityExceeded { capacity })?;

        let token_embeddings = self.embed_tokens.forward(input_ids);
        let positions = self
            .embed_positions
            .weight
            .val()
            .narrow(0, offset, seq)
            .unsqueeze::<3>();
        let mut hidden = token_embeddings + positions;
        observe_layer(0, &hidden);
        for (layer_index, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward(
                hidden,
                encoder_hidden_states.clone(),
                cache.as_deref_mut(),
                layer_index,
            )?;
            observe_layer(layer_index + 1, &hidden);
        }
        Ok(self.layer_norm.forward(hidden))
    }

    /// Project hidden states to vocabulary logits using the tied token table.
    pub fn logits(&self, hidden_states: Tensor<3>) -> Tensor<3> {
        let weight = self.embed_tokens.weight.val();
        let [batch, seq, _] = hidden_states.dims();
        let hidden: Tensor<2> = hidden_states.reshape([batch * seq, D_MODEL]);
        let logits: Tensor<2> = hidden.matmul(weight.transpose());
        logits.reshape([batch, seq, VOCAB_SIZE])
    }

    /// Number of decoder blocks.
    pub fn block_count(&self) -> usize {
        self.layers.len()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use burn::module::{Module, ModuleVisitor, Param};
    use burn::nn::{EmbeddingConfig, LayerNormConfig};
    use burn::tensor::{DType, Device, Tensor};

    use super::{
        DecoderPositions, WhisperDecoder, WhisperDecoderBlock, D_MODEL, FFN_DIM, HEAD_DIM,
        MAX_TARGET_POSITIONS, N_DECODER_LAYERS, N_HEADS, VOCAB_SIZE,
    };

    #[derive(Default)]
    struct StateNames {
        path: Vec<String>,
        names: Vec<String>,
    }

    impl ModuleVisitor for StateNames {
        fn visit_float<const D: usize>(&mut self, _param: &Param<Tensor<D>>) {
            self.names.push(self.path.join("."));
        }

        fn enter_module(&mut self, name: &str, _container: &str) {
            self.path.push(name.to_owned());
        }

        fn exit_module(&mut self, _name: &str, _container: &str) {
            self.path.pop();
        }
    }

    fn collect_names(module: &impl Module) -> Vec<String> {
        let mut visitor = StateNames::default();
        module.visit(&mut visitor);
        visitor.names.sort();
        visitor.names
    }

    fn toy_decoder(device: &Device) -> WhisperDecoder {
        let d_model = 4;
        let ffn_dim = 8;
        WhisperDecoder {
            embed_tokens: EmbeddingConfig::new(8, d_model).init(device),
            embed_positions: DecoderPositions {
                weight: Param::from_tensor(Tensor::zeros([5, d_model], (device, DType::F32))),
            },
            layers: (0..N_DECODER_LAYERS)
                .map(|_| WhisperDecoderBlock::with_dimensions(device, d_model, ffn_dim, 2))
                .collect(),
            layer_norm: LayerNormConfig::new(d_model).init(device),
        }
    }

    /// Decoder vocabularies contain 51,866 values.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct DecoderTokenId(pub u32);

    impl TryFrom<i64> for DecoderTokenId {
        type Error = String;

        fn try_from(value: i64) -> Result<Self, Self::Error> {
            let token = u32::try_from(value).map_err(|_| "token id is outside u32 range")?;
            if token as usize >= crate::decoder::VOCAB_SIZE {
                return Err(format!("token id {token} is outside decoder vocabulary"));
            }
            Ok(Self(token))
        }
    }

    #[test]
    fn decoder_token_ids_reject_out_of_vocabulary_values() {
        assert!(DecoderTokenId::try_from(0).is_ok());
        assert!(DecoderTokenId::try_from(51_865).is_ok());
        assert!(DecoderTokenId::try_from(51_866).is_err());
        assert!(DecoderTokenId::try_from(-1).is_err());
    }

    #[test]
    fn decoder_state_paths_match_every_checkpoint_key_once() {
        let device = Device::flex();
        let decoder = toy_decoder(&device);
        let names = collect_names(&decoder);
        let expected = checkpoint_paths();
        assert_eq!(names, expected);
        assert_eq!(names.len(), 2 + 2 + N_DECODER_LAYERS * 24);
        assert!(!names.iter().any(|name| name.ends_with("k_proj.bias")));
        assert_eq!(
            names
                .iter()
                .filter(|name| name.ends_with("embed_tokens.weight"))
                .count(),
            1
        );
        assert!(!names.iter().any(|name| name.starts_with("proj_out")));
        assert_eq!(module_state_names_for_loader_test().len(), names.len());
    }

    pub(crate) fn module_state_names_for_loader_test() -> Vec<String> {
        let device = Device::flex();
        collect_names(&toy_decoder(&device))
    }

    fn checkpoint_paths() -> Vec<String> {
        let mut paths = vec![
            "embed_tokens.weight".to_owned(),
            "embed_positions.weight".to_owned(),
            "layer_norm.gamma".to_owned(),
            "layer_norm.beta".to_owned(),
        ];
        let per_layer = [
            "self_attn_layer_norm.gamma",
            "self_attn_layer_norm.beta",
            "self_attn.q_proj.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.v_proj.bias",
            "self_attn.out_proj.weight",
            "self_attn.out_proj.bias",
            "encoder_attn_layer_norm.gamma",
            "encoder_attn_layer_norm.beta",
            "encoder_attn.k_proj.weight",
            "encoder_attn.q_proj.weight",
            "encoder_attn.q_proj.bias",
            "encoder_attn.v_proj.weight",
            "encoder_attn.v_proj.bias",
            "encoder_attn.out_proj.weight",
            "encoder_attn.out_proj.bias",
            "final_layer_norm.gamma",
            "final_layer_norm.beta",
            "fc1.weight",
            "fc1.bias",
            "fc2.weight",
            "fc2.bias",
        ];
        for layer in 0..N_DECODER_LAYERS {
            for suffix in per_layer {
                paths.push(format!("layers.{layer}.{suffix}"));
            }
        }
        paths.sort();
        paths
    }

    #[test]
    fn production_decoder_constants_match_checkpoint_dimensions() {
        assert_eq!(N_DECODER_LAYERS, 4);
        assert_eq!(HEAD_DIM, 64);
        assert_eq!(VOCAB_SIZE, 51_866);
        assert_eq!(MAX_TARGET_POSITIONS, 448);
        assert_eq!(D_MODEL, 1280);
        assert_eq!(N_HEADS, 20);
        assert_eq!(FFN_DIM, 5120);
    }
}
