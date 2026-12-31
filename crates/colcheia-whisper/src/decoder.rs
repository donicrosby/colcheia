//! Whisper decoder modules, checkpoint state, and incremental cache.
//!
//! Every dimension the tree is built to is read from the checkpoint's
//! configuration record ([`WhisperModelConfig`]); the decoder holds no
//! checkpoint constant of its own.

mod attention;
mod block;
mod generate;
mod tokenizer;

pub use attention::MultiHeadAttention;
pub use block::WhisperDecoderBlock;
use colcheia_layers::cache::{CacheError, KVCache};
use colcheia_layers::layernorm_direct;
pub use generate::{
    beam_decode, greedy_decode, greedy_decode_observed, greedy_decode_timestamped,
    greedy_decode_timestamped_with_length, greedy_decode_timestamped_with_timing_observer,
    greedy_decode_with_length,
};
pub use tokenizer::{decode_transcript, whisper_tokenizer, WhisperTokenizer};

use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm};
use burn::tensor::{DType, Device, DeviceError, Tensor};

use crate::config::WhisperModelConfig;

/// Allocate a decoder key/value cache sized from the model configuration.
///
/// The self-attention buffers span the configuration's decoder layer count at
/// its maximum decode positions, in the device's configured float dtype; a
/// step writes one position and reads the bucket-sized view of the buffers.
pub fn new_cache(batch: usize, device: &Device, config: &WhisperModelConfig) -> KVCache {
    KVCache::new(
        batch,
        config.decoder_layers as usize,
        config.decoder_attention_heads as usize,
        config.max_target_positions as usize,
        config.decoder_head_dim(),
        device,
    )
}

/// Decoder position bucket ends for `config`: the cache bucket ends derived
/// from its configured positional capacity.
///
/// A step that has written `L` positions reads the smallest bucket end at
/// least `L`; the checkpoint's 448 positions give 16, 32, 64, 128, 256 and 448.
pub fn position_buckets(config: &WhisperModelConfig) -> Vec<usize> {
    colcheia_layers::cache::position_bucket_ends(config.max_target_positions as usize)
}

/// Whisper's token embedding, learned position table, blocks, and final normalization.
#[derive(Module, Debug)]
pub struct WhisperDecoder {
    /// Token lookup table; the output projection reuses this parameter.
    pub embed_tokens: Embedding,
    /// Learned positional table loaded from the checkpoint.
    pub embed_positions: DecoderPositions,
    /// `config.decoder_layers` pre-LN decoder blocks.
    pub layers: Vec<WhisperDecoderBlock>,
    /// Final normalization after all decoder blocks.
    pub layer_norm: LayerNorm,
}

/// Wrapped position weights so the module visitor exposes `embed_positions.weight`.
#[derive(Module, Debug)]
pub struct DecoderPositions {
    /// Learned `[max_target_positions, d_model]` position table from the checkpoint.
    pub weight: Param<Tensor<2>>,
}

impl WhisperDecoder {
    /// Initialize decoder modules on `device` from the checkpoint's record with F16 parameters.
    ///
    /// Every dimension — the vocabulary, the hidden width, the positional table,
    /// the block count and the feed-forward width — comes from `config`. The real
    /// weights are loaded from the safetensors checkpoint by the weight loader.
    pub fn new(device: &Device, config: &WhisperModelConfig) -> Result<Self, DeviceError> {
        let d_model = config.d_model as usize;
        let decoder_device = crate::loader::device_configured_for_checkpoint(device)?;
        Ok(Self {
            embed_tokens: EmbeddingConfig::new(config.vocab_size as usize, d_model)
                .init(&decoder_device),
            embed_positions: DecoderPositions {
                weight: Param::from_tensor(Tensor::zeros(
                    [config.max_target_positions as usize, d_model],
                    (&decoder_device, DType::F16),
                )),
            },
            layers: (0..config.decoder_layers as usize)
                .map(|_| WhisperDecoderBlock::new(&decoder_device, config))
                .collect(),
            layer_norm: layernorm_direct::layer_norm(d_model, &decoder_device),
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
    /// `config.decoder_layers` are the outputs of blocks 0 through
    /// `config.decoder_layers - 1`. The final `layer_norm` runs after the last
    /// observation, as in the encoder. `cache` follows [`Self::forward`]: `None` is
    /// the teacher-forced pass, `Some` the incremental step at `cache.len()`.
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
        // Without a cache the capacity is the positional table's row count.
        let capacity = cache.as_ref().map_or_else(
            || self.embed_positions.weight.val().dims()[0],
            |cache| cache.capacity(),
        );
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
        Ok(layernorm_direct::layernorm(hidden, &self.layer_norm))
    }

    /// Project hidden states to vocabulary logits using the tied token table.
    pub fn logits(&self, hidden_states: Tensor<3>) -> Tensor<3> {
        let weight = self.embed_tokens.weight.val();
        let [vocab_size, d_model] = weight.dims();
        let [batch, seq, _] = hidden_states.dims();
        let hidden: Tensor<2> = hidden_states.reshape([batch * seq, d_model]);
        let logits: Tensor<2> = hidden.matmul(weight.transpose());
        logits.reshape([batch, seq, vocab_size])
    }

    /// Number of decoder blocks.
    pub fn block_count(&self) -> usize {
        self.layers.len()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use burn::module::{Module, ModuleVisitor, Param};
    use burn::nn::EmbeddingConfig;
    use burn::tensor::{DType, Device, Tensor};

    use crate::config::WhisperModelConfig;
    use colcheia_layers::layernorm_direct;

    use super::{DecoderPositions, WhisperDecoder, WhisperDecoderBlock};

    /// The committed checkpoint's `config.json`, verbatim.
    const COMMITTED_CONFIG_JSON: &str =
        include_str!("../tests/fixtures/whisper-large-v3-turbo/config.json");

    /// The committed checkpoint's own configuration record.
    fn checkpoint_config() -> WhisperModelConfig {
        WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses")
    }

    /// A toy-width twin of the checkpoint record: the checkpoint's field names
    /// and decoder layer count with 4-wide hidden and feed-forward dimensions and
    /// a tiny vocabulary so the state-name proof stays cheap.
    ///
    /// State names are a property of the field names and the layer count, not of
    /// the tensor shapes, so the twin's paths are exactly the production tree's.
    fn toy_config() -> WhisperModelConfig {
        let mut config = checkpoint_config();
        config.d_model = 4;
        config.decoder_ffn_dim = 8;
        config.decoder_attention_heads = 2;
        config.vocab_size = 8;
        config
    }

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

    /// A toy decoder built directly from a record (no device configuration), so
    /// the state-name proof runs on the host `flex` backend.
    fn toy_decoder(device: &Device, config: &WhisperModelConfig) -> WhisperDecoder {
        let d_model = config.d_model as usize;
        WhisperDecoder {
            embed_tokens: EmbeddingConfig::new(config.vocab_size as usize, d_model).init(device),
            embed_positions: DecoderPositions {
                weight: Param::from_tensor(Tensor::zeros(
                    [config.max_target_positions as usize, d_model],
                    (device, DType::F32),
                )),
            },
            layers: (0..config.decoder_layers as usize)
                .map(|_| WhisperDecoderBlock::new(device, config))
                .collect(),
            layer_norm: layernorm_direct::layer_norm(d_model, device),
        }
    }

    #[test]
    fn decoder_state_paths_match_every_checkpoint_key_once() {
        let device = Device::flex();
        let config = toy_config();
        let decoder = toy_decoder(&device, &config);
        let names = collect_names(&decoder);
        let expected = checkpoint_paths(&config);
        assert_eq!(names, expected);
        assert_eq!(names.len(), 2 + 2 + config.decoder_layers as usize * 24);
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
        collect_names(&toy_decoder(&device, &toy_config()))
    }

    fn checkpoint_paths(config: &WhisperModelConfig) -> Vec<String> {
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
        for layer in 0..config.decoder_layers as usize {
            for suffix in per_layer {
                paths.push(format!("layers.{layer}.{suffix}"));
            }
        }
        paths.sort();
        paths
    }
}
