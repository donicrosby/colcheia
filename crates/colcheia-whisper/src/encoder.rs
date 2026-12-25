//! The Whisper encoder: log-mel in, encoder hidden states out.
//!
//! The tree mirrors the checkpoint key hierarchy (`openspec/specs/whisper-encoder/spec.md`
//! and `openspec/specs/whisper-checkpoint-loader/spec.md`): `stem`, `embed_positions`,
//! `layers.{n}` and the final `layer_norm`.
//!
//! Every dimension the tree is built to is read from the checkpoint's
//! configuration record ([`WhisperModelConfig`]); the encoder holds no
//! checkpoint constant of its own.

use burn::module::{Module, Param};
use burn::nn::{LayerNorm, LayerNormConfig};
use burn::tensor::{Device, Tensor};

use crate::config::WhisperModelConfig;

mod block;
mod stem;

pub use block::{EncoderBlockStage, SelfAttention, WhisperEncoderBlock};
pub use stem::ConvStem;

/// Encoder forward-pass boundary observed by the timing harness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderStage {
    /// Before the full encoder begins.
    Start,
    /// After the stem and positional embedding setup complete.
    StemComplete,
    /// Before the block loop starts.
    BlockLoopStart,
    /// Between the block loop and final LayerNorm.
    BlockLoopComplete,
    /// After the final layer normalization completes.
    FinalLayerNorm,
}

/// One observable timing boundary in the encoder forward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderTimingEvent {
    /// A stage boundary.
    Stage(EncoderStage),
    /// A branch boundary in the selected block.
    Branch(EncoderBlockStage),
    /// Completion of an encoder block.
    BlockComplete(usize),
    /// First computation in the encoder block loop.
    FirstBlockStart,
}

/// The learned positional embedding, wrapped so the `Module` derive visits its
/// `weight` as a state path.
///
/// A bare `Tensor<2>` field would be invisible to the visitor: `Module for
/// Tensor` has an empty `visit` (VERIFIED —
/// `crates/burn-core/src/module/param/constant.rs:98-103` at
/// `b4c723732f2819c5952df1a54b9f587b6a3e477a`), whereas `Param<Tensor<2>>` is
/// visited (`.../module/param/tensor.rs:189`). The wrapper makes the state path
/// `embed_positions.weight`, the checkpoint key once the loader strips
/// `model.encoder.` (spec §4.5, §4.6).
#[derive(Module, Debug)]
pub struct EmbedPositions {
    /// `[max_source_positions, d_model]`, loaded from the checkpoint, not recomputed.
    pub weight: Param<Tensor<2>>,
}

/// Whisper encoder: `(batch, num_mel_bins, frames)` mel -> `(batch, frames / 2, d_model)`.
#[derive(Module, Debug)]
pub struct WhisperEncoder {
    pub stem: ConvStem,
    pub embed_positions: EmbedPositions,
    pub layers: Vec<WhisperEncoderBlock>,
    pub layer_norm: LayerNorm,
}

impl WhisperEncoder {
    /// Initialize the module tree on `device` from the checkpoint's record.
    ///
    /// Every dimension — the stem channels, the positional table, the block
    /// count and the hidden width — comes from `config`. The real weights are
    /// loaded from the safetensors checkpoint by the weight loader.
    pub fn new(device: &Device, config: &WhisperModelConfig) -> Self {
        let stem = ConvStem::new(device, config);
        let embed_positions = EmbedPositions {
            weight: Param::from_tensor(Tensor::zeros(
                [
                    config.max_source_positions as usize,
                    config.d_model as usize,
                ],
                device,
            )),
        };
        let layers = (0..config.encoder_layers as usize)
            .map(|_| WhisperEncoderBlock::new(device, config))
            .collect();
        let layer_norm = LayerNormConfig::new(config.d_model as usize).init(device);

        Self {
            stem,
            embed_positions,
            layers,
            layer_norm,
        }
    }

    /// Run the encoder forward pass (spec §4.5).
    pub fn forward(&self, mel: Tensor<3>) -> Tensor<3> {
        self.forward_with_observer(mel, |_, output| output.clone())
    }

    /// Run the forward pass and observe the output of each block.
    pub(crate) fn forward_with_observer(
        &self,
        mel: Tensor<3>,
        mut observe_block: impl FnMut(usize, &Tensor<3>) -> Tensor<3>,
    ) -> Tensor<3> {
        self.forward_with_layer_observer(mel, |index, output| {
            if index == 0 {
                output.clone()
            } else {
                observe_block(index - 1, output)
            }
        })
    }

    /// Run the forward pass and observe the stem output and each block output.
    ///
    /// The observer index 0 is the stem output after positional embeddings; indices
    /// 1 through `encoder_layers` are outputs of blocks 0 through `encoder_layers - 1`.
    pub fn forward_with_layer_observer(
        &self,
        mel: Tensor<3>,
        observe_layer: impl FnMut(usize, &Tensor<3>) -> Tensor<3>,
    ) -> Tensor<3> {
        self.forward_observed(mel, observe_layer, None, |_| {})
    }

    /// Run a forward pass with stage, block, and one block's branch observations.
    ///
    /// The callbacks do not alter the forward values. Synchronizing inside them
    /// gives an instrumented breakdown separate from the regular forward timing.
    pub fn forward_with_timing_observer(
        &self,
        mel: Tensor<3>,
        observed_block: usize,
        observe: impl FnMut(EncoderTimingEvent),
    ) -> Tensor<3> {
        self.forward_observed(
            mel,
            |_, output| output.clone(),
            Some(observed_block),
            observe,
        )
    }

    fn forward_observed(
        &self,
        mel: Tensor<3>,
        mut observe_layer: impl FnMut(usize, &Tensor<3>) -> Tensor<3>,
        observed_block: Option<usize>,
        mut observe: impl FnMut(EncoderTimingEvent),
    ) -> Tensor<3> {
        observe(EncoderTimingEvent::Stage(EncoderStage::Start));

        let stem = self.stem.forward(mel);
        let x = stem.swap_dims(1, 2);
        let positions = self
            .embed_positions
            .weight
            .val()
            .narrow(0, 0, x.dims()[1])
            .unsqueeze::<3>();
        let mut x = x + positions;
        observe(EncoderTimingEvent::Stage(EncoderStage::StemComplete));
        x = observe_layer(0, &x);

        observe(EncoderTimingEvent::Stage(EncoderStage::BlockLoopStart));
        for (index, layer) in self.layers.iter().enumerate() {
            if index == 0 {
                observe(EncoderTimingEvent::FirstBlockStart);
            }
            x = if observed_block == Some(index) {
                layer.forward_with_branch_observer(x, |event| {
                    observe(EncoderTimingEvent::Branch(event));
                })
            } else {
                layer.forward(x)
            };
            x = observe_layer(index + 1, &x);
            observe(EncoderTimingEvent::BlockComplete(index));
        }
        observe(EncoderTimingEvent::Stage(EncoderStage::BlockLoopComplete));

        let x = self.layer_norm.forward(x);
        observe(EncoderTimingEvent::Stage(EncoderStage::FinalLayerNorm));
        x
    }

    /// Number of encoder blocks in the loop.
    pub fn block_count(&self) -> usize {
        self.layers.len()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::config::read_safetensors_header;
    use crate::loader::key_remapper;
    use burn::module::ModuleVisitor;
    use burn_store::burn_pack::{Bytes, DType as PackDType, Tensor as PackTensor};
    use burn_store::StoreTensor;

    /// The committed checkpoint's `config.json`, verbatim.
    const COMMITTED_CONFIG_JSON: &str =
        include_str!("../tests/fixtures/whisper-large-v3-turbo/config.json");

    /// The committed checkpoint's own configuration record.
    fn checkpoint_config() -> WhisperModelConfig {
        WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses")
    }

    /// A toy-width twin of the checkpoint record: the checkpoint's field
    /// structure (32 encoder layers, 1500 positions, 128 mel bins) with 4-wide
    /// hidden and feed-forward dimensions so the state-name proof stays cheap.
    ///
    /// State names are a property of the field names and the layer count, not of
    /// the tensor shapes, so the twin's paths are exactly the production tree's.
    fn toy_config() -> WhisperModelConfig {
        let mut config = checkpoint_config();
        config.d_model = 4;
        config.encoder_ffn_dim = 8;
        config.encoder_attention_heads = 2;
        config
    }

    /// Collects every visited parameter's dotted module path.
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

    fn collect(encoder: &WhisperEncoder) -> Vec<String> {
        let mut visitor = StateNames::default();
        encoder.visit(&mut visitor);
        let mut names = visitor.names;
        names.sort();
        names
    }

    fn collect_attention(attention: &SelfAttention) -> Vec<String> {
        let mut visitor = StateNames::default();
        attention.visit(&mut visitor);
        let mut names = visitor.names;
        names.sort();
        names
    }

    /// The encoder tensor names read from the committed safetensors header,
    /// through the serving binary's model-input resolve.
    fn checkpoint_encoder_keys() -> Vec<String> {
        use colcheia_executor::test_support;
        let dir = test_support::checkpoint_directory_from_env()
            .expect("the model input resolves")
            .expect("set MODEL to the checkpoint directory");
        let header = read_safetensors_header(dir.join("model.safetensors"))
            .expect("read the committed header");
        let mut keys: Vec<String> = header
            .keys()
            .filter(|key| key.starts_with("model.encoder."))
            .cloned()
            .collect();
        keys.sort();
        keys
    }

    /// Apply the loader's ordered key-remapping rules to checkpoint key names.
    fn remap_keys(keys: &[String]) -> Vec<String> {
        let remapper = key_remapper();
        let tensors: Vec<StoreTensor> = keys
            .iter()
            .map(|name| {
                StoreTensor::from(PackTensor::new(
                    name.clone(),
                    PackDType::F16,
                    [0],
                    None,
                    Bytes::from_bytes_vec(Vec::new()),
                ))
            })
            .collect();
        remapper
            .remap(tensors)
            .0
            .into_iter()
            .map(|tensor| tensor.name().to_owned())
            .collect()
    }

    /// Assert that the remapped source keys are a bijection onto the module paths.
    fn assert_bijection(source_keys: &[String], module_names: &[String]) {
        let mapped = remap_keys(source_keys);
        let module_set: std::collections::BTreeSet<&str> =
            module_names.iter().map(String::as_str).collect();
        let mapped_set: std::collections::BTreeSet<&str> =
            mapped.iter().map(String::as_str).collect();
        assert_eq!(source_keys.len(), module_names.len(), "key count");
        assert_eq!(
            module_set.len(),
            module_names.len(),
            "module paths are unique"
        );
        assert_eq!(
            mapped.len(),
            source_keys.len(),
            "every source key is remapped"
        );
        assert_eq!(mapped_set.len(), mapped.len(), "remapped paths are unique");
        assert_eq!(mapped_set, module_set);
    }

    #[test]
    #[ignore = "reads the committed model.safetensors header; set MODEL to the checkpoint directory and run with --ignored"]
    fn encoder_state_names_are_the_checkpoint_keys() {
        if colcheia_executor::test_support::checkpoint_directory_from_env()
            .expect("the model input resolves")
            .is_none()
        {
            eprintln!(
                "set {} to the checkpoint directory; ignoring",
                colcheia_executor::test_support::MODEL_VAR
            );
            return;
        }
        // The positional table is a visited parameter at the checkpoint path:
        // the committed record builds it `[max_source_positions, d_model]`.
        let config = checkpoint_config();
        assert_eq!(config.max_source_positions, 1500);
        assert_eq!(config.d_model, 1280);
        assert_eq!(config.encoder_layers, 32);

        let device = Device::flex();
        let encoder = WhisperEncoder::new(&device, &toy_config());
        let module_names = collect(&encoder);

        // 7 top-level tensors + 32 layers × 15 tensors.
        assert_eq!(module_names.len(), 487, "module state-name count");

        // `k_proj` carries no bias: no such path exists anywhere.
        assert!(
            !module_names
                .iter()
                .any(|name| name.ends_with("k_proj.bias")),
            "k_proj must have no bias parameter"
        );

        // The remapped header keys equal the module state names, 487 ↔ 487.
        let source_keys = checkpoint_encoder_keys();
        assert_eq!(source_keys.len(), 487, "header encoder key count");
        assert_bijection(&source_keys, &module_names);

        // Mutation controls: a renamed source key, a renamed module path and a
        // spurious `k_proj.bias` path each break the bijection.
        let mut renamed_source = source_keys.clone();
        let source = renamed_source
            .iter_mut()
            .find(|name| name.ends_with("embed_positions.weight"))
            .expect("position embedding source key exists");
        *source = source.replace("embed_positions", "renamed_positions");
        assert!(
            std::panic::catch_unwind(|| { assert_bijection(&renamed_source, &module_names) })
                .is_err()
        );

        let mut renamed_module = module_names.clone();
        let module_path = renamed_module
            .iter_mut()
            .find(|name| name.ends_with("embed_positions.weight"))
            .expect("position embedding module path exists");
        *module_path = module_path.replace("embed_positions", "renamed_positions");
        assert!(
            std::panic::catch_unwind(|| { assert_bijection(&source_keys, &renamed_module) })
                .is_err()
        );

        let mut biased_module = module_names.clone();
        let key_projection = biased_module
            .iter_mut()
            .find(|name| name.ends_with("self_attn.k_proj.weight"))
            .expect("self-attention key projection path exists");
        *key_projection = key_projection.replace("k_proj.weight", "k_proj.bias");
        assert!(
            std::panic::catch_unwind(|| { assert_bijection(&source_keys, &biased_module) })
                .is_err()
        );
    }

    #[test]
    fn production_self_attention_has_no_k_projection_bias() {
        let device = Device::flex();
        let attention = SelfAttention::new(&device, &checkpoint_config());
        let names = collect_attention(&attention);

        assert!(names.iter().any(|name| name == "k_proj.weight"));
        assert!(!names.iter().any(|name| name == "k_proj.bias"));
    }
}
