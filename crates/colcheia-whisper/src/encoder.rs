//! The Whisper encoder: log-mel in, encoder hidden states out.
//!
//! The tree mirrors the checkpoint key hierarchy (spec
//! `spec/m1-whisper-encoder.md` §4.2–§4.5, §4.6): `stem`, `embed_positions`,
//! `layers.{n}` and the final `layer_norm`.

use burn::module::{Module, Param};
use burn::nn::{LayerNorm, LayerNormConfig};
use burn::tensor::{Device, Tensor};

mod block;
mod stem;

#[cfg(test)]
pub(crate) use stem::CONV2_STRIDE;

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

/// Hidden size (`d_model`).
pub(crate) const D_MODEL: usize = 1280;

/// Attention heads.
pub(crate) const N_HEADS: usize = 20;

/// Per-head dimension, `D_MODEL / N_HEADS`.
pub(crate) const HEAD_DIM: usize = 64;

/// Conv-stem input channels: the 128 mel bins.
pub(crate) const N_MELS: usize = 128;

/// Feed-forward inner size.
pub(crate) const FFN_DIM: usize = 5120;

/// Encoder sequence length / positional-embedding table.
pub(crate) const MAX_SOURCE_POSITIONS: usize = 1500;

/// Number of pre-LN encoder blocks in Whisper-large-v3-turbo.
pub const N_LAYERS: usize = 32;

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
    /// `[1500, 1280]`, loaded from the checkpoint, not recomputed.
    pub weight: Param<Tensor<2>>,
}

/// Whisper-large-v3-turbo encoder: `(batch, 128, 3000)` mel -> `(batch, 1500, 1280)`.
#[derive(Module, Debug)]
pub struct WhisperEncoder {
    pub stem: ConvStem,
    pub embed_positions: EmbedPositions,
    pub layers: Vec<WhisperEncoderBlock>,
    pub layer_norm: LayerNorm,
}

impl WhisperEncoder {
    /// Initialize the module tree on `device` with default-initialized weights.
    /// The real weights are loaded from the safetensors checkpoint by the
    /// weight-loader package.
    pub fn new(device: &Device) -> Self {
        let stem = ConvStem::new(device);
        let embed_positions = EmbedPositions {
            weight: Param::from_tensor(Tensor::zeros([MAX_SOURCE_POSITIONS, D_MODEL], device)),
        };
        let layers = (0..N_LAYERS)
            .map(|_| WhisperEncoderBlock::new(device))
            .collect();
        let layer_norm = LayerNormConfig::new(D_MODEL).init(device);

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
    /// 1 through 32 are outputs of blocks 0 through 31, respectively.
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
    use burn::module::ModuleVisitor;
    use burn::nn::conv::Conv1dConfig;
    use burn::nn::{LinearConfig, PaddingConfig1d};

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

    pub(crate) fn module_state_names_for_loader_test() -> Vec<String> {
        let device = Device::flex();
        collect(&toy_encoder(&device))
    }

    fn collect_attention(attention: &SelfAttention) -> Vec<String> {
        let mut visitor = StateNames::default();
        attention.visit(&mut visitor);
        let mut names = visitor.names;
        names.sort();
        names
    }

    /// A toy-dimension twin of [`WhisperEncoder::new`].
    ///
    /// The assertion is about the *state-name map*, which is a property of the
    /// struct/field definitions, not of the tensor shapes or values. Building
    /// the real 1280-wide encoder would allocate ~2.5 GB; the toy widths keep
    /// the test cheap while every field, subtree and the `N_LAYERS` index range
    /// stay the ones production uses. Adding or renaming a field breaks this
    /// constructor at compile time, so it cannot drift silently.
    fn toy_encoder(device: &Device) -> WhisperEncoder {
        let d = 4;
        let ffn = 8;
        let layer = |device: &Device| WhisperEncoderBlock {
            self_attn_layer_norm: LayerNormConfig::new(d).init(device),
            self_attn: SelfAttention {
                q_proj: LinearConfig::new(d, d).init(device),
                k_proj: LinearConfig::new(d, d).with_bias(false).init(device),
                v_proj: LinearConfig::new(d, d).init(device),
                out_proj: LinearConfig::new(d, d).init(device),
            },
            final_layer_norm: LayerNormConfig::new(d).init(device),
            fc1: LinearConfig::new(d, ffn).init(device),
            fc2: LinearConfig::new(ffn, d).init(device),
        };

        WhisperEncoder {
            stem: ConvStem {
                conv1: Conv1dConfig::new(2, d, 3)
                    .with_padding(PaddingConfig1d::Explicit(1, 1))
                    .init(device),
                conv2: Conv1dConfig::new(d, d, 3)
                    .with_stride(2)
                    .with_padding(PaddingConfig1d::Explicit(1, 1))
                    .init(device),
            },
            embed_positions: EmbedPositions {
                weight: Param::from_tensor(Tensor::zeros([2, d], device)),
            },
            layers: (0..N_LAYERS).map(|_| layer(device)).collect(),
            layer_norm: LayerNormConfig::new(d).init(device),
        }
    }

    /// The §4.6 module field paths, including `stem.`; LayerNorm entries use
    /// checkpoint `weight`/`bias` spellings for set comparison.
    fn checkpoint_keys() -> Vec<String> {
        let mut keys = vec![
            "stem.conv1.weight".to_owned(),
            "stem.conv1.bias".to_owned(),
            "stem.conv2.weight".to_owned(),
            "stem.conv2.bias".to_owned(),
            "embed_positions.weight".to_owned(),
            "layer_norm.weight".to_owned(),
            "layer_norm.bias".to_owned(),
        ];
        let per_layer = [
            "self_attn_layer_norm.weight",
            "self_attn_layer_norm.bias",
            "self_attn.q_proj.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.v_proj.bias",
            "self_attn.out_proj.weight",
            "self_attn.out_proj.bias",
            "final_layer_norm.weight",
            "final_layer_norm.bias",
            "fc1.weight",
            "fc1.bias",
            "fc2.weight",
            "fc2.bias",
        ];
        for n in 0..N_LAYERS {
            for suffix in per_layer {
                keys.push(format!("layers.{n}.{suffix}"));
            }
        }
        keys.sort();
        keys
    }

    /// Burn names a normalization's scale/bias `gamma`/`beta`
    /// (`crates/burn-nn/src/modules/norm/layer.rs` at the pin), so the module's
    /// own state names differ from the checkpoint keys by that alias — which is
    /// what the loader's naming adaptation resolves (`burn-store`'s
    /// `PyTorchToBurnAdapter` maps `weight -> gamma`, `bias -> beta`, VERIFIED at
    /// `crates/burn-store/src/adapter.rs:443,514-516` at the pin).
    fn gamma_beta_to_weight_bias(names: &[String]) -> Vec<String> {
        names
            .iter()
            .map(|name| {
                name.strip_suffix(".gamma")
                    .map(|prefix| format!("{prefix}.weight"))
                    .or_else(|| {
                        name.strip_suffix(".beta")
                            .map(|prefix| format!("{prefix}.bias"))
                    })
                    .unwrap_or_else(|| name.clone())
            })
            .collect()
    }

    #[test]
    fn encoder_state_names_are_the_checkpoint_keys() {
        let device = Device::flex();
        let encoder = toy_encoder(&device);
        let module_names = collect(&encoder);

        // 7 top-level tensors + 32 layers × 15 tensors.
        assert_eq!(module_names.len(), 487, "module state-name count");

        // The module's own names carry burn's `gamma`/`beta` spelling for the
        // normalization params; that alias is what the loader resolves. Applying
        // it, every module state name is exactly a §4.6 checkpoint key.
        let mut renamed = gamma_beta_to_weight_bias(&module_names);
        renamed.sort();
        assert_eq!(renamed, checkpoint_keys());

        // `k_proj` carries no bias: no such path exists anywhere.
        assert!(
            !module_names
                .iter()
                .any(|name| name.ends_with("k_proj.bias")),
            "k_proj must have no bias parameter"
        );

        // The raw burn-side spelling, for the loader's naming adaptation.
        let test_layer = "layers.0.self_attn_layer_norm.gamma";
        assert!(
            module_names.iter().any(|name| name == test_layer),
            "expected the burn-side norm spelling {test_layer}"
        );
    }

    #[test]
    fn production_self_attention_has_no_k_projection_bias() {
        let device = Device::flex();
        let attention = SelfAttention::new(&device);
        let names = collect_attention(&attention);

        assert!(names.iter().any(|name| name == "k_proj.weight"));
        assert!(!names.iter().any(|name| name == "k_proj.bias"));
    }
}
