//! The talker decoder's weight keys map onto its parameters one to one.
//!
//! The weights file holds every talker component's tensors under the
//! `talker.` prefix; the store remaps them before they are applied to the
//! decoder's module tree. The remap is proved against the committed header
//! without reading any weight bytes: every talker tensor of the decoder lands
//! on exactly one parameter name, and every parameter name is the image of
//! exactly one tensor.

use burn::tensor::Device;
use burn_store::ModuleSnapshot;
use colcheia_qwen3_tts::talker::{remap_key, TalkerDecoder, TalkerShape};

/// The committed header of the checkpoint's talker weights file.
const TALKER_HEADER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b/model.safetensors.header.json"
);

/// The code predictor's prefix inside the talker weights file; the decoder
/// does not carry the predictor, so its tensors stay unused.
const PREDICTOR_PREFIX: &str = "talker.code_predictor.";

/// A shape with the checkpoint's layer count and small projections: the
/// parameter names depend on the module layout and the layer number only.
fn naming_shape() -> TalkerShape {
    TalkerShape {
        hidden_size: 8,
        intermediate_size: 16,
        num_hidden_layers: 28,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 8,
        codec_vocab_size: 12,
        text_vocab_size: 20,
        text_hidden_size: 6,
        max_position_embeddings: 64,
        rms_norm_eps: 1.0e-6,
        rope_theta: 1.0e6,
        mrope_section: [1, 1, 2],
        position_id_per_seconds: Some(13),
    }
}

/// The remapped talker keys of the committed header equal the decoder's
/// parameter names.
#[test]
fn talker_weight_keys_map_onto_parameters_one_to_one() {
    let header: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(TALKER_HEADER).expect("the header reads"))
            .expect("the header is JSON");
    let mut source: Vec<String> = header
        .as_object()
        .expect("the header is an object")
        .keys()
        .filter(|name| name.starts_with("talker.") && !name.starts_with(PREDICTOR_PREFIX))
        .map(|name| remap_key(name))
        .collect();
    source.sort();

    let device = Device::flex();
    let decoder = TalkerDecoder::new(&naming_shape(), &device);
    let mut parameters: Vec<String> = decoder
        .collect(None, None, false)
        .iter()
        .map(|tensor| tensor.name.clone())
        .collect();
    parameters.sort();

    assert_eq!(
        parameters, source,
        "the decoder's parameter names are the remapped talker tensor keys"
    );
    assert_eq!(
        source.len(),
        8 + 11 * 28,
        "the decoder carries eight outer tensors and eleven per layer"
    );
}
