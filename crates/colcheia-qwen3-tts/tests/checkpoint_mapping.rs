//! Every header entry is placed in the module its prefix names.

mod fixture;

use std::collections::BTreeMap;

use colcheia_qwen3_tts::checkpoint::{Qwen3TtsCheckpoint, TensorModule};

use fixture::SyntheticCheckpoint;

/// The module the design's prefix set gives each tensor.
const EXPECTED: &[(&str, TensorModule)] = &[
    ("talker.model.norm.weight", TensorModule::TalkerModel),
    (
        "talker.model.layers.0.self_attn.q_norm.weight",
        TensorModule::TalkerModel,
    ),
    ("talker.codec_head.weight", TensorModule::TalkerCodecHead),
    (
        "talker.code_predictor.lm_head.0.weight",
        TensorModule::TalkerCodePredictor,
    ),
    (
        "talker.code_predictor.model.codec_embedding.14.weight",
        TensorModule::TalkerCodePredictor,
    ),
    (
        "talker.text_projection.linear_fc1.bias",
        TensorModule::TalkerTextProjection,
    ),
    ("decoder.pre_conv.conv.bias", TensorModule::DecoderPreConv),
    (
        "decoder.pre_transformer.layers.7.input_layernorm.weight",
        TensorModule::DecoderPreTransformer,
    ),
    ("decoder.decoder.0.conv.weight", TensorModule::DecoderBlock),
    (
        "decoder.decoder.4.block.3.conv2.conv.weight",
        TensorModule::DecoderBlock,
    ),
    ("decoder.decoder.6.conv.weight", TensorModule::DecoderBlock),
    (
        "decoder.quantizer.rvq_rest.vq.layers.14._codebook.embedding_sum",
        TensorModule::DecoderQuantizer,
    ),
    (
        "decoder.upsample.1.1.pwconv2.weight",
        TensorModule::DecoderUpsample,
    ),
    (
        "encoder.downsample.conv.weight",
        TensorModule::EncoderDownsample,
    ),
    (
        "encoder.encoder.layers.10.block.3.conv.weight",
        TensorModule::EncoderLayers,
    ),
    (
        "encoder.encoder_transformer.layers.7.mlp.fc1.weight",
        TensorModule::EncoderTransformer,
    ),
    (
        "encoder.quantizer.acoustic_residual_vector_quantizer.layers.30.codebook.initialized",
        TensorModule::EncoderAcousticQuantizer,
    ),
    (
        "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.embed_sum",
        TensorModule::EncoderSemanticQuantizer,
    ),
];

#[test]
fn the_loader_places_every_entry_in_the_module_its_prefix_names() {
    let (directory, _config) = SyntheticCheckpoint::complete();

    let checkpoint =
        Qwen3TtsCheckpoint::load(directory.path()).expect("a complete checkpoint loads");

    for (name, module) in EXPECTED {
        assert_eq!(
            checkpoint
                .talker()
                .module(name)
                .or_else(|| checkpoint.tokenizer().module(name)),
            Some(*module),
            "{name} is placed in {module:?}"
        );
    }

    for index in [checkpoint.talker(), checkpoint.tokenizer()] {
        assert_eq!(index.len(), index.names().count());
        for name in index.names() {
            assert!(index.module(name).is_some(), "{name} is in no module");
            assert!(TensorModule::of(name).is_some(), "{name} is unplaced");
        }
    }
}

#[test]
fn the_loader_groups_the_tensors_as_the_inventory_derives() {
    let (directory, _config) = SyntheticCheckpoint::complete();

    let checkpoint =
        Qwen3TtsCheckpoint::load(directory.path()).expect("a complete checkpoint loads");

    let mut counts: BTreeMap<TensorModule, usize> = BTreeMap::new();
    for index in [checkpoint.talker(), checkpoint.tokenizer()] {
        for name in index.names() {
            let module = index.module(name).expect("every entry is placed");
            *counts.entry(module).or_default() += 1;
        }
    }

    let expected = [
        (TensorModule::TalkerModel, 311),
        (TensorModule::TalkerCodecHead, 1),
        (TensorModule::TalkerCodePredictor, 86),
        (TensorModule::TalkerTextProjection, 4),
        (TensorModule::DecoderPreConv, 2),
        (TensorModule::DecoderPreTransformer, 93),
        (TensorModule::DecoderBlock, 118),
        (TensorModule::DecoderQuantizer, 36),
        (TensorModule::DecoderUpsample, 22),
        (TensorModule::EncoderDownsample, 1),
        (TensorModule::EncoderLayers, 28),
        (TensorModule::EncoderTransformer, 96),
        (TensorModule::EncoderAcousticQuantizer, 95),
        (TensorModule::EncoderSemanticQuantizer, 5),
    ];

    for (module, count) in expected {
        assert_eq!(counts.remove(&module), Some(count), "{module:?}");
    }
    assert!(
        counts.is_empty(),
        "no other module carries a tensor: {counts:?}"
    );
}
