//! Applying the checkpoint's safetensors weights to the talker decoder.
//!
//! The talker's weights file carries every talker component's tensors under
//! the `talker.` prefix, the code predictor's among them. The store applies
//! the decoder's own tensors through the key remapper and the PyTorch-to-burn
//! adapter, casting the checkpoint's BF16 floats to the f32 the decoder runs
//! in; the code predictor's tensors are counted as unused.

use std::path::Path;

use burn::tensor::{DType, Device};
use burn_store::{
    FloatCastAdapter, KeyRemapper, ModuleAdapter, ModuleSnapshot, PyTorchToBurnAdapter,
    SafetensorsStore, SafetensorsStoreError,
};

use super::decoder::TalkerDecoder;
use super::shape::TalkerShape;
use crate::error::Qwen3TtsError;

/// The number of tensors one decoder layer carries: the four attention
/// projections, the two head norms, the two layer norms and the three
/// feed-forward projections.
const LAYER_TENSORS: usize = 11;

/// The tensors the decoder carries outside its layers: the two embedding
/// tables, the final norm, the text projection's two weighted linear layers
/// and the codec head.
const OUTER_TENSORS: usize = 8;

/// Load the talker decoder's weights from a checkpoint's talker weights file.
///
/// Every parameter of the module tree must receive a tensor: a missing or
/// refused tensor is a load failure, not a zero-filled parameter. The file's
/// other tensors are the code predictor's own and stay unused.
pub fn load_decoder(
    path: &Path,
    shape: &TalkerShape,
    device: &Device,
) -> Result<TalkerDecoder, Qwen3TtsError> {
    let mut store = SafetensorsStore::from_file(path.to_path_buf())
        .remap(key_remapper())
        .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(DType::F32)))
        .allow_partial(true);
    let mut decoder = TalkerDecoder::new(shape, device);
    let result = ModuleSnapshot::load_from(&mut decoder, &mut store).map_err(|source| {
        Qwen3TtsError::WeightsLoad {
            file: path.to_path_buf(),
            source,
        }
    })?;
    let expected_applied = OUTER_TENSORS + LAYER_TENSORS * shape.num_hidden_layers;
    let unused_elsewhere = result
        .unused
        .iter()
        .any(|name| !name.starts_with("code_predictor."));
    if !result.errors.is_empty()
        || !result.missing.is_empty()
        || result.applied.len() != expected_applied
        || unused_elsewhere
    {
        return Err(Qwen3TtsError::WeightsLoad {
            file: path.to_path_buf(),
            source: SafetensorsStoreError::ValidationFailed(format!(
                "talker weight application mismatch: applied={}, expected={expected_applied}, missing={}, unused={}, errors={:?}",
                result.applied.len(),
                result.missing.len(),
                result.unused.len(),
                result.errors,
            )),
        });
    }
    Ok(decoder)
}

/// The store's key remapper for the checkpoint's talker tensors.
///
/// The `talker.` prefix is dropped, and each RMSNorm weight takes the name of
/// the module field it fills.
pub fn key_remapper() -> KeyRemapper {
    KeyRemapper::from_patterns(vec![
        (r"^talker\.", ""),
        (
            r"(^|\.)(input_layernorm|post_attention_layernorm|q_norm|k_norm|norm)\.weight$",
            "$1$2.gamma",
        ),
    ])
    .expect("static talker key patterns must compile")
}

/// The name the store presents for one checkpoint tensor key.
///
/// Applies the remapper's patterns in order, so the key mapping can be proved
/// against the module's own parameter names without a weights file.
pub fn remap_key(key: &str) -> String {
    key_remapper()
        .to_regex_pairs()
        .iter()
        .fold(key.to_string(), |name, (pattern, replacement)| {
            if pattern.is_match(&name) {
                pattern
                    .replace_all(&name, replacement.as_str())
                    .into_owned()
            } else {
                name
            }
        })
}
