//! Load the Whisper checkpoint's decoder parameters into the decoder module.

use std::path::Path;

use burn::tensor::{Device, FloatDType};
use burn_store::{
    KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore, SafetensorsStoreError,
};

use crate::decoder::WhisperDecoder;

const DECODER_TENSOR_COUNT: usize = 100;
const ENCODER_TENSOR_COUNT: usize = 487;

/// Load the decoder parameters from a full Whisper safetensors checkpoint.
pub fn load_decoder(
    path: impl AsRef<Path>,
    device: &Device,
) -> Result<WhisperDecoder, SafetensorsStoreError> {
    let mut decoder_device = device.clone();
    if decoder_device.settings().float_dtype != FloatDType::F16 {
        decoder_device
            .configure(FloatDType::F16)
            .map_err(|error| SafetensorsStoreError::Other(error.to_string()))?;
    }
    let mut store = SafetensorsStore::from_file(path.as_ref().to_path_buf())
        .remap(key_remapper())
        .with_from_adapter(PyTorchToBurnAdapter)
        .allow_partial(true);
    let mut decoder = WhisperDecoder::new(&decoder_device)
        .map_err(|error| SafetensorsStoreError::Other(error.to_string()))?;
    let result = ModuleSnapshot::load_from(&mut decoder, &mut store)?;
    if !result.errors.is_empty()
        || !result.missing.is_empty()
        || result.applied.len() != DECODER_TENSOR_COUNT
        || result.unused.len() != ENCODER_TENSOR_COUNT
        || result
            .unused
            .iter()
            .any(|name| !name.starts_with("model.encoder."))
    {
        return Err(SafetensorsStoreError::ValidationFailed(format!(
            "decoder checkpoint application mismatch: applied={}, missing={}, unused={}, errors={:?}",
            result.applied.len(),
            result.missing.len(),
            result.unused.len(),
            result.errors,
        )));
    }
    Ok(decoder)
}

fn key_remapper() -> KeyRemapper {
    KeyRemapper::from_patterns(vec![
        (r"^model\.decoder\.", ""),
        (
            r"(^|\.)(layer_norm|self_attn_layer_norm|encoder_attn_layer_norm|final_layer_norm)\.weight$",
            "$1$2.gamma",
        ),
        (
            r"(^|\.)(layer_norm|self_attn_layer_norm|encoder_attn_layer_norm|final_layer_norm)\.bias$",
            "$1$2.beta",
        ),
    ])
    .expect("static Whisper decoder key patterns must compile")
}
