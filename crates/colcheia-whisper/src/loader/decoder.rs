//! Load the Whisper checkpoint's decoder parameters into the decoder module.

use std::path::Path;

use burn::tensor::{Device, FloatDType};
use burn_store::{
    KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore, SafetensorsStoreError,
};

use crate::config::{cross_check_safetensors_header, WhisperModelConfig};
use crate::decoder::WhisperDecoder;
use crate::loader::LoadCounts;

/// Load the decoder parameters from a full Whisper safetensors checkpoint.
pub fn load_decoder(
    path: impl AsRef<Path>,
    device: &Device,
    config: &WhisperModelConfig,
) -> Result<WhisperDecoder, SafetensorsStoreError> {
    load_decoder_report(path, device, config).map(|(decoder, _)| decoder)
}

/// Load the decoder and report the applied, missing and unused tensor counts.
///
/// The record is cross-checked against the safetensors header before any tensor
/// moves, and the reported counts come from the store's own application result,
/// so a caller can assert what the load measured rather than restating the
/// loader's expectations.
pub fn load_decoder_report(
    path: impl AsRef<Path>,
    device: &Device,
    config: &WhisperModelConfig,
) -> Result<(WhisperDecoder, LoadCounts), SafetensorsStoreError> {
    // The header is the oracle: refuse a header the record does not describe
    // before any tensor is read.
    cross_check_safetensors_header(config, path.as_ref())
        .map_err(|error| SafetensorsStoreError::Other(error.to_string()))?;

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
    let mut decoder = WhisperDecoder::new(&decoder_device, config)
        .map_err(|error| SafetensorsStoreError::Other(error.to_string()))?;
    let result = ModuleSnapshot::load_from(&mut decoder, &mut store)?;

    let expected_applied = 4 + config.decoder_layers as usize * 24;
    let expected_unused = 7 + config.encoder_layers as usize * 15;
    if !result.errors.is_empty()
        || !result.missing.is_empty()
        || result.applied.len() != expected_applied
        || result.unused.len() != expected_unused
        || result
            .unused
            .iter()
            .any(|name| !name.starts_with("model.encoder."))
    {
        return Err(SafetensorsStoreError::ValidationFailed(format!(
            "decoder checkpoint application mismatch: applied={}, missing={}, unused={}, errors={:?}; \
             expected applied={expected_applied} (4 + {} × 24), unused={expected_unused} (7 + {} × 15), missing=0",
            result.applied.len(),
            result.missing.len(),
            result.unused.len(),
            result.errors,
            config.decoder_layers,
            config.encoder_layers,
        )));
    }
    Ok((
        decoder,
        LoadCounts {
            applied: result.applied.len(),
            missing: result.missing.len(),
            unused: result.unused.len(),
        },
    ))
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
