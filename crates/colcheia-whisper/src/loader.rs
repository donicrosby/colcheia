//! Load the full Hugging Face `model.safetensors` file into the Whisper encoder.

use std::path::Path;

use burn::tensor::{Device, DeviceError, FloatDType};
use burn_store::{
    KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore, SafetensorsStoreError,
};

use crate::config::{cross_check_safetensors_header, WhisperModelConfig};
use crate::encoder::WhisperEncoder;

/// Counts reported by one checkpoint application pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadCounts {
    /// Checkpoint tensors applied to module parameters.
    pub applied: usize,
    /// Module parameters left at their initialization because the checkpoint had no source.
    pub missing: usize,
    /// Checkpoint tensors no module parameter consumed.
    pub unused: usize,
}

/// Configure `device` for the checkpoint's default float dtype, F16.
///
/// It must be called before any tensor is created on the device, and before
/// any other configuration call: a device's default data types lock on its
/// first tensor operation or on a first `configure`, and a later change is
/// refused with [`DeviceError::AlreadyInitialized`] (burn at
/// `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
/// `crates/burn-tensor/src/device.rs`, `configure`). The decoder's attention
/// cache is allocated in the device's configured dtype, so the configuration
/// is not skippable: a device left at its default would allocate that cache at
/// F32 and change the decode's numerics.
///
/// A device whose settings are already F16 is returned unchanged.
///
/// # Errors
///
/// Returns the device's own error when its settings were initialized at
/// another dtype, and [`DeviceError::UnsupportedDType`] when the backend does
/// not support F16.
pub fn device_configured_for_checkpoint(device: &Device) -> Result<Device, DeviceError> {
    let mut configured = device.clone();
    if configured.settings().float_dtype != FloatDType::F16 {
        configured.configure(FloatDType::F16)?;
    }
    Ok(configured)
}

/// Load the full checkpoint's `model.safetensors` file onto `device`.
///
/// The path must name the safetensors file, not its containing directory. The device is
/// configured to F16 before module initialization. Source tensors remain F16:
/// `PyTorchToBurnAdapter` transposes linear weights without casting their dtype.
/// The `model.encoder.` prefix, stem nesting, and LayerNorm spellings are handled by the
/// ordered key-remapping rules below.
pub fn load_encoder(
    path: impl AsRef<Path>,
    device: &Device,
    config: &WhisperModelConfig,
) -> Result<WhisperEncoder, SafetensorsStoreError> {
    load_encoder_report(path, device, config).map(|(encoder, _)| encoder)
}

/// Load the encoder and report the applied, missing and unused tensor counts.
///
/// The record is cross-checked against the safetensors header before any tensor
/// moves, and the reported counts come from the store's own application result,
/// so a caller can assert what the load measured rather than restating the
/// loader's expectations.
pub fn load_encoder_report(
    path: impl AsRef<Path>,
    device: &Device,
    config: &WhisperModelConfig,
) -> Result<(WhisperEncoder, LoadCounts), SafetensorsStoreError> {
    // The header is the oracle: refuse a header the record does not describe
    // before any tensor is read.
    cross_check_safetensors_header(config, path.as_ref())
        .map_err(|error| SafetensorsStoreError::Other(error.to_string()))?;

    let encoder_device = device_configured_for_checkpoint(device)
        .map_err(|error| SafetensorsStoreError::Other(error.to_string()))?;
    let mut store = SafetensorsStore::from_file(path.as_ref().to_path_buf())
        .remap(key_remapper())
        .with_from_adapter(PyTorchToBurnAdapter)
        .allow_partial(true);
    let mut encoder = WhisperEncoder::new(&encoder_device, config);
    let result = ModuleSnapshot::load_from(&mut encoder, &mut store)?;

    let expected_applied = 7 + config.encoder_layers as usize * 15;
    let expected_unused = 4 + config.decoder_layers as usize * 24;
    if !result.errors.is_empty()
        || !result.missing.is_empty()
        || result.applied.len() != expected_applied
        || result.unused.len() != expected_unused
        || result
            .unused
            .iter()
            .any(|name| !name.starts_with("model.decoder."))
    {
        return Err(SafetensorsStoreError::ValidationFailed(format!(
            "checkpoint application mismatch: applied={}, missing={}, unused={}, errors={:?}; \
             expected applied={expected_applied} (7 + {} × 15), unused={expected_unused} (4 + {} × 24), missing=0",
            result.applied.len(),
            result.missing.len(),
            result.unused.len(),
            result.errors,
            config.encoder_layers,
            config.decoder_layers,
        )));
    }

    Ok((
        encoder,
        LoadCounts {
            applied: result.applied.len(),
            missing: result.missing.len(),
            unused: result.unused.len(),
        },
    ))
}

pub(crate) fn key_remapper() -> KeyRemapper {
    // KeyRemapper applies each pattern to the previous path; see
    // `crates/burn-store/src/keyremapper.rs` at burn b4c723732f2819c5952df1a54b9f587b6a3e477a.
    KeyRemapper::from_patterns(vec![
        (r"^model\.encoder\.", ""),
        (r"^(conv1|conv2)\.", "stem.$1."),
        (
            r"(^|\.)(layer_norm|self_attn_layer_norm|final_layer_norm)\.weight$",
            "$1$2.gamma",
        ),
        (
            r"(^|\.)(layer_norm|self_attn_layer_norm|final_layer_norm)\.bias$",
            "$1$2.beta",
        ),
    ])
    .expect("static Whisper checkpoint key patterns must compile")
}

mod decoder;

pub use decoder::{load_decoder, load_decoder_report};
