//! Load the full Hugging Face `model.safetensors` file into the Whisper encoder.

use std::path::Path;

use burn::tensor::{Device, FloatDType};
use burn_store::{
    KeyRemapper, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore, SafetensorsStoreError,
};

use crate::encoder::WhisperEncoder;

const ENCODER_TENSOR_COUNT: usize = 487;
const DECODER_TENSOR_COUNT: usize = 100;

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
) -> Result<WhisperEncoder, SafetensorsStoreError> {
    load_encoder_report(path, device).map(|(encoder, _)| encoder)
}

/// Load the encoder and report the applied, missing and unused tensor counts.
///
/// The reported counts come from the store's own application result, so a caller can
/// assert what the load measured rather than restating the loader's expectations.
pub fn load_encoder_report(
    path: impl AsRef<Path>,
    device: &Device,
) -> Result<(WhisperEncoder, LoadCounts), SafetensorsStoreError> {
    let mut encoder_device = device.clone();
    if encoder_device.settings().float_dtype != FloatDType::F16 {
        encoder_device
            .configure(FloatDType::F16)
            .map_err(|error| SafetensorsStoreError::Other(error.to_string()))?;
    }
    let mut store = SafetensorsStore::from_file(path.as_ref().to_path_buf())
        .remap(key_remapper())
        .with_from_adapter(PyTorchToBurnAdapter)
        .allow_partial(true);
    let mut encoder = WhisperEncoder::new(&encoder_device);
    let result = ModuleSnapshot::load_from(&mut encoder, &mut store)?;

    if !result.errors.is_empty()
        || !result.missing.is_empty()
        || result.applied.len() != ENCODER_TENSOR_COUNT
        || result.unused.len() != DECODER_TENSOR_COUNT
        || result
            .unused
            .iter()
            .any(|name| !name.starts_with("model.decoder."))
    {
        return Err(SafetensorsStoreError::ValidationFailed(format!(
            "checkpoint application mismatch: applied={}, missing={}, unused={}, errors={:?}",
            result.applied.len(),
            result.missing.len(),
            result.unused.len(),
            result.errors,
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

fn key_remapper() -> KeyRemapper {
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
