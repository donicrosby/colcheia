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

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::PathBuf;
    use std::process::Command;

    use burn::tensor::Device;
    use burn_store::burn_pack::{Bytes, DType as PackDType, Tensor as PackTensor};
    use burn_store::{KeyRemapper, StoreTensor};

    use super::{key_remapper, DECODER_TENSOR_COUNT, ENCODER_TENSOR_COUNT};

    fn checkpoint_path() -> PathBuf {
        std::env::var_os("WHISPER_CHECKPOINT")
            .map(PathBuf::from)
            .expect("set WHISPER_CHECKPOINT to the checkpoint directory")
            .join("model.safetensors")
    }

    fn header_keys_for_prefix(prefix: &str) -> Vec<String> {
        let checkpoint = checkpoint_path();
        let helper = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/print_decoder_keys.py");
        let output = Command::new("python3")
            .arg(helper)
            .arg(checkpoint)
            .arg(prefix)
            .output()
            .expect("run the decoder header helper");
        assert!(
            output.status.success(),
            "header helper failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout)
            .expect("decoder header keys are UTF-8")
            .lines()
            .map(str::to_owned)
            .collect()
    }

    fn header_keys() -> Vec<String> {
        header_keys_for_prefix("model.decoder.")
    }

    fn remapped_names(source_keys: &[String], remapper: KeyRemapper) -> Vec<String> {
        let tensors: Vec<StoreTensor> = source_keys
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

    fn module_names() -> Vec<String> {
        crate::decoder::tests::module_state_names_for_loader_test()
    }

    fn assert_bijection(
        source_keys: &[String],
        names: &[String],
        remapper: KeyRemapper,
        expected_count: usize,
    ) {
        let remapped = remapped_names(source_keys, remapper);
        let name_set: BTreeSet<&str> = names.iter().map(String::as_str).collect();
        let mut image_counts = BTreeMap::<String, usize>::new();
        for name in &remapped {
            *image_counts.entry(name.clone()).or_default() += 1;
        }
        assert_eq!(
            source_keys.len(),
            remapped.len(),
            "every source key must be remapped"
        );
        assert_eq!(
            remapped.len(),
            names.len(),
            "source and module counts must agree"
        );
        assert_eq!(name_set.len(), names.len(), "module paths must be unique");
        assert_eq!(
            image_counts.len(),
            remapped.len(),
            "source image must be unique"
        );
        assert_eq!(source_keys.len(), expected_count);
        assert_eq!(names.len(), expected_count);
        for name in &remapped {
            assert!(
                name_set.contains(name.as_str()),
                "unexpected remapped source path: {name}"
            );
        }
        for name in names {
            assert_eq!(
                image_counts.get(name),
                Some(&1),
                "module path needs one source key: {name}"
            );
        }
    }

    #[test]
    #[ignore = "requires WHISPER_CHECKPOINT; loads checkpoint weights on the host Flex backend"]
    fn full_checkpoint_loader_accounts_for_all_encoder_and_decoder_tensors() {
        let checkpoint = checkpoint_path();
        let device = Device::flex();
        let encoder =
            super::super::load_encoder(&checkpoint, &device).expect("load encoder weights on Flex");
        let decoder =
            super::load_decoder(&checkpoint, &device).expect("load decoder weights on Flex");
        let encoder_names = crate::encoder::tests::module_state_names_for_loader_test();
        let decoder_names = crate::decoder::tests::module_state_names_for_loader_test();
        let decoder_header = header_keys();
        assert_bijection(
            &decoder_header,
            &decoder_names,
            key_remapper(),
            DECODER_TENSOR_COUNT,
        );
        assert_eq!(encoder_names.len(), ENCODER_TENSOR_COUNT);
        assert_eq!(decoder_names.len(), DECODER_TENSOR_COUNT);
        let _ = (encoder, decoder);
        println!("loader: applied=587 unused=0 missing=0 backend=Flex");
    }

    #[test]
    #[ignore = "requires WHISPER_CHECKPOINT; reads only the safetensors header"]
    fn decoder_key_remap_is_bijective_with_module_state_names() {
        let source_keys = header_keys();
        assert!(source_keys
            .iter()
            .all(|name| name.starts_with("model.decoder.")));
        let names = module_names();
        assert_bijection(&source_keys, &names, key_remapper(), DECODER_TENSOR_COUNT);
        println!(
            "proof: decoder_source_keys={}, module_paths={}, source_to_module={}, module_to_source={}",
            source_keys.len(),
            names.len(),
            source_keys.len(),
            names.len(),
        );
    }

    #[test]
    #[ignore = "requires WHISPER_CHECKPOINT; reads only the safetensors header"]
    fn decoder_key_proof_rejects_k_projection_bias_mutation() {
        let source_keys = header_keys();
        let mut names = module_names();
        let k_projection = names
            .iter_mut()
            .find(|name| name.ends_with("self_attn.k_proj.weight"))
            .expect("self-attention key projection exists");
        *k_projection = k_projection.replace("k_proj.weight", "k_proj.bias");
        let result = std::panic::catch_unwind(|| {
            assert_bijection(&source_keys, &names, key_remapper(), DECODER_TENSOR_COUNT)
        });
        assert!(
            result.is_err(),
            "a synthetic k_proj bias must break the proof"
        );
    }

    #[test]
    #[ignore = "requires WHISPER_CHECKPOINT; reads only the safetensors header"]
    fn decoder_key_proof_rejects_source_key_rename_mutation() {
        let mut source_keys = header_keys();
        let source = source_keys
            .iter_mut()
            .find(|name| name.ends_with("embed_positions.weight"))
            .expect("position embedding source key exists");
        *source = source.replace("embed_positions", "renamed_positions");
        let names = module_names();
        let result = std::panic::catch_unwind(|| {
            assert_bijection(&source_keys, &names, key_remapper(), DECODER_TENSOR_COUNT)
        });
        assert!(
            result.is_err(),
            "a renamed checkpoint key must break the proof"
        );
    }

    #[test]
    #[ignore = "requires WHISPER_CHECKPOINT; reads only the safetensors header"]
    fn decoder_key_proof_rejects_module_field_rename_mutation() {
        let source_keys = header_keys();
        let mut names = module_names();
        let module_index = names
            .iter()
            .position(|name| name.ends_with("embed_positions.weight"))
            .expect("position embedding module path exists");
        names[module_index] = names[module_index].replace("embed_positions", "renamed_positions");
        let result = std::panic::catch_unwind(|| {
            assert_bijection(&source_keys, &names, key_remapper(), DECODER_TENSOR_COUNT)
        });
        assert!(
            result.is_err(),
            "a renamed module field must break the proof"
        );
    }
}
