use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::path::PathBuf;
use std::process::Command;

use burn::tensor::{DType, Device, Tensor};
use burn_store::burn_pack::{Bytes, DType as PackDType, Tensor as PackTensor};
use burn_store::{KeyRemapper, StoreTensor};

use super::{key_remapper, load_encoder, DECODER_TENSOR_COUNT, ENCODER_TENSOR_COUNT};

fn checkpoint_file() -> PathBuf {
    env::var_os("WHISPER_CHECKPOINT")
        .map(PathBuf::from)
        .expect("set WHISPER_CHECKPOINT to the checkpoint directory")
        .join("model.safetensors")
}

fn apply_remapper(paths: Vec<String>, remapper: KeyRemapper) -> Vec<String> {
    let tensors: Vec<StoreTensor> = paths
        .into_iter()
        .map(|name| {
            StoreTensor::from(PackTensor::new(
                name,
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

#[test]
#[ignore = "requires WHISPER_CHECKPOINT; reads only the safetensors header"]
fn checkpoint_key_remap_is_bijective_with_module_state_names() {
    let checkpoint = checkpoint_file();
    let helper = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/print_encoder_keys.py");
    let output = Command::new("python3")
        .arg(helper)
        .arg(&checkpoint)
        .output()
        .expect("run the header-only safetensors key helper");
    assert!(
        output.status.success(),
        "header helper failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let checkpoint_keys: Vec<String> = String::from_utf8(output.stdout)
        .expect("header helper output is UTF-8")
        .lines()
        .map(str::to_owned)
        .collect();
    let checkpoint_count = checkpoint_keys.len();
    assert_eq!(checkpoint_count, ENCODER_TENSOR_COUNT);
    assert!(checkpoint_keys
        .iter()
        .all(|name| name.starts_with("model.encoder.")));

    let remapped = apply_remapper(checkpoint_keys, key_remapper());
    let module_names = crate::encoder::tests::module_state_names_for_loader_test();
    let module_set: BTreeSet<&str> = module_names.iter().map(String::as_str).collect();
    let mut image_counts = BTreeMap::<String, usize>::new();
    for name in &remapped {
        *image_counts.entry(name.clone()).or_default() += 1;
    }

    assert_eq!(module_names.len(), ENCODER_TENSOR_COUNT);
    assert_eq!(
        module_set.len(),
        ENCODER_TENSOR_COUNT,
        "module names are unique"
    );
    assert_eq!(remapped.len(), ENCODER_TENSOR_COUNT);
    assert_eq!(
        image_counts.len(),
        ENCODER_TENSOR_COUNT,
        "remapped images are unique"
    );

    for name in &remapped {
        assert!(
            module_set.contains(name.as_str()),
            "unexpected remapped key: {name}"
        );
    }
    for name in &module_names {
        assert_eq!(
            image_counts.get(name),
            Some(&1),
            "module state name must have exactly one checkpoint source: {name}"
        );
    }

    println!(
        "proof: checkpoint_keys={checkpoint_count}, module_names={}, checkpoint_to_module={}, module_to_checkpoint={}, unique_images={}",
        module_names.len(),
        remapped.len(),
        module_names.len(),
        image_counts.len(),
    );
}

#[test]
#[ignore = "requires WHISPER_CHECKPOINT, a ROCm/HIP device and the memory-limited container invocation — DO NOT RUN until the memory fix lands"]
fn checkpoint_load_and_zero_mel_forward_produce_finite_encoder_output() {
    let device = Device::rocm(0);
    let encoder = load_encoder(checkpoint_file(), &device).expect("load encoder checkpoint");
    let mel = Tensor::<3>::zeros([1, 128, 3000], (&device, DType::F16));
    let output = encoder.forward(mel);

    assert_eq!(output.dims(), [1, 1500, 1280]);
    assert_eq!(output.dtype(), DType::F16);
    let output_shape = output.dims();
    let output_dtype = output.dtype();
    let contains_nan = output.clone().contains_nan().into_scalar::<bool>();
    assert!(!contains_nan, "encoder output contains NaN");
    println!(
        "smoke: backend=HIP output_shape={output_shape:?} dtype={output_dtype:?} contains_nan={contains_nan} applied={ENCODER_TENSOR_COUNT} unused_decoder={DECODER_TENSOR_COUNT}"
    );
}
