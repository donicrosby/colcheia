use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::path::PathBuf;
use std::process::Command;

use burn::tensor::{DType, Device, Tensor};
use burn_store::burn_pack::{Bytes, DType as PackDType, Tensor as PackTensor};
use burn_store::{KeyRemapper, StoreTensor};

use crate::encoder::{CONV2_STRIDE, D_MODEL, N_LAYERS};

use super::{key_remapper, load_encoder, DECODER_TENSOR_COUNT, ENCODER_TENSOR_COUNT};

const SMOKE_MEL_FRAMES: usize = 200;

fn smoke_output_shape() -> [usize; 3] {
    [1, SMOKE_MEL_FRAMES.div_ceil(CONV2_STRIDE), D_MODEL]
}

fn forward_with_block_reads(
    encoder: &super::super::WhisperEncoder,
    mel: Tensor<3>,
    phase: &str,
) -> Tensor<3> {
    let mut reads = 0;
    let output = encoder.forward_with_observer(mel, |block, output| {
        let contains_nan = output.clone().contains_nan().into_scalar::<bool>();
        assert!(!contains_nan, "block {block} produced NaN");
        eprintln!("phase={phase}_block_read index={block}");
        reads += 1;
        output.clone()
    });
    assert_eq!(reads, N_LAYERS, "every encoder block was read");
    output
}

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
#[ignore = "requires WHISPER_CHECKPOINT, a ROCm/HIP device and the memory-limited container invocation in the crate README"]
fn checkpoint_load_and_zero_mel_forward_produce_finite_encoder_output() {
    let device = Device::rocm(0);
    eprintln!("phase=checkpoint_load_start");
    let encoder = load_encoder(checkpoint_file(), &device).expect("load encoder checkpoint");
    eprintln!("phase=checkpoint_load_complete");
    let mel = Tensor::<3>::zeros([1, 128, SMOKE_MEL_FRAMES], (&device, DType::F16));
    eprintln!("phase=first_forward_start");
    let output = forward_with_block_reads(&encoder, mel, "first_forward");
    let output_shape = output.dims();
    let output_dtype = output.dtype();
    let contains_nan = output.clone().contains_nan().into_scalar::<bool>();
    assert_eq!(output_shape, smoke_output_shape());
    assert_eq!(output_dtype, DType::F16);
    assert!(!contains_nan, "encoder output contains NaN");
    drop(output);
    eprintln!("phase=first_forward_complete");

    let mel = Tensor::<3>::zeros([1, 128, SMOKE_MEL_FRAMES], (&device, DType::F16));
    eprintln!("phase=second_forward_start");
    let output = forward_with_block_reads(&encoder, mel, "second_forward");
    eprintln!("phase=second_forward_complete");
    assert_eq!(output.dims(), smoke_output_shape());
    assert_eq!(output.dtype(), DType::F16);
    let contains_nan = output.contains_nan().into_scalar::<bool>();
    assert!(!contains_nan, "second encoder output contains NaN");
    println!(
        "smoke: backend=HIP output_shape={output_shape:?} dtype={output_dtype:?} contains_nan={contains_nan} applied={ENCODER_TENSOR_COUNT} unused_decoder={DECODER_TENSOR_COUNT}"
    );
}
