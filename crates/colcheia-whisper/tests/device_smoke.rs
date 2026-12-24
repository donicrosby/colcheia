//! The device smoke test, isolated in its own process.
//!
//! The checkpoint-dependent tests live in `tests/` integration binaries so no two
//! concerns share process state: a sibling test that builds a module on the host
//! `flex` backend first locks the process-wide default float dtype, and a later F16
//! load configuration in the same process then fails. One integration binary per
//! concern keeps the device test on the HIP backend and the host tests on `flex`.

use std::path::PathBuf;

use burn::tensor::{DType, Device, Tensor};
use colcheia_executor::test_support;
use colcheia_whisper::{load_encoder, WhisperModelConfig};

/// The checkpoint directory through the serving binary's model-input
/// resolve; an absent model input reports the skip instead of failing.
fn checkpoint_directory() -> Option<PathBuf> {
    match test_support::checkpoint_directory_from_env() {
        Ok(Some(directory)) => Some(directory),
        Ok(None) => {
            eprintln!(
                "set {} to the checkpoint directory; ignoring",
                test_support::MODEL_VAR
            );
            None
        }
        Err(error) => panic!("{error}"),
    }
}

/// Mel frames of the smoke input; the stem halves the frame count once.
const SMOKE_MEL_FRAMES: usize = 200;

/// Encoder output shape for the smoke mel: `(1, frames / 2, d_model)`.
fn smoke_output_shape() -> [usize; 3] {
    [1, SMOKE_MEL_FRAMES / 2, 1280]
}

#[test]
#[ignore = "requires the MODEL variable, a ROCm/HIP device and the memory-limited container invocation in the crate README"]
fn zero_mel_forward_produces_finite_encoder_output() {
    let device = Device::rocm(0);
    let Some(checkpoint) = checkpoint_directory() else {
        return;
    };
    let config =
        WhisperModelConfig::from_checkpoint_dir(&checkpoint).expect("the committed config parses");
    let checkpoint = checkpoint.join("model.safetensors");
    eprintln!("phase=checkpoint_load_start");
    let encoder = load_encoder(&checkpoint, &device, &config).expect("load encoder checkpoint");
    eprintln!("phase=checkpoint_load_complete");

    let mel = Tensor::<3>::zeros([1, 128, SMOKE_MEL_FRAMES], (&device, DType::F16));
    eprintln!("phase=forward_start");
    let output = encoder.forward(mel);
    eprintln!("phase=forward_complete");
    let output_shape = output.dims();
    let output_dtype = output.dtype();
    let contains_nan = output.contains_nan().into_scalar::<bool>();
    assert_eq!(output_shape, smoke_output_shape());
    assert_eq!(output_dtype, DType::F16);
    assert!(!contains_nan, "encoder output contains NaN");
    println!(
        "smoke: backend=HIP output_shape={output_shape:?} dtype={output_dtype:?} contains_nan={contains_nan} blocks={}",
        encoder.block_count()
    );
}
