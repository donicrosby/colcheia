//! The frontend's tensors on a device configured to F16 before anything else.
//!
//! This file is one test binary of its own because the device's default float
//! dtype locks process-wide: the device is configured to F16 before the first
//! tensor of this process exists — the condition the long-form path creates by
//! configuring the device for the checkpoint before it constructs anything —
//! and the test names the dtype each frontend tensor is built at.

use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData};
use colcheia_whisper::{WhisperFrontend, WhisperModelConfig, WhisperPreprocessorConfig};

/// The committed checkpoint's `config.json`, verbatim.
const COMMITTED_CONFIG_JSON: &str = include_str!("fixtures/whisper-large-v3-turbo/config.json");
/// The committed checkpoint's `preprocessor_config.json`, verbatim.
const COMMITTED_PREPROCESSOR_JSON: &str =
    include_str!("fixtures/whisper-large-v3-turbo/preprocessor_config.json");

#[test]
fn the_frontend_tensors_are_built_in_f32_on_an_f16_configured_device() {
    // The long-form path configures the device for the checkpoint before any
    // tensor exists on it; this process is the device's first user.
    let mut device = Device::flex();
    device
        .configure(FloatDType::F16)
        .expect("the host device is configured to F16 before its first tensor");
    assert_eq!(
        device.settings().float_dtype,
        FloatDType::F16,
        "the device's default float dtype"
    );

    let model = WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
        .expect("the committed model record parses");
    let preprocessor = WhisperPreprocessorConfig::from_json_str(COMMITTED_PREPROCESSOR_JSON)
        .expect("the committed preprocessor record parses");
    let frontend = WhisperFrontend::new(
        &device,
        model.num_mel_bins,
        preprocessor.n_fft,
        preprocessor.n_samples,
    )
    .expect("the committed records build the frontend");

    assert_eq!(
        frontend.mel_filters.dtype(),
        DType::F32,
        "the mel filterbank is built in F32 on a device whose default float dtype is F16"
    );
    assert_eq!(
        frontend.hann_window.dtype(),
        DType::F32,
        "the Hann window is built in F32 on a device whose default float dtype is F16"
    );

    // Both tensors in F32 is what lets the first window's forward run on this
    // device: a tensor built at the device default is an operand of a second
    // dtype in the F32 pipeline, which the pinned matmul refuses.
    let audio = Tensor::<2>::from_data(
        TensorData::new(vec![0.0_f32; 16_000], [1, 16_000]),
        (&device, DType::F32),
    );
    let mel = frontend
        .log_mel_f32(audio)
        .expect("a one-second waveform runs");
    assert_eq!(mel.dtype(), DType::F32, "the log-mel is computed in F32");
}
