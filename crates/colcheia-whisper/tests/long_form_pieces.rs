//! The long-form pieces load in the one order a device accepts.
//!
//! This file is one test binary of its own because the device's default float
//! dtype locks process-wide: the first tensor of this process is created after
//! the device has been configured for the checkpoint. The constructor's first
//! act is proved where the device is still fresh — in a child process of this
//! same test, where `LongFormPieces::load` is the first thing that touches the
//! host device. Set `MODEL` to the checkpoint directory (the serving binary's
//! model input) and
//! `VOICE_ACTIVITY_BASELINE_WEIGHTS` to the detector file the long-form path
//! loads by default; a test whose variable is unset prints which and passes
//! without asserting.

use std::path::{Path, PathBuf};
use std::process::Command;

use burn::tensor::{Device, FloatDType};
use colcheia_executor::test_support;
use colcheia_whisper::{
    device_configured_for_checkpoint, LongFormPieces, WhisperCheckpointConfig,
    WhisperPreprocessorConfig,
};

const TEST_NAME: &str = "the_long_form_pieces_load_in_an_order_a_device_accepts";
const CHILD_VARIABLE: &str = "LONG_FORM_PIECES_CHILD_LOAD";

/// Load the four pieces from a device with no tensors on it yet.
fn load_on_a_fresh_device(
    weights: &Path,
    model_file: &Path,
    record: &WhisperCheckpointConfig,
    preprocessor: &WhisperPreprocessorConfig,
) {
    let device = Device::flex();
    let pieces = LongFormPieces::load(&device, weights, model_file, record, preprocessor)
        .expect("the constructor configures a fresh device and builds every piece");
    assert_eq!(
        device.settings().float_dtype,
        FloatDType::F16,
        "the constructor configured the fresh device for the checkpoint"
    );
    drop(pieces);
}

#[test]
fn the_long_form_pieces_load_in_an_order_a_device_accepts() {
    let Some(checkpoint) =
        test_support::checkpoint_directory_from_env().expect("the model input resolves")
    else {
        println!(
            "skipping {TEST_NAME}: set {} to the checkpoint directory",
            test_support::MODEL_VAR
        );
        return;
    };
    let Some(weights) = std::env::var_os("VOICE_ACTIVITY_BASELINE_WEIGHTS").map(PathBuf::from)
    else {
        println!(
            "skipping {TEST_NAME}: set VOICE_ACTIVITY_BASELINE_WEIGHTS to the detector's weights file"
        );
        return;
    };

    let record = WhisperCheckpointConfig::from_checkpoint_dir(&checkpoint)
        .expect("the checkpoint's configuration records parse");
    let preprocessor = WhisperPreprocessorConfig::from_checkpoint_dir(&checkpoint)
        .expect("the checkpoint's preprocessor records parse");
    let model_file = checkpoint.join("model.safetensors");

    // The child process is the one whose device has no tensors yet: there the
    // constructor's own first call is what configures it.
    if std::env::var_os(CHILD_VARIABLE).is_some() {
        load_on_a_fresh_device(&weights, &model_file, &record, &preprocessor);
        return;
    }

    // In this process the function is read first: a fresh device comes back
    // configured, and a second call leaves the settings as they were.
    let device = Device::flex();
    let configured = device_configured_for_checkpoint(&device)
        .expect("a fresh device is configured for the checkpoint");
    assert_eq!(
        configured.settings().float_dtype,
        FloatDType::F16,
        "the configured device's default float dtype is F16"
    );
    let configured_again = device_configured_for_checkpoint(&configured)
        .expect("an already configured device is returned unchanged");
    assert_eq!(
        configured_again.settings(),
        configured.settings(),
        "the second call leaves the settings as they were"
    );
    let pieces = LongFormPieces::load(
        &configured_again,
        &weights,
        &model_file,
        &record,
        &preprocessor,
    )
    .expect("both models and the frontend stand on one device");
    assert_eq!(
        configured_again.settings().float_dtype,
        FloatDType::F16,
        "the four pieces stand on a device whose default float dtype is F16"
    );
    println!(
        "{TEST_NAME}: detector, encoder, decoder and frontend loaded on one device, settings {:?}",
        configured_again.settings()
    );
    drop(pieces);

    // The order the binaries take — the constructor on a device nothing has
    // touched — runs in a child process of this test.
    let status = Command::new(std::env::current_exe().expect("the test binary's path"))
        .args(["--exact", TEST_NAME, "--nocapture"])
        .env(CHILD_VARIABLE, "1")
        .status()
        .expect("spawn the child test process");
    assert!(
        status.success(),
        "the constructor on a device with no tensors yet failed in the child process"
    );
}
