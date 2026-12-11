//! A detector loaded first locks the device out of the checkpoint's dtype.
//!
//! This file is one test binary of its own because the device's default float
//! dtype locks process-wide: the detector's load creates the first tensor of
//! this process on a fresh device, which locks the settings at the backend's
//! default (F32), and the checkpoint's configuration is then refused. Set
//! `VOICE_ACTIVITY_BASELINE_WEIGHTS` to a detector weights file; a test whose
//! variable is unset prints which and passes without asserting.

use std::path::PathBuf;

use burn::tensor::Device;
use colcheia_voice_activity::{DetectorConfig, VoiceActivityDetector};
use colcheia_whisper::device_configured_for_checkpoint;

#[test]
fn a_detector_first_load_locks_the_device_out_of_the_checkpoint_dtype() {
    let Some(weights) = std::env::var_os("VOICE_ACTIVITY_BASELINE_WEIGHTS").map(PathBuf::from)
    else {
        println!(
            "skipping a_detector_first_load_locks_the_device_out_of_the_checkpoint_dtype: set VOICE_ACTIVITY_BASELINE_WEIGHTS to the detector's weights file"
        );
        return;
    };

    let device = Device::flex();
    let detector = VoiceActivityDetector::from_file(&weights, &device, &DetectorConfig::default())
        .expect("the detector loads on a fresh device");

    let error = device_configured_for_checkpoint(&device)
        .expect_err("a device whose tensors exist refuses the checkpoint's dtype");
    println!("a_detector_first_load_locks_the_device_out_of_the_checkpoint_dtype: {error}");
    assert!(
        error.to_string().contains("already been initialized"),
        "the error names the lock: {error}"
    );
    drop(detector);
}
