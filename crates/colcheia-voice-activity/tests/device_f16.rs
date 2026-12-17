//! The detector on the selected runtime's device, configured to F16 before
//! anything else.
//!
//! This file is one test binary of its own because the device's default float
//! dtype locks process-wide: the device is configured to F16 before the first
//! tensor of this process exists, which is the condition the long-form
//! composition creates. Set `VOICE_ACTIVITY_GOLDEN_DIR` to the crate's golden
//! directory, both weights variables to their files, and
//! `VOICE_ACTIVITY_PROBABILITY_DIR` to the directory the default-device test
//! wrote its arrays into, which must run first; a test whose variable is unset
//! prints which and passes without asserting.

mod support;

use std::path::PathBuf;

use burn::tensor::FloatDType;
use colcheia_test_backends::report;
use support::{
    array_path, detector, provenance, read_f32, read_oracle, read_waveform, sha256_hex, write_f32,
    Agreement, INPUTS, ORACLES,
};

#[test]
fn the_detector_is_the_same_on_a_device_configured_for_f16() {
    let backend = report("the_detector_is_the_same_on_a_device_configured_for_f16");
    // The device is configured before the first tensor of this process exists.
    let mut device = backend.device();
    device
        .configure(FloatDType::F16)
        .expect("configure the selected runtime's device to F16");
    println!(
        "the_detector_is_the_same_on_a_device_configured_for_f16: settings {:?}",
        device.settings()
    );
    let Some(golden) = std::env::var_os("VOICE_ACTIVITY_GOLDEN_DIR").map(PathBuf::from) else {
        println!(
            "skipping the_detector_is_the_same_on_a_device_configured_for_f16: set VOICE_ACTIVITY_GOLDEN_DIR to the crate's golden directory"
        );
        return;
    };
    let mut weights = Vec::new();
    for oracle in ORACLES {
        match std::env::var_os(oracle.variable) {
            Some(path) => weights.push((oracle, PathBuf::from(path))),
            None => {
                println!(
                    "skipping the_detector_is_the_same_on_a_device_configured_for_f16: set {} to the weights file",
                    oracle.variable
                );
                return;
            }
        }
    }
    let Some(directory) = std::env::var_os("VOICE_ACTIVITY_PROBABILITY_DIR").map(PathBuf::from)
    else {
        println!(
            "skipping the_detector_is_the_same_on_a_device_configured_for_f16: set VOICE_ACTIVITY_PROBABILITY_DIR to the directory the default-device test wrote"
        );
        return;
    };

    let document = provenance(&golden);
    let samples: Vec<(&str, Vec<f32>)> = INPUTS
        .iter()
        .map(|name| (*name, read_waveform(&golden, name, &document)))
        .collect();

    for (oracle, weights_path) in weights {
        let mut detector = detector(&weights_path, &device, oracle.file);
        for (name, waveform) in &samples {
            let probabilities = detector
                .score_recording(waveform)
                .unwrap_or_else(|error| panic!("score {name}: {error}"));
            let reference = read_oracle(&golden, oracle.label, name, &document);
            let agreement = Agreement::between(&probabilities, &reference);
            agreement.assert_within_rule(
                "the_detector_is_the_same_on_a_device_configured_for_f16",
                name,
            );
            println!(
                "the_detector_is_the_same_on_a_device_configured_for_f16 / {} / {name}: {} frames, greatest |difference| {:e} at frame {}",
                oracle.label, agreement.frames, agreement.max_abs_diff, agreement.at_frame
            );

            let default_path =
                array_path(&directory, backend.name(), "default", oracle.label, name);
            let default = read_f32(&default_path);
            assert_eq!(
                probabilities.len(),
                default.len(),
                "{}: the F16 device and the default device score the same frames",
                oracle.label
            );
            for (frame, (f16, default)) in probabilities.iter().zip(&default).enumerate() {
                assert_eq!(
                    f16.to_bits(),
                    default.to_bits(),
                    "{} / {name} frame {frame}: the F16-configured device's probability differs from the default device's",
                    oracle.label
                );
            }
            let f16_bytes: Vec<u8> = probabilities
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            let default_bytes: Vec<u8> = default
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            let f16_path = array_path(&directory, backend.name(), "f16", oracle.label, name);
            write_f32(&f16_path, &probabilities);
            println!(
                "the_detector_is_the_same_on_a_device_configured_for_f16 / {} / {name}: default sha256 {}, f16 sha256 {}, bit for bit equal, wrote {}",
                oracle.label,
                sha256_hex(&default_bytes),
                sha256_hex(&f16_bytes),
                f16_path.display()
            );
        }
    }
}
