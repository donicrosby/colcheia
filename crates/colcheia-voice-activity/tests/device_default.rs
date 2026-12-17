//! The detector's probabilities on the selected runtime's default-configured
//! device.
//!
//! This file is one test binary of its own because the device's default float
//! dtype locks process-wide: it creates the first tensor of its process on a
//! default-configured device and records the arrays the F16 test compares
//! against. Nothing before the test creates a tensor on the device the run
//! selected.
//!
//! Set `VOICE_ACTIVITY_GOLDEN_DIR` to the crate's golden directory, both
//! weights variables to their files, and `VOICE_ACTIVITY_PROBABILITY_DIR` to a
//! writable directory; a test whose variable is unset prints which and passes
//! without asserting.

mod support;

use std::path::PathBuf;

use colcheia_test_backends::report;
use support::{
    array_path, detector, provenance, read_oracle, read_waveform, write_f32, Agreement, INPUTS,
    ORACLES,
};

#[test]
fn the_default_device_probabilities_are_recorded() {
    let backend = report("the_default_device_probabilities_are_recorded");
    let device = backend.device();
    let Some(golden) = std::env::var_os("VOICE_ACTIVITY_GOLDEN_DIR").map(PathBuf::from) else {
        println!(
            "skipping the_default_device_probabilities_are_recorded: set VOICE_ACTIVITY_GOLDEN_DIR to the crate's golden directory"
        );
        return;
    };
    let mut weights = Vec::new();
    for oracle in ORACLES {
        match std::env::var_os(oracle.variable) {
            Some(path) => weights.push((oracle, PathBuf::from(path))),
            None => {
                println!(
                    "skipping the_default_device_probabilities_are_recorded: set {} to the weights file",
                    oracle.variable
                );
                return;
            }
        }
    }
    let Some(directory) = std::env::var_os("VOICE_ACTIVITY_PROBABILITY_DIR").map(PathBuf::from)
    else {
        println!(
            "skipping the_default_device_probabilities_are_recorded: set VOICE_ACTIVITY_PROBABILITY_DIR to a writable directory"
        );
        return;
    };
    std::fs::create_dir_all(&directory)
        .unwrap_or_else(|error| panic!("create {}: {error}", directory.display()));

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
            agreement.assert_within_rule("the_default_device_probabilities_are_recorded", name);
            println!(
                "the_default_device_probabilities_are_recorded / {} / {name}: {} frames, greatest |difference| {:e} at frame {}",
                oracle.label, agreement.frames, agreement.max_abs_diff, agreement.at_frame
            );
            let path = array_path(&directory, backend.name(), "default", oracle.label, name);
            write_f32(&path, &probabilities);
            println!(
                "the_default_device_probabilities_are_recorded / {} / {name}: wrote {} (sha256 {})",
                oracle.label,
                path.display(),
                support::sha256_hex(&std::fs::read(&path).expect("read back the written array"))
            );
        }
    }
}
