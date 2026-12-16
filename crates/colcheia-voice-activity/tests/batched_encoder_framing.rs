//! The batched encoder reproduces the per-frame framing on every frame.
//!
//! Three committed fixtures stand in for real recordings: a LibriSpeech clip,
//! a synthesized passage and a six-second window cut from the clip. Each is
//! scored twice on the portable host backend — once by the per-frame streaming
//! path, once by the path whose encoder runs over every row in one pass — and
//! the two must agree frame for frame within the crate's golden rule.
//!
//! The waveform files are the speech-windowing goldens' inputs, written from
//! the fixtures' committed audio. `VOICE_ACTIVITY_RELEASE_WEIGHTS` and
//! `VOICE_ACTIVITY_BASELINE_WEIGHTS` name the weights files; an oracle whose
//! variable is unset is skipped with the reason printed.

mod support;

use std::path::{Path, PathBuf};

use burn::tensor::Device;
use colcheia_voice_activity::{DetectorConfig, VoiceActivityDetector};

use support::{sha256_hex, ORACLES, RULE};

/// One committed fixture and the waveform file its audio was decoded into.
struct Fixture {
    /// The fixture's name in the voice golden directory.
    name: &'static str,
    /// The speech-windowing golden input holding the decoded samples.
    input: &'static str,
    /// The sample count the golden records.
    samples: usize,
    /// The sha256 of the little-endian f32 payload.
    sha256: &'static str,
}

/// The three fixtures the detector's framing is proven on.
const FIXTURES: [Fixture; 3] = [
    Fixture {
        name: "librispeech-scarlet-letter",
        input: "human-clip",
        samples: 397_600,
        sha256: "385b7e864d55662632a089328df6cf78b8b1b79607f957187ceb4a9e3c8b40c1",
    },
    Fixture {
        name: "kokoro-pride-and-prejudice",
        input: "synthesized-passage",
        samples: 344_677,
        sha256: "3fbc1d5d9443ef56cb570951a6c4cbc61c15adc1c289bf2983a5af7ff300f133",
    },
    Fixture {
        name: "librispeech-scarlet-letter-window",
        input: "window-cut",
        samples: 96_000,
        sha256: "4973c701b022cae50a0fe83501842ec66c136d8aaa3f7bf1eaae2070ad487a40",
    },
];

/// Read one fixture's waveform and prove its bytes and sample count.
fn read_fixture(fixture: &Fixture) -> Vec<f32> {
    let golden = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../colcheia-speech-windowing/golden/inputs")
        .join(format!("{}.f32", fixture.input));
    let raw =
        std::fs::read(&golden).unwrap_or_else(|error| panic!("read {}: {error}", golden.display()));
    assert_eq!(
        sha256_hex(&raw),
        fixture.sha256,
        "{} holds the bytes the golden records",
        golden.display()
    );
    let (words, remainder) = raw.as_chunks::<4>();
    assert!(
        remainder.is_empty(),
        "{} holds a whole number of float32 samples",
        golden.display()
    );
    let samples: Vec<f32> = words.iter().map(|word| f32::from_le_bytes(*word)).collect();
    assert_eq!(
        samples.len(),
        fixture.samples,
        "{} holds the recorded sample count",
        golden.display()
    );
    samples
}

/// The largest absolute difference between two score vectors.
fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len(), "the paths score every frame");
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn the_batched_detector_reproduces_the_per_frame_framing() {
    let device = Device::flex();
    let mut scored_any = false;

    for oracle in ORACLES {
        let Some(weights) = std::env::var_os(oracle.variable).map(PathBuf::from) else {
            println!(
                "skipping the {} oracle: set {} to the detector's weights file",
                oracle.label, oracle.variable
            );
            continue;
        };
        scored_any = true;
        let config = DetectorConfig::for_file(oracle.file);
        let mut detector = VoiceActivityDetector::from_file(&weights, &device, &config)
            .unwrap_or_else(|error| panic!("load the {} oracle: {error}", oracle.label));

        for fixture in &FIXTURES {
            let samples = read_fixture(fixture);
            let per_frame = detector
                .score_recording(&samples)
                .unwrap_or_else(|error| panic!("score {} per frame: {error}", fixture.name));
            let batched = detector
                .score_recording_batched(&samples)
                .unwrap_or_else(|error| panic!("score {} batched: {error}", fixture.name));
            let difference = max_abs_diff(&per_frame, &batched);
            println!(
                "{} {}: frames = {}, max_abs_diff = {difference:e}",
                oracle.label,
                fixture.name,
                per_frame.len()
            );
            assert!(
                difference <= RULE,
                "{} {}: max_abs_diff {difference:e} exceeds {RULE:e}",
                oracle.label,
                fixture.name
            );
        }
    }

    if !scored_any {
        println!(
            "skipping the_batched_detector_reproduces_the_per_frame_framing: set \
             VOICE_ACTIVITY_RELEASE_WEIGHTS or VOICE_ACTIVITY_BASELINE_WEIGHTS to a detector weights file"
        );
    }
}
