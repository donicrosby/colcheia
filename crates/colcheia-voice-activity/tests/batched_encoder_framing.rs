//! The detector scores each row at a fixed device extent and reproduces the
//! per-frame framing on every frame.
//!
//! Three committed fixtures stand in for real recordings: a LibriSpeech clip,
//! a synthesized passage and a six-second window cut from the clip. Each is
//! scored twice on the selected runtime — once by a per-frame reference
//! composed in this test from the network's single-row forward, once by the
//! detector's recording path, which scores every row at the same fixed device
//! extent — and the two must agree frame for frame within the crate's golden
//! rule.
//!
//! The device comes from the shared selector: `COLCHEIA_BACKEND` names the
//! runtime (`cpu`, `hip` or `cuda`; unset is the CPU runtime), and the test
//! prints its name with the runtime as its first output line, so a run's output
//! says what produced it.
//!
//! The waveform files are the speech-windowing goldens' inputs, written from
//! the fixtures' committed audio. `VOICE_ACTIVITY_RELEASE_WEIGHTS` and
//! `VOICE_ACTIVITY_BASELINE_WEIGHTS` name the weights files; an oracle whose
//! variable is unset is skipped with the reason printed.

mod support;

use std::path::{Path, PathBuf};

use burn::tensor::{DType, Device, Tensor, TensorData};
use colcheia_voice_activity::{
    load_network, DetectorConfig, FramingConfig, VoiceActivityDetector, VoiceActivityNetwork,
};

use support::{sha256_hex, Agreement, ORACLES};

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

/// The three fixtures used to prove the detector's row framing.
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

/// Score `samples` frame by frame: one row per frame through the network's
/// single-row forward.
///
/// Each row is the previous frame's trailing context samples followed by the
/// frame's new samples, with zeros for the first row's context and for a
/// partial last frame's tail. A recording whose length is already a whole
/// number of frames scores one extra zero frame, the reference library's
/// padding. The recurrent state is carried from one row's call to the next.
fn frame_by_frame_probabilities(
    network: &VoiceActivityNetwork,
    framing: FramingConfig,
    samples: &[f32],
    device: &Device,
) -> Vec<f32> {
    let context_samples = framing.context_samples();
    let new_samples = framing.new_samples();
    let frame_samples = framing.frame_samples();
    let frames = if samples.is_empty() {
        0
    } else {
        (samples.len() + new_samples - samples.len() % new_samples) / new_samples
    };
    let mut context = vec![0.0f32; context_samples];
    let mut state = None;
    let mut probabilities = Vec::with_capacity(frames);
    let mut offset = 0;
    for _ in 0..frames {
        let new = (samples.len() - offset).min(new_samples);
        let mut row = vec![0.0f32; frame_samples];
        row[..context_samples].copy_from_slice(&context);
        row[context_samples..context_samples + new].copy_from_slice(&samples[offset..offset + new]);
        context.copy_from_slice(&row[frame_samples - context_samples..]);
        offset += new;

        let input = Tensor::<2>::from_data(
            TensorData::new(row, [1, frame_samples]),
            (device, DType::F32),
        );
        let (probability, next_state) = network
            .forward(input, state.take())
            .unwrap_or_else(|error| panic!("score a frame on its own: {error}"));
        let values = probability
            .reshape([1])
            .into_data()
            .try_to_vec::<f32>()
            .expect("the probability reads back");
        probabilities.push(values[0]);
        state = Some(next_state);
    }
    probabilities
}

#[test]
fn the_batched_detector_reproduces_the_per_frame_framing() {
    let backend =
        colcheia_test_backends::report("the_batched_detector_reproduces_the_per_frame_framing");
    let device = backend.device();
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
        let (network, _proof) = load_network(&weights, &device, &config)
            .unwrap_or_else(|error| panic!("load the {} oracle: {error}", oracle.label));
        let mut detector = VoiceActivityDetector::from_file(&weights, &device, &config)
            .unwrap_or_else(|error| panic!("load the {} detector: {error}", oracle.label));

        for fixture in &FIXTURES {
            let samples = read_fixture(fixture);
            let per_frame =
                frame_by_frame_probabilities(&network, config.framing(), &samples, &device);
            let scored = detector
                .score_recording(&samples)
                .unwrap_or_else(|error| panic!("score {} at fixed extent: {error}", fixture.name));
            let agreement = Agreement::between(&scored, &per_frame);
            println!(
                "{} {}: frames = {}, max_abs_diff = {:e}",
                oracle.label, fixture.name, agreement.frames, agreement.max_abs_diff
            );
            agreement.assert_within_rule(
                "the_batched_detector_reproduces_the_per_frame_framing",
                &format!("{} {}", oracle.label, fixture.name),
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
