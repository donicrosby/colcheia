//! The detector's numeric goldens: each weights file against its own oracle.
//!
//! The committed `golden/` directory carries one waveform per input and one
//! per-frame probability dump per oracle. The weights files are operator
//! supplies and never committed; a test whose file is absent is skipped with
//! the reason printed. Each test asserts the waveform's sha256 against the
//! golden's provenance before scoring, so a dump and a waveform are always
//! the pair that was generated together.
//!
//! Running the numeric tests needs the two files mounted and their variables
//! set:
//!
//! * `VOICE_ACTIVITY_RELEASE_WEIGHTS` — the detector release's safetensors file;
//! * `VOICE_ACTIVITY_BASELINE_WEIGHTS` — the speed baseline's bundled ONNX file.
//!
//! Set `VOICE_ACTIVITY_GOLDEN_DIFFERENCES` to a directory and every measurement
//! is written there as JSON, which is where the golden's provenance takes its
//! numbers from.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use burn::tensor::Device;
use serde_json::{json, Value};

use crate::framing::{DetectorConfig, FramingConfig, PadSide, WeightsFile};
use crate::loader::{load_network, KeyProof};
use crate::streaming::VoiceActivityDetector;

/// The numeric rule: the port's probabilities differ from the oracle's by at
/// most this much in absolute value, with no NaN or Inf.
const RULE: f32 = 1e-05;

/// The committed inputs, one waveform each.
const INPUTS: [&str; 2] = ["human-clip", "silence-and-tone"];

const RELEASE_VARIABLE: &str = "VOICE_ACTIVITY_RELEASE_WEIGHTS";
const BASELINE_VARIABLE: &str = "VOICE_ACTIVITY_BASELINE_WEIGHTS";
const DIFFERENCES_VARIABLE: &str = "VOICE_ACTIVITY_GOLDEN_DIFFERENCES";

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("golden")
}

fn provenance() -> Value {
    let path = golden_dir().join("PROVENANCE.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_str(&text).expect("the golden's provenance is JSON")
}

fn weights_path(test: &str, variable: &str) -> Option<PathBuf> {
    match std::env::var_os(variable) {
        Some(value) => Some(PathBuf::from(value)),
        None => {
            println!("skipping {test}: set {variable} to the weights file");
            None
        }
    }
}

fn read_waveform(name: &str, document: &Value) -> Vec<f32> {
    let path = golden_dir().join("inputs").join(format!("{name}.f32"));
    let raw =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let expected = document["inputs"][name]["waveform_sha256"]
        .as_str()
        .expect("the provenance names the waveform's sha256");
    assert_eq!(
        sha256_hex(&raw),
        expected,
        "{} holds the bytes the provenance names",
        path.display()
    );
    let (words, remainder) = raw.as_chunks::<4>();
    assert!(
        remainder.is_empty(),
        "{} holds a whole number of float32 samples",
        path.display()
    );
    let samples: Vec<f32> = words.iter().map(|word| f32::from_le_bytes(*word)).collect();
    let expected_samples = document["inputs"][name]["samples"]
        .as_u64()
        .expect("samples") as usize;
    assert_eq!(
        samples.len(),
        expected_samples,
        "{} holds the recorded sample count",
        path.display()
    );
    samples
}

fn read_dump(oracle: &str, name: &str, document: &Value) -> Vec<f32> {
    let filename = format!("probabilities_{oracle}_{name}.f32");
    let path = golden_dir().join(&filename);
    let raw =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let expected = document["arrays"][&filename]["sha256"]
        .as_str()
        .unwrap_or_else(|| panic!("the provenance names {filename}'s sha256"));
    assert_eq!(
        sha256_hex(&raw),
        expected,
        "{} holds the bytes the provenance names",
        path.display()
    );
    let (words, remainder) = raw.as_chunks::<4>();
    assert!(
        remainder.is_empty(),
        "{} holds a whole number of float32 samples",
        path.display()
    );
    let probabilities: Vec<f32> = words.iter().map(|word| f32::from_le_bytes(*word)).collect();
    let frames = document["arrays"][&filename]["frames"]
        .as_u64()
        .expect("frames") as usize;
    assert_eq!(
        probabilities.len(),
        frames,
        "{filename} holds the recorded frame count"
    );
    probabilities
}

/// The measured agreement of one port run with its oracle.
#[derive(Clone, Debug)]
struct Agreement {
    frames: usize,
    max_abs_diff: f32,
    at_frame: usize,
    nan_or_inf: bool,
}

impl Agreement {
    fn between(port: &[f32], oracle: &[f32]) -> Self {
        assert_eq!(
            port.len(),
            oracle.len(),
            "the port and the oracle score the same frames"
        );
        let mut max_abs_diff = 0.0f32;
        let mut at_frame = 0usize;
        let mut nan_or_inf = false;
        for (frame, (candidate, reference)) in port.iter().zip(oracle).enumerate() {
            if !candidate.is_finite() || !reference.is_finite() {
                nan_or_inf = true;
                continue;
            }
            let difference = (candidate - reference).abs();
            if difference > max_abs_diff {
                max_abs_diff = difference;
                at_frame = frame;
            }
        }
        Self {
            frames: port.len(),
            max_abs_diff,
            at_frame,
            nan_or_inf,
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "frames": self.frames,
            "max_abs_diff": self.max_abs_diff,
            "at_frame": self.at_frame,
            "nan_or_inf": self.nan_or_inf,
        })
    }
}

/// Score both committed inputs with one weights file and compare each dump.
fn score_file(
    test: &str,
    weights: &Path,
    config: &DetectorConfig,
    oracle: &str,
    document: &Value,
) -> BTreeMap<&'static str, Agreement> {
    let device = Device::flex();
    let mut measurements = BTreeMap::new();
    for name in INPUTS {
        let samples = read_waveform(name, document);
        let mut detector = VoiceActivityDetector::from_file(weights, &device, config)
            .unwrap_or_else(|error| panic!("{test}: load {}: {error}", weights.display()));
        let port = detector
            .score_recording(&samples)
            .unwrap_or_else(|error| panic!("{test}: score {name}: {error}"));
        let reference = read_dump(oracle, name, document);
        let agreement = Agreement::between(&port, &reference);
        println!(
            "{test} / {name}: {} frames compared, greatest |difference| {:e} at frame {}",
            agreement.frames, agreement.max_abs_diff, agreement.at_frame
        );
        assert!(
            !agreement.nan_or_inf,
            "{test} / {name}: the port produced NaN or Inf"
        );
        assert!(
            agreement.max_abs_diff <= RULE,
            "{test} / {name}: greatest |difference| {:e} is above the numeric rule {:e}",
            agreement.max_abs_diff,
            RULE
        );
        measurements.insert(name, agreement);
    }
    measurements
}

fn write_differences(filename: &str, document: Value) {
    let Some(directory) = std::env::var_os(DIFFERENCES_VARIABLE) else {
        return;
    };
    let directory = PathBuf::from(directory);
    std::fs::create_dir_all(&directory).expect("create the differences directory");
    let path = directory.join(filename);
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&document).expect("serialize the differences"),
    )
    .unwrap_or_else(|error| panic!("write {}: {error}", path.display()));
}

fn differences_document(file: &str, measurements: &BTreeMap<&'static str, Agreement>) -> Value {
    let inputs: serde_json::Map<String, Value> = measurements
        .iter()
        .map(|(name, agreement)| ((*name).to_owned(), agreement.to_json()))
        .collect();
    json!({ "file": file, "inputs": inputs })
}

fn framing_json(framing: FramingConfig) -> Value {
    let side = match framing.reflect_pad_side() {
        PadSide::Left => "left",
        PadSide::Right => "right",
    };
    let row_order = match framing.cell_row_order() {
        crate::framing::CellRowOrder::InputForgetCandidateOutput => "input,forget,candidate,output",
        crate::framing::CellRowOrder::InputOutputForgetCandidate => "input,output,forget,candidate",
    };
    json!({
        "context_samples": framing.context_samples(),
        "new_samples": framing.new_samples(),
        "reflect_pad_samples": framing.reflect_pad_samples(),
        "reflect_pad_side": side,
        "cell_row_order": row_order,
    })
}

fn candidate_name(framing: FramingConfig) -> String {
    let side = match framing.reflect_pad_side() {
        PadSide::Left => "left",
        PadSide::Right => "right",
    };
    format!("reflect-{}-{side}", framing.reflect_pad_samples())
}

#[test]
fn release_file_matches_export_probabilities() {
    let Some(weights) = weights_path(
        "release_file_matches_export_probabilities",
        RELEASE_VARIABLE,
    ) else {
        return;
    };
    let document = provenance();
    let config = DetectorConfig::for_file(WeightsFile::ReleaseSafetensors);
    let measurements = score_file(
        "release_file_matches_export_probabilities",
        &weights,
        &config,
        "release",
        &document,
    );
    write_differences(
        "release_file.json",
        differences_document("release", &measurements),
    );
}

#[test]
fn baseline_file_matches_installed_detector_probabilities() {
    let Some(weights) = weights_path(
        "baseline_file_matches_installed_detector_probabilities",
        BASELINE_VARIABLE,
    ) else {
        return;
    };
    let document = provenance();
    let config = DetectorConfig::for_file(WeightsFile::BaselineOnnx);
    let measurements = score_file(
        "baseline_file_matches_installed_detector_probabilities",
        &weights,
        &config,
        "baseline",
        &document,
    );
    write_differences(
        "baseline_file.json",
        differences_document("baseline", &measurements),
    );
}

#[test]
fn baseline_file_framing_is_settled_by_the_golden() {
    let Some(weights) = weights_path(
        "baseline_file_framing_is_settled_by_the_golden",
        BASELINE_VARIABLE,
    ) else {
        return;
    };
    let document = provenance();
    let device = Device::flex();
    let samples: BTreeMap<&str, Vec<f32>> = INPUTS
        .iter()
        .map(|name| (*name, read_waveform(name, &document)))
        .collect();
    let oracle: BTreeMap<&str, Vec<f32>> = INPUTS
        .iter()
        .map(|name| (*name, read_dump("baseline", name, &document)))
        .collect();

    let declared = FramingConfig::baseline();
    let mut declared_run: Option<BTreeMap<&str, Vec<f32>>> = None;
    let mut candidates = Vec::new();
    for candidate in FramingConfig::baseline_candidates() {
        let config = DetectorConfig::for_file(WeightsFile::BaselineOnnx).with_framing(candidate);
        let mut run = BTreeMap::new();
        let mut input_measurements = serde_json::Map::new();
        for name in INPUTS {
            let mut detector = VoiceActivityDetector::from_file(&weights, &device, &config)
                .unwrap_or_else(|error| {
                    panic!(
                        "framing candidate {}: load: {error}",
                        candidate_name(candidate)
                    )
                });
            let probabilities = detector
                .score_recording(&samples[name])
                .unwrap_or_else(|error| {
                    panic!(
                        "framing candidate {}: score {name}: {error}",
                        candidate_name(candidate)
                    )
                });
            let agreement = Agreement::between(&probabilities, &oracle[name]);
            println!(
                "framing candidate {} / {name}: greatest |difference| {:e} at frame {}",
                candidate_name(candidate),
                agreement.max_abs_diff,
                agreement.at_frame
            );
            input_measurements.insert(name.to_owned(), agreement.to_json());
            run.insert(name, probabilities);
        }
        if candidate == declared {
            declared_run = Some(run.clone());
        }
        candidates.push((candidate, run, Value::Object(input_measurements)));
    }

    let declared_run = declared_run.expect("the declared framing is one of the candidates");
    let mut matched = Vec::new();
    let mut identical_to_declared = Vec::new();
    let mut record = Vec::new();
    for (candidate, run, input_measurements) in &candidates {
        let within_rule = INPUTS.iter().all(|name| {
            let port = &run[name];
            let reference = &oracle[name];
            port.len() == reference.len()
                && port
                    .iter()
                    .zip(reference)
                    .all(|(a, b)| a.is_finite() && b.is_finite() && (a - b).abs() <= RULE)
        });
        let identical = INPUTS.iter().all(|name| {
            run[name].len() == declared_run[name].len()
                && run[name]
                    .iter()
                    .zip(&declared_run[name])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        });
        if within_rule {
            matched.push(candidate_name(*candidate));
        }
        identical_to_declared.push(identical);
        record.push(json!({
            "name": candidate_name(*candidate),
            "framing": framing_json(*candidate),
            "inputs": input_measurements,
            "within_rule": within_rule,
            "bitwise_equal_to_declared": identical,
        }));
    }

    println!(
        "framing: the declared {} reproduces the oracle; candidates within the rule: {:?}",
        candidate_name(declared),
        matched
    );
    assert!(
        matched.iter().any(|name| name == &candidate_name(declared)),
        "the declared framing reproduces the installed detector's probabilities"
    );
    // Two framings that measure within the rule under different probabilities
    // would leave the file's declared framing unsettled; two names for one
    // behaviour do not. Every candidate within the rule must score the same
    // bytes as the declared one, and this is the settlement's uniqueness proof.
    for (index, candidate) in candidates.iter().enumerate() {
        let name = candidate_name(candidate.0);
        if matched.contains(&name) {
            assert!(
                identical_to_declared[index],
                "candidate {name} is within the numeric rule but scores differently from the declared framing: \
                 the file's framing is not settled and the design must be corrected"
            );
        }
    }

    write_differences(
        "framing.json",
        json!({
            "declared": candidate_name(declared),
            "declared_framing": framing_json(declared),
            "candidates": record,
            "matched": matched,
            "matched_behaviour": "a one-sided reflect pad on the right; a longer right pad is the same function because its extra samples fall outside every spectral window",
            "rule": RULE,
        }),
    );
}

/// Score the committed inputs on one detector instance: after an empty input
/// and after another recording, a recording still meets its oracle. The
/// committed inputs are multi-row recordings with a partial final row, so the
/// pass covers multi-row scoring, a partial final row, empty input and
/// consecutive recordings.
#[test]
fn consecutive_recordings_and_empty_input_meet_the_detector_oracle() {
    let device = Device::flex();
    let document = provenance();
    let mut scored = 0usize;
    for (oracle, variable, file) in [
        ("baseline", BASELINE_VARIABLE, WeightsFile::BaselineOnnx),
        ("release", RELEASE_VARIABLE, WeightsFile::ReleaseSafetensors),
    ] {
        let Some(weights) = weights_path(
            "consecutive_recordings_and_empty_input_meet_the_detector_oracle",
            variable,
        ) else {
            continue;
        };
        let config = DetectorConfig::for_file(file);
        let mut detector = VoiceActivityDetector::from_file(&weights, &device, &config)
            .unwrap_or_else(|error| panic!("{oracle}: load: {error}"));
        for pass in 0..2 {
            for name in INPUTS {
                let empty = detector
                    .score_recording(&[])
                    .unwrap_or_else(|error| panic!("{oracle} / {name}: score empty: {error}"));
                assert!(
                    empty.is_empty(),
                    "{oracle} / {name} pass {pass}: an empty recording scores no frame"
                );
                let samples = read_waveform(name, &document);
                let port = detector
                    .score_recording(&samples)
                    .unwrap_or_else(|error| panic!("{oracle} / {name}: score: {error}"));
                let reference = read_dump(oracle, name, &document);
                let agreement = Agreement::between(&port, &reference);
                println!(
                    "{oracle} / {name} pass {pass}: {} frames compared, greatest |difference| {:e} at frame {}",
                    agreement.frames, agreement.max_abs_diff, agreement.at_frame
                );
                assert!(
                    !agreement.nan_or_inf,
                    "{oracle} / {name} pass {pass}: the port produced NaN or Inf"
                );
                assert!(
                    agreement.max_abs_diff <= RULE,
                    "{oracle} / {name} pass {pass}: greatest |difference| {:e} is above the numeric rule {:e}",
                    agreement.max_abs_diff,
                    RULE
                );
            }
        }
        scored += 1;
    }
    println!("consecutive recordings: {scored} of 2 weights files present");
}

#[test]
fn the_real_files_load_and_prove_their_keys() {
    let mut loaded = Vec::new();
    if let Some(weights) = weights_path(
        "the_real_files_load_and_prove_their_keys (release file)",
        RELEASE_VARIABLE,
    ) {
        loaded.push((
            weights,
            DetectorConfig::for_file(WeightsFile::ReleaseSafetensors),
            15usize,
            0usize,
        ));
    }
    if let Some(weights) = weights_path(
        "the_real_files_load_and_prove_their_keys (baseline file)",
        BASELINE_VARIABLE,
    ) {
        loaded.push((
            weights,
            DetectorConfig::for_file(WeightsFile::BaselineOnnx),
            14usize,
            10usize,
        ));
    }
    for (weights, config, source_tensors, constants) in loaded {
        let device = Device::flex();
        let (network, proof): (crate::network::VoiceActivityNetwork, KeyProof) =
            load_network(&weights, &device, &config)
                .unwrap_or_else(|error| panic!("load {}: {error}", weights.display()));
        println!(
            "{}: {} source tensors, {} graph constants, {} module parameters, {} destinations",
            weights.display(),
            proof.source_tensors,
            proof.graph_constants,
            proof.module_parameters,
            proof.destinations
        );
        assert_eq!(proof.weights_file, config.weights_file());
        assert_eq!(
            proof.source_tensors, source_tensors,
            "the file's source tensor count"
        );
        assert_eq!(
            proof.graph_constants, constants,
            "the file's graph constant count"
        );
        assert_eq!(proof.module_parameters, 27, "the network's parameter count");
        assert_eq!(
            proof.destinations, 27,
            "every parameter is the image of one source tensor"
        );
        assert_eq!(network.framing(), config.framing());
    }
}

#[test]
fn the_default_file_construction_loads_the_baseline_and_the_release() {
    let device = Device::flex();
    let mut constructed = 0usize;
    if let Some(weights) = weights_path(
        "the_default_file_construction_loads_the_baseline_and_the_release (baseline file)",
        BASELINE_VARIABLE,
    ) {
        let config = DetectorConfig::default();
        let detector =
            VoiceActivityDetector::from_file(&weights, &device, &config).unwrap_or_else(|error| {
                panic!("the default configuration loads the baseline file: {error}")
            });
        assert_eq!(detector.weights_file(), WeightsFile::BaselineOnnx);
        assert_eq!(detector.framing(), FramingConfig::baseline());
        let frame = vec![0.0f32; detector.framing().new_samples()];
        let mut detector = detector;
        let probabilities = detector
            .score_recording(&frame)
            .expect("the baseline file scores a frame");
        assert_eq!(
            probabilities.len(),
            2,
            "a whole frame scores its frame plus the reference's extra zero frame"
        );
        assert!(
            probabilities[0].is_finite(),
            "the default file's probability is finite"
        );
        constructed += 1;
    }
    if let Some(weights) = weights_path(
        "the_default_file_construction_loads_the_baseline_and_the_release (release file)",
        RELEASE_VARIABLE,
    ) {
        let config = DetectorConfig::for_file(WeightsFile::ReleaseSafetensors);
        let detector =
            VoiceActivityDetector::from_file(&weights, &device, &config).unwrap_or_else(|error| {
                panic!("the release configuration loads the release file: {error}")
            });
        assert_eq!(detector.weights_file(), WeightsFile::ReleaseSafetensors);
        assert_eq!(detector.framing(), FramingConfig::release());
        let frame = vec![0.0f32; detector.framing().new_samples()];
        let mut detector = detector;
        let probabilities = detector
            .score_recording(&frame)
            .expect("the release file scores a frame");
        assert_eq!(
            probabilities.len(),
            2,
            "a whole frame scores its frame plus the reference's extra zero frame"
        );
        assert!(
            probabilities[0].is_finite(),
            "the release file's probability is finite"
        );
        constructed += 1;
    }
    println!("default-file construction: {constructed} of 2 weights files present");
}

/// The standard library has no digest; a golden test needs one to pin its
/// inputs. SHA-256 of the message, as FIPS 180-4 states it.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = data.to_vec();
    let bit_length = (data.len() as u64) * 8;
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_length.to_be_bytes());
    for chunk in message.as_chunks::<64>().0 {
        let mut words = [0u32; 64];
        for (index, word) in words.iter_mut().take(16).enumerate() {
            *word = u32::from_be_bytes([
                chunk[index * 4],
                chunk[index * 4 + 1],
                chunk[index * 4 + 2],
                chunk[index * 4 + 3],
            ]);
        }
        for index in 16..64 {
            let s0 = words[index - 15].rotate_right(7)
                ^ words[index - 15].rotate_right(18)
                ^ (words[index - 15] >> 3);
            let s1 = words[index - 2].rotate_right(17)
                ^ words[index - 2].rotate_right(19)
                ^ (words[index - 2] >> 10);
            words[index] = words[index - 16]
                .wrapping_add(s0)
                .wrapping_add(words[index - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for index in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(choice)
                .wrapping_add(K[index])
                .wrapping_add(words[index]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(value);
        }
    }
    state.iter().map(|word| format!("{word:08x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::sha256_hex;

    #[test]
    fn the_digest_matches_the_published_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
