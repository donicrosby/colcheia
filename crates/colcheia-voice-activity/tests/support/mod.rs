//! Shared reading and scoring for the detector's device-default tests.
//!
//! The two device tests read the committed golden directory themselves: the
//! crate's golden comparison lives in its unit tests, and these tests apply the
//! same rule (a maximum absolute difference of at most 1e-5 with no NaN or Inf)
//! to the committed oracle dumps without widening the crate's public API.

// Each test binary compiles this whole module and uses a part of it.
#![allow(dead_code, reason = "each device test uses part of this helper")]

use std::path::{Path, PathBuf};

use colcheia_voice_activity::{DetectorConfig, VoiceActivityDetector, WeightsFile};
use serde_json::Value;

/// The crate's golden rule: the port's probabilities differ from the oracle's
/// by at most this much in absolute value, with no NaN or Inf.
pub const RULE: f32 = 1e-05;

/// The two committed inputs, one waveform each.
pub const INPUTS: [&str; 2] = ["human-clip", "silence-and-tone"];

/// One weights file and the variable that names it at run time.
pub struct Oracle {
    /// The dump's oracle label (`probabilities_<label>_<input>.f32`).
    pub label: &'static str,
    /// The environment variable naming the weights file.
    pub variable: &'static str,
    /// The file the configuration declares.
    pub file: WeightsFile,
}

/// The two supported weights files.
pub const ORACLES: [Oracle; 2] = [
    Oracle {
        label: "release",
        variable: "VOICE_ACTIVITY_RELEASE_WEIGHTS",
        file: WeightsFile::ReleaseSafetensors,
    },
    Oracle {
        label: "baseline",
        variable: "VOICE_ACTIVITY_BASELINE_WEIGHTS",
        file: WeightsFile::BaselineOnnx,
    },
];

/// Read the golden directory's provenance document.
pub fn provenance(golden: &Path) -> Value {
    let path = golden.join("PROVENANCE.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_str(&text).expect("the golden's provenance is JSON")
}

fn read_f32_file(path: &Path) -> Vec<f32> {
    let raw =
        std::fs::read(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let (words, remainder) = raw.as_chunks::<4>();
    assert!(
        remainder.is_empty(),
        "{} holds a whole number of float32 samples",
        path.display()
    );
    words.iter().map(|word| f32::from_le_bytes(*word)).collect()
}

/// Read one committed waveform and assert its digest and sample count.
pub fn read_waveform(golden: &Path, name: &str, document: &Value) -> Vec<f32> {
    let path = golden.join("inputs").join(format!("{name}.f32"));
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
    let samples = read_f32_file(&path);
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

/// Read one oracle dump and assert its digest and frame count.
pub fn read_oracle(golden: &Path, oracle: &str, name: &str, document: &Value) -> Vec<f32> {
    let filename = format!("probabilities_{oracle}_{name}.f32");
    let path = golden.join(&filename);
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
    let probabilities = read_f32_file(&path);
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

/// The measured agreement of one run with its oracle.
pub struct Agreement {
    /// Compared frame count.
    pub frames: usize,
    /// The greatest absolute difference, frame by frame.
    pub max_abs_diff: f32,
    /// The frame that carries it.
    pub at_frame: usize,
    /// Whether either side produced a non-finite value.
    pub nan_or_inf: bool,
}

impl Agreement {
    /// Measure one run against its oracle.
    pub fn between(candidate: &[f32], oracle: &[f32]) -> Self {
        assert_eq!(
            candidate.len(),
            oracle.len(),
            "the run and the oracle score the same frames"
        );
        let mut max_abs_diff = 0.0f32;
        let mut at_frame = 0usize;
        let mut nan_or_inf = false;
        for (frame, (candidate, reference)) in candidate.iter().zip(oracle).enumerate() {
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
            frames: candidate.len(),
            max_abs_diff,
            at_frame,
            nan_or_inf,
        }
    }

    /// Assert the crate's golden rule.
    pub fn assert_within_rule(&self, test: &str, name: &str) {
        assert!(
            !self.nan_or_inf,
            "{test} / {name}: the port produced NaN or Inf"
        );
        assert!(
            self.max_abs_diff <= RULE,
            "{test} / {name}: greatest |difference| {:e} is above the numeric rule {:e}",
            self.max_abs_diff,
            RULE
        );
    }
}

/// Load one weights file on `device`.
pub fn detector(
    weights: &Path,
    device: &burn::tensor::Device,
    file: WeightsFile,
) -> VoiceActivityDetector {
    VoiceActivityDetector::from_file(weights, device, &DetectorConfig::for_file(file))
        .unwrap_or_else(|error| panic!("load {}: {error}", weights.display()))
}

/// Write raw little-endian f32 values.
pub fn write_f32(path: &Path, values: &[f32]) {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    std::fs::write(path, &bytes)
        .unwrap_or_else(|error| panic!("write {}: {error}", path.display()));
}

/// Read raw little-endian f32 values.
pub fn read_f32(path: &Path) -> Vec<f32> {
    read_f32_file(path)
}

/// The path a probability array is written under, tagged by the runtime that
/// produced it.
///
/// The runtime's name leads the file name, so a directory shared by runs on
/// different runtimes never hands one runtime's array back as another's.
pub fn array_path(
    directory: &Path,
    runtime: &str,
    prefix: &str,
    oracle: &str,
    name: &str,
) -> PathBuf {
    directory.join(format!("{runtime}_{prefix}_{oracle}_{name}.f32"))
}

/// SHA-256 of the message, as FIPS 180-4 states it.
pub fn sha256_hex(data: &[u8]) -> String {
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
