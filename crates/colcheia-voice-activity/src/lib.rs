//! A model-independent voice-activity detector: one speech probability per
//! 512-sample frame of 16 kHz audio, with streaming context and recurrent
//! state carried across frames.
//!
//! The port implements the detector release's operation list on the pinned
//! model framework: a spectral convolution over the framed input, a magnitude
//! step, four convolutions with their activations, a recurrent cell carrying
//! its state, and a projection. Two weights files are supported, each with its
//! declared input framing and recurrent cell-row order; the default is the
//! speed baseline's bundled file. The portable CPU path is always built; the
//! accelerator code sits behind the `accel` feature. Burn also requires a
//! runtime feature from the consumer to compile that path; this crate enables
//! no runtime by default. The accelerator code is backend-agnostic by
//! construction; which runtimes it has been measured on is a record, not a
//! gate.
//!
//! Weights are an operator-supplied input: the repository bundles none, and
//! the loader proves every source tensor's key before any tensor loads. The
//! crate's golden tests take the two supported files at run time through
//! `VOICE_ACTIVITY_RELEASE_WEIGHTS` (the detector release's safetensors file)
//! and `VOICE_ACTIVITY_BASELINE_WEIGHTS` (the speed baseline's bundled ONNX
//! file); a test whose variable is unset is skipped with the reason printed.

pub mod error;
pub mod framing;
pub mod loader;
pub mod network;
pub mod recurrent;
pub mod streaming;

#[cfg(test)]
mod golden;

pub use framing::{CellRowOrder, DetectorConfig, FramingConfig, PadSide, WeightsFile};
pub use loader::{load_network, load_network_from_bytes, KeyProof, LoadError};
pub use network::VoiceActivityNetwork;
pub use streaming::{DetectorError, VoiceActivityDetector};

#[cfg(test)]
mod manifest_tests {
    use std::path::{Path, PathBuf};

    fn rust_files(directory: &Path, files: &mut Vec<PathBuf>) {
        let entries = std::fs::read_dir(directory)
            .unwrap_or_else(|error| panic!("read {}: {error}", directory.display()));
        for entry in entries {
            let path = entry.expect("a directory entry").path();
            if path.is_dir() {
                rust_files(&path, files);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                files.push(path);
            }
        }
    }

    /// The crate names no transcription model. Its manifest may name the
    /// package itself, the framework it is built on, and the shared test
    /// selector, a test-only dependency that names no model; any other
    /// workspace crate is refused. Every source file is scanned for the model
    /// name too.
    #[test]
    fn sources_and_manifest_name_no_model() {
        let manifest = include_str!("../Cargo.toml");
        let package_name = "colcheia-voice-activity";
        let mut names = Vec::new();
        for line in manifest.lines() {
            if let Some(rest) = line.strip_prefix("name = \"") {
                if let Some(name) = rest.strip_suffix('"') {
                    names.push(name);
                }
            }
        }
        assert_eq!(
            names,
            vec![package_name],
            "the manifest names exactly its own package"
        );
        // The shared selector carries the run-time backend selection into the
        // test build; every other workspace crate stays out.
        let selector = "colcheia-test-backends";
        for line in manifest.lines().filter(|line| line.contains("colcheia-")) {
            assert!(
                line.contains(package_name) || line.contains(selector),
                "the manifest names a workspace crate besides its own package and the shared selector: {line}"
            );
        }

        // The model name is assembled here so this test's own source cannot
        // match the scan it runs.
        let model = ["wh", "is", "per"].concat();
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = vec![manifest_dir.join("Cargo.toml")];
        rust_files(&manifest_dir.join("src"), &mut files);
        assert!(!files.is_empty(), "the crate has source files");
        for file in files {
            let text = std::fs::read_to_string(&file)
                .unwrap_or_else(|error| panic!("read {}: {error}", file.display()));
            assert!(
                !text.to_lowercase().contains(&model),
                "{} names a transcription model",
                file.display()
            );
        }
    }
}
