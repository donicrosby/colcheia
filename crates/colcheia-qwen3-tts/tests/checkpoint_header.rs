//! The loader reads the released weights files' headers and keeps them.
//!
//! The committed snapshots beside the crate are the released headers of the
//! checkpoint's two weights files: every tensor name `model.safetensors` and
//! `speech_tokenizer/model.safetensors` carry, with the dtype and shape the
//! released files give it. The loader is exercised against the released
//! headers, not against the inventory it derives, so a refusal is a
//! disagreement with the released files and nothing else.

mod fixture;

use std::collections::BTreeMap;
use std::path::Path;

use colcheia_qwen3_tts::checkpoint::{DerivedTensor, Qwen3TtsCheckpoint};
use safetensors::tensor::Dtype;

use fixture::{Entry, SyntheticCheckpoint};

/// The released header of the talker's weights file.
const TALKER_HEADER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b/model.safetensors.header.json"
);

/// The released header of the tokenizer's weights file.
const TOKENIZER_HEADER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b/speech_tokenizer/model.safetensors.header.json"
);

/// The ways a derived inventory disagrees with a released header.
#[derive(Debug, Default, PartialEq, Eq)]
struct Disagreement {
    /// Names the released header carries that the inventory does not place.
    unknown: Vec<String>,
    /// Names the inventory requires that the released header does not carry.
    missing: Vec<String>,
    /// Shared names whose dtype the inventory gets wrong.
    dtype_mismatch: Vec<String>,
    /// Shared names whose shape the inventory gets wrong.
    shape_mismatch: Vec<String>,
}

impl Disagreement {
    /// Whether the inventory agrees with the released header everywhere.
    fn is_zero(&self) -> bool {
        self.unknown.is_empty()
            && self.missing.is_empty()
            && self.dtype_mismatch.is_empty()
            && self.shape_mismatch.is_empty()
    }

    /// One line naming the three counts against a weights file.
    fn report(&self, file: &str) -> String {
        format!(
            "{file}: unknown={} missing={} dtype-mismatch={} shape-mismatch={}",
            self.unknown.len(),
            self.missing.len(),
            self.dtype_mismatch.len(),
            self.shape_mismatch.len()
        )
    }
}

/// Compare a derived inventory against a released header.
fn compare(derived: &[DerivedTensor], released: &[Entry]) -> Disagreement {
    let derived: BTreeMap<&str, (Dtype, &[usize])> = derived
        .iter()
        .map(|tensor| {
            (
                tensor.name.as_str(),
                (tensor.dtype, tensor.shape.as_slice()),
            )
        })
        .collect();
    let released: BTreeMap<&str, (Dtype, &[usize])> = released
        .iter()
        .map(|(name, dtype, shape)| (name.as_str(), (*dtype, shape.as_slice())))
        .collect();

    let mut disagreement = Disagreement::default();
    for name in released.keys() {
        if !derived.contains_key(name) {
            disagreement.unknown.push((*name).to_owned());
        }
    }
    for (name, (dtype, shape)) in &derived {
        match released.get(name) {
            None => disagreement.missing.push((*name).to_owned()),
            Some((released_dtype, released_shape)) => {
                if released_dtype != dtype {
                    disagreement.dtype_mismatch.push((*name).to_owned());
                }
                if released_shape != shape {
                    disagreement.shape_mismatch.push((*name).to_owned());
                }
            }
        }
    }
    disagreement
}

#[test]
fn the_loader_reads_the_released_headers() {
    let talker = fixture::read_snapshot(Path::new(TALKER_HEADER));
    let tokenizer = fixture::read_snapshot(Path::new(TOKENIZER_HEADER));
    let (directory, config) = SyntheticCheckpoint::from_headers(&talker, &tokenizer);

    let (talker_derived, tokenizer_derived) = Qwen3TtsCheckpoint::inventory(&config);
    let talker_gap = compare(&talker_derived, &talker);
    let tokenizer_gap = compare(&tokenizer_derived, &tokenizer);
    println!("{}", talker_gap.report("model.safetensors"));
    println!(
        "{}",
        tokenizer_gap.report("speech_tokenizer/model.safetensors")
    );
    assert!(
        talker_gap.is_zero(),
        "the talker's released header is inventoried exactly: {talker_gap:?}"
    );
    assert!(
        tokenizer_gap.is_zero(),
        "the tokenizer's released header is inventoried exactly: {tokenizer_gap:?}"
    );

    let checkpoint = Qwen3TtsCheckpoint::load(directory.path())
        .expect("the released headers load with no refusal");
    assert_eq!(checkpoint.talker().len(), talker.len());
    assert_eq!(checkpoint.tokenizer().len(), tokenizer.len());
}

#[test]
fn the_loader_reads_the_talker_and_the_tokenizer_headers() {
    let (directory, _config) = SyntheticCheckpoint::complete();

    let checkpoint =
        Qwen3TtsCheckpoint::load(directory.path()).expect("a complete checkpoint loads");

    assert_eq!(
        checkpoint.talker().len(),
        402,
        "the talker's inventory holds the transformer, the codec head, the code \
         predictor and the text projection"
    );
    assert_eq!(
        checkpoint.tokenizer().len(),
        496,
        "the tokenizer's inventory holds the decoder the synthesis reads and \
         the encoder the checkpoint carries"
    );
    assert_eq!(
        checkpoint.talker().path(),
        directory.talker_weights().as_path()
    );
    assert_eq!(
        checkpoint.tokenizer().path(),
        directory.tokenizer_weights().as_path()
    );
    assert!(!checkpoint.talker().is_empty());
    assert!(!checkpoint.tokenizer().is_empty());
}

#[test]
fn the_loader_keeps_each_entrys_dtype_and_shape() {
    let (directory, _config) = SyntheticCheckpoint::complete();

    let checkpoint =
        Qwen3TtsCheckpoint::load(directory.path()).expect("a complete checkpoint loads");

    let embedding = checkpoint
        .talker()
        .entry("talker.model.codec_embedding.weight")
        .expect("the talker's codec embedding is in the header");
    assert_eq!(embedding.dtype, Dtype::BF16);
    assert_eq!(embedding.shape, vec![3072, 1024]);

    let pre_conv = checkpoint
        .tokenizer()
        .entry("decoder.pre_conv.conv.weight")
        .expect("the tokenizer decoder's pre-convolution is in the header");
    assert_eq!(pre_conv.dtype, Dtype::F32);
    assert_eq!(pre_conv.shape, vec![1024, 512, 3]);

    let codebook = checkpoint
        .tokenizer()
        .entry("encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.embed_sum")
        .expect("the semantic codebook is in the header");
    assert_eq!(codebook.shape, vec![2048, 256]);

    assert!(checkpoint
        .talker()
        .entry("talker.model.layers.28.norm.weight")
        .is_none());
}

#[test]
fn the_loader_checks_the_headers_against_the_directorys_record() {
    let (directory, config) = SyntheticCheckpoint::complete();

    let checkpoint =
        Qwen3TtsCheckpoint::load(directory.path()).expect("a complete checkpoint loads");

    assert_eq!(
        checkpoint.config().checkpoint.talker.hidden_size,
        config.checkpoint.talker.hidden_size
    );
    assert_eq!(
        checkpoint
            .config()
            .checkpoint
            .speech_tokenizer
            .encoder
            .codebook_size,
        config.checkpoint.speech_tokenizer.encoder.codebook_size
    );
}
