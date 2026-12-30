//! The checkpoint loader reads both weights files' headers and keeps them.

mod fixture;

use std::path::Path;

use colcheia_qwen3_tts::checkpoint::Qwen3TtsCheckpoint;
use safetensors::tensor::Dtype;

use fixture::SyntheticCheckpoint;

/// The committed header snapshot of the talker's weights file.
const TALKER_SNAPSHOT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b/model.safetensors.header.json"
);

/// The committed header snapshot of the tokenizer's weights file.
const TOKENIZER_SNAPSHOT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b/speech_tokenizer/model.safetensors.header.json"
);

#[test]
fn the_loader_reads_the_committed_header_snapshots() {
    let (directory, config) = SyntheticCheckpoint::complete();
    let (talker, tokenizer) = fixture::derived(&config);

    assert_eq!(
        fixture::read_snapshot(Path::new(TALKER_SNAPSHOT)),
        fixture::sorted(talker),
        "the talker's snapshot names and shapes"
    );
    assert_eq!(
        fixture::read_snapshot(Path::new(TOKENIZER_SNAPSHOT)),
        fixture::sorted(tokenizer),
        "the tokenizer's snapshot names and shapes"
    );

    Qwen3TtsCheckpoint::load(directory.path()).expect("the snapshotted inventory loads");
}

/// Rewrite the committed header snapshots from the record.
///
/// The snapshots are the key names, dtypes and shapes of each weights file
/// and no tensor byte; run this when the fixtures the record is read from
/// change:
/// `cargo test -p colcheia-qwen3-tts --test checkpoint_header -- --ignored`.
#[test]
#[ignore = "regenerates the committed header snapshots"]
fn regenerate_the_header_snapshots() {
    let (_directory, config) = SyntheticCheckpoint::complete();
    let (talker, tokenizer) = fixture::derived(&config);

    std::fs::write(TALKER_SNAPSHOT, fixture::snapshot(&talker)).expect("write the talker snapshot");
    std::fs::write(TOKENIZER_SNAPSHOT, fixture::snapshot(&tokenizer))
        .expect("write the tokenizer snapshot");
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
