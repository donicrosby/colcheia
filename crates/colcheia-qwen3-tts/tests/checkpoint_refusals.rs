//! Every way a checkpoint's headers can disagree with its record is refused.

mod fixture;

use colcheia_qwen3_tts::checkpoint::Qwen3TtsCheckpoint;
use colcheia_qwen3_tts::error::Qwen3TtsError;
use safetensors::tensor::Dtype;

use fixture::{derived, write_header, Entry, SyntheticCheckpoint};

/// Rewrite one header of a complete checkpoint, keeping the other as it is.
fn rewrite(
    directory: &SyntheticCheckpoint,
    talker_entry: Option<Entry>,
    tokenizer_entry: Option<Entry>,
) {
    let (mut talker, mut tokenizer) = derived(&directory.config());
    if let Some(entry) = talker_entry {
        replace(&mut talker, entry);
    }
    if let Some(entry) = tokenizer_entry {
        replace(&mut tokenizer, entry);
    }
    write_header(&directory.talker_weights(), &talker);
    write_header(&directory.tokenizer_weights(), &tokenizer);
}

/// Put an entry in place of the one of the same name, appending it otherwise.
fn replace(entries: &mut Vec<Entry>, entry: Entry) {
    match entries.iter_mut().find(|existing| existing.0 == entry.0) {
        Some(existing) => *existing = entry,
        None => entries.push(entry),
    }
}

#[test]
fn the_loader_refuses_a_missing_weights_file() {
    let directory = SyntheticCheckpoint::empty();

    let error = Qwen3TtsCheckpoint::load(directory.path()).expect_err("there are no weights files");

    match error {
        Qwen3TtsError::MissingFile { file, .. } => {
            assert!(
                file.ends_with("model.safetensors"),
                "the refusal names the talker's file, got {}",
                file.display()
            );
        }
        other => panic!("expected a missing file refusal, got {other}"),
    }
}

#[test]
fn the_loader_refuses_an_unreadable_header() {
    let (directory, _config) = SyntheticCheckpoint::complete();
    std::fs::write(directory.talker_weights(), b"a checkpoint is not this").expect("clobber");

    let error = Qwen3TtsCheckpoint::load(directory.path()).expect_err("the header is not one");

    assert!(
        matches!(error, Qwen3TtsError::UnreadableHeader { .. }),
        "expected an unreadable header refusal, got {error}"
    );
}

#[test]
fn the_loader_refuses_a_shape_mismatch() {
    let (directory, _config) = SyntheticCheckpoint::complete();
    rewrite(
        &directory,
        None,
        Some((
            "decoder.pre_conv.conv.weight".to_owned(),
            Dtype::F32,
            vec![1024, 512, 5],
        )),
    );

    let error = Qwen3TtsCheckpoint::load(directory.path()).expect_err("the shape disagrees");

    match error {
        Qwen3TtsError::ShapeMismatch {
            name,
            expected,
            actual,
            ..
        } => {
            assert_eq!(name, "decoder.pre_conv.conv.weight");
            assert_eq!(expected, vec![1024, 512, 3]);
            assert_eq!(actual, vec![1024, 512, 5]);
        }
        other => panic!("expected a shape refusal, got {other}"),
    }
}

#[test]
fn the_loader_refuses_an_unplaced_tensor() {
    let (directory, _config) = SyntheticCheckpoint::complete();
    rewrite(
        &directory,
        Some((
            "talker.speaker_encoder.fc.weight".to_owned(),
            Dtype::BF16,
            vec![512, 512],
        )),
        None,
    );

    let error =
        Qwen3TtsCheckpoint::load(directory.path()).expect_err("the name is placed by nothing");

    match error {
        Qwen3TtsError::UnplacedTensor { name, .. } => {
            assert_eq!(name, "talker.speaker_encoder.fc.weight");
        }
        other => panic!("expected an unplaced tensor refusal, got {other}"),
    }
}

#[test]
fn the_loader_refuses_an_unknown_tensor_name() {
    let (directory, _config) = SyntheticCheckpoint::complete();
    rewrite(
        &directory,
        None,
        Some((
            "encoder.encoder.layers.99.conv.weight".to_owned(),
            Dtype::F32,
            vec![64, 1, 7],
        )),
    );

    let error = Qwen3TtsCheckpoint::load(directory.path()).expect_err("no such encoder layer");

    match error {
        Qwen3TtsError::UnknownTensor { name, .. } => {
            assert_eq!(name, "encoder.encoder.layers.99.conv.weight");
        }
        other => panic!("expected an unknown tensor refusal, got {other}"),
    }
}

#[test]
fn the_loader_refuses_a_missing_tensor() {
    let (directory, _config) = SyntheticCheckpoint::complete();
    let (talker, tokenizer) = derived(&directory.config());
    write_header(
        &directory.talker_weights(),
        &keep_out(&talker, "talker.text_projection.linear_fc2.bias"),
    );
    write_header(&directory.tokenizer_weights(), &tokenizer);

    let error = Qwen3TtsCheckpoint::load(directory.path()).expect_err("a derived tensor is absent");

    match error {
        Qwen3TtsError::MissingTensor { name, .. } => {
            assert_eq!(name, "talker.text_projection.linear_fc2.bias");
        }
        other => panic!("expected a missing tensor refusal, got {other}"),
    }
}

#[test]
fn the_loader_refuses_a_dtype_mismatch() {
    let (directory, _config) = SyntheticCheckpoint::complete();
    rewrite(
        &directory,
        Some((
            "talker.model.norm.weight".to_owned(),
            Dtype::F32,
            vec![1024],
        )),
        None,
    );

    let error = Qwen3TtsCheckpoint::load(directory.path()).expect_err("the dtype disagrees");

    match error {
        Qwen3TtsError::DtypeMismatch {
            name,
            expected,
            actual,
            ..
        } => {
            assert_eq!(name, "talker.model.norm.weight");
            assert_eq!(expected, Dtype::BF16);
            assert_eq!(actual, Dtype::F32);
        }
        other => panic!("expected a dtype refusal, got {other}"),
    }
}

#[test]
fn the_loader_reads_the_semantic_codebook_width_from_the_header() {
    let (directory, _config) = SyntheticCheckpoint::complete();

    let checkpoint =
        Qwen3TtsCheckpoint::load(directory.path()).expect("a 2048-wide semantic codebook loads");
    assert_eq!(
        checkpoint
            .tokenizer()
            .entry(
                "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.embed_sum"
            )
            .expect("the semantic codebook is in the header")
            .shape,
        vec![2048, 256]
    );

    rewrite(
        &directory,
        None,
        Some((
            "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.embed_sum"
                .to_owned(),
            Dtype::F32,
            vec![4096, 256],
        )),
    );

    let error = Qwen3TtsCheckpoint::load(directory.path())
        .expect_err("the configuration's 4096 is not the header's width");

    match error {
        Qwen3TtsError::ShapeMismatch {
            name,
            expected,
            actual,
            ..
        } => {
            assert_eq!(
                name,
                "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.embed_sum"
            );
            assert_eq!(expected, vec![2048, 256]);
            assert_eq!(actual, vec![4096, 256]);
        }
        other => panic!("expected a shape refusal, got {other}"),
    }
}

#[test]
fn the_loader_ignores_the_header_metadata_entry() {
    let (directory, _config) = SyntheticCheckpoint::complete();
    let (talker, tokenizer) = derived(&directory.config());

    fixture::write_header_with(
        &directory.talker_weights(),
        &talker,
        Some(serde_json::json!({"format": "pt"})),
    );
    write_header(&directory.tokenizer_weights(), &tokenizer);

    Qwen3TtsCheckpoint::load(directory.path()).expect("the metadata entry belongs to no module");
}

/// The entries with one name left out.
fn keep_out(entries: &[Entry], omitted: &str) -> Vec<Entry> {
    entries
        .iter()
        .filter(|entry| entry.0 != omitted)
        .cloned()
        .collect()
}
