//! Every way the text tokenizer refuses is typed.

mod fixture;

use colcheia_qwen3_tts::error::Qwen3TtsError;
use colcheia_qwen3_tts::text_tokenizer::Qwen3TtsTextTokenizer;

use fixture::SyntheticTokenizer;

/// The tokenizer of a checkpoint holding the fixture's record and files.
fn tokenizer(checkpoint: &SyntheticTokenizer) -> Qwen3TtsTextTokenizer {
    Qwen3TtsTextTokenizer::from_pretrained(checkpoint.path()).expect("load the tokenizer")
}

#[test]
fn the_tokenizer_refuses_a_missing_vocabulary() {
    let checkpoint = SyntheticTokenizer::new().without("vocab.json");

    let error = Qwen3TtsTextTokenizer::from_pretrained(checkpoint.path())
        .expect_err("refuse a checkpoint with no vocabulary");

    assert!(
        matches!(error, Qwen3TtsError::MissingFile { ref file, .. } if file.ends_with("vocab.json")),
        "{error}"
    );
}

#[test]
fn the_tokenizer_refuses_a_missing_merge_order() {
    let checkpoint = SyntheticTokenizer::new().without("merges.txt");

    let error = Qwen3TtsTextTokenizer::from_pretrained(checkpoint.path())
        .expect_err("refuse a checkpoint with no merge order");

    assert!(
        matches!(error, Qwen3TtsError::MissingFile { ref file, .. } if file.ends_with("merges.txt")),
        "{error}"
    );
}

#[test]
fn the_tokenizer_refuses_a_record_it_disagrees_with() {
    let checkpoint = SyntheticTokenizer::new().with_record_id("tts_pad_token_id", 100);

    let error = Qwen3TtsTextTokenizer::from_pretrained(checkpoint.path())
        .expect_err("refuse a tokenizer that does not spell the record's ids");

    assert!(
        matches!(
            error,
            Qwen3TtsError::TokenizerVocabularyMismatch { ref token, record: 100, .. }
                if token == "<tts_pad>"
        ),
        "{error}"
    );
}

#[test]
fn the_tokenizer_refuses_empty_text() {
    let checkpoint = SyntheticTokenizer::new();
    let tokenizer = tokenizer(&checkpoint);

    let error = tokenizer
        .tokenize("", "serena", "english")
        .expect_err("refuse empty text");

    assert!(matches!(error, Qwen3TtsError::EmptyText), "{error}");
}

#[test]
fn the_tokenizer_refuses_text_past_the_position_limit() {
    let checkpoint = SyntheticTokenizer::new().with_position_limit(8);
    let tokenizer = tokenizer(&checkpoint);

    let error = tokenizer
        .tokenize("Hello, world.", "serena", "english")
        .expect_err("refuse a prompt past the record's position limit");

    assert!(
        matches!(error, Qwen3TtsError::TextTooLong { limit: 8, .. }),
        "{error}"
    );
}

#[test]
fn the_tokenizer_refuses_an_unknown_speaker() {
    let checkpoint = SyntheticTokenizer::new();
    let tokenizer = tokenizer(&checkpoint);

    let error = tokenizer
        .tokenize("Hello, world.", "nobody", "english")
        .expect_err("refuse a speaker the record does not name");

    assert!(
        matches!(error, Qwen3TtsError::UnknownSpeaker { ref speaker } if speaker == "nobody"),
        "{error}"
    );
}

#[test]
fn the_tokenizer_refuses_an_unknown_language() {
    let checkpoint = SyntheticTokenizer::new();
    let tokenizer = tokenizer(&checkpoint);

    let error = tokenizer
        .tokenize("Hello, world.", "serena", "klingon")
        .expect_err("refuse a language the record does not name");

    assert!(
        matches!(error, Qwen3TtsError::UnknownLanguage { ref language } if language == "klingon"),
        "{error}"
    );
}
