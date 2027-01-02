//! The text tokenizer's ids, against the reference processor's.

mod fixture;

use colcheia_qwen3_tts::text_tokenizer::Qwen3TtsTextTokenizer;

use fixture::{reference, reference_texts, SyntheticTokenizer};

#[test]
fn the_tokenizer_matches_the_reference_ids() {
    let checkpoint = SyntheticTokenizer::new();
    let tokenizer =
        Qwen3TtsTextTokenizer::from_pretrained(checkpoint.path()).expect("load the tokenizer");

    for text in reference_texts() {
        let tokens = tokenizer
            .tokenize(&text, "serena", "english")
            .unwrap_or_else(|error| panic!("tokenize {text:?}: {error}"));
        assert_eq!(tokens.text, reference(&text), "{text:?}");
    }
}

#[test]
fn the_tokenizer_composes_the_record_markers_in_order() {
    let checkpoint = SyntheticTokenizer::new();
    let tokenizer =
        Qwen3TtsTextTokenizer::from_pretrained(checkpoint.path()).expect("load the tokenizer");
    let record = checkpoint.config();
    let ids = &record.checkpoint.talker.token_ids;

    let text = reference_texts().remove(0);
    let tokens = tokenizer
        .tokenize(&text, "serena", "english")
        .expect("tokenize the first fixture text");
    let composed = tokens.text;

    let start = ids.im_start as u32;
    let assistant = ids.assistant as u32;
    assert_eq!(composed.first().copied(), Some(start), "{text:?}");
    assert_eq!(composed.get(1).copied(), Some(assistant), "{text:?}");

    let end = ids.im_end as u32;
    let tail = composed.len() - 5;
    assert_eq!(composed.get(tail).copied(), Some(end), "{text:?}");
    assert_eq!(composed.get(tail + 2).copied(), Some(start), "{text:?}");
    assert_eq!(composed.get(tail + 3).copied(), Some(assistant), "{text:?}");
}

#[test]
fn the_tokenizer_resolves_the_speaker_and_language_tables() {
    let checkpoint = SyntheticTokenizer::new();
    let tokenizer =
        Qwen3TtsTextTokenizer::from_pretrained(checkpoint.path()).expect("load the tokenizer");
    let record = checkpoint.config();
    let talker = &record.checkpoint.talker;

    for (speaker, language) in [("serena", "english"), ("uncle_fu", "chinese")] {
        let tokens = tokenizer
            .tokenize("Hello, world.", speaker, language)
            .unwrap_or_else(|error| panic!("tokenize for {speaker}/{language}: {error}"));
        assert_eq!(tokens.speaker_id as usize, talker.speaker_ids[speaker]);
        assert_eq!(
            tokens.language_id,
            Some(talker.language_ids[language] as u32)
        );
    }
}

#[test]
fn the_tokenizer_leaves_the_language_slot_open_for_auto() {
    let checkpoint = SyntheticTokenizer::new();
    let tokenizer =
        Qwen3TtsTextTokenizer::from_pretrained(checkpoint.path()).expect("load the tokenizer");
    let tokens = tokenizer
        .tokenize("Hello, world.", "serena", "auto")
        .expect("tokenize with the language left open");
    assert_eq!(tokens.language_id, None);
}
