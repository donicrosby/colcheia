//! The prompt composer's gates against the committed reference fixture.
//!
//! The fixture carries, for every committed text, both language conditions
//! (think: a named language; nothink: `auto`) and both track layouts, the
//! token ids of both tracks and the composed embedding sequence the reference
//! builder handed the talker. The ids are compared without the checkpoint;
//! the embeddings are built from the checkpoint's embedding tables, so the
//! embedding check reads the checkpoint directory named by
//! `COLCHEIA_TALKER_CHECKPOINT` and skips while the variable is unset.

use std::path::PathBuf;

use burn::tensor::Device;
use colcheia_qwen3_tts::checkpoint::Qwen3TtsCheckpoint;
use colcheia_qwen3_tts::config::Qwen3TtsConfig;
use colcheia_qwen3_tts::prompt::{PromptComposer, PromptLayout};
use colcheia_qwen3_tts::talker::TalkerDecoder;
use colcheia_qwen3_tts::text_tokenizer::Tokens;
use safetensors::SafeTensors;

/// The reference prompt fixture.
const PROMPT_REFERENCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b/prompt/prompt.safetensors"
);

/// The provenance of the reference prompt fixture: the cases it carries.
const PROVENANCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b/prompt/PROVENANCE.json"
);

/// The crate's CustomVoice 0.6B configuration fixtures.
const RECORD_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b"
);

/// The checkpoint directory holding the weights the fixture was captured from.
const CHECKPOINT_VAR: &str = "COLCHEIA_TALKER_CHECKPOINT";

/// The largest absolute difference the composed embeddings tolerate.
///
/// The fixture is fp32 CPU; the reference and the decoder build the same
/// projection from the same weights through different summation orders. The
/// first host runs measure 4.2e-7 over every case, so the bound carries a
/// tenfold margin over the fp32 rounding floor.
const TOLERANCE: f32 = 5.0e-6;

/// One fixture case: a committed text in one language condition and layout.
struct Case {
    name: String,
    slug: String,
    language: Option<String>,
    layout: PromptLayout,
}

/// The checkpoint record the fixture was captured from.
fn record() -> Qwen3TtsConfig {
    Qwen3TtsConfig::from_checkpoint_dir(RECORD_DIR).expect("the record fixture reads")
}

/// The cases the provenance names.
fn cases(provenance: &serde_json::Value) -> Vec<Case> {
    provenance["cases"]
        .as_array()
        .expect("the provenance carries the cases")
        .iter()
        .map(|case| {
            let name = case["name"].as_str().expect("a case name").to_string();
            let slug = case["slug"].as_str().expect("a case slug").to_string();
            let language = case["language"].as_str().expect("a case language");
            let language = (language != "auto").then(|| language.to_lowercase());
            let layout = match case["layout"].as_str().expect("a case layout") {
                "streaming" => PromptLayout::Streaming,
                "non_streaming" => PromptLayout::NonStreaming,
                other => panic!("unknown layout {other}"),
            };
            Case {
                name,
                slug,
                language,
                layout,
            }
        })
        .collect()
}

/// One int32 tensor the fixture carries, as its id list.
fn fixture_ids(tensors: &SafeTensors, name: &str) -> Vec<u32> {
    let view = tensors
        .tensor(name)
        .unwrap_or_else(|_| panic!("the fixture carries `{name}`"));
    let (words, _) = view.data().as_chunks::<4>();
    words
        .iter()
        .map(|word| i32::from_le_bytes(*word) as u32)
        .collect()
}

/// One f32 tensor the fixture carries, as a flat vector.
fn fixture_values(tensors: &SafeTensors, name: &str) -> Vec<f32> {
    let view = tensors
        .tensor(name)
        .unwrap_or_else(|_| panic!("the fixture carries `{name}`"));
    let (words, _) = view.data().as_chunks::<4>();
    words.iter().map(|word| f32::from_le_bytes(*word)).collect()
}

/// The tokenizer's output for a case, taken from the fixture's captured
/// input ids and the record's speaker and language tables.
fn tokens_for(
    record: &Qwen3TtsConfig,
    tensors: &SafeTensors,
    provenance: &serde_json::Value,
    case: &Case,
) -> Tokens {
    let talker = &record.checkpoint.talker;
    let speaker = provenance["speaker"]
        .as_str()
        .expect("the provenance names the speaker");
    Tokens {
        text: fixture_ids(tensors, &format!("{}_input_ids", case.slug)),
        speaker_id: talker.speaker_ids[speaker] as u32,
        language_id: case
            .language
            .as_deref()
            .map(|language| talker.language_ids[language] as u32),
    }
}

/// Load the talker decoder from the checkpoint named by the environment, or
/// `None` when the variable is unset.
fn load_decoder(device: &Device) -> Option<TalkerDecoder> {
    let Some(directory) = std::env::var_os(CHECKPOINT_VAR) else {
        eprintln!("{CHECKPOINT_VAR} is unset; skipping the prompt embedding check");
        return None;
    };
    let checkpoint =
        Qwen3TtsCheckpoint::load(PathBuf::from(directory)).expect("the checkpoint directory loads");
    Some(TalkerDecoder::from_checkpoint(&checkpoint, device).expect("the talker decoder loads"))
}

/// The largest absolute difference between two equal-length value lists.
fn max_abs_difference(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(
        left.len(),
        right.len(),
        "the two sets cover the same positions"
    );
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

/// For every committed text, both language conditions and both layouts, the
/// composed tracks equal the reference's ids token for token.
#[test]
fn the_prompt_tracks_match_the_reference_ids() {
    let record = record();
    let composer = PromptComposer::new(record.checkpoint.talker.token_ids.clone());
    let bytes = std::fs::read(PROMPT_REFERENCE).expect("the prompt reference fixture reads");
    let tensors = SafeTensors::deserialize(&bytes).expect("the fixture parses as safetensors");
    let provenance: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(PROVENANCE).expect("the provenance reads"))
            .expect("the provenance parses");

    for case in cases(&provenance) {
        let tokens = tokens_for(&record, &tensors, &provenance, &case);
        let composed = composer
            .compose(&tokens, case.layout)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(
            composed.text_ids,
            fixture_ids(&tensors, &format!("{}_text_ids", case.name)),
            "{}: text track",
            case.name
        );
        assert_eq!(
            composed.codec_ids,
            fixture_ids(&tensors, &format!("{}_codec_ids", case.name)),
            "{}: codec track",
            case.name
        );
        assert_eq!(
            composed.trailing_ids,
            fixture_ids(&tensors, &format!("{}_trailing_ids", case.name)),
            "{}: trailing text track",
            case.name
        );
        eprintln!(
            "prompt tracks: {} text {} codec {} trailing {} ids match",
            case.name,
            composed.text_ids.len(),
            composed.codec_ids.len(),
            composed.trailing_ids.len()
        );
    }
}

/// A CustomVoice prompt carries the recorded preset speaker's id in the
/// voice-conditioning slot of the codec prefill: right after the prefill ids
/// (four for a named language, three for `auto`).
#[test]
fn the_prompt_codec_prefill_carries_the_preset_speaker_id() {
    let record = record();
    let composer = PromptComposer::new(record.checkpoint.talker.token_ids.clone());
    let bytes = std::fs::read(PROMPT_REFERENCE).expect("the prompt reference fixture reads");
    let tensors = SafeTensors::deserialize(&bytes).expect("the fixture parses as safetensors");
    let provenance: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(PROVENANCE).expect("the provenance reads"))
            .expect("the provenance parses");
    let speaker = provenance["speaker"]
        .as_str()
        .expect("the provenance names the speaker");
    let speaker_id = record.checkpoint.talker.speaker_ids[speaker] as u32;

    for case in cases(&provenance)
        .into_iter()
        .filter(|case| case.layout == PromptLayout::Streaming)
    {
        let tokens = tokens_for(&record, &tensors, &provenance, &case);
        let composed = composer
            .compose(&tokens, case.layout)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let slot = if case.language.is_some() { 4 } else { 3 };
        assert_eq!(composed.codec_ids[slot], speaker_id, "{}", case.name);
    }
}

/// A text track shorter than the assistant prefix, one text token and the
/// closing suffix is refused with a typed error.
#[test]
fn the_prompt_refuses_a_truncated_text_track() {
    let record = record();
    let composer = PromptComposer::new(record.checkpoint.talker.token_ids.clone());
    let tokens = Tokens {
        text: vec![151644, 77091, 198],
        speaker_id: record.checkpoint.talker.speaker_ids["ryan"] as u32,
        language_id: None,
    };
    let error = composer
        .compose(&tokens, PromptLayout::Streaming)
        .expect_err("refuse a text track with no room for the prompt");
    assert!(
        matches!(
            error,
            colcheia_qwen3_tts::error::Qwen3TtsError::PromptTooShort { tokens: 3, .. }
        ),
        "{error}"
    );
}

/// The composed embeddings equal the reference's embedding for embedding.
#[test]
fn the_prompt_embeddings_match_the_reference_embeddings() {
    let record = record();
    let composer = PromptComposer::new(record.checkpoint.talker.token_ids.clone());
    let device = Device::flex();
    let Some(decoder) = load_decoder(&device) else {
        return;
    };
    let bytes = std::fs::read(PROMPT_REFERENCE).expect("the prompt reference fixture reads");
    let tensors = SafeTensors::deserialize(&bytes).expect("the fixture parses as safetensors");
    let provenance: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(PROVENANCE).expect("the provenance reads"))
            .expect("the provenance parses");

    for case in cases(&provenance) {
        let tokens = tokens_for(&record, &tensors, &provenance, &case);
        let composed = composer
            .compose(&tokens, case.layout)
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let (prompt, trailing) = composed.embed(&decoder, &device);
        let prompt = prompt
            .to_data()
            .try_to_vec::<f32>()
            .expect("the prompt embeddings read");
        let expected = fixture_values(&tensors, &format!("{}_prompt_embeddings", case.name));
        let prompt_difference = max_abs_difference(&prompt, &expected);
        assert!(
            prompt_difference <= TOLERANCE,
            "{}: prompt embeddings differ by {prompt_difference}, tolerance {TOLERANCE}",
            case.name
        );
        let trailing = trailing
            .to_data()
            .try_to_vec::<f32>()
            .expect("the trailing embeddings read");
        let expected = fixture_values(&tensors, &format!("{}_trailing_embeddings", case.name));
        let trailing_difference = max_abs_difference(&trailing, &expected);
        assert!(
            trailing_difference <= TOLERANCE,
            "{}: trailing embeddings differ by {trailing_difference}, tolerance {TOLERANCE}",
            case.name
        );
        eprintln!(
            "prompt embeddings: {} prompt max difference {prompt_difference:.3e}, trailing max difference {trailing_difference:.3e}",
            case.name
        );
    }
}
