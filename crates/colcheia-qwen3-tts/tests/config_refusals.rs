//! Every refusal path of the configuration record fires once, and the typed
//! error names the checkpoint file, the JSON path of the key it read and the
//! offending value.

use std::fs;
use std::path::{Path, PathBuf};

use colcheia_qwen3_tts::config::Qwen3TtsConfig;
use colcheia_qwen3_tts::error::ConfigError;
use serde_json::{json, Value};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b"
);

const MODEL: &str = "config.json";
const GENERATION: &str = "generation_config.json";
const TOKENIZER: &str = "speech_tokenizer/config.json";

/// One refusal: a single key of one checkpoint file set to a value the
/// configuration record does not accept, and the typed error it must raise.
struct Refusal {
    case: &'static str,
    file: &'static str,
    path: &'static [&'static str],
    value: Value,
    key: &'static str,
    rendered: Option<&'static str>,
}

fn refusal(
    case: &'static str,
    file: &'static str,
    path: &'static [&'static str],
    value: Value,
    key: &'static str,
    rendered: Option<&'static str>,
) -> Refusal {
    Refusal {
        case,
        file,
        path,
        value,
        key,
        rendered,
    }
}

fn fixture_copy(case: &str) -> PathBuf {
    let source = Path::new(FIXTURE);
    let destination = std::env::temp_dir().join(format!("qwen3-tts-refusal-{case}"));
    let _ = fs::remove_dir_all(&destination);
    fs::create_dir_all(destination.join("speech_tokenizer")).unwrap();
    for relative in [MODEL, GENERATION, TOKENIZER] {
        fs::copy(source.join(relative), destination.join(relative)).unwrap();
    }
    destination
}

/// Sets `path` in `document` to `value`, creating a missing final key.
fn set(document: &mut Value, path: &[&str], value: Value) {
    let (last, parents) = path.split_last().expect("a JSON path");
    let mut cursor = document;
    for name in parents {
        cursor = cursor
            .get_mut(*name)
            .unwrap_or_else(|| panic!("the fixture has no {name}"));
    }
    cursor
        .as_object_mut()
        .expect("a JSON object")
        .insert((*last).to_owned(), value);
}

/// Loads the fixture with one key mutated and returns the typed error.
fn load_with(case: &str, file: &str, path: &[&str], value: Value) -> ConfigError {
    let directory = fixture_copy(case);
    let target = directory.join(file);
    let mut document: Value = serde_json::from_str(&fs::read_to_string(&target).unwrap()).unwrap();
    set(&mut document, path, value);
    fs::write(&target, serde_json::to_vec(&document).unwrap()).unwrap();
    let error = Qwen3TtsConfig::from_checkpoint_dir(&directory).expect_err(case);
    fs::remove_dir_all(&directory).unwrap();
    error
}

fn check(refusals: &[Refusal]) {
    for refusal in refusals {
        let error = load_with(
            refusal.case,
            refusal.file,
            refusal.path,
            refusal.value.clone(),
        );
        match error {
            ConfigError::Unsupported {
                file, key, value, ..
            } => {
                assert_eq!(file, refusal.file, "{}: file", refusal.case);
                assert_eq!(key, refusal.key, "{}: key", refusal.case);
                if let Some(rendered) = refusal.rendered {
                    assert_eq!(value, rendered, "{}: value", refusal.case);
                }
            }
            other => panic!("{}: unexpected error {other:?}", refusal.case),
        }
    }
}

#[test]
fn config_refuses_unknown_tokenizer_type() {
    check(&[refusal(
        "tokenizer-type",
        MODEL,
        &["tokenizer_type"],
        json!("qwen3_tts_tokenizer_16khz"),
        "tokenizer_type",
        Some("\"qwen3_tts_tokenizer_16khz\""),
    )]);
}

#[test]
fn config_refuses_zero_talker_scalars() {
    check(&[
        refusal(
            "code-groups",
            MODEL,
            &["talker_config", "num_code_groups"],
            json!(0),
            "talker_config.num_code_groups",
            Some("0"),
        ),
        refusal(
            "text-vocab",
            MODEL,
            &["talker_config", "text_vocab_size"],
            json!(0),
            "talker_config.text_vocab_size",
            Some("0"),
        ),
        refusal(
            "text-hidden",
            MODEL,
            &["talker_config", "text_hidden_size"],
            json!(0),
            "talker_config.text_hidden_size",
            Some("0"),
        ),
    ]);
}

#[test]
fn config_refuses_unknown_talker_activation() {
    check(&[refusal(
        "talker-activation",
        MODEL,
        &["talker_config", "hidden_act"],
        json!("gelu"),
        "talker_config.hidden_act",
        Some("\"gelu\""),
    )]);
}

#[test]
fn config_refuses_unsupported_talker_rotary_scaling() {
    let section = &["talker_config", "rope_scaling", "mrope_section"];
    check(&[
        refusal(
            "rotary-interleaved",
            MODEL,
            &["talker_config", "rope_scaling", "interleaved"],
            json!(false),
            "talker_config.rope_scaling.interleaved",
            Some("false"),
        ),
        refusal(
            "rotary-type",
            MODEL,
            &["talker_config", "rope_scaling", "rope_type"],
            json!("linear"),
            "talker_config.rope_scaling.rope_type",
            Some("\"linear\""),
        ),
        refusal(
            "rotary-section-length",
            MODEL,
            section,
            json!([24, 20]),
            "talker_config.rope_scaling.mrope_section",
            Some("[24, 20]"),
        ),
        refusal(
            "rotary-section-zero",
            MODEL,
            section,
            json!([24, 20, 0]),
            "talker_config.rope_scaling.mrope_section",
            Some("[24, 20, 0]"),
        ),
        refusal(
            "rotary-section-sum",
            MODEL,
            section,
            json!([24, 20, 19]),
            "talker_config.rope_scaling.mrope_section",
            Some("[24, 20, 19]"),
        ),
    ]);
}

#[test]
fn config_refuses_missing_talker_rotary_scaling() {
    let directory = fixture_copy("rotary-missing");
    let target = directory.join(MODEL);
    let mut document: Value = serde_json::from_str(&fs::read_to_string(&target).unwrap()).unwrap();
    let talker = document
        .get_mut("talker_config")
        .and_then(Value::as_object_mut)
        .unwrap();
    talker.remove("rope_scaling");
    fs::write(&target, serde_json::to_vec(&document).unwrap()).unwrap();
    match Qwen3TtsConfig::from_checkpoint_dir(&directory).unwrap_err() {
        ConfigError::Missing { file, key } => {
            assert_eq!(file, MODEL);
            assert_eq!(key, "talker_config.rope_scaling");
        }
        other => panic!("unexpected error {other:?}"),
    }
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn config_refuses_zero_talker_dimensions() {
    let keys = [
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "max_position_embeddings",
    ];
    for key in keys {
        let path = ["talker_config", key];
        let error = load_with("talker-dimension", MODEL, &path, json!(0));
        match error {
            ConfigError::Unsupported {
                file,
                key: named,
                value,
                ..
            } => {
                assert_eq!(file, MODEL);
                assert_eq!(named, format!("talker_config.{key}"));
                assert_eq!(value, "0");
            }
            other => panic!("{key}: unexpected error {other:?}"),
        }
    }
}

#[test]
fn config_refuses_mismatched_talker_head_counts() {
    check(&[
        refusal(
            "talker-heads-indivisible",
            MODEL,
            &["talker_config", "num_attention_heads"],
            json!(7),
            "talker_config.num_attention_heads",
            Some("7"),
        ),
        refusal(
            "talker-head-dim-odd",
            MODEL,
            &["talker_config", "head_dim"],
            json!(127),
            "talker_config.head_dim",
            Some("127"),
        ),
        refusal(
            "talker-eps",
            MODEL,
            &["talker_config", "rms_norm_eps"],
            json!(0.0),
            "talker_config.rms_norm_eps",
            Some("0.0"),
        ),
        refusal(
            "talker-theta",
            MODEL,
            &["talker_config", "rope_theta"],
            json!(0.0),
            "talker_config.rope_theta",
            Some("0.0"),
        ),
    ]);
}

#[test]
fn config_refuses_zero_predictor_dimensions() {
    let keys = [
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "max_position_embeddings",
    ];
    for key in keys {
        let error = load_with(
            "predictor-dimension",
            MODEL,
            &["talker_config", "code_predictor_config", key],
            json!(0),
        );
        match error {
            ConfigError::Unsupported {
                file,
                key: named,
                value,
                ..
            } => {
                assert_eq!(file, MODEL);
                assert_eq!(named, format!("talker_config.code_predictor_config.{key}"));
                assert_eq!(value, "0");
            }
            other => panic!("{key}: unexpected error {other:?}"),
        }
    }
}

#[test]
fn config_refuses_zero_predictor_vocabulary() {
    let directory = fixture_copy("predictor-vocabulary");
    for (file, path, value) in [
        (
            MODEL,
            &["talker_config", "code_predictor_config", "vocab_size"][..],
            json!(0),
        ),
        (GENERATION, &["subtalker_top_k"][..], json!(0)),
    ] {
        let target = directory.join(file);
        let mut document: Value =
            serde_json::from_str(&fs::read_to_string(&target).unwrap()).unwrap();
        set(&mut document, path, value);
        fs::write(&target, serde_json::to_vec(&document).unwrap()).unwrap();
    }
    match Qwen3TtsConfig::from_checkpoint_dir(&directory).unwrap_err() {
        ConfigError::Unsupported {
            file, key, value, ..
        } => {
            assert_eq!(file, MODEL);
            assert_eq!(key, "talker_config.code_predictor_config.vocab_size");
            assert_eq!(value, "0");
        }
        other => panic!("unexpected error {other:?}"),
    }
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn config_refuses_mismatched_predictor_head_counts() {
    check(&[
        refusal(
            "predictor-heads-indivisible",
            MODEL,
            &[
                "talker_config",
                "code_predictor_config",
                "num_attention_heads",
            ],
            json!(7),
            "talker_config.code_predictor_config.num_attention_heads",
            Some("7"),
        ),
        refusal(
            "predictor-head-dim-odd",
            MODEL,
            &["talker_config", "code_predictor_config", "head_dim"],
            json!(127),
            "talker_config.code_predictor_config.head_dim",
            Some("127"),
        ),
        refusal(
            "predictor-eps",
            MODEL,
            &["talker_config", "code_predictor_config", "rms_norm_eps"],
            json!(0.0),
            "talker_config.code_predictor_config.rms_norm_eps",
            Some("0.0"),
        ),
        refusal(
            "predictor-theta",
            MODEL,
            &["talker_config", "code_predictor_config", "rope_theta"],
            json!(0.0),
            "talker_config.code_predictor_config.rope_theta",
            Some("0.0"),
        ),
    ]);
}

#[test]
fn config_refuses_unsupported_predictor_settings() {
    check(&[
        refusal(
            "predictor-code-groups",
            MODEL,
            &["talker_config", "code_predictor_config", "num_code_groups"],
            json!(8),
            "talker_config.code_predictor_config.num_code_groups",
            Some("8"),
        ),
        refusal(
            "predictor-activation",
            MODEL,
            &["talker_config", "code_predictor_config", "hidden_act"],
            json!("gelu"),
            "talker_config.code_predictor_config.hidden_act",
            Some("\"gelu\""),
        ),
        refusal(
            "predictor-rotary",
            MODEL,
            &["talker_config", "code_predictor_config", "rope_scaling"],
            json!({"interleaved": true, "mrope_section": [24, 20, 20], "rope_type": "default"}),
            "talker_config.code_predictor_config.rope_scaling",
            None,
        ),
        refusal(
            "predictor-layers",
            MODEL,
            &["talker_config", "code_predictor_config", "layer_types"],
            json!(["full_attention"]),
            "talker_config.code_predictor_config.layer_types",
            Some("[\"full_attention\"]"),
        ),
        refusal(
            "predictor-temperature",
            MODEL,
            &["talker_config", "code_predictor_config", "temperature"],
            json!(0.0),
            "talker_config.code_predictor_config.temperature",
            Some("0.0"),
        ),
        refusal(
            "predictor-top-p",
            MODEL,
            &["talker_config", "code_predictor_config", "top_p"],
            json!(1.5),
            "talker_config.code_predictor_config.top_p",
            Some("1.5"),
        ),
        refusal(
            "predictor-top-k",
            MODEL,
            &["talker_config", "code_predictor_config", "top_k"],
            json!(99999),
            "talker_config.code_predictor_config.top_k",
            Some("99999"),
        ),
        refusal(
            "predictor-repetition",
            MODEL,
            &[
                "talker_config",
                "code_predictor_config",
                "repetition_penalty",
            ],
            json!(0.0),
            "talker_config.code_predictor_config.repetition_penalty",
            Some("0.0"),
        ),
    ]);
}

#[test]
fn config_refuses_speaker_id_outside_talker_vocabulary() {
    check(&[refusal(
        "speaker-id",
        MODEL,
        &["talker_config", "spk_id", "serena"],
        json!(4096),
        "talker_config.spk_id.serena",
        Some("4096"),
    )]);
}

#[test]
fn config_refuses_unknown_speaker_dialect() {
    check(&[refusal(
        "speaker-dialect",
        MODEL,
        &["talker_config", "spk_is_dialect", "serena"],
        json!("klingon"),
        "talker_config.spk_is_dialect.serena",
        None,
    )]);
}

#[test]
fn config_refuses_non_boolean_speaker_dialect() {
    check(&[refusal(
        "speaker-dialect-kind",
        MODEL,
        &["talker_config", "spk_is_dialect", "serena"],
        json!(7),
        "talker_config.spk_is_dialect.serena",
        None,
    )]);
}

#[test]
fn config_refuses_language_id_outside_talker_vocabulary() {
    check(&[refusal(
        "language-id",
        MODEL,
        &["talker_config", "codec_language_id", "chinese"],
        json!(99999),
        "talker_config.codec_language_id.chinese",
        Some("99999"),
    )]);
}

#[test]
fn config_refuses_root_token_id_outside_text_vocabulary() {
    let keys = [
        "assistant_token_id",
        "im_start_token_id",
        "im_end_token_id",
        "tts_bos_token_id",
        "tts_eos_token_id",
        "tts_pad_token_id",
    ];
    for key in keys {
        let error = load_with("root-token-id", MODEL, &[key], json!(999999));
        match error {
            ConfigError::Unsupported {
                file,
                key: named,
                value,
                ..
            } => {
                assert_eq!(file, MODEL);
                assert_eq!(named, key);
                assert_eq!(value, "999999");
            }
            other => panic!("{key}: unexpected error {other:?}"),
        }
    }
}

#[test]
fn config_refuses_codec_token_id_outside_talker_vocabulary() {
    let keys = [
        "codec_bos_id",
        "codec_eos_token_id",
        "codec_pad_id",
        "codec_think_id",
        "codec_nothink_id",
        "codec_think_bos_id",
        "codec_think_eos_id",
    ];
    for key in keys {
        let error = load_with(
            "codec-token-id",
            MODEL,
            &["talker_config", key],
            json!(999999),
        );
        match error {
            ConfigError::Unsupported {
                file,
                key: named,
                value,
                ..
            } => {
                assert_eq!(file, MODEL);
                assert_eq!(named, format!("talker_config.{key}"));
                assert_eq!(value, "999999");
            }
            other => panic!("{key}: unexpected error {other:?}"),
        }
    }
}

#[test]
fn config_refuses_unsupported_speaker_encoder_settings() {
    check(&[
        refusal(
            "speaker-encoder-dim",
            MODEL,
            &["speaker_encoder_config"],
            json!({"enc_dim": 0, "sample_rate": 24000}),
            "speaker_encoder_config.enc_dim",
            Some("0"),
        ),
        refusal(
            "speaker-encoder-rate",
            MODEL,
            &["speaker_encoder_config"],
            json!({"enc_dim": 1024, "sample_rate": 16000}),
            "speaker_encoder_config.sample_rate",
            Some("16000"),
        ),
    ]);
}

#[test]
fn config_refuses_unsupported_talker_sampling() {
    check(&[
        refusal(
            "talker-temperature",
            GENERATION,
            &["temperature"],
            json!(0.0),
            "temperature",
            Some("0.0"),
        ),
        refusal(
            "talker-top-p",
            GENERATION,
            &["top_p"],
            json!(0.0),
            "top_p",
            Some("0.0"),
        ),
        refusal(
            "talker-top-k",
            GENERATION,
            &["top_k"],
            json!(999999),
            "top_k",
            Some("999999"),
        ),
        refusal(
            "talker-repetition",
            GENERATION,
            &["repetition_penalty"],
            json!(0.0),
            "repetition_penalty",
            Some("0.0"),
        ),
        refusal(
            "talker-max-new-tokens",
            GENERATION,
            &["max_new_tokens"],
            json!(0),
            "max_new_tokens",
            Some("0"),
        ),
    ]);
}

#[test]
fn config_refuses_unsupported_predictor_sampling() {
    check(&[
        refusal(
            "subtalker-temperature",
            GENERATION,
            &["subtalker_temperature"],
            json!(0.0),
            "subtalker_temperature",
            Some("0.0"),
        ),
        refusal(
            "subtalker-top-p",
            GENERATION,
            &["subtalker_top_p"],
            json!(0.0),
            "subtalker_top_p",
            Some("0.0"),
        ),
        refusal(
            "subtalker-top-k",
            GENERATION,
            &["subtalker_top_k"],
            json!(999999),
            "subtalker_top_k",
            Some("999999"),
        ),
    ]);
}

#[test]
fn config_refuses_zero_speech_tokenizer_rates() {
    let keys = [
        "input_sample_rate",
        "output_sample_rate",
        "encode_downsample_rate",
        "decode_upsample_rate",
    ];
    for key in keys {
        let error = load_with("tokenizer-rate", TOKENIZER, &[key], json!(0));
        match error {
            ConfigError::Unsupported {
                file,
                key: named,
                value,
                ..
            } => {
                assert_eq!(file, TOKENIZER);
                assert_eq!(named, key);
                assert_eq!(value, "0");
            }
            other => panic!("{key}: unexpected error {other:?}"),
        }
    }
}

#[test]
fn config_refuses_unsupported_decoder_quantizers() {
    check(&[
        refusal(
            "decoder-quantizers",
            TOKENIZER,
            &["decoder_config", "num_quantizers"],
            json!(0),
            "decoder_config.num_quantizers",
            Some("0"),
        ),
        refusal(
            "decoder-semantic-quantizers",
            TOKENIZER,
            &["decoder_config", "num_semantic_quantizers"],
            json!(0),
            "decoder_config.num_semantic_quantizers",
            Some("0"),
        ),
    ]);
}

#[test]
fn config_refuses_unsupported_decoder_activation() {
    check(&[refusal(
        "decoder-activation",
        TOKENIZER,
        &["decoder_config", "hidden_act"],
        json!("gelu"),
        "decoder_config.hidden_act",
        Some("\"gelu\""),
    )]);
}

#[test]
fn config_refuses_upsampling_that_does_not_reach_the_decode_rate() {
    check(&[refusal(
        "decoder-upsample",
        TOKENIZER,
        &["decoder_config", "upsample_rates"],
        json!([8, 5, 4, 4]),
        "decoder_config.upsample_rates",
        Some("[8, 5, 4, 4]"),
    )]);
}

#[test]
fn config_refuses_zero_encoder_config_dimensions() {
    let keys = [
        ("num_hidden_layers", "num_hidden_layers", "0"),
        ("hidden_size", "hidden_size", "0"),
        ("intermediate_size", "intermediate_size", "0"),
        ("num_attention_heads", "num_attention_heads", "0"),
        ("num_key_value_heads", "num_key_value_heads", "0"),
        ("head_dim", "head_dim", "0"),
        ("codebook_size", "codebook_size", "0"),
        ("sliding_window", "sliding_window", "0"),
        ("norm_eps", "norm_eps", "0.0"),
        ("rope_theta", "rope_theta", "0.0"),
    ];
    for (field, named, rendered) in keys {
        let case = format!("encoder-dimension-{field}");
        let error = load_with(&case, TOKENIZER, &["encoder_config", field], json!(0));
        match error {
            ConfigError::Unsupported {
                file, key, value, ..
            } => {
                assert_eq!(file, TOKENIZER);
                assert_eq!(key, format!("encoder_config.{named}"));
                assert_eq!(value, rendered);
            }
            other => panic!("{case}: unexpected error {other:?}"),
        }
    }
}

#[test]
fn config_refuses_mismatched_encoder_config_head_counts() {
    check(&[
        refusal(
            "encoder-heads-indivisible",
            TOKENIZER,
            &["encoder_config", "num_attention_heads"],
            json!(7),
            "encoder_config.num_attention_heads",
            Some("7"),
        ),
        refusal(
            "encoder-head-dim-odd",
            TOKENIZER,
            &["encoder_config", "head_dim"],
            json!(127),
            "encoder_config.head_dim",
            Some("127"),
        ),
    ]);
}

#[test]
fn config_refuses_unsupported_encoder_config_settings() {
    check(&[
        refusal(
            "encoder-activation",
            TOKENIZER,
            &["encoder_config", "hidden_act"],
            json!("silu"),
            "encoder_config.hidden_act",
            Some("\"silu\""),
        ),
        refusal(
            "encoder-semantic-quantizers",
            TOKENIZER,
            &["encoder_config", "num_semantic_quantizers"],
            json!(2),
            "encoder_config.num_semantic_quantizers",
            Some("2"),
        ),
        refusal(
            "encoder-quantizers",
            TOKENIZER,
            &["encoder_config", "num_quantizers"],
            json!(1),
            "encoder_config.num_quantizers",
            Some("1"),
        ),
    ]);
}

#[test]
fn config_refuses_encoder_upsampling_with_a_zero_step() {
    check(&[refusal(
        "encoder-upsampling",
        TOKENIZER,
        &["encoder_config", "upsampling_ratios"],
        json!([8, 6, 5, 4, 1, 0]),
        "encoder_config.upsampling_ratios",
        Some("[8, 6, 5, 4, 1, 0]"),
    )]);
}

#[test]
fn config_refuses_zero_encoder_valid_quantizers() {
    check(&[refusal(
        "encoder-valid-quantizers",
        TOKENIZER,
        &["encoder_valid_num_quantizers"],
        json!(0),
        "encoder_valid_num_quantizers",
        Some("0"),
    )]);
}

#[test]
fn config_refuses_zero_decoder_config_dimensions() {
    let keys = [
        ("num_hidden_layers", "0"),
        ("hidden_size", "0"),
        ("intermediate_size", "0"),
        ("num_attention_heads", "0"),
        ("num_key_value_heads", "0"),
        ("head_dim", "0"),
        ("rms_norm_eps", "0.0"),
        ("rope_theta", "0.0"),
        ("max_position_embeddings", "0"),
    ];
    for (key, rendered) in keys {
        let error = load_with(
            "decoder-dimension",
            TOKENIZER,
            &["decoder_config", key],
            json!(0),
        );
        match error {
            ConfigError::Unsupported {
                file,
                key: named,
                value,
                ..
            } => {
                assert_eq!(file, TOKENIZER);
                assert_eq!(named, format!("decoder_config.{key}"));
                assert_eq!(value, rendered);
            }
            other => panic!("{key}: unexpected error {other:?}"),
        }
    }
}

#[test]
fn config_refuses_mismatched_decoder_config_head_counts() {
    check(&[
        refusal(
            "decoder-heads-indivisible",
            TOKENIZER,
            &["decoder_config", "num_attention_heads"],
            json!(7),
            "decoder_config.num_attention_heads",
            Some("7"),
        ),
        refusal(
            "decoder-head-dim-odd",
            TOKENIZER,
            &["decoder_config", "head_dim"],
            json!(127),
            "decoder_config.head_dim",
            Some("127"),
        ),
    ]);
}

#[test]
fn config_refuses_zero_vocoder_dimensions() {
    let keys = [
        ("sliding_window", "sliding_window"),
        ("num_quantizers", "num_quantizers"),
        ("semantic_codebook_size", "semantic_codebook_size"),
        ("codebook_dim", "codebook_dim"),
        ("latent_dim", "latent_dim"),
        ("decoder_dim", "decoder_dim"),
        ("codebook_size", "codebook_size"),
        (
            "vector_quantization_hidden_dimension",
            "vector_quantization_hidden_dimension",
        ),
    ];
    for (field, named) in keys {
        let case = format!("decoder-dimension-{field}");
        let error = load_with(&case, TOKENIZER, &["decoder_config", field], json!(0));
        match error {
            ConfigError::Unsupported {
                file, key, value, ..
            } => {
                assert_eq!(file, TOKENIZER);
                assert_eq!(key, format!("decoder_config.{named}"));
                assert_eq!(value, "0");
            }
            other => panic!("{case}: unexpected error {other:?}"),
        }
    }
}

#[test]
fn config_refuses_unsupported_convolution_settings() {
    check(&[
        refusal(
            "decoder-layer-scale",
            TOKENIZER,
            &["decoder_config", "layer_scale_initial_scale"],
            json!(0.0),
            "decoder_config.layer_scale_initial_scale",
            Some("0.0"),
        ),
        refusal(
            "decoder-upsample-empty",
            TOKENIZER,
            &["decoder_config", "upsample_rates"],
            json!([]),
            "decoder_config.upsample_rates",
            Some("[]"),
        ),
    ]);
}

#[test]
fn config_refuses_a_missing_checkpoint_file() {
    let directory = fixture_copy("missing-file");
    fs::remove_file(directory.join(GENERATION)).unwrap();
    match Qwen3TtsConfig::from_checkpoint_dir(&directory).unwrap_err() {
        ConfigError::Io { file, .. } => assert_eq!(file, GENERATION),
        other => panic!("unexpected error {other:?}"),
    }
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn config_refuses_invalid_json() {
    let directory = fixture_copy("invalid-json");
    fs::write(directory.join(MODEL), b"{\"architectures\": [").unwrap();
    match Qwen3TtsConfig::from_checkpoint_dir(&directory).unwrap_err() {
        ConfigError::Json { file, .. } => assert_eq!(file, MODEL),
        other => panic!("unexpected error {other:?}"),
    }
    fs::remove_dir_all(&directory).unwrap();
}
