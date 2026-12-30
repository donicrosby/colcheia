use std::fs;
use std::path::{Path, PathBuf};

use colcheia_qwen3_tts::config::{CheckpointConfig, Qwen3TtsConfig};
use colcheia_qwen3_tts::error::ConfigError;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b"
);

fn fixture_copy() -> PathBuf {
    let source = Path::new(FIXTURE);
    let destination = std::env::temp_dir().join(format!(
        "qwen3-tts-config-{}-{}",
        std::process::id(),
        std::thread::current().name().unwrap_or("config")
    ));
    let _ = fs::remove_dir_all(&destination);
    fs::create_dir_all(destination.join("speech_tokenizer")).unwrap();
    for relative in [
        "config.json",
        "generation_config.json",
        "speech_tokenizer/config.json",
    ] {
        fs::copy(source.join(relative), destination.join(relative)).unwrap();
    }
    destination
}

#[test]
fn config_reads_custom_voice_fixture_and_separates_architecture_constants() {
    let config = Qwen3TtsConfig::from_checkpoint_dir(FIXTURE).unwrap();
    let talker = &config.checkpoint.talker;
    assert_eq!(config.checkpoint.source.tts_model_type, "custom_voice");
    assert_eq!(config.checkpoint.source.tts_model_size, "0b6");
    assert_eq!(talker.num_hidden_layers, 28);
    assert_eq!(talker.hidden_size, 1024);
    assert_eq!(talker.intermediate_size, 3072);
    assert_eq!(talker.num_attention_heads, 16);
    assert_eq!(talker.num_key_value_heads, 8);
    assert_eq!(talker.head_dim, 128);
    assert_eq!(talker.vocab_size, 3072);
    assert_eq!(talker.num_code_groups, 16);
    assert_eq!(talker.text_vocab_size, 151936);
    assert_eq!(talker.text_hidden_size, 2048);
    assert_eq!(
        talker.rope_scaling.as_ref().unwrap().mrope_section,
        [24, 20, 20]
    );
    assert_eq!(talker.speaker_ids.len(), 9);
    assert_eq!(talker.speaker_ids["serena"], 3066);
    assert_eq!(talker.speaker_dialects["eric"], "sichuan_dialect");
    assert_eq!(talker.language_ids.len(), 12);
    assert!(config.checkpoint.generation.talker.do_sample);
    assert_eq!(config.checkpoint.generation.talker.temperature, 0.9);
    assert_eq!(config.checkpoint.generation.talker.top_k, 50);
    assert_eq!(config.checkpoint.generation.talker.max_new_tokens, 8192);
    assert_eq!(config.checkpoint.generation.predictor.temperature, 0.9);
    assert_eq!(
        config.checkpoint.speech_tokenizer.decoder.num_hidden_layers,
        8
    );
    assert_eq!(config.checkpoint.speech_tokenizer.decoder.hidden_size, 512);
    assert_eq!(
        config.checkpoint.speech_tokenizer.decoder.num_quantizers,
        16
    );
    assert_eq!(config.checkpoint.speech_tokenizer.encoder.frame_rate, 12.5);
    assert_eq!(
        config.checkpoint.speech_tokenizer.encoder.num_quantizers,
        32
    );
    assert!(config.checkpoint.speaker_encoder.is_none());
    assert_eq!(config.architecture.speaker_encoder.mel_dim, 128);
    assert_eq!(
        config.architecture.speaker_encoder.channels,
        [512, 512, 512, 512, 1536]
    );
    assert_eq!(config.architecture.speaker_encoder.mel.n_fft, 1024);
    assert_eq!(config.architecture.generation.min_new_tokens, 2);
    assert_eq!(config.architecture.generation.suppress_last_tokens, 1024);
}

#[test]
fn unsupported_sampling_value_reports_file_key_and_value() {
    let directory = fixture_copy();
    let generation_path = directory.join("generation_config.json");
    let source = fs::read_to_string(&generation_path).unwrap();
    fs::write(&generation_path, source.replace("1.0", "1.1")).unwrap();
    let error = Qwen3TtsConfig::from_checkpoint_dir(&directory).unwrap_err();
    match error {
        ConfigError::Unsupported {
            file, key, value, ..
        } => {
            assert_eq!(file, "generation_config.json");
            assert_eq!(key, "top_p");
            assert_eq!(value, "1.1");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn unknown_checkpoint_metadata_is_ignored() {
    let directory = fixture_copy();
    let path = directory.join("config.json");
    let source = fs::read_to_string(&path).unwrap();
    let updated = source.replacen("{", "{\n  \"future_metadata\": {\"ignored\": true},", 1);
    fs::write(&path, updated).unwrap();
    CheckpointConfig::from_checkpoint_dir(&directory).unwrap();
    fs::remove_dir_all(directory).unwrap();
}
