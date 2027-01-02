//! Host tests for the Qwen3-TTS architecture registration: loading a
//! checkpoint through the executor registry, the per-stream cache slots and
//! their reset, and the warm-up shapes the record's positional capacity
//! serves.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use burn::tensor::{Device, Tensor, TensorData};
use colcheia_executor::{
    Architecture, ArchitectureId, ArchitectureRegistry, CheckpointLoader, CheckpointResolveError,
    CheckpointSource, EngineStartup, ExecutorError, Revision, WarmupShape,
};
use colcheia_qwen3_tts::architecture::{Qwen3TtsArchitecture, Qwen3TtsArchitectureError};
use colcheia_qwen3_tts::config::Qwen3TtsConfig;
use serde_json::{json, Value};

mod fixture;

/// The crate's compact configuration fixture: the text vocabulary is small,
/// the positional capacity is 64 and the text tokenizer's tables are here.
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/text-tokenizer");

static SEQUENCE: AtomicUsize = AtomicUsize::new(0);

/// A small checkpoint directory the tests load: the compact record shrunk to
/// two talker layers of width 8, with the record's own tensor inventory
/// written as zero-filled weights.
struct TinyCheckpoint {
    root: PathBuf,
}

impl TinyCheckpoint {
    fn create() -> Self {
        let root = std::env::temp_dir().join(format!(
            "colcheia-qwen3-tts-architecture-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("speech_tokenizer")).expect("create the checkpoint directory");

        for name in [
            "generation_config.json",
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
        ] {
            fs::copy(Path::new(FIXTURES).join(name), root.join(name))
                .unwrap_or_else(|error| panic!("copy the fixture {name}: {error}"));
        }
        fs::copy(
            Path::new(FIXTURES).join("speech_tokenizer/config.json"),
            root.join("speech_tokenizer/config.json"),
        )
        .expect("copy the tokenizer configuration fixture");

        let mut document: Value = serde_json::from_str(
            &fs::read_to_string(Path::new(FIXTURES).join("config.json"))
                .expect("read the configuration fixture"),
        )
        .expect("parse the configuration fixture");
        shrink_dims(&mut document);
        fs::write(
            root.join("config.json"),
            serde_json::to_vec(&document).expect("serialize"),
        )
        .expect("write the shrunken configuration");

        let checkpoint = Self { root };
        let record = Qwen3TtsConfig::from_checkpoint_dir(&checkpoint.root)
            .expect("the shrunken record validates");
        let (talker, tokenizer) = fixture::derived(&record);
        fixture::write_header(&checkpoint.root.join("model.safetensors"), &talker);
        fixture::write_header(
            &checkpoint.root.join("speech_tokenizer/model.safetensors"),
            &tokenizer,
        );
        checkpoint
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn source(&self) -> CheckpointSource {
        CheckpointSource::Local {
            path: self.root.clone(),
        }
    }
}

impl Drop for TinyCheckpoint {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Shrink the record's hidden dimensions to a two-layer talker of width 8
/// while keeping its vocabularies and token ids, so a host load is cheap.
fn shrink_dims(document: &mut Value) {
    let talker = document
        .get_mut("talker_config")
        .expect("the configuration carries the talker section");
    let fields = [
        ("hidden_size", json!(8)),
        ("intermediate_size", json!(16)),
        ("num_hidden_layers", json!(2)),
        ("num_attention_heads", json!(2)),
        ("num_key_value_heads", json!(1)),
        ("head_dim", json!(8)),
        ("text_hidden_size", json!(8)),
    ];
    for (field, value) in fields {
        talker[field] = value;
    }
    talker["rope_scaling"]["mrope_section"] = json!([2, 1, 1]);

    let predictor = talker
        .get_mut("code_predictor_config")
        .expect("the talker section carries the code predictor");
    let predictor_fields = [
        ("hidden_size", json!(8)),
        ("intermediate_size", json!(16)),
        ("num_hidden_layers", json!(1)),
        ("num_attention_heads", json!(2)),
        ("num_key_value_heads", json!(1)),
        ("head_dim", json!(8)),
        ("max_position_embeddings", json!(64)),
    ];
    for (field, value) in predictor_fields {
        predictor[field] = value;
    }
    predictor["layer_types"] = json!(["full_attention"]);
}

fn flex() -> Device {
    Device::flex()
}

#[test]
fn architecture_id_pins_the_registered_name() {
    assert_eq!(
        Qwen3TtsArchitecture::architecture_id(),
        ArchitectureId::new("qwen3-tts")
    );
    assert_eq!(
        Qwen3TtsArchitecture::new(flex()).id(),
        ArchitectureId::new("qwen3-tts")
    );
}

#[test]
fn checkpoint_files_are_the_checkpoint_file_set_in_read_order() {
    assert_eq!(
        Qwen3TtsArchitecture::new(flex()).checkpoint_files(),
        &[
            "config.json",
            "generation_config.json",
            "speech_tokenizer/config.json",
            "model.safetensors",
            "speech_tokenizer/model.safetensors",
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
        ]
    );
}

#[test]
fn loading_a_checkpoint_through_the_registry_yields_the_talker_with_its_cache_slot() {
    let checkpoint = TinyCheckpoint::create();
    let id = Qwen3TtsArchitecture::architecture_id();
    let mut registry = ArchitectureRegistry::new();
    registry
        .register(Qwen3TtsArchitecture::new(flex()))
        .expect("register the architecture");
    registry
        .load(&id, &checkpoint.source())
        .expect("load the checkpoint through the registry");
    registry
        .allocate_cache::<Qwen3TtsArchitecture>(&id)
        .expect("allocate the cache slot");

    let engine = registry
        .engine::<Qwen3TtsArchitecture>(&id)
        .expect("the loaded engine");
    assert_eq!(engine.talker.hidden_size, 8);
    assert_eq!(engine.talker.model.layers.len(), 2);
    assert_eq!(
        engine
            .checkpoint
            .config()
            .checkpoint
            .talker
            .max_position_embeddings,
        64
    );

    let cache = registry
        .cache::<Qwen3TtsArchitecture>(&id)
        .expect("the allocated slot");
    assert_eq!(cache.batch(), 1);
    assert_eq!(cache.capacity(), 64);
    assert_eq!(cache.len(), 0);
}

#[test]
fn the_engine_startup_starts_the_talker_through_the_loader_registry() {
    let checkpoint = TinyCheckpoint::create();
    let id = Qwen3TtsArchitecture::architecture_id();
    let mut startup = EngineStartup::new().expect("the environment resolves a model home");
    startup
        .register(Qwen3TtsArchitecture::new(flex()))
        .expect("register the architecture");
    {
        let engine = startup
            .start::<Qwen3TtsArchitecture>(&id, &checkpoint.source())
            .expect("start the talker engine");
        assert_eq!(engine.talker.hidden_size, 8);
        assert_eq!(engine.talker.model.layers.len(), 2);
    }
    let cache = startup
        .cache::<Qwen3TtsArchitecture>(&id)
        .expect("the allocated cache slot");
    assert_eq!(cache.capacity(), 64);
    assert_eq!(cache.len(), 0);
}

#[test]
fn two_streams_allocate_distinct_slots_and_a_reset_restores_the_initial_state() {
    let checkpoint = TinyCheckpoint::create();
    let architecture = Qwen3TtsArchitecture::new(flex());
    let engine = architecture
        .load(&checkpoint.source())
        .expect("load the checkpoint");
    let device = flex();

    let mut first = architecture
        .allocate_cache(&engine)
        .expect("allocate the first slot");
    let mut second = architecture
        .allocate_cache(&engine)
        .expect("allocate the second slot");

    let written = |value: f32| -> Tensor<4> {
        Tensor::from_data(TensorData::new(vec![value; 8], [1, 1, 1, 8]), &device)
    };

    // A write into the first slot leaves the second one at its initial state.
    let keys = first
        .write_self(0, written(1.0), written(-1.0))
        .expect("write the first slot")
        .key;
    let bucket = first
        .bucket_end(first.len() + 1)
        .expect("the written position fits the cache");
    assert_eq!(
        keys.to_data()
            .try_to_vec::<f32>()
            .expect("read the key back"),
        [vec![1.0; 8], vec![0.0; (bucket - 1) * 8]].concat()
    );
    first.advance().expect("advance the first slot");
    assert_eq!(first.len(), 1);
    assert_eq!(second.len(), 0, "the other slot is untouched");

    // The reset returns the written slot to its initial state: the slot's
    // unfilled positions read back as zero.
    architecture
        .reset_cache(&mut first)
        .expect("reset the first slot");
    assert_eq!(first.len(), 0);
    first.advance().expect("advance the reset slot");
    let keys = first
        .write_self(0, written(2.0), written(-2.0))
        .expect("write after the reset")
        .key;
    let bucket = first
        .bucket_end(first.len() + 1)
        .expect("the written position fits the cache");
    let read_back = keys
        .to_data()
        .try_to_vec::<f32>()
        .expect("read the keys back");
    assert_eq!(
        read_back,
        [vec![0.0; 8], vec![2.0; 8], vec![0.0; (bucket - 2) * 8]].concat(),
        "the slot reads back zero at the position the reset cleared and the new write above it"
    );

    // The second slot still reads back its own initial state.
    let keys = second
        .write_self(0, written(3.0), written(-3.0))
        .expect("write the second slot")
        .key;
    let bucket = second
        .bucket_end(second.len() + 1)
        .expect("the written position fits the cache");
    assert_eq!(
        keys.to_data()
            .try_to_vec::<f32>()
            .expect("read the key back"),
        [vec![3.0; 8], vec![0.0; (bucket - 1) * 8]].concat()
    );
}

#[test]
fn warmup_shapes_are_the_position_buckets_of_the_record() {
    let checkpoint = TinyCheckpoint::create();
    let record =
        Qwen3TtsConfig::from_checkpoint_dir(checkpoint.path()).expect("read the shrunken record");
    assert_eq!(
        Qwen3TtsArchitecture::served_shapes(&record),
        vec![
            WarmupShape::new("talker:16"),
            WarmupShape::new("talker:32"),
            WarmupShape::new("talker:64"),
        ]
    );

    // The full-capacity record derives the same buckets below its capacity,
    // then the capacity itself.
    let full = Qwen3TtsConfig::from_checkpoint_dir(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/custom-voice-0.6b"
    ))
    .expect("read the full record");
    assert_eq!(
        Qwen3TtsArchitecture::served_shapes(&full),
        vec![
            WarmupShape::new("talker:16"),
            WarmupShape::new("talker:32"),
            WarmupShape::new("talker:64"),
            WarmupShape::new("talker:128"),
            WarmupShape::new("talker:256"),
            WarmupShape::new("talker:32768"),
        ]
    );
}

#[test]
fn warmup_runs_every_served_bucket_and_leaves_the_slot_reset() {
    let checkpoint = TinyCheckpoint::create();
    let architecture = Qwen3TtsArchitecture::new(flex());
    let mut engine = architecture
        .load(&checkpoint.source())
        .expect("load the checkpoint");
    let mut slot = architecture
        .allocate_cache(&engine)
        .expect("allocate the cache slot");

    let shapes = architecture
        .warmup_shapes(&engine)
        .expect("enumerate the served shapes");
    for shape in &shapes {
        architecture
            .warmup(&mut engine, &mut slot, shape)
            .unwrap_or_else(|error| panic!("warm {}: {error}", shape.as_str()));
        assert_eq!(slot.len(), 0, "the bucket leaves the slot reset");
    }

    let refused = architecture
        .warmup(&mut engine, &mut slot, &WarmupShape::new("talker:17"))
        .expect_err("a shape the record does not serve is refused");
    assert!(matches!(
        refused,
        Qwen3TtsArchitectureError::UnknownWarmupShape { .. }
    ));
    assert!(refused.to_string().contains("talker:17"));
}

/// A checkpoint loader that records the file list the resolution hands it
/// and settles a remote source onto the tiny checkpoint's directory.
struct RecordingLoader {
    directory: PathBuf,
    files: Arc<Mutex<Option<Vec<String>>>>,
}

impl CheckpointLoader for RecordingLoader {
    fn name(&self) -> &str {
        "recording"
    }

    fn settle(
        &self,
        _source: &CheckpointSource,
        files: &[&str],
    ) -> Result<PathBuf, CheckpointResolveError> {
        *self.files.lock().expect("the recording is not poisoned") =
            Some(files.iter().map(|file| (*file).to_string()).collect());
        Ok(self.directory.clone())
    }
}

#[test]
fn a_remote_source_settles_through_the_loader_registry_with_the_architecture_files() {
    let checkpoint = TinyCheckpoint::create();
    let id = Qwen3TtsArchitecture::architecture_id();
    let files = Arc::new(Mutex::new(None));
    let mut startup = EngineStartup::new().expect("the environment resolves a model home");
    startup
        .register_loader(RecordingLoader {
            directory: checkpoint.path().to_path_buf(),
            files: Arc::clone(&files),
        })
        .expect("register the loader");
    startup
        .register(Qwen3TtsArchitecture::new(flex()))
        .expect("register the architecture");
    let source = CheckpointSource::Remote {
        reference: "owner/model".to_owned(),
        revision: Revision::Latest,
    };
    startup
        .start_with_loader::<Qwen3TtsArchitecture>("recording", &id, &source)
        .expect("a remote source settles through the registered loader and loads");

    let handed = files
        .lock()
        .expect("the recording is not poisoned")
        .clone()
        .expect("the loader received the architecture's file list");
    assert_eq!(
        handed,
        vec![
            "config.json",
            "generation_config.json",
            "speech_tokenizer/config.json",
            "model.safetensors",
            "speech_tokenizer/model.safetensors",
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
        ]
    );
}

#[test]
fn an_unknown_architecture_id_is_refused_naming_the_id() {
    let mut registry = ArchitectureRegistry::new();
    registry
        .register(Qwen3TtsArchitecture::new(flex()))
        .expect("register the architecture");
    let checkpoint = TinyCheckpoint::create();

    let error = registry
        .load(&ArchitectureId::new("not-a-model"), &checkpoint.source())
        .expect_err("an unknown architecture id is refused");
    assert!(matches!(error, ExecutorError::UnknownArchitecture { .. }));
    assert!(
        error.to_string().contains("not-a-model"),
        "the refusal names the unknown id: {error}"
    );
}

#[test]
fn a_missing_checkpoint_is_refused_by_a_typed_error_naming_the_architecture() {
    let mut registry = ArchitectureRegistry::new();
    registry
        .register(Qwen3TtsArchitecture::new(flex()))
        .expect("register the architecture");
    let missing = std::env::temp_dir().join(format!(
        "colcheia-qwen3-tts-missing-checkpoint-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&missing);

    let error = registry
        .load(
            &Qwen3TtsArchitecture::architecture_id(),
            &CheckpointSource::Local { path: missing },
        )
        .expect_err("a missing checkpoint is refused");
    assert!(matches!(error, ExecutorError::ArchitectureLoad { .. }));
    assert!(
        error.to_string().contains("qwen3-tts"),
        "the refusal names the architecture: {error}"
    );
    let source =
        std::error::Error::source(&error).expect("the architecture refusal rides as the source");
    assert!(matches!(
        source.downcast_ref::<Qwen3TtsArchitectureError>(),
        Some(Qwen3TtsArchitectureError::Checkpoint { .. })
    ));
}
