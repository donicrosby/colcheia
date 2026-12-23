//! Host tests for starting the served Whisper architecture through the
//! executor registry on the committed fixture checkpoint tree, without any
//! network.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use burn::tensor::Device;
use colcheia::architecture::whisper::{WhisperArchitecture, WhisperLoadError};
use colcheia_executor::{
    Architecture, ArchitectureId, ArchitectureRegistry, CheckpointSource, EngineStartup,
    ExecutorError, Revision, WarmupShape,
};
use colcheia_layers::cache::KVCache;
use colcheia_whisper::{LongFormLoadError, WhisperCheckpointConfig, WhisperPreprocessorConfig};

/// Serializes the fixture loads: the device's default float dtype is
/// process-wide and the first load configures it.
static FIXTURE_LOAD: Mutex<()> = Mutex::new(());

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../colcheia-whisper/tests/fixtures/whisper-large-v3-turbo")
}

fn fixture_architecture(fixture: &Path) -> WhisperArchitecture {
    WhisperArchitecture::new(
        Device::flex(),
        fixture.join("voice-activity-baseline.safetensors"),
    )
}

#[test]
fn the_fixture_configs_parse_and_the_local_load_refuses_with_pieces() {
    let _guard = FIXTURE_LOAD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let fixture = fixture_dir();

    WhisperCheckpointConfig::from_checkpoint_dir(&fixture)
        .expect("the committed checkpoint record parses");
    WhisperPreprocessorConfig::from_checkpoint_dir(&fixture)
        .expect("the committed preprocessor record parses");

    let Err(error) = fixture_architecture(&fixture).load(&CheckpointSource::Local {
        path: fixture.clone(),
    }) else {
        panic!("the fixture commits the two config records and no weights file");
    };

    let WhisperLoadError::Pieces { source } = error else {
        panic!("a missing weights file must refuse as Pieces, not {error:?}");
    };
    assert!(
        matches!(source, LongFormLoadError::Detector(_)),
        "the first weights file the pieces stage reads is the detector's, got {source:?}"
    );
}

#[test]
fn a_remote_source_refuses_without_touching_the_network() {
    let fixture = fixture_dir();
    let Err(error) = fixture_architecture(&fixture).load(&CheckpointSource::Remote {
        reference: "openai/whisper-large-v3-turbo".to_owned(),
        revision: Revision::Latest,
    }) else {
        panic!("no resolver fetches a remote source");
    };

    assert!(matches!(error, WhisperLoadError::RemoteUnresolved));
}

#[test]
fn registering_the_adapter_and_loading_the_fixture_keeps_the_typed_refusal_as_the_source() {
    let _guard = FIXTURE_LOAD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let fixture = fixture_dir();
    let id = WhisperArchitecture::architecture_id();
    let mut registry = ArchitectureRegistry::new();
    registry
        .register(fixture_architecture(&fixture))
        .expect("the adapter registers");

    let error = registry
        .load(&id, &CheckpointSource::Local { path: fixture })
        .expect_err("the fixture has no weights file");

    assert!(matches!(error, ExecutorError::ArchitectureLoad { .. }));
    let source = std::error::Error::source(&error).expect("the typed refusal is preserved");
    let typed = source
        .downcast_ref::<WhisperLoadError>()
        .expect("the source is the architecture's typed refusal");
    assert!(matches!(typed, WhisperLoadError::Pieces { .. }));
}

#[test]
fn the_executor_startup_refuses_a_duplicate_registration_before_any_load() {
    let fixture = fixture_dir();
    let mut startup = EngineStartup::new().expect("the environment resolves a model home");
    startup
        .register(fixture_architecture(&fixture))
        .expect("first registration succeeds");

    let error = startup
        .register(fixture_architecture(&fixture))
        .expect_err("the duplicate identifier is refused");

    let id = WhisperArchitecture::architecture_id();
    assert!(matches!(
        error,
        ExecutorError::DuplicateArchitecture { id: duplicate } if duplicate == id
    ));
}

/// The config-only stand-in the startup test loads: the committed fixture
/// checkpoint's two configuration records exist but no weights file does, so
/// a full engine load is impossible on the host. The stand-in's load reads
/// the checkpoint record and its cache allocation is the served
/// architecture's own slot allocation.
struct ConfigOnlyArchitecture {
    whisper: WhisperArchitecture,
}

struct ConfigOnlyEngine {
    checkpoint: WhisperCheckpointConfig,
}

impl Architecture for ConfigOnlyArchitecture {
    type Engine = ConfigOnlyEngine;
    type Cache = KVCache;
    type Error = WhisperLoadError;

    fn id(&self) -> ArchitectureId {
        ArchitectureId::new("config-only-whisper")
    }

    fn load(&self, source: &CheckpointSource) -> Result<Self::Engine, Self::Error> {
        let CheckpointSource::Local { path } = source else {
            return Err(WhisperLoadError::RemoteUnresolved);
        };
        let checkpoint = WhisperCheckpointConfig::from_checkpoint_dir(path)
            .map_err(|source| WhisperLoadError::CheckpointConfig { source })?;
        Ok(ConfigOnlyEngine { checkpoint })
    }

    fn allocate_cache(&self, engine: &Self::Engine) -> Result<Self::Cache, Self::Error> {
        self.whisper.allocate_slot(&engine.checkpoint)
    }

    fn reset_cache(&self, cache: &mut Self::Cache) -> Result<(), Self::Error> {
        cache
            .reset()
            .map_err(|source| WhisperLoadError::Cache { source })
    }

    fn warmup_shapes(&self, _engine: &Self::Engine) -> Result<Vec<WarmupShape>, Self::Error> {
        Ok(Vec::new())
    }

    fn warmup(
        &self,
        _engine: &mut Self::Engine,
        _cache: &mut Self::Cache,
        _shape: &WarmupShape,
    ) -> Result<std::time::Duration, Self::Error> {
        Ok(std::time::Duration::ZERO)
    }
}

#[test]
fn startup_allocates_the_slot_from_the_checkpoint_config() {
    let _guard = FIXTURE_LOAD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let fixture = fixture_dir();
    let checkpoint = WhisperCheckpointConfig::from_checkpoint_dir(&fixture)
        .expect("the committed checkpoint record parses");
    let expected_capacity = checkpoint.model.max_target_positions as usize;

    let id = ArchitectureId::new("config-only-whisper");
    let mut startup = EngineStartup::new().expect("the environment resolves a model home");
    startup
        .register(ConfigOnlyArchitecture {
            whisper: WhisperArchitecture::new(Device::flex(), PathBuf::new()),
        })
        .expect("the stand-in registers");
    startup
        .start::<ConfigOnlyArchitecture>(&id, &CheckpointSource::Local { path: fixture })
        .expect("the startup loads the checkpoint record and allocates the slot");

    let slot = startup
        .cache::<ConfigOnlyArchitecture>(&id)
        .expect("the startup's slot resolves");
    assert_eq!(slot.batch(), 1, "one window is decoded at a time");
    assert_eq!(
        slot.capacity(),
        expected_capacity,
        "the slot spans the checkpoint's max_target_positions"
    );
    assert_eq!(
        slot.len(),
        0,
        "the startup's slot holds no committed positions"
    );
}
