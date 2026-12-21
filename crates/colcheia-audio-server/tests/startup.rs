//! Host tests for starting the served Whisper architecture through the
//! executor registry on the committed fixture checkpoint tree, without any
//! network.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use burn::tensor::Device;
use colcheia_audio_server::architecture::{WhisperArchitecture, WhisperLoadError};
use colcheia_executor::{
    Architecture, ArchitectureRegistry, CheckpointSource, EngineStartup, ExecutorError, Revision,
};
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
    let mut startup = EngineStartup::new();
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
