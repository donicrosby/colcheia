//! The architecture's load configures the device before it reads any piece of
//! the checkpoint.
//!
//! One test per binary: a device's default float dtype is process-wide, so the
//! assertion reads the settings of a device no other test has configured.

use std::path::{Path, PathBuf};

use burn::tensor::{Device, FloatDType};
use colcheia::architecture::whisper::{WhisperArchitecture, WhisperLoadError};
use colcheia::DetectorWeights;
use colcheia_executor::{CheckpointSource, EngineStartup, ExecutorError};

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("crates/colcheia-whisper/tests/fixtures/whisper-large-v3-turbo")
}

#[test]
fn startup_loads_the_fixture_through_the_registry_and_configures_the_device_before_any_piece() {
    let fixture = fixture_dir();
    let device = Device::flex();
    assert_eq!(
        device.settings().float_dtype,
        FloatDType::F32,
        "a fresh device starts at the backend's default dtype"
    );

    let mut startup = EngineStartup::new().expect("the environment resolves a model home");
    let id = WhisperArchitecture::architecture_id();
    startup
        .register(WhisperArchitecture::new(
            device.clone(),
            DetectorWeights::from(Vec::new()),
        ))
        .expect("the architecture registers");
    let error = startup
        .start::<WhisperArchitecture>(&id, &CheckpointSource::Local { path: fixture })
        .err()
        .expect("the fixture carries no weights file");

    assert!(matches!(error, ExecutorError::ArchitectureLoad { .. }));
    let typed = std::error::Error::source(&error)
        .and_then(|source| source.downcast_ref::<WhisperLoadError>())
        .expect("the architecture's typed refusal is the executor error's source");
    assert!(matches!(typed, WhisperLoadError::Pieces { .. }));
    assert_eq!(
        device.settings().float_dtype,
        FloatDType::F16,
        "the load configured the device before it read any piece"
    );
}
