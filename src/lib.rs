//! The `colcheia` facade: the crate that names both sides of the engine —
//! the executor and the model crates.
//!
//! It holds the explicit compile-time architecture list: one entry per model
//! crate, mapping the architecture-name constant to the factory that
//! registers and starts its implementation. There is no auto-registration
//! and no dynamic loading; a lookup fails closed on an unknown name, naming
//! the unknown name and the registered set.
//!
//! The crate also re-exports the model glue the serving modules compose, so
//! they name the facade and never a model crate.

#![forbid(unsafe_code)]

extern crate self as colcheia;

pub mod architecture;
pub mod error;
pub mod server;

use burn::tensor::Device;
use colcheia_executor::EngineStartup;

pub use architecture::whisper::{WhisperArchitecture, WhisperEngine, WhisperLoadError};
pub use colcheia_executor::{ArchitectureId, CheckpointSource, ExecutorError};
pub use colcheia_qwen3_tts::architecture::{
    Qwen3TtsArchitecture, Qwen3TtsArchitectureError, Qwen3TtsEngine,
};
pub use colcheia_whisper::{
    long_form_setup, transcribe_long_form, transcribe_long_form_reporting, LongFormPieces,
};
pub use error::FacadeError;

/// The voice-activity detector's weights held in memory: the bytes the
/// server fetched at startup, owned once behind an `Arc` so every clone of
/// the serving arguments shares one buffer.
#[derive(Clone)]
pub struct DetectorWeights(std::sync::Arc<[u8]>);

impl DetectorWeights {
    /// The weights bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl From<Vec<u8>> for DetectorWeights {
    fn from(bytes: Vec<u8>) -> Self {
        Self(bytes.into())
    }
}

impl std::fmt::Debug for DetectorWeights {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DetectorWeights")
            .field("bytes", &self.0.len())
            .finish()
    }
}

/// The settled serving arguments an architecture's factory builds from.
#[derive(Debug, Clone)]
pub struct ServeArguments {
    /// The device the engine settles before any piece is read.
    pub device: Device,
    /// The voice-activity detector's weights, fetched at startup.
    pub detector_weights: DetectorWeights,
}

/// One entry of the compile-time architecture list: the model crate's
/// architecture-name constant and the factory that registers and starts its
/// implementation on an engine startup.
#[derive(Debug)]
pub struct ArchitectureSpec {
    /// The architecture-name constant of the model crate that owns it.
    pub name: &'static str,
    /// Register and start the entry's implementation on `startup`, loading
    /// its engine from `source`.
    start: fn(&mut EngineStartup, &ServeArguments, &CheckpointSource) -> Result<(), ExecutorError>,
}

impl ArchitectureSpec {
    /// Register and start this entry's implementation on `startup`, loading
    /// its engine from `source`.
    ///
    /// # Errors
    ///
    /// As [`EngineStartup::register`] and [`EngineStartup::start`].
    pub fn start(
        &self,
        startup: &mut EngineStartup,
        arguments: &ServeArguments,
        source: &CheckpointSource,
    ) -> Result<(), ExecutorError> {
        (self.start)(startup, arguments, source)
    }
}

/// The explicit compile-time architecture list: one entry per model crate,
/// each cited by its model crate's name constant.
pub static ARCHITECTURES: &[ArchitectureSpec] = &[
    ArchitectureSpec {
        name: colcheia_whisper::ARCHITECTURE_ID,
        start: start_whisper,
    },
    ArchitectureSpec {
        name: colcheia_qwen3_tts::ARCHITECTURE_ID,
        start: start_qwen3_tts,
    },
];

/// Register whisper, load its engine from `source` and resolve it typed.
fn start_whisper(
    startup: &mut EngineStartup,
    arguments: &ServeArguments,
    source: &CheckpointSource,
) -> Result<(), ExecutorError> {
    let id = WhisperArchitecture::architecture_id();
    startup.register(WhisperArchitecture::new(
        arguments.device.clone(),
        arguments.detector_weights.clone(),
    ))?;
    startup.start::<WhisperArchitecture>(&id, source)?;
    Ok(())
}

/// Register Qwen3-TTS, load its engine from `source` and resolve it typed.
fn start_qwen3_tts(
    startup: &mut EngineStartup,
    arguments: &ServeArguments,
    source: &CheckpointSource,
) -> Result<(), ExecutorError> {
    let id = Qwen3TtsArchitecture::architecture_id();
    startup.register(Qwen3TtsArchitecture::new(arguments.device.clone()))?;
    startup.start::<Qwen3TtsArchitecture>(&id, source)?;
    Ok(())
}

/// The registered architecture names, in list order.
fn registered_names() -> Vec<&'static str> {
    ARCHITECTURES.iter().map(|entry| entry.name).collect()
}

/// Look up the architecture registered under `name` in the compile-time list.
///
/// # Errors
///
/// Returns [`FacadeError::UnknownArchitecture`] when `name` carries no entry;
/// the refusal names the unknown name and the registered set.
pub fn architecture(name: &str) -> Result<&'static ArchitectureSpec, FacadeError> {
    ARCHITECTURES
        .iter()
        .find(|entry| entry.name == name)
        .ok_or_else(|| FacadeError::UnknownArchitecture {
            name: name.to_owned(),
            registered: registered_names().join(", "),
        })
}

/// Start the served engine: register the compile-time list's architecture,
/// load its engine from `source` and resolve its identifier — before any
/// listener binds.
///
/// # Errors
///
/// Returns [`ExecutorError`] when the architecture refuses registration or
/// the load.
///
/// # Panics
///
/// Panics when the compile-time list registers no architecture; a build that
/// ships an empty list cannot serve anything.
pub fn start_engine(
    arguments: &ServeArguments,
    source: &CheckpointSource,
) -> Result<(EngineStartup, ArchitectureId), ExecutorError> {
    let spec = ARCHITECTURES
        .first()
        .expect("the compile-time architecture list registers at least one architecture");
    let mut startup = EngineStartup::new()?;
    spec.start(&mut startup, arguments, source)?;
    Ok((startup, ArchitectureId::new(spec.name)))
}

#[cfg(test)]
mod tests {
    use super::architecture;

    #[test]
    fn the_registered_architecture_name_resolves_to_its_entry() {
        architecture(colcheia_whisper::ARCHITECTURE_ID).expect("the registered name resolves");
    }

    #[test]
    fn the_talker_architecture_name_resolves_to_its_entry() {
        let spec = architecture(colcheia_qwen3_tts::ARCHITECTURE_ID)
            .expect("the registered talker name resolves");
        assert_eq!(spec.name, "qwen3-tts");
    }

    #[test]
    fn an_unknown_architecture_name_fails_closed_naming_the_registered_set() {
        let error = architecture("not-a-model").expect_err("an unknown name is refused");
        assert!(
            error.to_string().contains("not-a-model"),
            "the refusal names the unknown name: {error}"
        );
        assert!(
            error
                .to_string()
                .contains(colcheia_whisper::ARCHITECTURE_ID),
            "the refusal names the registered set: {error}"
        );
        assert!(
            error
                .to_string()
                .contains(colcheia_qwen3_tts::ARCHITECTURE_ID),
            "the refusal names the registered set: {error}"
        );
    }
}
