//! The `colcheia` facade crate: the one crate that names both sides of the
//! engine — the executor and the model crates.
//!
//! It holds the explicit compile-time architecture list: one entry per model
//! crate, mapping the architecture-name constant to the factory that
//! registers and starts its implementation. There is no auto-registration
//! and no dynamic loading; a lookup fails closed on an unknown name, naming
//! the unknown name and the registered set.
//!
//! The crate also re-exports the model glue the serving surface composes, so
//! the serving crate names the facade and never a model crate.

#![forbid(unsafe_code)]

pub mod architecture;

use std::path::PathBuf;

use burn::tensor::Device;
use colcheia_executor::EngineStartup;

pub use architecture::{WhisperArchitecture, WhisperEngine, WhisperLoadError};
pub use colcheia_executor::{ArchitectureId, CheckpointSource, ExecutorError};
pub use colcheia_whisper::{transcribe_long_form, LongFormPieces};

/// The settled serving arguments an architecture's factory builds from.
#[derive(Debug, Clone)]
pub struct ServeArguments {
    /// The device the engine settles before any piece is read.
    pub device: Device,
    /// The voice-activity detector's weights, resolved beside the checkpoint.
    pub detector_weights: PathBuf,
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
pub static ARCHITECTURES: &[ArchitectureSpec] = &[ArchitectureSpec {
    name: colcheia_whisper::ARCHITECTURE_ID,
    start: start_whisper,
}];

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

/// A looked-up architecture name carried no entry in the compile-time list.
#[derive(Debug, thiserror::Error)]
#[error("unknown architecture `{name}`; registered architectures: {registered}")]
pub struct UnknownArchitecture {
    /// The name that was looked up.
    pub name: String,
    /// The registered set, rendered for the refusal.
    pub registered: String,
}

/// The registered architecture names, in list order.
fn registered_names() -> Vec<&'static str> {
    ARCHITECTURES.iter().map(|entry| entry.name).collect()
}

/// Look up the architecture registered under `name` in the compile-time list.
///
/// # Errors
///
/// Returns [`UnknownArchitecture`] when `name` carries no entry; the refusal
/// names the unknown name and the registered set.
pub fn architecture(name: &str) -> Result<&'static ArchitectureSpec, UnknownArchitecture> {
    ARCHITECTURES
        .iter()
        .find(|entry| entry.name == name)
        .ok_or_else(|| UnknownArchitecture {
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
    let mut startup = EngineStartup::new();
    spec.start(&mut startup, arguments, source)?;
    Ok((startup, ArchitectureId::new(spec.name)))
}

#[cfg(test)]
mod tests {
    use super::{architecture, WhisperArchitecture, ARCHITECTURES};
    use crate::ArchitectureId;

    #[test]
    fn the_registered_architecture_name_resolves_to_its_entry() {
        let spec =
            architecture(colcheia_whisper::ARCHITECTURE_ID).expect("the registered name resolves");
        assert_eq!(spec.name, colcheia_whisper::ARCHITECTURE_ID);
    }

    #[test]
    fn the_list_entry_registers_under_the_architecture_it_starts() {
        for entry in ARCHITECTURES {
            assert_eq!(
                ArchitectureId::new(entry.name),
                WhisperArchitecture::architecture_id(),
                "the list entry and the implementation register under one identifier"
            );
        }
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
    }
}
