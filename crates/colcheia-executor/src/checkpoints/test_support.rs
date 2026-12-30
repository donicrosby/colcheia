//! Test support: resolve a checkpoint directory through the same inputs and
//! the same loader-registry settle as the serving binary.
//!
//! The serving binary maps its model inputs — the `MODEL` variable (or
//! `--model` flag), `ENGINE` and `REVISION` — to a typed
//! [`CheckpointSource`] and settles a remote source through the
//! [`LoaderRegistry`]; the mapping this module mirrors is the binary's
//! `Config::model_inputs`. Tests and tools resolve their checkpoint here, so
//! a laid model home tree is served with zero requests and no test grows an
//! input of its own.

use std::path::{Path, PathBuf};

use thiserror::Error;

use super::detector_weights::HubFileFetch;
use super::registry::LoaderRegistry;
use crate::checkpoint::{CheckpointSource, Revision};
use crate::error::{CheckpointResolveError, ExecutorError};

/// The variable carrying the model input: a remote reference (`org/name`) or
/// a local directory. The serving binary's `MODEL_VAR`, mirrored.
pub const MODEL_VAR: &str = "MODEL";
/// The variable carrying the engine type, required with a local directory.
/// The serving binary's `ENGINE_VAR`, mirrored.
pub const ENGINE_VAR: &str = "ENGINE";
/// The variable carrying the optional revision pin. The serving binary's
/// `REVISION_VAR`, mirrored.
pub const REVISION_VAR: &str = "REVISION";

/// A checkpoint the test support could not resolve.
#[derive(Debug, Error)]
pub enum TestCheckpointError {
    /// No model input was given at all.
    #[error("no model input: set {MODEL_VAR} or pass --model")]
    MissingModel,
    /// The model input names a local directory but no engine type names the
    /// engine that reads it.
    #[error("a local model directory needs an engine type: set {ENGINE_VAR} or pass --engine")]
    MissingEngine,
    /// The model input is neither an existing directory nor a plain
    /// `org/name` reference.
    #[error(
        "the model input {value:?} is neither an existing directory nor a plain `org/name` reference"
    )]
    UnparseableReference { value: String },
    /// The revision pin is neither a full commit sha nor a tag name.
    #[error("the revision pin {value:?} is neither a full commit sha nor a tag name")]
    InvalidRevision { value: String },
    /// A revision pin was carried against a local directory.
    #[error("a local model directory takes no revision pin")]
    RevisionWithLocalDirectory,
    /// The loader registry refused to construct or carry the selection.
    #[error(transparent)]
    Registry(ExecutorError),
    /// Settling the source refused, naming the source, the revision and the
    /// home.
    #[error(transparent)]
    Settle(CheckpointResolveError),
}

/// Resolve the model input carried by the `MODEL`, `ENGINE` and `REVISION`
/// environment variables.
///
/// Returns `Ok(None)` when `MODEL` is unset, so a test whose checkpoint is
/// absent skips instead of failing. A set-but-malformed input is an error
/// that names the failing input.
pub fn checkpoint_directory_from_env() -> Result<Option<PathBuf>, TestCheckpointError> {
    let Some(model) = std::env::var_os(MODEL_VAR) else {
        return Ok(None);
    };
    let model = model.to_string_lossy().into_owned();
    let engine = std::env::var(ENGINE_VAR)
        .ok()
        .filter(|value| !value.is_empty());
    let revision = std::env::var(REVISION_VAR)
        .ok()
        .filter(|value| !value.is_empty());
    Ok(Some(checkpoint_directory_from(
        Some(model),
        engine,
        revision,
    )?))
}

/// Resolve a model input — a remote hub reference or a local checkpoint
/// directory — to the local directory the serving binary would settle it
/// to: a local directory settles to itself, a remote reference settles
/// through the loader registry.
///
/// # Errors
///
/// As [`TestCheckpointError`]: the input-mapping refusals the serving binary
/// raises before any device opens, then the registry's own refusals.
pub fn checkpoint_directory_from(
    model: Option<String>,
    engine: Option<String>,
    revision: Option<String>,
) -> Result<PathBuf, TestCheckpointError> {
    let Some(model) = model.filter(|value| !value.is_empty()) else {
        return Err(TestCheckpointError::MissingModel);
    };
    let source = source_from_inputs(&model, engine.as_deref(), revision.as_deref())?;
    match &source {
        CheckpointSource::Local { path } => Ok(path.clone()),
        CheckpointSource::Remote { .. } => {
            let registry = LoaderRegistry::new().map_err(TestCheckpointError::Registry)?;
            let selected = registry
                .select(engine.as_deref())
                .map_err(TestCheckpointError::Registry)?;
            selected
                .settle(&source, &[])
                .map_err(TestCheckpointError::Settle)
        }
    }
}

/// Map the model inputs to a typed checkpoint source, mirroring the serving
/// binary's `Config::model_inputs`: a local directory to `Local { path }`
/// (requiring an engine, refusing a pin), a remote reference to
/// `Remote { reference, revision }` with the pin carried exactly as given.
fn source_from_inputs(
    model: &str,
    engine: Option<&str>,
    revision: Option<&str>,
) -> Result<CheckpointSource, TestCheckpointError> {
    if Path::new(model).is_dir() {
        if engine.is_none() {
            return Err(TestCheckpointError::MissingEngine);
        }
        if revision.is_some() {
            return Err(TestCheckpointError::RevisionWithLocalDirectory);
        }
        return Ok(CheckpointSource::Local {
            path: PathBuf::from(model),
        });
    }
    let reference = remote_reference(model)?;
    let revision = match revision {
        None => Revision::Latest,
        Some(pin) => Revision::Pinned(valid_pin(pin)?),
    };
    Ok(CheckpointSource::Remote {
        reference,
        revision,
    })
}

/// The serving binary's reference rule, mirrored: exactly two plain
/// components, `org/name`.
fn remote_reference(input: &str) -> Result<String, TestCheckpointError> {
    let mut segments = input.split('/');
    match (segments.next(), segments.next(), segments.next()) {
        (Some(owner), Some(name), None)
            if is_plain_component(owner) && is_plain_component(name) =>
        {
            Ok(input.to_string())
        }
        _ => Err(TestCheckpointError::UnparseableReference {
            value: input.to_string(),
        }),
    }
}

/// The hub loader's plain-component rule, mirrored from the serving binary's
/// configuration so a malformed reference is refused before any request.
fn is_plain_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && !component.starts_with('-')
        && !component.contains('\\')
        && !component.bytes().any(|byte| byte.is_ascii_control())
}

/// The serving binary's pin rule, mirrored: a full commit sha or a tag name,
/// taken exactly as given.
fn valid_pin(pin: &str) -> Result<String, TestCheckpointError> {
    let full_sha = pin.len() == 64 && pin.bytes().all(|byte| byte.is_ascii_hexdigit());
    if full_sha || is_tag_name(pin) {
        return Ok(pin.to_string());
    }
    Err(TestCheckpointError::InvalidRevision {
        value: pin.to_string(),
    })
}

/// The git tag-format subset a pin's tag form must satisfy: git
/// check-ref-format's rules for a name under `refs/tags/`, slashes allowed
/// for hierarchical grouping. Mirrored from the serving binary's
/// configuration.
fn is_tag_name(pin: &str) -> bool {
    !pin.is_empty()
        && pin != "@"
        && !pin.contains("..")
        && !pin.contains("@{")
        && !pin.contains('\\')
        && !pin.starts_with('-')
        && !pin.starts_with('/')
        && !pin.ends_with('/')
        && !pin.ends_with('.')
        && !pin.ends_with(".lock")
        && !pin
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
        && !pin
            .chars()
            .any(|character| matches!(character, '~' | '^' | ':' | '?' | '*' | '['))
        && pin.split('/').all(|component| {
            !component.is_empty() && !component.starts_with('.') && !component.ends_with(".lock")
        })
}

/// A fake hub file fetch for tests: it serves the files it was built with
/// from memory and refuses every other fetch. It never touches the network.
pub struct FakeHubLoader {
    files: Vec<(String, String, Revision, Vec<u8>)>,
    failure: Option<String>,
}

impl FakeHubLoader {
    /// A fake loader serving one file of `reference` at `revision`.
    pub fn serving(
        reference: &str,
        file: &str,
        revision: Revision,
        bytes: impl Into<Vec<u8>>,
    ) -> Self {
        Self {
            files: vec![(
                reference.to_string(),
                file.to_string(),
                revision,
                bytes.into(),
            )],
            failure: None,
        }
    }

    /// A fake loader returning the supplied client error.
    pub fn failing(message: &str) -> Self {
        Self {
            files: Vec::new(),
            failure: Some(message.to_string()),
        }
    }

    /// A fake loader serving no file: every fetch is refused.
    pub fn refusing() -> Self {
        Self {
            files: Vec::new(),
            failure: None,
        }
    }
}

impl HubFileFetch for FakeHubLoader {
    fn fetch_file(
        &self,
        reference: &str,
        file: &str,
        revision: &Revision,
    ) -> Result<Vec<u8>, CheckpointResolveError> {
        if let Some(message) = &self.failure {
            return Err(CheckpointResolveError::FetchFailed {
                reference: reference.to_string(),
                revision: match revision {
                    Revision::Latest => "latest".to_string(),
                    Revision::Pinned(pin) => pin.clone(),
                },
                home: PathBuf::from("fake-model-home"),
                source: Box::new(std::io::Error::other(message.clone())),
            });
        }

        self.files
            .iter()
            .find(|(served_reference, served_file, served_revision, _)| {
                served_reference == reference && served_file == file && served_revision == revision
            })
            .map(|(_, _, _, bytes)| bytes.clone())
            .ok_or_else(|| CheckpointResolveError::UnresolvedRevision {
                reference: reference.to_string(),
                revision: match revision {
                    Revision::Latest => "latest".to_string(),
                    Revision::Pinned(pin) => pin.clone(),
                },
                home: PathBuf::from("fake-model-home"),
            })
    }
}
