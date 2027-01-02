//! Settled startup: the configuration's model inputs to the served engine,
//! in order — configuration, the typed checkpoint source, the resolve, the
//! device, the detector weights fetch, then the registry's start — before any
//! listener binds.
//!
//! With the `fake-engine` feature the engine is the fake transcription
//! engine: the model inputs, the device, the detector weights and the
//! registry are not consulted.

use burn::tensor::Device;
#[cfg(not(feature = "fake-engine"))]
use colcheia::DetectorWeights;
use colcheia::{ArchitectureSpec, ServeArguments};
#[cfg(not(feature = "fake-engine"))]
use colcheia_executor::{
    fetch_detector_weights, DetectorWeightsOrigin, DetectorWeightsSource, HubCheckpointLoader,
};
use colcheia_executor::{
    ArchitectureId, DetectorWeightsError, DeviceAbsence, EngineStartup, ExecutorError,
};
#[cfg(feature = "fake-engine")]
use colcheia_test_backends::FaultOnMarker;
#[cfg(feature = "fake-engine")]
use std::sync::Arc;

use crate::server::config::{Config, ConfigError, ModelInputs};
#[cfg(feature = "fake-engine")]
use crate::server::Transcriber;

/// Settle the configuration and start the served engine through `registry`:
/// the model inputs map to the executor's typed checkpoint source, the
/// executor's resolve refuses a pin the pin contract does not name, the
/// device opens, the detector weights are fetched, and the registry resolves
/// and starts the engine — before any listener binds.
///
/// # Errors
///
/// Returns [`StartupError`] when the arguments or the configuration refuse,
/// no device is present, the detector weights could not be fetched, the
/// registry refuses the engine input, or the load fails. Every refusal is
/// raised before any request is served.
pub fn start(
    argv: Vec<String>,
    registry: &impl EngineRegistry,
    open_device: &mut dyn FnMut() -> Result<Device, DeviceAbsence>,
) -> Result<Started, StartupError> {
    let config = Config::parse_args(argv).map_err(StartupError::Arguments)?;
    start_with_config(&config, registry, open_device)
}

/// Settle an already-parsed configuration exactly as [`start`] does.
///
/// # Errors
///
/// As [`start`].
pub fn start_with_config(
    config: &Config,
    registry: &impl EngineRegistry,
    open_device: &mut dyn FnMut() -> Result<Device, DeviceAbsence>,
) -> Result<Started, StartupError> {
    config
        .ensure_authenticated_if_exposed()
        .map_err(StartupError::Config)?;
    config.admission_limits().map_err(StartupError::Config)?;
    config.intake_limits().map_err(StartupError::Config)?;

    #[cfg(feature = "fake-engine")]
    let started = {
        let _ = (registry, open_device);
        Started {
            config: config.clone(),
            engine: Arc::new(FaultOnMarker::new()),
        }
    };

    #[cfg(not(feature = "fake-engine"))]
    let started = {
        let inputs = config.model_inputs().map_err(StartupError::Config)?;
        let detector_weights = config
            .detector_weights_source()
            .map_err(StartupError::Config)?;
        let mut startup = EngineStartup::new().map_err(StartupError::Engine)?;
        startup
            .resolve_checkpoint(&inputs.source)
            .map_err(StartupError::Engine)?;
        let device = open_device().map_err(StartupError::Device)?;
        let resolution = DetectorWeightsResolution::of(&detector_weights);
        let cache_dir = detector_weights_cache_dir()?;
        let outcome = fetch_detector_weights(&detector_weights, &cache_dir).map_err(|source| {
            StartupError::DetectorWeights {
                resolution: resolution.clone(),
                source: Box::new(source),
            }
        })?;
        resolution.emit(outcome.origin);
        let arguments = ServeArguments {
            device: device.clone(),
            detector_weights: DetectorWeights::from(outcome.bytes),
        };
        let id = registry.start(&mut startup, &arguments, &inputs)?;
        Started {
            config: config.clone(),
            startup,
            id,
            device,
        }
    };

    // The startup log names the engine that was constructed.
    #[cfg(feature = "fake-engine")]
    let engine_name = "fake";
    #[cfg(not(feature = "fake-engine"))]
    let engine_name = started.id.as_str();
    tracing::info!(
        target: module_path!(),
        engine = %engine_name,
        "the transcription engine is constructed",
    );

    Ok(started)
}

/// The started engine and the configuration and device that settled it.
#[cfg(not(feature = "fake-engine"))]
pub struct Started {
    pub config: Config,
    pub startup: EngineStartup,
    pub id: ArchitectureId,
    pub device: Device,
}

#[cfg(not(feature = "fake-engine"))]
impl std::fmt::Debug for Started {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Started")
            .field("config", &self.config)
            .field("id", &self.id)
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

/// The started fake engine and the configuration that settled it.
#[cfg(feature = "fake-engine")]
pub struct Started {
    pub config: Config,
    pub engine: Arc<dyn Transcriber>,
}

#[cfg(feature = "fake-engine")]
impl std::fmt::Debug for Started {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Started")
            .field("config", &self.config)
            .field("engine", &"fake")
            .finish_non_exhaustive()
    }
}

/// The detector weights resolution the startup line names: the source kind,
/// the host a remote source reads from (git and release), the repository
/// and the revision.
///
/// Every field is the typed source's own: a local path is named `local` and
/// no path text enters the record, and a git URL's userinfo part never
/// enters any of them.
#[derive(Debug, Clone)]
pub struct DetectorWeightsResolution {
    kind: &'static str,
    host: Option<String>,
    repository: Option<String>,
    revision: Option<String>,
}

impl DetectorWeightsResolution {
    /// Name the resolution of `source`.
    #[cfg(not(feature = "fake-engine"))]
    fn of(source: &DetectorWeightsSource) -> Self {
        Self {
            kind: source.kind(),
            host: source.host(),
            repository: source.repository(),
            revision: source.revision(),
        }
    }

    /// Emit the resolution as the startup line's structured event; a copy
    /// served from the cache file carries `cached: true`, the line's only
    /// difference from a fresh fetch.
    #[cfg(not(feature = "fake-engine"))]
    fn emit(&self, origin: DetectorWeightsOrigin) {
        tracing::info!(
            target: module_path!(),
            kind = self.kind,
            host = self.host.as_deref(),
            repository = self.repository.as_deref(),
            revision = self.revision.as_deref(),
            cached = matches!(origin, DetectorWeightsOrigin::Cached),
        );
    }
}

impl std::fmt::Display for DetectorWeightsResolution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the {} source", self.kind)?;
        if let Some(host) = &self.host {
            write!(f, " {host}")?;
        }
        if let Some(repository) = &self.repository {
            write!(f, " {repository}")?;
        }
        if let Some(revision) = &self.revision {
            write!(f, " at revision {revision}")?;
        }
        Ok(())
    }
}

/// The detector-weights cache: a `detector-weights` directory in the shared
/// model home, beside the resolved checkpoints.
#[cfg(not(feature = "fake-engine"))]
fn detector_weights_cache_dir() -> Result<std::path::PathBuf, ExecutorError> {
    let loader = HubCheckpointLoader::from_env()
        .map_err(|source| ExecutorError::CheckpointResolve { source })?;
    Ok(loader.home().join("detector-weights"))
}

/// The engine registry the startup resolves the served architecture through.
/// The engine input names the architecture; when no engine is named — a
/// remote reference's own resolution — the registry decides.
pub trait EngineRegistry {
    /// Resolve the engine input against the registry and start the selected
    /// architecture on `startup`, loading from `inputs`' checkpoint source.
    ///
    /// # Errors
    ///
    /// Returns [`StartupError::Registry`] when the engine input names no
    /// registered architecture, or [`StartupError::Engine`] when the load
    /// refuses.
    fn start(
        &self,
        startup: &mut EngineStartup,
        arguments: &ServeArguments,
        inputs: &ModelInputs,
    ) -> Result<ArchitectureId, StartupError>;
}

/// The registry backed by the facade's compile-time architecture list: the
/// engine input names an entry; with no engine input the list's declared
/// entry serves — the registry's own resolution of the source until a
/// checkpoint's configuration can name its engine.
pub struct FacadeRegistry;

impl EngineRegistry for FacadeRegistry {
    fn start(
        &self,
        startup: &mut EngineStartup,
        arguments: &ServeArguments,
        inputs: &ModelInputs,
    ) -> Result<ArchitectureId, StartupError> {
        let spec: &'static ArchitectureSpec = match inputs.engine.as_deref() {
            Some(name) => colcheia::architecture(name)
                .map_err(RegistryError::from)
                .map_err(StartupError::Registry)?,
            None => colcheia::ARCHITECTURES
                .first()
                .ok_or(StartupError::Registry(RegistryError::Empty))?,
        };
        spec.start(startup, arguments, &inputs.source)
            .map_err(StartupError::Engine)?;
        Ok(ArchitectureId::new(spec.name))
    }
}

/// Why the registry refused the engine input.
#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    /// The engine input names no registered architecture.
    #[error("unknown engine '{name}'; registered: {registered}")]
    UnknownEngine { name: String, registered: String },
    /// The registry holds no architecture to serve.
    #[error("the engine registry registers no architecture")]
    Empty,
}

impl From<colcheia::FacadeError> for RegistryError {
    fn from(error: colcheia::FacadeError) -> Self {
        match error {
            colcheia::FacadeError::UnknownArchitecture { name, registered } => {
                Self::UnknownEngine { name, registered }
            }
        }
    }
}

/// Why startup was refused.
#[derive(Debug)]
pub enum StartupError {
    /// The command line or the environment refused the arguments.
    Arguments(clap::Error),
    /// The configuration refused an input.
    Config(ConfigError),
    /// No accelerator device was present.
    Device(DeviceAbsence),
    /// The registry refused the engine input.
    Registry(RegistryError),
    /// The executor or the engine load refused.
    Engine(ExecutorError),
    /// The detector weights could not be fetched.
    DetectorWeights {
        /// The resolution named: source kind, host, repository, revision.
        resolution: DetectorWeightsResolution,
        /// The fetch failure.
        source: Box<DetectorWeightsError>,
    },
    /// The listener could not serve.
    Listener(std::io::Error),
}

impl std::fmt::Display for StartupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Arguments(error) => write!(f, "{error}"),
            Self::Config(error) => write!(f, "{error}"),
            Self::Device(error) => write!(f, "{error}"),
            Self::Registry(error) => write!(f, "the engine could not be resolved: {error}"),
            Self::Engine(error) => write!(f, "the engine could not be loaded: {error}"),
            Self::DetectorWeights { resolution, source } => write!(
                f,
                "the detector weights could not be fetched from {resolution}: {source}"
            ),
            Self::Listener(error) => write!(f, "the listener could not serve: {error}"),
        }
    }
}

impl std::error::Error for StartupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Arguments(error) => Some(error),
            Self::Config(error) => Some(error),
            Self::Device(error) => Some(error),
            Self::Registry(error) => Some(error),
            Self::Engine(error) => Some(error),
            Self::DetectorWeights { source, .. } => Some(source.as_ref()),
            Self::Listener(error) => Some(error),
        }
    }
}

impl From<RegistryError> for StartupError {
    fn from(error: RegistryError) -> Self {
        Self::Registry(error)
    }
}

impl From<ExecutorError> for StartupError {
    fn from(error: ExecutorError) -> Self {
        Self::Engine(error)
    }
}

#[cfg(all(test, not(feature = "fake-engine")))]
mod tests {
    use super::*;
    use colcheia_executor::parse_detector_weights_source;

    /// The four source forms' typed fields, read from the parsed reference:
    /// the startup line's own inputs.
    #[test]
    fn the_resolution_fields_come_from_the_parsed_source() {
        let path = std::env::temp_dir().join(format!(
            "colcheia-startup-resolution-{}.onnx",
            std::process::id()
        ));
        std::fs::write(&path, b"weights").expect("the temporary weights file is written");
        let local =
            parse_detector_weights_source(&path.to_string_lossy()).expect("a local path parses");
        std::fs::remove_file(&path).expect("the temporary weights file is removed");
        let resolution = DetectorWeightsResolution::of(&local);
        assert_eq!(resolution.kind, "local");
        assert_eq!(resolution.host, None);
        assert_eq!(resolution.repository, None);
        assert_eq!(resolution.revision, None);

        let hub = parse_detector_weights_source(
            "SYSTRAN/faster-whisper:silero_vad_v6.onnx@65882eee9f5cdbeeb2d877f1131d48cf241b327d",
        )
        .expect("a hub reference parses");
        let resolution = DetectorWeightsResolution::of(&hub);
        assert_eq!(resolution.kind, "hub");
        assert_eq!(resolution.host, None);
        assert_eq!(
            resolution.repository.as_deref(),
            Some("SYSTRAN/faster-whisper")
        );
        assert_eq!(
            resolution.revision.as_deref(),
            Some("65882eee9f5cdbeeb2d877f1131d48cf241b327d")
        );

        let git = parse_detector_weights_source(
            "git+https://github.com/SYSTRAN/faster-whisper#65882eee9f5cdbeeb2d877f1131d48cf241b327d:faster_whisper/assets/silero_vad_v6.onnx",
        )
        .expect("a git reference parses");
        let resolution = DetectorWeightsResolution::of(&git);
        assert_eq!(resolution.kind, "git");
        assert_eq!(resolution.host.as_deref(), Some("github.com"));
        assert_eq!(
            resolution.repository.as_deref(),
            Some("SYSTRAN/faster-whisper")
        );
        assert_eq!(
            resolution.revision.as_deref(),
            Some("65882eee9f5cdbeeb2d877f1131d48cf241b327d")
        );

        let release = parse_detector_weights_source(
            "release:SYSTRAN/faster-whisper#v1.2.1:silero_vad_v6.onnx",
        )
        .expect("a release reference parses");
        let resolution = DetectorWeightsResolution::of(&release);
        assert_eq!(resolution.kind, "release");
        assert_eq!(resolution.host.as_deref(), Some("github.com"));
        assert_eq!(
            resolution.repository.as_deref(),
            Some("SYSTRAN/faster-whisper")
        );
        assert_eq!(resolution.revision.as_deref(), Some("v1.2.1"));
    }
}
