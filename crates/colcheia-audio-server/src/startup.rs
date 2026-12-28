//! Settled startup: the configuration's model inputs to the served engine,
//! in order — configuration, the typed checkpoint source, the resolve, the
//! device, then the registry's start — before any listener binds.

use burn::tensor::Device;
use colcheia::{ArchitectureSpec, ServeArguments};
use colcheia_executor::{ArchitectureId, DeviceAbsence, EngineStartup, ExecutorError};

use crate::config::{Config, ConfigError, ModelInputs};

/// Settle the configuration and start the served engine through `registry`:
/// the model inputs map to the executor's typed checkpoint source, the
/// executor's resolve refuses a pin the pin contract does not name, the
/// device opens, and the registry resolves and starts the engine — before
/// any listener binds.
///
/// # Errors
///
/// Returns [`StartupError`] when the arguments or the configuration refuse,
/// no device is present, the registry refuses the engine input, or the load
/// fails. Every refusal is raised before any request is served.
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
    let inputs = config.model_inputs().map_err(StartupError::Config)?;
    let mut startup = EngineStartup::new().map_err(StartupError::Engine)?;
    startup
        .resolve_checkpoint(&inputs.source)
        .map_err(StartupError::Engine)?;
    let device = open_device().map_err(StartupError::Device)?;
    let arguments = ServeArguments {
        device: device.clone(),
        detector_weights: std::path::PathBuf::from(&config.detector_weights),
    };
    let id = registry.start(&mut startup, &arguments, &inputs)?;
    Ok(Started {
        config: config.clone(),
        startup,
        id,
        device,
    })
}

/// The started engine and the configuration and device that settled it.
pub struct Started {
    pub config: Config,
    pub startup: EngineStartup,
    pub id: ArchitectureId,
    pub device: Device,
}

impl std::fmt::Debug for Started {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Started")
            .field("config", &self.config)
            .field("id", &self.id)
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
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
