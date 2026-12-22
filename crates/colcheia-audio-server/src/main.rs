//! The `colcheia-audio-server` binary: settle the startup configuration and
//! the device, then listen.
//!
//! The transcription routes arrive with the endpoint; the startup policy they
//! depend on — the bind address, the optional token and the device — is
//! settled in the library before the listener binds.
//!
//! The served line has been measured on the ROCm runtime only; the CUDA
//! runtime and the portable CPU runtime are not measured for this server.

#[cfg(feature = "real-engine")]
use std::net::SocketAddr;
use std::process::ExitCode;

#[cfg(not(feature = "real-engine"))]
use axum::Router;
#[cfg(feature = "real-engine")]
use burn::tensor::Device;
use colcheia_audio_server::config::{Config, ConfigError};
#[cfg(feature = "real-engine")]
use colcheia_audio_server::device::{first_present_device, DeviceAbsence};
#[cfg(feature = "real-engine")]
use colcheia_audio_server::transcriber::LongFormTranscriber;
#[cfg(feature = "real-engine")]
use colcheia_executor::{CheckpointSource, ExecutorError};
use tokio::net::TcpListener;

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

/// Settle the startup configuration and the device, start the served
/// architecture through the executor, then listen.
#[cfg(feature = "real-engine")]
async fn run() -> Result<(), StartupError> {
    let config = Config::from_env().map_err(StartupError::Config)?;
    let device = first_present_device().map_err(StartupError::Device)?;
    let transcriber = start_transcriber(&device, &config).map_err(StartupError::Engine)?;
    serve(config.bind, device, std::sync::Arc::new(transcriber))
        .await
        .map_err(StartupError::Listener)
}

/// Start the served architecture through the facade — register, load from
/// the checkpoint source and resolve the engine typed — before any listener
/// binds.
#[cfg(feature = "real-engine")]
fn start_transcriber(
    device: &Device,
    config: &Config,
) -> Result<LongFormTranscriber, ExecutorError> {
    let arguments = colcheia::ServeArguments {
        device: device.clone(),
        detector_weights: config.detector_weights.clone(),
    };
    let source = CheckpointSource::Local {
        path: config.checkpoint.clone(),
    };
    let (startup, id) = colcheia::start_engine(&arguments, &source)?;
    Ok(LongFormTranscriber::new(startup, id))
}

/// Keep the listener available without loading the inference engine.
#[cfg(not(feature = "real-engine"))]
async fn run() -> Result<(), StartupError> {
    let config = Config::from_env().map_err(StartupError::Config)?;
    let listener = TcpListener::bind(config.bind)
        .await
        .map_err(StartupError::Listener)?;
    eprintln!("colcheia-audio-server listening on {}", config.bind);
    axum::serve(listener, Router::new())
        .await
        .map_err(StartupError::Listener)
}

/// Serve the router on `bind`, holding `device` for the life of the process.
#[cfg(feature = "real-engine")]
async fn serve(
    bind: SocketAddr,
    device: Device,
    transcriber: std::sync::Arc<dyn colcheia_audio_server::Transcriber>,
) -> std::io::Result<()> {
    let listener = TcpListener::bind(bind).await?;
    eprintln!("colcheia-audio-server listening on {bind} on {device:?}");
    axum::serve(listener, colcheia_audio_server::router(transcriber)).await
}

/// Why startup was refused.
#[derive(Debug)]
enum StartupError {
    Config(ConfigError),
    #[cfg(feature = "real-engine")]
    Device(DeviceAbsence),
    #[cfg(feature = "real-engine")]
    Engine(ExecutorError),
    Listener(std::io::Error),
}

impl std::fmt::Display for StartupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(error) => write!(f, "{error}"),
            #[cfg(feature = "real-engine")]
            Self::Device(error) => write!(f, "{error}"),
            #[cfg(feature = "real-engine")]
            Self::Engine(error) => write!(f, "the engine could not be loaded: {error}"),
            Self::Listener(error) => write!(f, "the listener could not serve: {error}"),
        }
    }
}

impl std::error::Error for StartupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(error) => Some(error),
            #[cfg(feature = "real-engine")]
            Self::Device(error) => Some(error),
            #[cfg(feature = "real-engine")]
            Self::Engine(error) => Some(error),
            Self::Listener(error) => Some(error),
        }
    }
}
