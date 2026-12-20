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
#[cfg(feature = "real-engine")]
use burn::tensor::DeviceError;
#[cfg(feature = "real-engine")]
use colcheia_audio_server::config::{Config, ConfigError};
#[cfg(not(feature = "real-engine"))]
use colcheia_audio_server::config::{Config, ConfigError};
#[cfg(feature = "real-engine")]
use colcheia_audio_server::device::{first_present_device, DeviceAbsence};
#[cfg(feature = "real-engine")]
use colcheia_whisper::device_configured_for_checkpoint;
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

/// Settle the startup configuration and the device, then listen.
#[cfg(feature = "real-engine")]
async fn run() -> Result<(), StartupError> {
    let config = Config::from_env().map_err(StartupError::Config)?;
    let device = first_present_device().map_err(StartupError::Device)?;
    let device = device_configured_for_checkpoint(&device).map_err(StartupError::DeviceSettings)?;
    let transcriber =
        colcheia_audio_server::transcriber::LongFormTranscriber::load(&device, &config)
            .map_err(|error| StartupError::Engine(error.to_string()))?;
    serve(config.bind, device, std::sync::Arc::new(transcriber))
        .await
        .map_err(StartupError::Listener)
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
    DeviceSettings(DeviceError),
    #[cfg(feature = "real-engine")]
    Engine(String),
    Listener(std::io::Error),
}

impl std::fmt::Display for StartupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(error) => write!(f, "{error}"),
            #[cfg(feature = "real-engine")]
            Self::Device(error) => write!(f, "{error}"),
            #[cfg(feature = "real-engine")]
            Self::DeviceSettings(error) => write!(
                f,
                "the device could not be configured for the checkpoint: {error}"
            ),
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
            Self::DeviceSettings(error) => Some(error),
            #[cfg(feature = "real-engine")]
            Self::Engine(_) => None,
            Self::Listener(error) => Some(error),
        }
    }
}
