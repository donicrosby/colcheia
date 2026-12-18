//! The `colcheia-audio-server` binary: settle the startup configuration and
//! the device, then listen.
//!
//! The transcription routes arrive with the endpoint; the startup policy they
//! depend on — the bind address, the optional token and the device — is
//! settled in the library before the listener binds.
//!
//! The served line has been measured on the ROCm runtime only; the CUDA
//! runtime and the portable CPU runtime are not measured for this server.

mod config;
mod device;
mod encode;
mod intake;

use std::net::SocketAddr;
use std::process::ExitCode;

use axum::Router;
use burn::tensor::{Device, DeviceError};
use colcheia_audio_server::config::{Config, ConfigError};
use colcheia_audio_server::device::{first_present_device, DeviceAbsence};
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
async fn run() -> Result<(), StartupError> {
    let config = Config::from_env().map_err(StartupError::Config)?;
    let device = first_present_device().map_err(StartupError::Device)?;
    let device = device_configured_for_checkpoint(&device).map_err(StartupError::DeviceSettings)?;
    serve(config.bind, device)
        .await
        .map_err(StartupError::Listener)
}

/// Serve the router on `bind`, holding `device` for the life of the process.
async fn serve(bind: SocketAddr, device: Device) -> std::io::Result<()> {
    let listener = TcpListener::bind(bind).await?;
    eprintln!("colcheia-audio-server listening on {bind} on {device:?}");
    axum::serve(listener, Router::new()).await
}

/// Why startup was refused.
#[derive(Debug)]
enum StartupError {
    /// The configuration was refused.
    Config(ConfigError),
    /// No accelerator device is present.
    Device(DeviceAbsence),
    /// The device could not be configured for the checkpoint.
    DeviceSettings(DeviceError),
    /// The listener could not bind or serve.
    Listener(std::io::Error),
}

impl std::fmt::Display for StartupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StartupError::Config(error) => write!(f, "{error}"),
            StartupError::Device(error) => write!(f, "{error}"),
            StartupError::DeviceSettings(error) => {
                write!(
                    f,
                    "the device could not be configured for the checkpoint: {error}"
                )
            }
            StartupError::Listener(error) => write!(f, "the listener could not serve: {error}"),
        }
    }
}

impl std::error::Error for StartupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            StartupError::Config(error) => Some(error),
            StartupError::Device(error) => Some(error),
            StartupError::DeviceSettings(error) => Some(error),
            StartupError::Listener(error) => Some(error),
        }
    }
}
