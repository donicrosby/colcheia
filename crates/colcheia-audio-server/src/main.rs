//! The `colcheia-audio-server` binary: settle the startup configuration and
//! the device, then listen.
//!
//! The transcription routes arrive with the endpoint; the startup policy they
//! depend on — the bind address, the optional token and the device — is
//! settled in the library before the listener binds. The model input resolves
//! through the executor: a remote reference fetched into the shared model
//! home, or a local directory read as it stands.
//!
//! The served line has been measured on the ROCm runtime only; the CUDA
//! runtime and the portable CPU runtime are not measured for this server.

#[cfg(not(feature = "real-engine"))]
use axum::Router;
use std::process::ExitCode;

#[cfg(not(feature = "real-engine"))]
use colcheia_audio_server::config::Config;
#[cfg(feature = "real-engine")]
use colcheia_audio_server::startup::Started;
use colcheia_audio_server::startup::StartupError;
#[cfg(feature = "real-engine")]
use colcheia_audio_server::startup::{start, FacadeRegistry};
#[cfg(feature = "real-engine")]
use colcheia_audio_server::transcriber::LongFormTranscriber;
#[cfg(feature = "real-engine")]
use std::sync::Arc;
#[cfg(not(feature = "real-engine"))]
use tokio::net::TcpListener;

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt().init();
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            tracing::error!("{error}");
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

/// Settle the startup configuration and the device, start the served
/// architecture through the executor's registry, then listen.
#[cfg(feature = "real-engine")]
async fn run() -> Result<(), StartupError> {
    let mut open_device = colcheia_audio_server::device::first_present_device;
    let started = start(
        std::env::args().collect(),
        &FacadeRegistry,
        &mut open_device,
    )?;
    serve_started(started).await
}

/// Serve the started engine, holding its device for the life of the process.
#[cfg(feature = "real-engine")]
async fn serve_started(started: Started) -> Result<(), StartupError> {
    let admission_limits = started
        .config
        .admission_limits()
        .map_err(StartupError::Config)?;
    let intake_limits = started
        .config
        .intake_limits()
        .map_err(StartupError::Config)?;
    let transcriber =
        LongFormTranscriber::new(started.startup, started.id, started.config.logit_margins);
    let listener = tokio::net::TcpListener::bind(started.config.bind)
        .await
        .map_err(StartupError::Listener)?;
    eprintln!(
        "colcheia-audio-server listening on {} on {:?}",
        started.config.bind, started.device
    );
    let auth = match &started.config.api_token {
        Some(token) => colcheia_audio_server::auth::Auth::authed(token.as_str().into()),
        None => colcheia_audio_server::auth::Auth::unauthed(),
    };
    axum::serve(
        listener,
        colcheia_audio_server::router_with_limits(
            Arc::new(transcriber),
            auth,
            colcheia_audio_server::admit::Admission::new(admission_limits),
            intake_limits,
        ),
    )
    .await
    .map_err(StartupError::Listener)
}

/// Keep the listener available without loading the inference engine.
#[cfg(not(feature = "real-engine"))]
async fn run() -> Result<(), StartupError> {
    let config = Config::parse_args(std::env::args().collect()).map_err(StartupError::Arguments)?;
    config
        .ensure_authenticated_if_exposed()
        .map_err(StartupError::Config)?;
    config.admission_limits().map_err(StartupError::Config)?;
    config.intake_limits().map_err(StartupError::Config)?;
    let listener = TcpListener::bind(config.bind)
        .await
        .map_err(StartupError::Listener)?;
    eprintln!("colcheia-audio-server listening on {}", config.bind);
    axum::serve(listener, Router::new())
        .await
        .map_err(StartupError::Listener)
}
