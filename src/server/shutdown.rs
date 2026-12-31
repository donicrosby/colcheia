//! Graceful shutdown on the termination signals.
//!
//! On SIGINT or SIGTERM the server stops accepting connections, every request
//! already accepted finishes under the limits the router enforces, and
//! [`serve`] returns so the process exits 0.

use std::sync::{Arc, OnceLock};
use std::time::Instant;

use axum::Router;
use tokio::net::TcpListener;
use tokio::signal::unix::{signal, Signal, SignalKind};

/// The signal that ended the serving loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminationSignal {
    /// SIGINT, the interrupt a terminal sends on Ctrl-C.
    Interrupt,
    /// SIGTERM, the stop request a service manager sends.
    Terminate,
}

impl TerminationSignal {
    /// The signal's name as the shutdown line carries it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Interrupt => "SIGINT",
            Self::Terminate => "SIGTERM",
        }
    }
}

/// What the signal watch reported: the moment a signal arrived, or that the
/// watch itself failed and the process can no longer be asked to stop.
enum StopOutcome {
    Signaled(Instant),
    Unwatchable,
}

/// Wait for the first of SIGINT and SIGTERM.
async fn stop_signal(terminate: &mut Signal) -> std::io::Result<TerminationSignal> {
    tokio::select! {
        interrupt = tokio::signal::ctrl_c() => interrupt.map(|()| TerminationSignal::Interrupt),
        received = terminate.recv() => received
            .map(|()| TerminationSignal::Terminate)
            .ok_or_else(|| std::io::Error::other("the SIGTERM signal stream closed")),
    }
}

/// Serve `router` on `listener` until the first of SIGINT and SIGTERM arrives.
///
/// On the signal the listener stops accepting, the connections already
/// accepted run to completion within the limits the router was built with,
/// and the function returns `Ok(())` once they have all closed. One `info`
/// line names the signal when it arrives, and one records the drain duration
/// when the drain completes.
///
/// # Errors
///
/// Returns the operating system's error when the listener fails to serve,
/// the SIGTERM handler cannot be installed, or the signal watch fails.
pub async fn serve(listener: TcpListener, router: Router) -> std::io::Result<()> {
    let mut terminate = signal(SignalKind::terminate())?;
    let outcome = Arc::new(OnceLock::new());
    let record = Arc::clone(&outcome);
    let served = axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            let stop = match stop_signal(&mut terminate).await {
                Ok(signal) => {
                    tracing::info!(
                        target: module_path!(),
                        signal = signal.name(),
                        "shutting down on {}",
                        signal.name(),
                    );
                    StopOutcome::Signaled(Instant::now())
                }
                Err(error) => {
                    tracing::error!(
                        target: module_path!(),
                        fault = %error,
                        "the termination signals could not be watched",
                    );
                    StopOutcome::Unwatchable
                }
            };
            let _ = record.set(stop);
        })
        .await;
    match outcome.get() {
        Some(StopOutcome::Signaled(signaled_at)) => {
            tracing::info!(
                target: module_path!(),
                drain_ms = signaled_at.elapsed().as_millis() as u64,
                "shutdown drained",
            );
            served
        }
        Some(StopOutcome::Unwatchable) => Err(std::io::Error::other(
            "the termination signals could not be watched",
        )),
        None => served,
    }
}
