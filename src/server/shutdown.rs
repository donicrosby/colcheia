//! Graceful shutdown on the termination signals and the engine-fault latch.
//!
//! On SIGINT or SIGTERM, or when the engine-fault latch sets, the server
//! stops accepting connections, every request already accepted finishes under
//! the limits the router enforces, and [`serve`] returns so the process can
//! exit: with success after a signal and with failure after an engine fault,
//! so the deployment's restart policy starts a fresh process.

use std::sync::{Arc, OnceLock};
use std::time::Instant;

use axum::Router;
use tokio::net::TcpListener;
use tokio::signal::unix::{signal, Signal, SignalKind};
use tokio::sync::Notify;

/// The signal that ended the serving loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TerminationSignal {
    /// SIGINT, the interrupt a terminal sends on Ctrl-C.
    Interrupt,
    /// SIGTERM, the stop request a service manager sends.
    Terminate,
}

impl TerminationSignal {
    /// The signal's name as the shutdown line carries it.
    fn name(self) -> &'static str {
        match self {
            Self::Interrupt => "SIGINT",
            Self::Terminate => "SIGTERM",
        }
    }
}

/// How the serving loop stopped once the drain completed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// A termination signal arrived: the process exits with success.
    Signaled,
    /// The engine fault latch set: the process exits with failure so the
    /// deployment's restart policy starts a fresh process.
    Fault,
}

/// What triggered the serving loop to stop, and when.
#[derive(Clone, Copy, Debug)]
struct Trigger {
    cause: Cause,
    at: Instant,
}

/// What triggered the serving loop to stop.
#[derive(Clone, Copy, Debug)]
enum Cause {
    /// A termination signal arrived.
    Signal(TerminationSignal),
    /// The engine fault latch set.
    Fault,
    /// The termination signals could not be watched.
    Unwatchable,
}

/// The engine-fault shutdown request shared between the admission controller
/// and [`serve`].
///
/// The admission controller raises it when an engine fault latches.
/// Whichever trigger records first — a termination signal or this request —
/// ends the serving loop and decides the exit status; a later trigger is
/// ignored. Clone freely: every clone governs the same request.
#[derive(Clone, Default)]
pub struct Shutdown {
    recorded: Arc<OnceLock<Trigger>>,
    raised: Arc<Notify>,
}

impl Shutdown {
    /// A shutdown request that has not been raised yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Raise the request after an engine fault: the server stops accepting,
    /// drains the requests already in flight and exits with a failure code.
    pub fn fault(&self) {
        self.record(Cause::Fault);
    }

    /// Record the first trigger; every later one is ignored.
    fn record(&self, cause: Cause) {
        if self
            .recorded
            .set(Trigger {
                cause,
                at: Instant::now(),
            })
            .is_ok()
        {
            self.raised.notify_one();
        }
    }

    /// The trigger that stopped the serving loop, once one is recorded.
    fn trigger(&self) -> Option<Trigger> {
        self.recorded.get().copied()
    }

    /// Wait until some trigger is recorded.
    async fn stopped(&self) {
        while self.recorded.get().is_none() {
            self.raised.notified().await;
        }
    }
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

/// Serve `router` on `listener` until the first of SIGINT, SIGTERM and the
/// engine-fault shutdown request arrives.
///
/// On that trigger the listener stops accepting, the connections already
/// accepted run to completion within the limits the router was built with,
/// and the function returns how the loop stopped once they have all closed:
/// [`Stop::Signaled`] after a termination signal, [`Stop::Fault`] after the
/// engine-fault latch. One `info` line names the signal when it arrives, or
/// one `error` line records the fault on the latch, and one `info` line
/// records the drain duration when the drain completes.
///
/// # Errors
///
/// Returns the operating system's error when the listener fails to serve,
/// the SIGTERM handler cannot be installed, or the signal watch fails.
pub async fn serve(
    listener: TcpListener,
    router: Router,
    shutdown: Shutdown,
) -> std::io::Result<Stop> {
    let mut terminate = signal(SignalKind::terminate())?;
    let watching = shutdown.clone();
    let served = axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            tokio::select! {
                signal = stop_signal(&mut terminate) => match signal {
                    Ok(signal) => watching.record(Cause::Signal(signal)),
                    Err(error) => {
                        tracing::error!(
                            target: module_path!(),
                            fault = %error,
                            "the termination signals could not be watched",
                        );
                        watching.record(Cause::Unwatchable);
                    }
                },
                () = watching.stopped() => {}
            }
            match watching.trigger().map(|trigger| trigger.cause) {
                Some(Cause::Signal(signal)) => {
                    tracing::info!(
                        target: module_path!(),
                        signal = signal.name(),
                        "shutting down on {}",
                        signal.name(),
                    );
                }
                Some(Cause::Fault) => {
                    tracing::error!(
                        target: module_path!(),
                        trigger = "engine_fault",
                        "shutting down after an engine fault",
                    );
                }
                Some(Cause::Unwatchable) | None => {}
            }
        })
        .await;
    let Some(trigger) = shutdown.trigger() else {
        return served.map(|()| Stop::Signaled);
    };
    match trigger.cause {
        Cause::Unwatchable => Err(std::io::Error::other(
            "the termination signals could not be watched",
        )),
        Cause::Signal(_) | Cause::Fault => {
            tracing::info!(
                target: module_path!(),
                drain_ms = trigger.at.elapsed().as_millis() as u64,
                "shutdown drained",
            );
            served.map(|()| match trigger.cause {
                Cause::Fault => Stop::Fault,
                _ => Stop::Signaled,
            })
        }
    }
}
