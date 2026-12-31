//! The serving state the health and readiness probes render.
//!
//! One process-wide value is the single truth behind both probe handlers and
//! the admission controller's latched refusal: the startup marks it ready,
//! the worker's fault latch marks it unhealthy, and a termination signal sets
//! it stopping. A probe answers a status code and a one-word body, never
//! cached; it touches no engine, queue, counter or limit, and the request log
//! begins only in the transcription handler.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};

use crate::server::AppState;

/// The serving phase the readiness probe reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Phase {
    /// The listener is bound and the engine is still loading.
    Starting = 0,
    /// The engine is loaded and no fault is latched.
    Ready = 1,
    /// A termination signal arrived and the server drains.
    Stopping = 2,
}

impl Phase {
    fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::Starting,
            1 => Self::Ready,
            _ => Self::Stopping,
        }
    }
}

#[derive(Debug)]
struct Inner {
    phase: AtomicU8,
    latched: AtomicBool,
}

/// A handle to the process-wide serving state: the phase the probes render
/// and the engine-fault latch. Cloning yields another handle to the same
/// state.
#[derive(Clone, Debug)]
pub struct ServingState(Arc<Inner>);

impl ServingState {
    /// A server whose listener is bound and whose engine is still loading.
    #[must_use]
    pub fn starting() -> Self {
        Self::new(Phase::Starting)
    }

    /// A server whose engine is loaded and whose fault latch is clear.
    #[must_use]
    pub fn ready() -> Self {
        Self::new(Phase::Ready)
    }

    fn new(phase: Phase) -> Self {
        Self(Arc::new(Inner {
            phase: AtomicU8::new(phase as u8),
            latched: AtomicBool::new(false),
        }))
    }

    /// Record that the engine is loaded and the server can serve.
    pub fn mark_ready(&self) {
        self.0.phase.store(Phase::Ready as u8, Ordering::Release);
    }

    /// Record that a termination signal arrived and the server drains.
    pub fn begin_shutdown(&self) {
        self.0.phase.store(Phase::Stopping as u8, Ordering::Release);
    }

    /// Set the process-wide fault latch: the engine is not called again until
    /// the process restarts.
    pub fn latch(&self) {
        self.0.latched.store(true, Ordering::Release);
    }

    /// Whether the fault latch is set.
    #[must_use]
    pub fn is_latched(&self) -> bool {
        self.0.latched.load(Ordering::Acquire)
    }

    /// The status and state word `GET /health` answers: liveness and the
    /// fault latch, independent of the load.
    fn health_answer(&self) -> (StatusCode, &'static str) {
        if self.is_latched() {
            (StatusCode::SERVICE_UNAVAILABLE, "unhealthy")
        } else {
            (StatusCode::OK, "healthy")
        }
    }

    /// The status and state word `GET /ready` answers: a draining server is
    /// stopping even when it is latched too, a latched server is unhealthy,
    /// and a server still loading the engine is not ready yet.
    fn ready_answer(&self) -> (StatusCode, &'static str) {
        match self.phase() {
            Phase::Stopping => (StatusCode::SERVICE_UNAVAILABLE, "stopping"),
            _ if self.is_latched() => (StatusCode::SERVICE_UNAVAILABLE, "unhealthy"),
            Phase::Starting => (StatusCode::SERVICE_UNAVAILABLE, "starting"),
            Phase::Ready => (StatusCode::OK, "ready"),
        }
    }

    fn phase(&self) -> Phase {
        Phase::from_u8(self.0.phase.load(Ordering::Acquire))
    }
}

/// `GET /health`: the liveness state and the fault latch.
pub(crate) async fn health(State(state): State<AppState>) -> Response {
    answer(state.serving.health_answer())
}

/// `GET /ready`: whether the server can accept work.
pub(crate) async fn ready(State(state): State<AppState>) -> Response {
    answer(state.serving.ready_answer())
}

fn answer((status, word): (StatusCode, &'static str)) -> Response {
    (status, [(header::CACHE_CONTROL, "no-store")], word).into_response()
}
