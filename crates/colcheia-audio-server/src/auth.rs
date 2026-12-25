//! The bearer-token gate in front of every route.
//!
//! The gate is configured with the token the configuration settled from the
//! environment-only variable, or left open when no token is configured: an
//! open gate passes every request through, an armed gate answers 401 unless
//! the request carries `Authorization: Bearer <token>` and the presented
//! token matches the configured one in constant time. The presented token is
//! never logged and never echoed into a response body.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::Response;
use subtle::ConstantTimeEq;

use crate::error::ApiError;
use crate::AppState;

/// The authentication state every request is checked against before it
/// reaches a route.
#[derive(Clone)]
pub struct AuthGate {
    token: Option<Arc<str>>,
}

impl AuthGate {
    /// The gate with no token configured: every request passes through.
    #[must_use]
    pub fn open() -> Self {
        Self { token: None }
    }

    /// The gate armed with the configured token, held behind a handle for
    /// the process's life.
    #[must_use]
    pub fn armed(token: Arc<str>) -> Self {
        Self { token: Some(token) }
    }

    /// Settle the request's `Authorization` header against the configured
    /// token.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::unauthorized`] when a token is configured and the
    /// header is absent, is not a bearer credential, or does not match. The
    /// error names no expected value and carries no presented token.
    pub fn authorize(&self, authorization: Option<&str>) -> Result<(), ApiError> {
        let Some(token) = &self.token else {
            return Ok(());
        };
        let presented = authorization.and_then(|value| {
            let (scheme, presented) = value.split_once(' ')?;
            scheme
                .eq_ignore_ascii_case("bearer")
                .then(|| presented.trim())
        });
        let matches = presented
            .is_some_and(|presented| bool::from(presented.as_bytes().ct_eq(token.as_bytes())));
        if matches {
            Ok(())
        } else {
            Err(ApiError::unauthorized("Missing or wrong bearer token."))
        }
    }
}

/// Answer every request that fails the gate with 401 before it reaches a
/// route; a request the gate passes continues unchanged.
pub(crate) async fn require_bearer(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    state.auth.authorize(
        request
            .headers()
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok()),
    )?;
    Ok(next.run(request).await)
}
