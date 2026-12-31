//! Bearer-token authentication in front of every route.
//!
//! The authentication is configured with the token the configuration settled
//! from the environment-only variable, or unauthed when no token is
//! configured: unauthed passes every request through, authed answers 401
//! unless the request carries `Authorization: Bearer <token>` whose SHA-256
//! digest matches the configured token's digest in constant time. The
//! presented token is never logged and never echoed into a response body.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::Response;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::server::error::ApiError;
use crate::server::AppState;

/// The length of a SHA-256 digest in bytes.
const DIGEST_LEN: usize = 32;

/// Digest a token with SHA-256 so the constant-time compare runs on a
/// fixed-length input, independent of the token's length.
fn digest_token(token: &str) -> [u8; DIGEST_LEN] {
    Sha256::digest(token.as_bytes()).into()
}

/// The authentication state every request is checked against before it
/// reaches a route.
#[derive(Clone)]
pub struct Auth {
    token_digest: Option<Arc<[u8; DIGEST_LEN]>>,
}

impl Auth {
    /// The unauthed state, with no token configured: every request passes
    /// through.
    #[must_use]
    pub fn unauthed() -> Self {
        Self { token_digest: None }
    }

    /// The authed state, with the configured token: the token's digest is
    /// computed once and held behind a handle for the process's life.
    #[must_use]
    pub fn authed(token: Arc<str>) -> Self {
        Self {
            token_digest: Some(Arc::new(digest_token(&token))),
        }
    }

    /// Settle the request's `Authorization` header against the configured
    /// token.
    ///
    /// The presented token is digested with SHA-256 and the digest compared
    /// to the configured token's precomputed digest, so the constant-time
    /// compare runs on two fixed-length inputs and never branches on either
    /// side's length.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError::unauthorized`] when a token is configured and the
    /// header is absent, is not a bearer credential, or does not match. The
    /// error names no expected value and carries no presented token.
    pub fn authorize(&self, authorization: Option<&str>) -> Result<(), ApiError> {
        let Some(expected) = &self.token_digest else {
            return Ok(());
        };
        let presented = authorization.and_then(|value| {
            let (scheme, presented) = value.split_once(' ')?;
            scheme
                .eq_ignore_ascii_case("bearer")
                .then(|| presented.trim())
        });
        let matches = presented.is_some_and(|presented| {
            let presented_digest = digest_token(presented);
            bool::from(presented_digest.as_slice().ct_eq(expected.as_slice()))
        });
        if matches {
            Ok(())
        } else {
            Err(ApiError::unauthorized("Missing or wrong bearer token."))
        }
    }
}

/// Answer every request that fails authentication with 401 before it
/// reaches a route; a request that passes authentication continues
/// unchanged.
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
