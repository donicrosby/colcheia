//! The transcription endpoint's error envelope.
//!
//! The error-codes page documents the nesting and `type`, `param`, and `code` [R3]. The exact Error-object field set is ASSUMED because no cited reference page states the complete schema. Fields that do not apply are JSON `null`; rate-limited and unavailable responses also set `Retry-After`.
//!
//! References: OpenAI API guide for error codes.

use std::fmt;

use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Serialize;

/// An HTTP error serialized using the transcription API error envelope.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    message: String,
    error_type: &'static str,
    param: Option<String>,
    code: Option<&'static str>,
    retry_after: Option<u64>,
    /// The cause an internal fault wraps, when the fault was raised around one.
    /// It never reaches the response envelope; the boundary fault line reads
    /// it to report what failed and why.
    source: Option<Box<dyn std::error::Error + Send + Sync>>,
}

impl ApiError {
    /// Build a 400 invalid-request error naming the offending field.
    #[must_use]
    pub fn invalid_request(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            error_type: "invalid_request_error",
            param: Some(param.into()),
            code: None,
            retry_after: None,
            source: None,
        }
    }

    /// Build a 413 error for a body over the upload cap.
    #[must_use]
    pub fn body_too_large(limit_bytes: usize) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: format!("The request body exceeds the {limit_bytes}-byte limit."),
            error_type: "invalid_request_error",
            param: Some("file".to_owned()),
            code: Some("payload_too_large"),
            retry_after: None,
            source: None,
        }
    }

    /// Build a 415 error for an undecodable audio codec.
    #[must_use]
    pub fn unsupported_format(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
            message: message.into(),
            error_type: "invalid_request_error",
            param: Some("file".to_owned()),
            code: Some("unsupported_audio_format"),
            retry_after: None,
            source: None,
        }
    }

    /// Build a 401 error for a missing or wrong token.
    #[must_use]
    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            message: message.into(),
            error_type: "invalid_request_error",
            param: None,
            code: None,
            retry_after: None,
            source: None,
        }
    }

    /// Build a 404 error for a model id the served-model constant does not name.
    #[must_use]
    pub fn model_not_found(model_id: &str) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: format!(
                "The model `{model_id}` does not exist or you do not have access to it."
            ),
            error_type: "invalid_request_error",
            param: Some("model".to_owned()),
            code: Some("model_not_found"),
            retry_after: None,
            source: None,
        }
    }

    /// Build a 404 error for a request path the router does not serve.
    #[must_use]
    pub fn invalid_url(path: &str) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: format!("Unknown request URL: {path}."),
            error_type: "invalid_request_error",
            param: None,
            code: None,
            retry_after: None,
            source: None,
        }
    }

    /// Build a 429 error for a full queue or an expired queue wait.
    #[must_use]
    pub fn rate_limited(retry_after: u64) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            message: format!("Rate limit reached; try again in {retry_after} seconds."),
            error_type: "rate_limit_error",
            param: None,
            code: Some("rate_limit_exceeded"),
            retry_after: Some(retry_after),
            source: None,
        }
    }

    /// Build a 503 error for an inference deadline or the fault latch.
    #[must_use]
    pub fn unavailable(retry_after: u64) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: format!(
                "The server is temporarily unable to handle the request; try again in \
                 {retry_after} seconds."
            ),
            error_type: "service_unavailable_error",
            param: None,
            code: None,
            retry_after: Some(retry_after),
            source: None,
        }
    }

    /// Build a 500 error for a server fault without exposing internal details.
    #[must_use]
    pub fn internal() -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: "The server had an error while processing your request".to_owned(),
            error_type: "server_error",
            param: None,
            code: None,
            retry_after: None,
            source: None,
        }
    }

    /// Build a 500 error for a server fault that wraps `source`. The envelope
    /// is the generic internal-fault body; the cause is kept so the boundary
    /// fault line can report it.
    #[must_use]
    pub fn internal_with_source(source: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self {
            source: Some(Box::new(source)),
            ..Self::internal()
        }
    }

    /// Build a 408 error for an upload that exceeds the intake deadline.
    #[must_use]
    pub fn intake_timeout(seconds: f64) -> Self {
        Self {
            status: StatusCode::REQUEST_TIMEOUT,
            message: format!("the upload did not finish within {seconds:.0} s"),
            error_type: "invalid_request_error",
            param: Some("file".to_owned()),
            code: None,
            retry_after: None,
            source: None,
        }
    }

    /// Return the HTTP status for this error.
    #[must_use]
    pub const fn status(&self) -> StatusCode {
        self.status
    }

    /// Return the category used in the error envelope.
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        self.error_type
    }

    /// Return the parameter associated with this error, if any.
    #[must_use]
    pub fn param(&self) -> Option<&str> {
        self.param.as_deref()
    }

    /// Return the machine-readable code, if any.
    #[must_use]
    pub fn code(&self) -> Option<&str> {
        self.code
    }

    /// Return the human-readable message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Return the `Retry-After` value in seconds, if the answer carries one.
    #[must_use]
    pub const fn retry_after(&self) -> Option<u64> {
        self.retry_after
    }
}

impl From<crate::server::intake::IntakeError> for ApiError {
    fn from(error: crate::server::intake::IntakeError) -> Self {
        let status = error.status();
        let (message, param, code) = error.into_envelope_fields();
        let error_type = match status.as_u16() {
            500..=599 => "server_error",
            429 => "rate_limit_error",
            _ => "invalid_request_error",
        };
        let retry_after = (status == StatusCode::TOO_MANY_REQUESTS).then_some(1);
        Self {
            status,
            message,
            error_type,
            param,
            code,
            retry_after,
            source: None,
        }
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ApiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source
            .as_deref()
            .map(|source| source as &(dyn std::error::Error + 'static))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = ErrorResponse {
            error: ErrorBody {
                message: self.message,
                error_type: self.error_type,
                param: self.param,
                code: self.code,
            },
        };
        let mut response = (self.status, axum::Json(body)).into_response();
        if let Some(retry_after) = self.retry_after {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from(retry_after));
        }
        response
    }
}

#[derive(Serialize)]
struct ErrorResponse {
    error: ErrorBody,
}

#[derive(Serialize)]
struct ErrorBody {
    message: String,
    #[serde(rename = "type")]
    error_type: &'static str,
    param: Option<String>,
    code: Option<&'static str>,
}
