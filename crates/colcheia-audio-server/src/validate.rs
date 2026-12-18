//! Request validation and the transcription error envelope.
//!
//! The reference error object has an `error` object with `message`, `type`,
//! `param`, and `code` fields. Its error-codes page documents the nesting and
//! field references ([R3]); the API schema confirms the full field set ([R1]).
//!
//! References: OpenAI API reference for `createTranscription` (Error schema)
//! and OpenAI API guide for error codes.

use std::fmt;

use axum::http::StatusCode;
use serde::Serialize;

use crate::models::accepts_model_id;

/// An HTTP error serialized using the transcription API error envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    status: StatusCode,
    message: String,
    error_type: &'static str,
    param: Option<String>,
    code: Option<String>,
}

impl ApiError {
    /// Build a 400 invalid-request error for a named field.
    #[must_use]
    pub fn invalid_request(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            error_type: "invalid_request_error",
            param: Some(param.into()),
            code: None,
        }
    }

    /// Build a 404 error for a model id not in the served-model list.
    #[must_use]
    pub fn model_not_found(model_id: &str) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: format!(
                "The model `{model_id}` does not exist or you do not have access to it."
            ),
            error_type: "invalid_request_error",
            param: Some("model".to_owned()),
            code: Some("model_not_found".to_owned()),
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
        self.code.as_deref()
    }

    /// Return the human-readable message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ApiError {}

impl axum::response::IntoResponse for ApiError {
    fn into_response(self) -> axum::response::Response {
        let body = ErrorResponse {
            error: ErrorBody {
                message: self.message,
                error_type: self.error_type,
                param: self.param,
                code: self.code,
            },
        };
        (self.status, axum::Json(body)).into_response()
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
    code: Option<String>,
}

/// Validated request options used by the transcription handler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptionOptions {
    /// Served model id or an accepted alias.
    pub model: String,
    /// Requested output format.
    pub response_format: ResponseFormat,
}

/// Supported transcription response formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseFormat {
    Json,
    Text,
    VerboseJson,
    Srt,
    Vtt,
}

/// Validate request fields against the served line's supported options.
///
/// Unknown fields are ignored. Unsupported values are rejected. Model ids
/// are checked against the models module's shared predicate and never used
/// as paths.
///
/// # Errors
///
/// Returns an API error when a supported field has an invalid value or the
/// requested model id is not served.
pub fn validate_request(fields: &[(String, String)]) -> Result<TranscriptionOptions, ApiError> {
    let mut model = None;
    let mut language = None;
    let mut temperature = None;
    let mut response_format_value = None;
    let mut timestamp_granularities = Vec::new();

    for (name, value) in fields {
        match name.as_str() {
            "model" => model = Some(value.as_str()),
            "language" => language = Some(value.as_str()),
            "temperature" => temperature = Some(value.as_str()),
            "response_format" => response_format_value = Some(value.as_str()),
            "timestamp_granularities[]" => timestamp_granularities.push(value.as_str()),
            "prompt"
            | "include[]"
            | "chunking_strategy"
            | "known_speaker_names[]"
            | "known_speaker_references[]"
            | "diarization" => {
                return Err(ApiError::invalid_request(
                    name,
                    "This field is not supported.",
                ));
            }
            _ => {}
        }
    }

    let model = model.unwrap_or("whisper-1");
    if !accepts_model_id(model) {
        return Err(ApiError::model_not_found(model));
    }

    if let Some(language) = language {
        if language != "en" {
            return Err(ApiError::invalid_request(
                "language",
                "Only English (`en`) is supported.",
            ));
        }
    }

    if let Some(value) = temperature {
        if value.parse::<f64>().ok() != Some(0.0) {
            return Err(ApiError::invalid_request(
                "temperature",
                "Only temperature 0 is supported.",
            ));
        }
    }

    if !timestamp_granularities.is_empty() {
        for granularity in timestamp_granularities {
            if granularity != "segment" {
                return Err(ApiError::invalid_request(
                    "timestamp_granularities[]",
                    "Only segment timestamps are supported.",
                ));
            }
        }
        let format = response_format(response_format_value)?;
        if format != ResponseFormat::VerboseJson {
            return Err(ApiError::invalid_request(
                "timestamp_granularities[]",
                "Timestamp granularities require `verbose_json` response format.",
            ));
        }
        return Ok(TranscriptionOptions {
            model: model.to_owned(),
            response_format: format,
        });
    }

    Ok(TranscriptionOptions {
        model: model.to_owned(),
        response_format: response_format(response_format_value)?,
    })
}

fn response_format(value: Option<&str>) -> Result<ResponseFormat, ApiError> {
    let Some(value) = value else {
        return Ok(ResponseFormat::Json);
    };
    match value {
        "json" => Ok(ResponseFormat::Json),
        "text" => Ok(ResponseFormat::Text),
        "verbose_json" => Ok(ResponseFormat::VerboseJson),
        "srt" => Ok(ResponseFormat::Srt),
        "vtt" => Ok(ResponseFormat::Vtt),
        _ => Err(ApiError::invalid_request(
            "response_format",
            "Expected one of `json`, `text`, `verbose_json`, `srt`, or `vtt`.",
        )),
    }
}
