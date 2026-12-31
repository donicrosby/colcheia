//! Transcription request validation.
//!
//! The reference error object nests `message`, `type`, `param`, and `code` in
//! an `error` object. The nesting is verified against the API error-codes page;
//! the complete field set is ASSUMED because no cited reference names the full schema.

pub use crate::server::error::ApiError;
use crate::server::models::accepts_model_id;
use std::collections::HashSet;

/// Validated request options used by the transcription handler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptionOptions {
    /// Served model id or an accepted alias.
    pub model: String,
    /// Requested output format.
    pub response_format: ResponseFormat,
    /// Whether the caller requested server-sent-event streaming.
    pub stream: bool,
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

impl ResponseFormat {
    /// The format's wire spelling, as the request names it and as the
    /// response's `Content-Type` names it.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Text => "text",
            Self::VerboseJson => "verbose_json",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
        }
    }
}

/// Validate the request's text fields against the endpoint's allow-lists.
///
/// # Errors
///
/// Returns a 400 naming the field for an unsupported value or a missing
/// `model`, and the reference's 404 not-found for a model id the
/// served-model constant does not name.
pub fn validate_request(fields: &[(String, String)]) -> Result<TranscriptionOptions, ApiError> {
    let mut model = None;
    let mut language = None;
    let mut temperature = None;
    let mut response_format_value = None;
    let mut stream = None;
    let mut timestamp_granularities = Vec::new();
    let mut seen_scalar_fields = HashSet::new();

    for (name, value) in fields {
        if !name.ends_with("[]") && !seen_scalar_fields.insert(name.as_str()) {
            return Err(ApiError::invalid_request(
                name.as_str(),
                format!("The `{name}` field may be sent only once"),
            ));
        }

        match name.as_str() {
            "model" => model = Some(value.as_str()),
            "language" => language = Some(value.as_str()),
            "temperature" => temperature = Some(value.as_str()),
            "response_format" => response_format_value = Some(value.as_str()),
            "stream" => stream = Some(value.as_str()),
            "timestamp_granularities[]" => timestamp_granularities.push(value.as_str()),
            "prompt" => {
                if !value.is_empty() {
                    return Err(ApiError::invalid_request(
                        "prompt",
                        "The prompt field is not supported.",
                    ));
                }
            }
            "include[]"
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

    let Some(model) = model else {
        return Err(ApiError::invalid_request(
            "model",
            "The model field is required.",
        ));
    };
    if !accepts_model_id(model) {
        return Err(ApiError::model_not_found(model));
    }
    if let Some((field, _)) = fields
        .iter()
        .find(|(name, _)| matches!(name.as_str(), "keywords" | "languages"))
    {
        return Err(ApiError::invalid_request(
            field,
            "This field is not supported.",
        ));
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
        let value = value.parse::<f64>().map_err(|_| {
            ApiError::invalid_request(
                "temperature",
                "Temperature must be a number; only 0 is supported.",
            )
        })?;
        if value != 0.0 {
            return Err(ApiError::invalid_request(
                "temperature",
                "Only temperature 0 is supported.",
            ));
        }
    }

    let stream = match stream {
        None | Some("false") => false,
        Some("true") => true,
        Some(_) => {
            return Err(ApiError::invalid_request(
                "stream",
                "Expected a boolean (`true` or `false`).",
            ));
        }
    };

    let response_format = response_format(response_format_value)?;

    if !timestamp_granularities.is_empty() {
        for granularity in timestamp_granularities {
            if granularity != "segment" {
                return Err(ApiError::invalid_request(
                    "timestamp_granularities[]",
                    "Only segment timestamps are supported.",
                ));
            }
        }
        if response_format != ResponseFormat::VerboseJson {
            return Err(ApiError::invalid_request(
                "timestamp_granularities[]",
                "Timestamp granularities require the `verbose_json` response format.",
            ));
        }
    }

    Ok(TranscriptionOptions {
        model: model.to_owned(),
        response_format,
        stream,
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
