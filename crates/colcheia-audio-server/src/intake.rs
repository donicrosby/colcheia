//! Multipart reading for the transcription request's audio upload.
//!
//! A request carries exactly one `file` part and a bounded set of small
//! non-file fields. [`read_upload`] reads the multipart stream into memory —
//! nothing is written to disk — and enforces the request-shape caps: the
//! parts may yield at most [`IntakeLimits::DEFAULT_MAX_BODY_BYTES`] together,
//! exactly one part must be named `file`, and there may be at most
//! [`IntakeLimits::DEFAULT_MAX_NON_FILE_FIELDS`] non-file fields of at most
//! [`IntakeLimits::DEFAULT_MAX_FIELD_BYTES`] each.
//!
//! The body cap counts the bytes the parts yield, not the multipart framing
//! between them; the HTTP layer's body limit bounds the wire body.

use axum::extract::Multipart;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;

/// The multipart part that carries the audio upload.
const FILE_FIELD: &str = "file";

/// The production request-shape caps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntakeLimits {
    /// The largest number of bytes the parts may yield together.
    pub max_body_bytes: usize,
    /// The largest number of non-file fields a request may carry.
    pub max_non_file_fields: usize,
    /// The largest content a non-file field may carry, in bytes.
    pub max_field_bytes: usize,
}

impl IntakeLimits {
    /// 25 MiB: the production cap on the body's part payloads.
    pub const DEFAULT_MAX_BODY_BYTES: usize = 26_214_400;
    /// The production cap on non-file fields.
    pub const DEFAULT_MAX_NON_FILE_FIELDS: usize = 32;
    /// 8 KiB: the production cap on one non-file field's content.
    pub const DEFAULT_MAX_FIELD_BYTES: usize = 8 * 1024;
}

impl Default for IntakeLimits {
    fn default() -> Self {
        Self {
            max_body_bytes: Self::DEFAULT_MAX_BODY_BYTES,
            max_non_file_fields: Self::DEFAULT_MAX_NON_FILE_FIELDS,
            max_field_bytes: Self::DEFAULT_MAX_FIELD_BYTES,
        }
    }
}

/// Why an upload was refused.
#[derive(Debug)]
pub enum IntakeError {
    /// The parts yielded more bytes than the body cap allows.
    BodyTooLarge {
        /// The cap the body exceeded, in bytes.
        limit_bytes: usize,
    },
    /// The request carried no `file` part.
    MissingFile,
    /// The request carried more than one `file` part.
    SecondFile,
    /// The request carried more non-file fields than the cap allows.
    TooManyFields {
        /// The field that crossed the cap.
        field: String,
        /// The cap on non-file fields.
        limit: usize,
    },
    /// A non-file field carried more content than the field cap allows.
    FieldTooLarge {
        /// The field that exceeded the cap.
        field: String,
        /// The cap on a field's content, in bytes.
        limit: usize,
    },
    /// The multipart stream could not be read.
    MalformedMultipart,
}

impl IntakeError {
    /// The status the refusal is answered with.
    #[must_use]
    pub fn status(&self) -> StatusCode {
        match self {
            Self::BodyTooLarge { .. } => StatusCode::PAYLOAD_TOO_LARGE,
            Self::MissingFile
            | Self::SecondFile
            | Self::TooManyFields { .. }
            | Self::FieldTooLarge { .. }
            | Self::MalformedMultipart => StatusCode::BAD_REQUEST,
        }
    }

    /// Consume the refusal into its envelope message, parameter and code.
    fn into_envelope_fields(self) -> (String, Option<String>, Option<&'static str>) {
        match self {
            Self::BodyTooLarge { limit_bytes } => (
                format!("the upload exceeds the {limit_bytes} byte body cap"),
                Some(FILE_FIELD.to_owned()),
                Some("payload_too_large"),
            ),
            Self::MissingFile => (
                "the request has no file part".to_owned(),
                Some(FILE_FIELD.to_owned()),
                None,
            ),
            Self::SecondFile => (
                "the request has more than one file part".to_owned(),
                Some(FILE_FIELD.to_owned()),
                None,
            ),
            Self::TooManyFields { field, limit } => (
                format!("the request carries more than {limit} non-file fields"),
                Some(field),
                None,
            ),
            Self::FieldTooLarge { field, limit } => (
                format!("the {field} field exceeds the {limit} byte field cap"),
                Some(field),
                None,
            ),
            Self::MalformedMultipart => (
                "the multipart body could not be read".to_owned(),
                None,
                None,
            ),
        }
    }
}

impl IntoResponse for IntakeError {
    fn into_response(self) -> Response {
        let status = self.status();
        let (message, param, code) = self.into_envelope_fields();
        let envelope = ErrorEnvelope {
            error: ErrorBody {
                message,
                error_type: "invalid_request_error",
                param,
                code,
            },
        };
        (status, Json(envelope)).into_response()
    }
}

/// Read the multipart upload into memory, enforcing the request-shape caps.
///
/// The returned bytes are the content of the single `file` part; non-file
/// fields are drained and discarded.
///
/// # Errors
///
/// Returns [`IntakeError`] when the parts yield more than the body cap
/// allows (a 413), when the request does not carry exactly one `file` part,
/// or when a non-file field breaks the field caps (a 400).
pub async fn read_upload(
    mut multipart: Multipart,
    limits: &IntakeLimits,
) -> Result<Vec<u8>, IntakeError> {
    let mut file = None;
    let mut total_bytes = 0usize;
    let mut non_file_fields = 0usize;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|_| IntakeError::MalformedMultipart)?
    {
        let name = field.name().unwrap_or_default().to_owned();

        if name == FILE_FIELD {
            if file.is_some() {
                return Err(IntakeError::SecondFile);
            }
            let mut bytes = Vec::new();
            while let Some(chunk) = field
                .chunk()
                .await
                .map_err(|_| IntakeError::MalformedMultipart)?
            {
                total_bytes = total_bytes.saturating_add(chunk.len());
                if total_bytes > limits.max_body_bytes {
                    return Err(IntakeError::BodyTooLarge {
                        limit_bytes: limits.max_body_bytes,
                    });
                }
                bytes.extend_from_slice(&chunk);
            }
            file = Some(bytes);
        } else {
            non_file_fields += 1;
            if non_file_fields > limits.max_non_file_fields {
                return Err(IntakeError::TooManyFields {
                    field: name,
                    limit: limits.max_non_file_fields,
                });
            }
            let mut field_bytes = 0usize;
            while let Some(chunk) = field
                .chunk()
                .await
                .map_err(|_| IntakeError::MalformedMultipart)?
            {
                total_bytes = total_bytes.saturating_add(chunk.len());
                if total_bytes > limits.max_body_bytes {
                    return Err(IntakeError::BodyTooLarge {
                        limit_bytes: limits.max_body_bytes,
                    });
                }
                field_bytes = field_bytes.saturating_add(chunk.len());
                if field_bytes > limits.max_field_bytes {
                    return Err(IntakeError::FieldTooLarge {
                        field: name,
                        limit: limits.max_field_bytes,
                    });
                }
            }
        }
    }

    file.ok_or(IntakeError::MissingFile)
}

#[derive(Serialize)]
struct ErrorEnvelope {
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
