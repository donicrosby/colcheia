//! The transcription request's audio upload: read under caps that bound what
//! one request can hold, then decoded and resampled by the audio frontend
//! crate.
//!
//! A request carries exactly one `file` part and a bounded set of small
//! non-file fields. [`read_upload`] reads the multipart stream into memory —
//! nothing is written to disk — and enforces the request-shape caps: the
//! parts may yield at most [`IntakeLimits::DEFAULT_MAX_BODY_BYTES`] together,
//! exactly one part must be named `file`, and there may be at most
//! [`IntakeLimits::DEFAULT_MAX_NON_FILE_FIELDS`] non-file fields of at most
//! [`IntakeLimits::DEFAULT_MAX_FIELD_BYTES`] each. A decoded duration past
//! [`IntakeLimits::DEFAULT_MAX_DURATION_SECONDS`] is refused as soon as the
//! running total crosses the cap, before the rest is decoded.
//!
//! Decode and resample live in `colcheia_audio_frontend`; this module calls
//! them under its own limits and maps [`DecodeError`] onto [`IntakeError`],
//! which owns the wire envelope.
//!
//! Two intakes run at a time ([`IntakeAdmission`]); a request that finds both
//! slots in use is refused before its body is read, and an intake must
//! finish within [`IntakeLimits::max_intake_seconds`].
//!
//! The body cap counts the bytes the parts yield, not the multipart framing
//! between them; the wire body is bounded by the route's own body limit.

use axum::extract::multipart::{Multipart, MultipartError};

use colcheia_audio_frontend::DecodeError;

use axum::http::header::RETRY_AFTER;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
pub use colcheia_audio_frontend::{DecodeOutcome, DecodedAudio};
use serde::Serialize;
use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// The multipart part that carries the audio upload.
const FILE_FIELD: &str = "file";

/// The production request-shape caps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntakeLimits {
    /// The largest number of bytes the parts may yield together.
    pub max_body_bytes: usize,
    /// The largest number of non-file fields a request may carry.
    pub max_non_file_fields: usize,
    /// The largest content a non-file field may carry, in bytes.
    pub max_field_bytes: usize,
    /// The longest decoded audio the request may carry, in seconds.
    pub max_duration_seconds: f64,
    /// How long one intake may take to read, decode and resample its upload,
    /// in seconds, before its slot is returned and it is refused.
    pub max_intake_seconds: f64,
}

impl IntakeLimits {
    /// 25 MiB: the production cap on the body's part payloads.
    pub const DEFAULT_MAX_BODY_BYTES: usize = 26_214_400;
    /// The production cap on non-file fields.
    pub const DEFAULT_MAX_NON_FILE_FIELDS: usize = 32;
    /// 8 KiB: the production cap on one non-file field's content.
    pub const DEFAULT_MAX_FIELD_BYTES: usize = 8 * 1024;

    /// The production cap on decoded duration, in seconds.
    pub const DEFAULT_MAX_DURATION_SECONDS: f64 = 1800.0;

    /// The production deadline on one intake, in seconds: a 25 MB upload
    /// fits on a 4 Mbps link, and a client dribbling its body cannot hold a
    /// slot for long.
    pub const DEFAULT_MAX_INTAKE_SECONDS: f64 = 60.0;
}

impl Default for IntakeLimits {
    fn default() -> Self {
        Self {
            max_body_bytes: Self::DEFAULT_MAX_BODY_BYTES,
            max_non_file_fields: Self::DEFAULT_MAX_NON_FILE_FIELDS,
            max_field_bytes: Self::DEFAULT_MAX_FIELD_BYTES,
            max_duration_seconds: Self::DEFAULT_MAX_DURATION_SECONDS,
            max_intake_seconds: Self::DEFAULT_MAX_INTAKE_SECONDS,
        }
    }
}

/// How many upload requests may read and decode at once.
pub const MAX_CONCURRENT_INTAKES: usize = 2;

/// The shared admission gate for upload reads and decoding.
#[derive(Clone, Debug)]
pub struct IntakeAdmission {
    slots: std::sync::Arc<Semaphore>,
}

impl Default for IntakeAdmission {
    fn default() -> Self {
        Self::new(MAX_CONCURRENT_INTAKES)
    }
}

impl IntakeAdmission {
    /// Create an admission gate with `limit` concurrent intake slots.
    #[must_use]
    pub fn new(limit: usize) -> Self {
        assert!(
            limit > 0,
            "an intake admission gate needs at least one slot"
        );
        Self {
            slots: Arc::new(Semaphore::new(limit)),
        }
    }

    /// Try to reserve an intake slot without waiting for an in-flight request.
    ///
    /// The returned guard holds the slot until dropped, normally when intake
    /// and decoding finish or the request future is cancelled.
    pub fn try_acquire(&self) -> Result<IntakePermit, IntakeError> {
        self.slots
            .clone()
            .try_acquire_owned()
            .map(IntakePermit)
            .map_err(|_| IntakeError::CapacityExceeded)
    }
}

/// An intake slot held until the request ends.
#[derive(Debug)]
#[expect(
    dead_code,
    reason = "the permit's value is its Drop: it releases the slot when the request ends"
)]
pub struct IntakePermit(OwnedSemaphorePermit);

/// Why an upload was refused.
#[derive(Debug)]
pub enum IntakeError {
    /// All intake slots are in use.
    CapacityExceeded,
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
    /// The upload's bytes are not audio this server can decode: an unsupported
    /// container or codec, a stream that fails to decode, or a stream whose
    /// parameters change mid-stream.
    Unsupported { detail: String },
    /// The decoded audio runs past the duration cap. Counted as packets
    /// arrive; the refusal comes as soon as the running total crosses the cap,
    /// before the rest is decoded, with the packets consumed so far.
    TooLong {
        seconds: f64,
        limit_seconds: f64,
        packets_consumed: usize,
    },
    /// The resampler could not be built for, or could not process, audio that
    /// decoded. Not the client's fault: a server error.
    ResampleFailed,
    /// The intake did not finish reading, decoding and resampling within the
    /// intake deadline; its slot is returned.
    TooSlow { seconds: f64 },
}

impl IntakeError {
    /// The status the refusal is answered with.
    #[must_use]
    pub fn status(&self) -> StatusCode {
        match self {
            Self::CapacityExceeded => StatusCode::TOO_MANY_REQUESTS,
            Self::BodyTooLarge { .. } => StatusCode::PAYLOAD_TOO_LARGE,
            Self::MissingFile
            | Self::SecondFile
            | Self::TooManyFields { .. }
            | Self::FieldTooLarge { .. }
            | Self::MalformedMultipart
            | Self::TooLong { .. } => StatusCode::BAD_REQUEST,
            Self::Unsupported { .. } => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            Self::ResampleFailed => StatusCode::INTERNAL_SERVER_ERROR,
            Self::TooSlow { .. } => StatusCode::REQUEST_TIMEOUT,
        }
    }

    /// Consume the refusal into its envelope message, parameter and code.
    pub(crate) fn into_envelope_fields(self) -> (String, Option<String>, Option<&'static str>) {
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
            // The decoder's reason stays in the variant for the route's log;
            // the client is told only that the upload cannot be decoded.
            Self::Unsupported { .. } => (
                "the upload cannot be decoded: unsupported container or codec".to_owned(),
                Some(FILE_FIELD.to_owned()),
                Some("unsupported_audio_format"),
            ),
            Self::TooLong {
                seconds,
                limit_seconds,
                ..
            } => (
                format!("the audio runs {seconds:.1} s, past the {limit_seconds:.0} s cap"),
                Some(FILE_FIELD.to_owned()),
                None,
            ),
            Self::ResampleFailed => (
                "the decoded audio could not be resampled".to_owned(),
                None,
                None,
            ),
            Self::CapacityExceeded => (
                "every intake slot is in use; retry shortly".to_owned(),
                None,
                Some("rate_limit_exceeded"),
            ),
            Self::TooSlow { seconds } => (
                format!("the upload did not finish within {seconds:.0} s"),
                Some(FILE_FIELD.to_owned()),
                None,
            ),
        }
    }
}

impl IntoResponse for IntakeError {
    fn into_response(self) -> Response {
        let status = self.status();
        let retry_after = matches!(self, Self::CapacityExceeded);
        let (message, param, code) = self.into_envelope_fields();
        let envelope = ErrorEnvelope {
            error: ErrorBody {
                message,
                error_type: match status.as_u16() {
                    500..=599 => "server_error",
                    429 => "rate_limit_error",
                    _ => "invalid_request_error",
                },
                param,
                code,
            },
        };
        let response = (status, Json(envelope)).into_response();
        if retry_after {
            let mut response = response;
            response
                .headers_mut()
                .insert(RETRY_AFTER, HeaderValue::from_static("1"));
            response
        } else {
            response
        }
    }
}

/// Map a multipart stream failure onto the intake's refusal.
///
/// The route's body limit surfaces here as a 413 from the multipart reader;
/// it is the same refusal as the body cap, so it keeps that status and code.
fn map_multipart_error(error: MultipartError, limits: &IntakeLimits) -> IntakeError {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        IntakeError::BodyTooLarge {
            limit_bytes: limits.max_body_bytes,
        }
    } else {
        IntakeError::MalformedMultipart
    }
}

/// Read the multipart upload into memory, enforcing the request-shape caps.
///
/// The returned bytes are the content of the single `file` part. Non-file
/// fields are returned in request order for validation.
///
/// # Errors
///
/// Returns [`IntakeError`] when the parts break the body, field or file caps.
pub async fn read_upload(
    mut multipart: Multipart,
    limits: &IntakeLimits,
) -> Result<(Vec<u8>, Vec<(String, String)>), IntakeError> {
    let mut file = None;
    let mut fields = Vec::new();
    let mut total_bytes = 0usize;
    let mut non_file_fields = 0usize;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|error| map_multipart_error(error, limits))?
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
                .map_err(|error| map_multipart_error(error, limits))?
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
            let mut value = Vec::new();
            while let Some(chunk) = field
                .chunk()
                .await
                .map_err(|error| map_multipart_error(error, limits))?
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
                value.extend_from_slice(&chunk);
            }
            fields.push((name, String::from_utf8_lossy(&value).into_owned()));
        }
    }

    file.ok_or(IntakeError::MissingFile)
        .map(|audio| (audio, fields))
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

/// Decode an upload to mono f32 at its own rate, under this module's error
/// boundary.
///
/// This holds the whole clip at its source rate and exists for the tests and
/// for callers that already hold the audio; the request path uses
/// [`decode_and_resample`], which never does.
pub fn decode(bytes: Vec<u8>, limits: &IntakeLimits) -> Result<DecodeOutcome, IntakeError> {
    colcheia_audio_frontend::decode(bytes, limits.max_duration_seconds).map_err(IntakeError::from)
}

/// Decode and resample an upload to the engine rate, under this module's
/// error boundary.
pub fn decode_and_resample(
    bytes: Vec<u8>,
    limits: &IntakeLimits,
) -> Result<DecodeOutcome, IntakeError> {
    colcheia_audio_frontend::decode_and_resample(bytes, limits.max_duration_seconds)
        .map_err(IntakeError::from)
}

/// Resample a clip already in memory to the engine rate, under this module's
/// error boundary.
pub fn resample(audio: DecodedAudio) -> Result<DecodedAudio, IntakeError> {
    colcheia_audio_frontend::resample(audio).map_err(IntakeError::from)
}

impl From<DecodeError> for IntakeError {
    fn from(error: DecodeError) -> Self {
        match error {
            DecodeError::Unsupported { detail } => Self::Unsupported { detail },
            DecodeError::TooLong {
                seconds,
                limit_seconds,
                packets_consumed,
            } => Self::TooLong {
                seconds,
                limit_seconds,
                packets_consumed,
            },
            DecodeError::ResampleFailed => Self::ResampleFailed,
        }
    }
}

/// Read, decode and resample one upload, holding an intake slot throughout.
///
/// The slot is taken before the first byte of the body is read, so a request
/// that finds every slot in use is refused without reading its body, and the
/// slot is returned with the request-owned permit. The whole intake must
/// finish within [`IntakeLimits::max_intake_seconds`].
///
/// Returns the decoded audio, the request's text fields, the uploaded file's
/// byte count and the intake permit, in that order.
///
/// # Errors
///
/// Every [`IntakeError`] the intake steps produce.
pub async fn intake(
    multipart: Multipart,
    admission: &IntakeAdmission,
    limits: &IntakeLimits,
) -> Result<(DecodedAudio, Vec<(String, String)>, usize, IntakePermit), IntakeError> {
    let permit = admission.try_acquire()?;
    let deadline =
        tokio::time::Instant::now() + std::time::Duration::from_secs_f64(limits.max_intake_seconds);
    let too_slow = || IntakeError::TooSlow {
        seconds: limits.max_intake_seconds,
    };
    // Reading yields on the network; decoding does not yield at all, so it
    // runs off the async worker thread. A decode that outlives the deadline
    // finishes in the background under the duration cap and is dropped.
    let (bytes, fields) = tokio::time::timeout_at(deadline, read_upload(multipart, limits))
        .await
        .map_err(|_| too_slow())??;
    let decode_limits = *limits;
    let uploaded_bytes = bytes.len();
    let decoded = tokio::task::spawn_blocking(move || decode_and_resample(bytes, &decode_limits));
    let audio = match tokio::time::timeout_at(deadline, decoded).await {
        Ok(joined) => joined.map_err(|_| IntakeError::ResampleFailed)??.audio,
        Err(_) => return Err(too_slow()),
    };
    Ok((audio, fields, uploaded_bytes, permit))
}
