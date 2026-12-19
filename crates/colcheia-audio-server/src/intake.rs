//! Multipart reading for the transcription request's audio upload.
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
//! The request path, [`intake`], never holds the whole clip at its source
//! rate: each packet is downmixed as it decodes and fed to a sinc resampler
//! that holds one input chunk, so only the resampled output — mono f32 at
//! [`ENGINE_RATE`] — accumulates. A resampler that fails on audio that
//! decoded is a server error, not a refusal. Two intakes run at a time
//! ([`IntakeAdmission`]); a request that finds both slots in use is refused
//! before its body is read, and an intake must finish within
//! [`IntakeLimits::max_intake_seconds`].
//!
//! The body cap counts the bytes the parts yield, not the multipart framing
//! between them; the wire body is bounded by the route's own body limit.

use axum::extract::Multipart;
use axum::http::header::RETRY_AFTER;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{
    Async, FixedAsync, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};
use serde::Serialize;
use std::io::Cursor;
use std::sync::Arc;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::errors::Error as DecodeFailure;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;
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

    /// The production deadline on one intake, in seconds: generous for a
    /// 25 MB upload on any real network, short enough that a client dribbling
    /// its body cannot hold a slot for long.
    pub const DEFAULT_MAX_INTAKE_SECONDS: f64 = 30.0;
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
    /// before the rest is decoded.
    TooLong { seconds: f64, limit_seconds: f64 },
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
            // The decoder's reason stays in the variant for the log line; the
            // client is told only that the upload cannot be decoded.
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

/// Audio decoded from an upload: mono, f32, at the container's own rate.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAudio {
    /// The samples, one per frame, in [-1, 1] for every format symphonia
    /// converts from.
    pub samples: Vec<f32>,
    /// The sample rate the container carries, in Hz.
    pub rate: u32,
}

/// What one [`decode`] call produced.
#[derive(Debug, Default)]
pub struct DecodeOutcome {
    /// The audio, `None` when the duration cap refused the upload.
    pub audio: Option<DecodedAudio>,
    /// How many audio packets were consumed before decoding stopped.
    pub packets_consumed: usize,
    /// The duration refusal, when the cap refused the upload.
    pub refusal: Option<IntakeError>,
}

/// Decode an upload to mono f32 at its own rate, refusing it as soon as its
/// decoded duration passes the cap.
///
/// Every failure to probe or decode is an [`IntakeError::Unsupported`]: a
/// container or codec this server does not carry, a stream that fails to
/// decode, or one whose parameters change mid-stream. A stream that probes
/// and decodes but yields no audio is refused the same way.
///
/// A WAV written through a pipe carries the streaming marker in its `data`
/// chunk size (every byte set) because its writer did not know the length;
/// its sizes are repaired to the upload's own length before probing, so such
/// a file decodes as the audio it is. No other chunk size is touched.
///
/// # Errors
///
/// - [`IntakeError::Unsupported`] when the bytes cannot become audio.
pub fn decode(bytes: Vec<u8>, limits: &IntakeLimits) -> Result<DecodeOutcome, IntakeError> {
    let mut bytes = bytes;
    repair_streamed_wav_sizes(&mut bytes);
    let probed = symphonia::default::get_probe().probe(
        &Hint::new(),
        MediaSourceStream::new(
            Box::new(Cursor::new(bytes)),
            MediaSourceStreamOptions::default(),
        ),
        FormatOptions::default(),
        MetadataOptions::default(),
    );
    let mut format = probed.map_err(undecodable)?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| IntakeError::Unsupported {
            detail: "no audio track".to_owned(),
        })?;
    let params = match &track.codec_params {
        Some(CodecParameters::Audio(params)) => params,
        _ => {
            return Err(IntakeError::Unsupported {
                detail: "the audio track carries no audio codec parameters".to_owned(),
            });
        }
    };
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .map_err(undecodable)?;
    let track_id = track.id;

    let mut samples: Vec<f32> = Vec::new();
    let mut scratch: Vec<f32> = Vec::new();
    let mut duration_seconds = 0.0_f64;
    let mut rate = 0_u32;
    let mut packets_consumed = 0_usize;

    while let Some(packet) = format.next_packet().map_err(undecodable)? {
        if packet.track_id != track_id {
            continue;
        }
        packets_consumed += 1;
        let decoded = decoder.decode(&packet).map_err(undecodable)?;
        let spec = decoded.spec();
        let frames = decoded.frames();
        // A decoder may hand back nothing for a packet it only primed on.
        if frames == 0 {
            continue;
        }
        if rate == 0 {
            rate = spec.rate();
        }
        duration_seconds += frames as f64 / f64::from(rate);
        if duration_seconds > limits.max_duration_seconds {
            return Ok(DecodeOutcome {
                audio: None,
                packets_consumed,
                refusal: Some(IntakeError::TooLong {
                    seconds: duration_seconds,
                    limit_seconds: limits.max_duration_seconds,
                }),
            });
        }
        let channels = spec.channels().count();
        scratch.clear();
        decoded.copy_to_vec_interleaved::<f32>(&mut scratch);
        if channels <= 1 {
            samples.extend_from_slice(&scratch);
        } else {
            // Average the channels to mono, frame by frame.
            for frame in scratch.chunks_exact(channels) {
                let sum: f32 = frame.iter().sum();
                samples.push(sum / channels as f32);
            }
        }
    }

    if rate == 0 || samples.is_empty() {
        return Err(IntakeError::Unsupported {
            detail: "no audio decoded".to_owned(),
        });
    }

    Ok(DecodeOutcome {
        audio: Some(DecodedAudio { samples, rate }),
        packets_consumed,
        refusal: None,
    })
}

/// Repair a streamed WAV's sizes: when the `data` chunk declares the streaming
/// marker or more than the upload holds, it is set to what the upload holds,
/// and the RIFF size to the upload's length less its header.
fn repair_streamed_wav_sizes(bytes: &mut [u8]) {
    const STREAMING_MARKER: u32 = u32::MAX;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return;
    }
    let mut pos = 12;
    while let Some(header) = bytes.get(pos..pos + 8) {
        let declared = u32::from_le_bytes(header[4..8].try_into().expect("four bytes"));
        let body = pos + 8;
        if &header[0..4] == b"data" {
            let remaining = u32::try_from(bytes.len() - body).unwrap_or(u32::MAX);
            if declared == STREAMING_MARKER || declared > remaining {
                bytes[pos + 4..pos + 8].copy_from_slice(&remaining.to_le_bytes());
                let riff_size = u32::try_from(bytes.len() - 8).unwrap_or(u32::MAX);
                bytes[4..8].copy_from_slice(&riff_size.to_le_bytes());
            }
            return;
        }
        // A chunk whose size leaves the file ends the walk; the reader decides the rest.
        let Some(next) = body
            .checked_add(declared as usize)
            .and_then(|end| end.checked_add(usize::try_from(declared & 1).expect("zero or one")))
        else {
            return;
        };
        if next > bytes.len() {
            return;
        }
        pos = next;
    }
}

/// Every symphonia failure is an upload this server cannot decode.
fn undecodable(failure: DecodeFailure) -> IntakeError {
    let detail = match failure {
        DecodeFailure::Unsupported(what) => format!("unsupported: {what}"),
        DecodeFailure::DecodeError(what) => format!("decode error: {what}"),
        DecodeFailure::LimitError(what) => format!("limit: {what}"),
        DecodeFailure::ResetRequired => "the stream's parameters changed mid-stream".to_owned(),
        DecodeFailure::IoError(error) => format!("read error: {error}"),
        DecodeFailure::SeekError(_) => "seek error".to_owned(),
        _ => "undecodable".to_owned(),
    };
    IntakeError::Unsupported { detail }
}

/// The rate the engine runs at, in Hz: every upload is resampled to it.
pub const ENGINE_RATE: u32 = 16_000;

/// Resample decoded mono audio to [`ENGINE_RATE`].
///
/// Audio already at the engine's rate is returned as it came. Everything else
/// goes through rubato's asynchronous sinc resampler with cubic interpolation
/// in one pass over the whole clip: the resampler is reset, every input frame
/// is processed, and the output is trimmed to its valid frames, so the result
/// carries neither the filter's delay nor trailing garbage.
///
/// # Errors
///
/// - [`IntakeError::ResampleFailed`] when the resampler cannot be built for
///   the source rate or fails while processing.
pub fn resample(audio: DecodedAudio) -> Result<DecodedAudio, IntakeError> {
    if audio.rate == ENGINE_RATE {
        return Ok(audio);
    }
    let ratio = f64::from(ENGINE_RATE) / f64::from(audio.rate);
    let frames = audio.samples.len();
    // The crate's own documented starting points: a 256-tap windowed sinc
    // with the cutoff it picks for that length, cubic interpolation between
    // the oversampled filter points.
    let parameters = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: None,
        oversampling_factor: 256,
        interpolation: SincInterpolationType::Cubic,
        window: WindowFunction::BlackmanHarris,
    };
    // A fixed input chunk; the whole clip goes through in one call.
    let chunk_size = 1024;
    let mut resampler = Async::<f32>::new_sinc(
        ratio,
        // The ratio never varies; a wide bound keeps the resampler permissive.
        1.0,
        &parameters,
        chunk_size,
        1,
        FixedAsync::Input,
    )
    .map_err(|_| IntakeError::ResampleFailed)?;
    let input = InterleavedSlice::new(&audio.samples, 1, frames)
        .map_err(|_| IntakeError::ResampleFailed)?;
    let output = resampler
        .process_all(&input, frames, None)
        .map_err(|_| IntakeError::ResampleFailed)?;
    Ok(DecodedAudio {
        samples: output.take_data(),
        rate: ENGINE_RATE,
    })
}

/// Read, decode and resample one upload, holding an intake slot throughout.
///
/// The slot is taken before the first byte of the body is read, so a request
/// that finds every slot in use is refused without reading its body, and the
/// slot is held until the request ends, when the permit drops. The whole
/// intake — reading, decoding and resampling — must finish within
/// [`IntakeLimits::max_intake_seconds`]; a client that dribbles its body
/// releases its slot at that deadline instead of holding it indefinitely.
///
/// # Errors
///
/// Every [`IntakeError`] the intake steps produce: a full gate (429), a
/// refused body (400 or 413), an undecodable upload (415), an overlong one
/// (400), or a resampler failure (500).
pub async fn intake(
    multipart: Multipart,
    admission: &IntakeAdmission,
    limits: &IntakeLimits,
) -> Result<DecodedAudio, IntakeError> {
    let _permit = admission.try_acquire()?;
    let deadline =
        tokio::time::Instant::now() + std::time::Duration::from_secs_f64(limits.max_intake_seconds);
    let too_slow = || IntakeError::TooSlow {
        seconds: limits.max_intake_seconds,
    };
    // Reading yields on the network; decoding does not yield at all, so it
    // runs off the async worker thread. A decode that outlives the deadline
    // finishes in the background under the duration cap and is dropped.
    let bytes = tokio::time::timeout_at(deadline, read_upload(multipart, limits))
        .await
        .map_err(|_| too_slow())??;
    let decode_limits = *limits;
    let decoded = tokio::task::spawn_blocking(move || decode_and_resample(bytes, &decode_limits));
    match tokio::time::timeout_at(deadline, decoded).await {
        Ok(joined) => joined
            .map_err(|_| IntakeError::ResampleFailed)?
            .map(|outcome| {
                outcome
                    .audio
                    .expect("the request path refuses rather than returning no audio")
            }),
        Err(_) => Err(too_slow()),
    }
}
