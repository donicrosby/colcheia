//! An OpenAI-compatible transcription API over the serving engine.
//!
//! The HTTP boundary owns request validation, audio intake and response
//! formatting. It receives an engine through [`Transcriber`], so transport
//! tests can exercise the route without loading a model. The audio-server
//! deployment is measured with the ROCm runtime only; CUDA and CPU are not
//! measured for serving.

pub mod auth;
pub mod config;
pub mod device;
pub mod encode;
pub mod error;
pub mod intake;
pub mod log;
pub mod models;
pub mod startup;
pub mod stream;
#[cfg(feature = "real-engine")]
pub mod transcriber;
pub mod validate;

use axum::extract::multipart::MultipartRejection;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use colcheia_executor::TranscribedSegment;
use error::ApiError;
use intake::{DecodedAudio, IntakeAdmission, IntakeLimits};
use log::RequestLogger;
use std::sync::Arc;
use std::time::Instant;
use validate::{ResponseFormat, TranscriptionOptions};

/// A transcription implementation supplied to the HTTP service.
pub trait Transcriber: Send + Sync + 'static {
    /// Transcribe decoded audio using validated request options.
    fn transcribe(
        &self,
        audio: &DecodedAudio,
        options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError>;

    /// Transcribe decoded audio, reporting each window's segments through
    /// `sink` as its window completes, and return the composed recording.
    ///
    /// The default reports nothing and returns the composed segments;
    /// engines that compose window by window override it to stream segment
    /// deltas as they complete.
    fn transcribe_streaming(
        &self,
        audio: &DecodedAudio,
        options: &TranscriptionOptions,
        sink: &mut dyn FnMut(&[TranscribedSegment]),
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        let _ = sink;
        self.transcribe(audio, options)
    }
}

#[derive(Clone)]
pub(crate) struct AppState {
    engine: Arc<dyn Transcriber>,
    admission: IntakeAdmission,
    limits: IntakeLimits,
    logger: RequestLogger,
    auth: auth::AuthGate,
}

/// Build a router for transcription requests and the served-model listing,
/// logging one structured line per request to stderr.
pub fn router(engine: Arc<dyn Transcriber>) -> Router {
    router_with_logger(engine, RequestLogger::to_stderr())
}

/// Build a router with an explicit request logger; the host tests capture
/// the lines in memory instead of writing to stderr.
pub fn router_with_logger(engine: Arc<dyn Transcriber>, logger: RequestLogger) -> Router {
    router_with_auth(engine, logger, auth::AuthGate::open())
}

/// Build a router with an explicit authentication gate over a request
/// logger: an armed gate answers 401 on every route, including the served
/// model listing and the fallback, unless the request carries the matching
/// bearer token; an open gate passes every request through.
pub fn router_with_auth(
    engine: Arc<dyn Transcriber>,
    logger: RequestLogger,
    gate: auth::AuthGate,
) -> Router {
    let state = AppState {
        engine,
        admission: IntakeAdmission::default(),
        limits: IntakeLimits::default(),
        logger,
        auth: gate,
    };
    Router::new()
        .route("/v1/audio/transcriptions", post(transcribe))
        .route("/v1/models", get(models::list_models))
        .fallback(unknown_path)
        .layer(DefaultBodyLimit::max(
            IntakeLimits::DEFAULT_MAX_BODY_BYTES + 8192,
        ))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            auth::require_bearer,
        ))
        .with_state(state)
}

async fn unknown_path(uri: axum::http::Uri) -> ApiError {
    ApiError::invalid_url(uri.path())
}

async fn transcribe(
    State(state): State<AppState>,
    multipart: Result<axum::extract::Multipart, MultipartRejection>,
) -> Response {
    let started = Instant::now();
    let logger = state.logger.clone();
    let mut line = log::RequestLog::begin(logger.next_counter());
    match serve(state, multipart, &mut line).await {
        Ok((response, compose_done)) => {
            let line = line.finish_success(
                response.status().as_u16(),
                compose_done,
                Instant::now(),
                started,
            );
            logger.emit(&line);
            response
        }
        Err(error) => {
            let line = line.finish_error(&error, Instant::now(), started);
            logger.emit(&line);
            error.into_response()
        }
    }
}

async fn serve(
    state: AppState,
    multipart: Result<axum::extract::Multipart, MultipartRejection>,
    line: &mut log::RequestLog,
) -> Result<(Response, Instant), ApiError> {
    // The multipart extractor only parses the boundary here; the body limit
    // surfaces while the parts are read (see `intake::read_upload`), where it
    // is answered with the envelope's body-cap error.
    let multipart = multipart
        .map_err(|_| ApiError::invalid_request("file", "Expected multipart/form-data."))?;
    let (audio, fields, uploaded_bytes, permit) =
        intake::intake(multipart, &state.admission, &state.limits).await?;
    drop(permit);
    let wait_started = Instant::now();
    line.record_intake(
        uploaded_bytes,
        audio.samples.len() as f64 / f64::from(audio.rate),
    );
    let options = validate::validate_request(&fields)?;
    line.record_options(&options.model, options.response_format, options.stream);
    if options.stream {
        // The engine runs on the blocking pool and its events stream to the
        // client as each window completes; the response is composed now.
        let response = stream::serve_streaming(Arc::clone(&state.engine), audio, options);
        return Ok((response, Instant::now()));
    }
    let engine = Arc::clone(&state.engine);
    let engine_options = options.clone();
    let (engine_started, segments) = tokio::task::spawn_blocking(move || {
        let started = Instant::now();
        let segments = engine.transcribe(&audio, &engine_options);
        (started, segments)
    })
    .await
    .map_err(|_| ApiError::internal())?;
    let segments = segments?;
    line.record_queue_wait(engine_started.duration_since(wait_started));
    let (content_type, body) = encode_response(options.response_format, &segments)?;
    let compose_done = Instant::now();
    let mut response = (StatusCode::OK, body).into_response();
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    Ok((response, compose_done))
}

fn encode_response(
    format: ResponseFormat,
    segments: &[TranscribedSegment],
) -> Result<(&'static str, String), ApiError> {
    match format {
        ResponseFormat::Json => Ok((
            "application/json",
            encode::json_body(segments).map_err(|_| ApiError::internal())?,
        )),
        ResponseFormat::Text => Ok(("text/plain; charset=utf-8", encode::text_body(segments))),
        ResponseFormat::VerboseJson => Ok((
            "application/json",
            encode::verbose_json_body(segments, segments.last().map_or(0.0, |segment| segment.end))
                .map_err(|_| ApiError::internal())?,
        )),
        ResponseFormat::Srt => Ok(("application/x-subrip", encode::srt_body(segments))),
        ResponseFormat::Vtt => Ok(("text/vtt", encode::vtt_body(segments))),
    }
}
