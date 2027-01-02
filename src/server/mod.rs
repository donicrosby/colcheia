//! An OpenAI-compatible transcription API over the serving engine.
//!
//! The HTTP boundary owns request validation, audio intake and response
//! formatting. It receives an engine through [`Transcriber`], so transport
//! tests can exercise the route without loading a model. The audio-server
//! deployment is measured with the ROCm runtime only; CUDA and CPU are not
//! measured for serving.

pub mod admit;
pub mod auth;
pub mod config;
pub mod device;
pub mod encode;
pub mod error;
#[cfg(feature = "fake-engine")]
mod fake;
pub mod intake;
pub mod log;
pub mod models;
pub mod probes;
pub mod shutdown;
pub mod startup;
pub mod stream;
#[cfg(feature = "engine")]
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
use std::sync::atomic::{AtomicU64, Ordering};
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
    inference_admission: admit::Admission,
    request_counter: Arc<AtomicU64>,
    auth: auth::Auth,
    serving: probes::ServingState,
}

/// Build a router for transcription requests and the served-model listing,
/// logging one structured line per request through `tracing`.
pub fn router(engine: Arc<dyn Transcriber>) -> Router {
    router_with_auth(engine, auth::Auth::unauthed())
}

/// Build a router with explicit bearer-token authentication: authed answers
/// 401 on every route, including the served model listing and the fallback,
/// unless the request carries the matching bearer token; unauthed passes
/// every request through.
pub fn router_with_auth(engine: Arc<dyn Transcriber>, auth: auth::Auth) -> Router {
    router_with_admission(engine, auth, admit::Admission::default())
}

/// Build a router with an explicit inference admission over bearer-token
/// authentication: host tests shorten the deadlines through the admission;
/// production settles the limits from the configuration through
/// [`router_with_limits`].
pub fn router_with_admission(
    engine: Arc<dyn Transcriber>,
    auth: auth::Auth,
    inference_admission: admit::Admission,
) -> Router {
    build_router(engine, auth, inference_admission, IntakeLimits::default())
}

/// Build a router with explicit serving limits — the inference admission
/// and the intake caps — over bearer-token authentication: production
/// settles both from the configuration; host tests shorten the deadlines
/// through [`router_with_admission`].
pub fn router_with_limits(
    engine: Arc<dyn Transcriber>,
    auth: auth::Auth,
    inference_admission: admit::Admission,
    limits: IntakeLimits,
) -> Router {
    build_router(engine, auth, inference_admission, limits)
}

/// The shared router assembly behind the builder seams.
fn build_router(
    engine: Arc<dyn Transcriber>,
    auth: auth::Auth,
    inference_admission: admit::Admission,
    limits: IntakeLimits,
) -> Router {
    let serving = inference_admission.serving_state();
    let state = AppState {
        engine,
        admission: IntakeAdmission::default(),
        limits,
        inference_admission,
        request_counter: Arc::new(AtomicU64::new(0)),
        auth,
        serving,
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
        // Registered after the auth layer so the probe paths answer without
        // the bearer token; every other path keeps it.
        .route("/health", get(probes::health))
        .route("/ready", get(probes::ready))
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
    let request = state.request_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let mut line = log::RequestLog::begin(request);
    match serve(state, multipart, &mut line).await {
        Ok((response, compose_done)) => {
            let line = line.finish_success(
                response.status().as_u16(),
                compose_done,
                Instant::now(),
                started,
            );
            line.emit();
            response
        }
        Err(error) => {
            if let Some(fault) = log::FaultLog::for_fault(request, line.decoded_seconds(), &error) {
                fault.emit();
            }
            let line = line.finish_error(&error, Instant::now(), started);
            line.emit();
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
    let response_format = options.response_format;
    if options.stream {
        // The composition waits in the admission queue and its events stream
        // to the client as each window completes; the response is composed
        // once the worker picks the request up.
        let (response, picked_up) = state
            .inference_admission
            .begin_stream(Arc::clone(&state.engine), audio, options)
            .await?;
        line.record_queue_wait(picked_up.duration_since(wait_started));
        return Ok((response, Instant::now()));
    }
    let (segments, picked_up) = state
        .inference_admission
        .compose(Arc::clone(&state.engine), audio, options)
        .await?;
    line.record_queue_wait(picked_up.duration_since(wait_started));
    let (content_type, body) = encode_response(response_format, &segments)?;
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
            encode::json_body(segments).map_err(ApiError::internal_with_source)?,
        )),
        ResponseFormat::Text => Ok(("text/plain; charset=utf-8", encode::text_body(segments))),
        ResponseFormat::VerboseJson => Ok((
            "application/json",
            encode::verbose_json_body(segments, segments.last().map_or(0.0, |segment| segment.end))
                .map_err(ApiError::internal_with_source)?,
        )),
        ResponseFormat::Srt => Ok(("application/x-subrip", encode::srt_body(segments))),
        ResponseFormat::Vtt => Ok(("text/vtt", encode::vtt_body(segments))),
    }
}
