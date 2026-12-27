//! One structured log line per request, metadata only.
//!
//! The line carries the request metadata the serving design names —
//! timestamp, request counter, status, duration, queue wait, uploaded bytes,
//! decoded seconds, served model id, response format, stream flag, the
//! composition wall and the error class on failure — and never audio bytes,
//! transcript text, prompt text or the token. The measurement client pairs
//! its timings with the composition wall by request order.
//!
//! The line is one `tracing` event on this module's target, written to the
//! installed subscriber's default stream, stdout, and encoded by
//! `tracing-subscriber`'s standard format: a text line carrying the
//! timestamp, the level, the target and the event's fields as `key=value`
//! pairs.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::error::ApiError;
use crate::validate::ResponseFormat;

/// One request's log event: the fields recorded into the `tracing` event
/// emitted at the request's answer. Every field is request metadata; no
/// field can carry audio, transcript, prompt or token content.
#[derive(Debug)]
pub struct RequestLog {
    /// Unix timestamp in seconds (UTC); the crate pulls no time-formatting
    /// dependency for the log line.
    ts: f64,
    /// Monotonic per-server request counter, starting at 1.
    req: u64,
    /// HTTP status answered to the request.
    status: u16,
    /// Wall time from the request's arrival at the handler to its answer.
    duration_ms: u64,
    /// Wait between the intake permit's release and the worker's pickup —
    /// the interval the bounded queue occupies.
    queue_wait_ms: u64,
    /// Size of the uploaded audio file.
    uploaded_bytes: u64,
    /// Length of the decoded audio.
    decoded_seconds: f64,
    /// Served model id the validated request carried.
    model: Option<String>,
    /// Response format the validated request carried.
    response_format: Option<&'static str>,
    /// Whether the validated request asked for server-sent-event streaming.
    stream: Option<bool>,
    /// Composition wall: the request's wait, inference and response
    /// composition, from arrival to the composed body. The measurement
    /// client pairs its timings with this figure by request order.
    composition_wall_ms: u64,
    /// Error class on failure; absent on success.
    error_class: Option<&'static str>,
}

impl RequestLog {
    /// Begin a line at the request boundary: stamp the counter and time.
    pub fn begin(req: u64) -> Self {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        Self {
            ts: ts.as_secs_f64(),
            req,
            status: 0,
            duration_ms: 0,
            queue_wait_ms: 0,
            uploaded_bytes: 0,
            decoded_seconds: 0.0,
            model: None,
            response_format: None,
            stream: None,
            composition_wall_ms: 0,
            error_class: None,
        }
    }

    /// Record the intake outcome: uploaded size and decoded length.
    pub fn record_intake(&mut self, uploaded_bytes: usize, decoded_seconds: f64) {
        self.uploaded_bytes = uploaded_bytes as u64;
        self.decoded_seconds = decoded_seconds;
    }

    /// Record the validated request options.
    pub fn record_options(&mut self, model: &str, response_format: ResponseFormat, stream: bool) {
        self.model = Some(model.to_owned());
        self.response_format = Some(response_format.as_str());
        self.stream = Some(stream);
    }

    /// Record the wait that preceded the engine call.
    pub fn record_queue_wait(&mut self, wait: Duration) {
        self.queue_wait_ms = wait.as_millis() as u64;
    }

    /// Finish the line for an answered request: the status, the composition
    /// wall up to the composed body and the total duration to the answer.
    pub fn finish_success(
        mut self,
        status: u16,
        compose_done: Instant,
        answered: Instant,
        started: Instant,
    ) -> Self {
        self.status = status;
        self.composition_wall_ms = compose_done.duration_since(started).as_millis() as u64;
        self.duration_ms = answered.duration_since(started).as_millis() as u64;
        self
    }

    /// Finish the line for a failed request: the status, the error class and
    /// the duration to the answer. Composition fields stay unset — a failed
    /// request has no composition wall.
    pub fn finish_error(mut self, error: &ApiError, answered: Instant, started: Instant) -> Self {
        self.status = error.status().as_u16();
        self.error_class = Some(error.error_type());
        self.duration_ms = answered.duration_since(started).as_millis() as u64;
        self
    }

    /// Emit the line as one `info!` event on this module's target; the
    /// installed subscriber encodes it with the timestamp, the level, the
    /// target and these fields as `key=value` pairs. An unset option is
    /// omitted from the event, so it does not appear in the line.
    pub fn emit(&self) {
        tracing::info!(
            target: module_path!(),
            ts = self.ts,
            req = self.req,
            status = self.status,
            duration_ms = self.duration_ms,
            queue_wait_ms = self.queue_wait_ms,
            uploaded_bytes = self.uploaded_bytes,
            decoded_seconds = self.decoded_seconds,
            model = self.model.as_deref(),
            response_format = self.response_format,
            stream = self.stream,
            composition_wall_ms = self.composition_wall_ms,
            error_class = self.error_class,
        );
    }
}
