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
//!
//! An internal fault gets one more line before the request line: [`FaultLog`]
//! reports the cause the answered 500 carries, so an operator can read what
//! failed even though the client is told only that the server had an error.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;

use crate::server::error::ApiError;
use crate::server::validate::ResponseFormat;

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

    /// The length of the decoded audio recorded for this request, in seconds.
    /// Zero until [`Self::record_intake`] runs.
    #[must_use]
    pub fn decoded_seconds(&self) -> f64 {
        self.decoded_seconds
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

/// The boundary's fault line: one `error` event for an answered internal
/// fault, emitted where the typed error becomes an HTTP response and before
/// the request line closes the request. It carries the request id and decoded
/// length the request line carries, the answered status and error class, and
/// the fault's display text with every cause beneath it.
#[derive(Debug)]
pub struct FaultLog {
    /// Monotonic per-server request counter, starting at 1.
    req: u64,
    /// HTTP status answered to the request.
    status: u16,
    /// Error class the envelope carries.
    error_class: &'static str,
    /// Length of the decoded audio recorded for the request.
    decoded_seconds: f64,
    /// The fault's display text and every cause beneath it, joined with `: `.
    fault: String,
}

impl FaultLog {
    /// Build the fault line for `error` when it is an internal fault; `None`
    /// for a refusal, whose boundary line is a `warn` event naming its rule.
    #[must_use]
    pub fn for_fault(req: u64, decoded_seconds: f64, error: &ApiError) -> Option<Self> {
        (error.status() == StatusCode::INTERNAL_SERVER_ERROR).then(|| Self {
            req,
            status: error.status().as_u16(),
            error_class: error.error_type(),
            decoded_seconds,
            fault: chain_text(error),
        })
    }

    /// Emit the line as one `error!` event on this module's target, before the
    /// request line closes the request.
    pub fn emit(&self) {
        tracing::error!(
            target: module_path!(),
            req = self.req,
            status = self.status,
            error_class = self.error_class,
            decoded_seconds = self.decoded_seconds,
            fault = %self.fault,
        );
    }
}

/// An error's own display text and every level of its source chain beneath it,
/// joined with `: `, so the text ends at the root cause. A level whose text the
/// text already ends with is not appended again — a variant that embeds the
/// wrapped error's text in its own prints it once.
fn chain_text(error: &(impl std::error::Error + ?Sized)) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(level) = source {
        let level_text = level.to_string();
        if !text.ends_with(&level_text) {
            text.push_str(": ");
            text.push_str(&level_text);
        }
        source = level.source();
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An error whose display text is a fixed label and whose source chain is
    /// as deep as it is built.
    #[derive(Debug)]
    struct Chained {
        text: &'static str,
        source: Option<Box<Chained>>,
    }

    impl std::fmt::Display for Chained {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.text)
        }
    }

    impl std::error::Error for Chained {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.source
                .as_deref()
                .map(|source| source as &(dyn std::error::Error + 'static))
        }
    }

    /// An internal fault's line carries the request id, the answered status,
    /// the error class and the fault's display with both cause levels.
    #[test]
    fn a_fault_line_names_the_request_and_the_whole_cause_chain() {
        let cause = Chained {
            text: "cause",
            source: None,
        };
        let engine = Chained {
            text: "engine error",
            source: Some(Box::new(cause)),
        };
        let error = ApiError::internal_with_source(engine);

        let fault = FaultLog::for_fault(7, 3.5, &error).expect("a 500 is a fault");

        assert_eq!(fault.req, 7);
        assert_eq!(fault.status, 500);
        assert_eq!(fault.error_class, "server_error");
        assert_eq!(fault.decoded_seconds, 3.5);
        assert!(
            fault.fault.contains("engine error"),
            "the fault text names the engine error: {}",
            fault.fault
        );
        assert!(
            fault.fault.contains("cause"),
            "the fault text names the cause beneath it: {}",
            fault.fault
        );
    }

    /// A refusal is not a fault: the boundary answers it without a fault line.
    #[test]
    fn a_refusal_is_not_a_fault() {
        assert!(FaultLog::for_fault(1, 0.0, &ApiError::rate_limited(30)).is_none());
        assert!(FaultLog::for_fault(1, 0.0, &ApiError::unavailable(30)).is_none());
        assert!(FaultLog::for_fault(1, 0.0, &ApiError::internal()).is_some());
    }
}
