//! One structured JSON log line per request, metadata only.
//!
//! The line carries the request metadata the serving design names —
//! timestamp, request counter, status, duration, queue wait, uploaded bytes,
//! decoded seconds, served model id, response format, stream flag, the
//! composition wall and the error class on failure — and never audio bytes,
//! transcript text, prompt text or the token. The measurement client pairs
//! its timings with the composition wall by request order.

use std::io::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::error::ApiError;
use crate::validate::ResponseFormat;

/// One structured log line's fields, serialized as a single JSON object and
/// emitted by [`RequestLogger`]. Every field is request metadata; no field
/// can carry audio, transcript, prompt or token content.
#[derive(Debug, Serialize)]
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
    /// Wait between the intake permit's release and the engine call's start
    /// — the interval a bounded queue would occupy. The queue requirement is
    /// not built yet, so today this spans the pre-inference validation and
    /// the blocking pool's queue for the engine.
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
}

/// Where serialized log lines go. Production writes to stderr; host tests
/// capture lines in memory.
pub trait LogSink: Send + Sync {
    /// Emit one already-serialized line, without the trailing newline.
    fn emit(&self, line: &str);
}

/// The production sink: one line per request on stderr.
struct StderrSink;

impl LogSink for StderrSink {
    fn emit(&self, line: &str) {
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "{line}");
    }
}

/// Counts requests and emits one structured line per request to its sink.
#[derive(Clone)]
pub struct RequestLogger {
    counter: Arc<AtomicU64>,
    sink: Arc<dyn LogSink>,
}

impl RequestLogger {
    /// A logger emitting one line per request to stderr.
    pub fn to_stderr() -> Self {
        Self {
            counter: Arc::new(AtomicU64::new(0)),
            sink: Arc::new(StderrSink),
        }
    }

    /// A logger capturing lines in memory, for host tests that assert on the
    /// emitted lines. The capture is returned with the logger.
    pub fn to_memory() -> (Self, LogCapture) {
        let capture = LogCapture::default();
        let logger = Self {
            counter: Arc::new(AtomicU64::new(0)),
            sink: Arc::new(capture.clone()),
        };
        (logger, capture)
    }

    /// Claim the next request counter, starting at 1.
    pub fn next_counter(&self) -> u64 {
        self.counter.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Serialize and emit one line. Serialization cannot fail — every field
    /// is a scalar or an option of one — so a failure is dropped rather than
    /// reported into the same stderr stream the request content must never
    /// reach by mistake.
    pub fn emit(&self, line: &RequestLog) {
        if let Ok(serialized) = serde_json::to_string(line) {
            self.sink.emit(&serialized);
        }
    }
}

/// The lines a [`RequestLogger`] built with [`RequestLogger::to_memory`]
/// emitted, in order.
#[derive(Clone, Default)]
pub struct LogCapture {
    lines: Arc<Mutex<Vec<String>>>,
}

impl LogCapture {
    /// The captured lines, in emission order.
    pub fn lines(&self) -> Vec<String> {
        self.lines
            .lock()
            .map(|lines| lines.clone())
            .unwrap_or_default()
    }
}

impl LogSink for LogCapture {
    fn emit(&self, line: &str) {
        if let Ok(mut lines) = self.lines.lock() {
            lines.push(line.to_owned());
        }
    }
}
