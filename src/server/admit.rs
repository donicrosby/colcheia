//! Admission: one inference at a time behind a bounded queue.
//!
//! A single worker owns the engine call; a bounded queue of waiting requests
//! sits in front of it. The 60 s upload deadline lives in
//! [`crate::server::intake::DEFAULT_MAX_INTAKE_SECONDS`] and is applied by `intake`;
//! this module owns the queue-wait deadline (30 s), the inference deadline
//! (600 s), the per-write deadline (30 s) and the fault latch, so nothing is
//! applied twice. An engine-call error answers its request 500, latches the
//! server unhealthy and raises the graceful shutdown: every later request and
//! every request still queued answers 503 with `Retry-After` without another
//! engine call, the process drains and exits with failure, and the deployment
//! restarts it — no recovery is attempted in-process.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::response::Response;
use colcheia_executor::TranscribedSegment;
use tokio::sync::{mpsc, oneshot};
use tokio::time::timeout;

use crate::server::error::ApiError;
use crate::server::intake::DecodedAudio;
use crate::server::probes::ServingState;
use crate::server::shutdown::Shutdown;
use crate::server::stream::{self, StreamItem};
use crate::server::validate::TranscriptionOptions;
use crate::server::Transcriber;

/// The retry hint, in seconds, answered with every admission refusal and
/// every latched 503.
const RETRY_AFTER_SECONDS: u64 = 30;

/// The production admission limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionLimits {
    /// How many requests may wait for the single worker.
    pub queue_capacity: usize,
    /// How long a request may wait for the worker before it is refused.
    pub max_queue_wait: Duration,
    /// How long a request may wait for its inference before it is answered
    /// 503; the in-flight composition still runs to completion.
    pub max_inference: Duration,
    /// How long one response write may stall before it is abandoned.
    pub max_write: Duration,
}

impl AdmissionLimits {
    /// The bounded queue's capacity, in waiting requests.
    pub const QUEUE_CAPACITY: usize = 8;
    /// The queue-wait deadline.
    pub const MAX_QUEUE_WAIT: Duration = Duration::from_secs(30);
    /// The inference deadline.
    pub const MAX_INFERENCE: Duration = Duration::from_secs(600);
    /// The per-write deadline.
    pub const MAX_WRITE: Duration = Duration::from_secs(30);
}

impl Default for AdmissionLimits {
    /// The production limits of the serving design.
    fn default() -> Self {
        Self {
            queue_capacity: Self::QUEUE_CAPACITY,
            max_queue_wait: Self::MAX_QUEUE_WAIT,
            max_inference: Self::MAX_INFERENCE,
            max_write: Self::MAX_WRITE,
        }
    }
}

/// One unit of engine work the worker owns, in queue order.
enum Job {
    Compose {
        engine: Arc<dyn Transcriber>,
        audio: DecodedAudio,
        options: TranscriptionOptions,
        picked_up: oneshot::Sender<Instant>,
        reply: oneshot::Sender<Result<Vec<TranscribedSegment>, ApiError>>,
    },
    Stream {
        engine: Arc<dyn Transcriber>,
        audio: DecodedAudio,
        options: TranscriptionOptions,
        picked_up: oneshot::Sender<Instant>,
        events: mpsc::UnboundedSender<StreamItem>,
    },
}

/// The state shared by an admission controller and its worker.
struct Shared {
    serving: ServingState,
    shutdown: Shutdown,
    worker_rx: Mutex<Option<mpsc::Receiver<Job>>>,
}

impl Shared {
    /// Record an engine fault: latch the serving state unhealthy and raise
    /// the graceful shutdown, so the process drains and exits with failure
    /// for the deployment to restart it.
    fn latch(&self) {
        self.serving.latch();
        self.shutdown.fault();
    }

    /// Whether an engine fault has latched.
    fn is_latched(&self) -> bool {
        self.serving.is_latched()
    }
}

/// The admission controller in front of the engine: the bounded queue, the
/// deadlines and the fault latch. Clone freely; every clone governs the same
/// queue and latch.
#[derive(Clone)]
pub struct Admission {
    limits: AdmissionLimits,
    queue: mpsc::Sender<Job>,
    shared: Arc<Shared>,
}

impl Default for Admission {
    fn default() -> Self {
        Self::new(AdmissionLimits::default(), Shutdown::new())
    }
}

impl Admission {
    /// An admission controller with the given limits; an engine fault raises
    /// `shutdown` so the process exits and the deployment restarts it.
    #[must_use]
    pub fn new(limits: AdmissionLimits, shutdown: Shutdown) -> Self {
        Self::with_serving_state_and_shutdown(limits, ServingState::ready(), shutdown)
    }

    /// An admission controller with the given limits over an explicit serving
    /// state: the startup that still loads its engine passes a state that is
    /// not ready yet.
    #[must_use]
    pub fn with_serving_state(limits: AdmissionLimits, serving: ServingState) -> Self {
        Self::with_serving_state_and_shutdown(limits, serving, Shutdown::new())
    }

    /// The shared constructor: the limits, the serving state the probes
    /// render and the shutdown request an engine fault raises.
    fn with_serving_state_and_shutdown(
        limits: AdmissionLimits,
        serving: ServingState,
        shutdown: Shutdown,
    ) -> Self {
        let (queue, worker_rx) = mpsc::channel(limits.queue_capacity);
        Self {
            limits,
            queue,
            shared: Arc::new(Shared {
                serving,
                shutdown,
                worker_rx: Mutex::new(Some(worker_rx)),
            }),
        }
    }

    /// A handle to the serving state the probes render.
    #[must_use]
    pub fn serving_state(&self) -> ServingState {
        self.shared.serving.clone()
    }

    /// Compose a transcription behind the queue.
    ///
    /// The request waits for the single worker at most [`AdmissionLimits::max_queue_wait`]
    /// and for its inference at most [`AdmissionLimits::max_inference`]. At the
    /// inference deadline the request is answered 503 with `Retry-After` while
    /// the in-flight composition runs to completion and the next request
    /// queues behind it: the engine has no cancellation seam.
    ///
    /// Returns the composed segments and the instant the worker picked the
    /// request up, the queue-wait boundary the request log records.
    ///
    /// # Errors
    ///
    /// A full queue or an over-wait answers 429 `rate_limit_error` with
    /// `Retry-After`; the inference deadline and the fault latch answer 503
    /// `unavailable` with `Retry-After`; an engine-call error answers its own
    /// error (500) and latches.
    pub async fn compose(
        &self,
        engine: Arc<dyn Transcriber>,
        audio: DecodedAudio,
        options: TranscriptionOptions,
    ) -> Result<(Vec<TranscribedSegment>, Instant), ApiError> {
        self.refuse_if_latched()?;
        self.ensure_worker();
        let (picked_up_tx, picked_up_rx) = oneshot::channel();
        let (reply_tx, reply_rx) = oneshot::channel();
        self.submit(Job::Compose {
            engine,
            audio,
            options,
            picked_up: picked_up_tx,
            reply: reply_tx,
        })?;
        let picked_up = self.wait_for_pickup(picked_up_rx).await?;
        match timeout(self.limits.max_inference, reply_rx).await {
            Ok(Ok(result)) => result.map(|segments| (segments, picked_up)),
            // The worker is gone without answering; a server fault.
            Ok(Err(_)) | Err(_) => Err(ApiError::unavailable(RETRY_AFTER_SECONDS)),
        }
    }

    /// Begin a streaming transcription behind the queue.
    ///
    /// The returned response's body carries the stream; the writer task
    /// bounds each response write with [`AdmissionLimits::max_write`] and the
    /// stream's total life with [`AdmissionLimits::max_inference`]. The
    /// queue-wait deadline is enforced here, before the response exists.
    ///
    /// # Errors
    ///
    /// A full queue or an over-wait answers 429 `rate_limit_error` with
    /// `Retry-After`; the fault latch answers 503 `unavailable` with
    /// `Retry-After`.
    pub async fn begin_stream(
        &self,
        engine: Arc<dyn Transcriber>,
        audio: DecodedAudio,
        options: TranscriptionOptions,
    ) -> Result<(Response, Instant), ApiError> {
        self.refuse_if_latched()?;
        self.ensure_worker();
        let (response, frames) = stream::response_and_frames();
        // Unbounded: the composition reports its windows from a blocking
        // thread and must never wait on a writer the runtime may not be
        // driving; the per-write deadline binds on the bounded frame channel.
        let (events_tx, events_rx) = mpsc::unbounded_channel();
        tokio::spawn(write_events(events_rx, frames, self.limits));
        let (picked_up_tx, picked_up_rx) = oneshot::channel();
        self.submit(Job::Stream {
            engine,
            audio,
            options,
            picked_up: picked_up_tx,
            events: events_tx,
        })?;
        let picked_up = self.wait_for_pickup(picked_up_rx).await?;
        Ok((response, picked_up))
    }

    /// Answer 503 when the server has latched unhealthy; the engine is not
    /// called again until the process restarts.
    fn refuse_if_latched(&self) -> Result<(), ApiError> {
        if self.shared.is_latched() {
            return Err(ApiError::unavailable(RETRY_AFTER_SECONDS));
        }
        Ok(())
    }

    /// Enqueue one unit of work, refusing 429 immediately when the queue is
    /// full.
    fn submit(&self, job: Job) -> Result<(), ApiError> {
        self.queue
            .try_send(job)
            .map_err(|_| ApiError::rate_limited(RETRY_AFTER_SECONDS))
    }

    /// Wait for the worker to pick the request up: a request the worker
    /// refuses at pickup after the latch answers 503 with `Retry-After`, and
    /// an over-wait answers 429 at the queue-wait deadline.
    async fn wait_for_pickup(
        &self,
        picked_up: oneshot::Receiver<Instant>,
    ) -> Result<Instant, ApiError> {
        match timeout(self.limits.max_queue_wait, picked_up).await {
            Ok(Ok(picked_up)) => Ok(picked_up),
            // The worker refused the request at pickup after the fault latched,
            // or it is gone.
            Ok(Err(_)) => Err(ApiError::unavailable(RETRY_AFTER_SECONDS)),
            Err(_) => Err(ApiError::rate_limited(RETRY_AFTER_SECONDS)),
        }
    }

    /// Start the worker on first use. Called from request handlers, where a
    /// runtime is present.
    fn ensure_worker(&self) {
        let rx = self
            .shared
            .worker_rx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(rx) = rx {
            tokio::spawn(worker_loop(rx, Arc::clone(&self.shared)));
        }
    }
}

/// The single worker: own each engine call in queue order, run every
/// composition to completion, and latch the first fault.
async fn worker_loop(mut rx: mpsc::Receiver<Job>, shared: Arc<Shared>) {
    while let Some(job) = rx.recv().await {
        if shared.is_latched() {
            // A request queued before the latch is refused at pickup: its
            // handler answers the latched 503 without another engine call.
            drop(job);
            continue;
        }
        match job {
            Job::Compose {
                engine,
                audio,
                options,
                picked_up,
                reply,
            } => {
                let _ = picked_up.send(Instant::now());
                let result =
                    tokio::task::spawn_blocking(move || engine.transcribe(&audio, &options))
                        .await
                        .unwrap_or_else(|join| Err(ApiError::internal_with_source(join)));
                if result.is_err() {
                    shared.latch();
                }
                let _ = reply.send(result);
            }
            Job::Stream {
                engine,
                audio,
                options,
                picked_up,
                events,
            } => {
                let _ = picked_up.send(Instant::now());
                let outcome = tokio::task::spawn_blocking(move || {
                    stream::run_streaming(engine, audio, options, events)
                })
                .await
                .unwrap_or_else(|join| Err(ApiError::internal_with_source(join)));
                if outcome.is_err() {
                    shared.latch();
                }
            }
        }
    }
}

/// Relay a streaming composition's events into the response body: one SSE
/// data frame per event, each frame's send bounded by the per-write deadline
/// and the stream's total life bounded by the inference deadline. A stalled
/// write is abandoned at its deadline, a deadline hit mid-stream ends the
/// stream (the status is already sent, so no error body follows), and an
/// engine error ends the stream without a done event. Dropping the frame
/// channel ends the body; dropping the event channel frees the composition's
/// sender, which still runs to completion against the failed sends.
async fn write_events(
    mut events: mpsc::UnboundedReceiver<StreamItem>,
    frames: mpsc::Sender<String>,
    limits: AdmissionLimits,
) {
    let deadline = Instant::now() + limits.max_inference;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let item = match timeout(remaining, events.recv()).await {
            Ok(Some(item)) => item,
            // The inference deadline ended the stream's life, or the
            // composition ended and closed the channel.
            _ => break,
        };
        let frame = match item {
            StreamItem::Delta(payload) | StreamItem::Done(payload) => stream::data_frame(&payload),
            StreamItem::Failed => break,
        };
        match timeout(remaining.min(limits.max_write), frames.send(frame)).await {
            Ok(Ok(())) => {}
            // The stalled write is abandoned at the per-write deadline, or
            // the client is gone.
            _ => break,
        }
    }
}
