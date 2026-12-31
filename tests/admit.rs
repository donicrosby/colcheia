//! Admission proofs: the bounded queue, the deadlines and the fault latch,
//! through the `Transcriber` seam with the deadlines shortened.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body, Bytes};
use axum::http::{header::RETRY_AFTER, Method, Request, StatusCode};
use colcheia::server::admit::{Admission, AdmissionLimits};
use colcheia::server::auth::Auth;
use colcheia::server::error::ApiError;
use colcheia::server::intake::DecodedAudio;
use colcheia::server::shutdown::Shutdown;
use colcheia::server::validate::TranscriptionOptions;
use colcheia::server::{router_with_admission, Transcriber};
use colcheia_executor::TranscribedSegment;
use serde_json::Value;
use tokio::sync::oneshot;
use tokio::task::JoinSet;
use tower::ServiceExt as _;

const BOUNDARY: &str = "XTESTBOUNDARY";

/// A short PCM WAV so intake stays in the milliseconds and the admission
/// behavior is what the request times.
fn tiny_wav() -> Vec<u8> {
    let sample_rate = 16_000u32;
    let seconds = 1u32;
    let data_len = sample_rate * seconds * 2;
    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    bytes.resize(bytes.len() + data_len as usize, 0);
    bytes
}

fn multipart_body(fields: &[(&str, &str)]) -> (String, Vec<u8>) {
    multipart_with_audio(fields, &tiny_wav())
}

fn multipart_with_audio(fields: &[(&str, &str)], audio: &[u8]) -> (String, Vec<u8>) {
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(value.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"tone.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
    );
    body.extend_from_slice(audio);
    body.extend_from_slice(b"\r\n");
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={BOUNDARY}"), body)
}

async fn post(
    app: axum::Router,
    fields: &[(&str, &str)],
) -> (StatusCode, axum::http::HeaderMap, Bytes) {
    post_audio(app, fields, &tiny_wav()).await
}

async fn post_audio(
    app: axum::Router,
    fields: &[(&str, &str)],
    audio: &[u8],
) -> (StatusCode, axum::http::HeaderMap, Bytes) {
    let (content_type, body) = multipart_with_audio(fields, audio);
    let response = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(axum::http::header::CONTENT_TYPE, content_type)
                .body(Body::from(body))
                .expect("the request is well formed"),
        )
        .await
        .expect("the router responds");
    let status = response.status();
    let headers = response.headers().clone();
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the body collects");
    (status, headers, body)
}

async fn probe(app: axum::Router, path: &str) -> (StatusCode, Bytes) {
    let response = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(path)
                .body(Body::empty())
                .expect("the request is well formed"),
        )
        .await
        .expect("the router responds");
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the body collects");
    (status, body)
}

fn app(engine: Arc<dyn Transcriber>, limits: AdmissionLimits) -> axum::Router {
    router_with_admission(
        engine,
        Auth::unauthed(),
        Admission::new(limits, Shutdown::new()),
    )
}

fn segment(start: f64, end: f64, text: &str) -> TranscribedSegment {
    TranscribedSegment {
        start,
        end,
        text: text.to_owned(),
    }
}

/// The engine behind the queue tests: the first call signals its start and
/// holds until the test releases it, occupying the single worker; later
/// calls answer immediately.
struct BlockingStub {
    started: Mutex<Option<oneshot::Sender<()>>>,
    release: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    calls: Arc<AtomicUsize>,
}

impl Transcriber for BlockingStub {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            if let Some(started) = self.started.lock().expect("started").take() {
                let _ = started.send(());
            }
            self.release
                .lock()
                .expect("release")
                .take()
                .expect("the first call holds the worker")
                .recv()
                .expect("the test releases the worker");
        }
        Ok(vec![segment(0.0, 1.0, "held")])
    }
}

#[tokio::test]
async fn queue_overflow_is_429() {
    let (started_tx, started_rx) = oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let calls = Arc::new(AtomicUsize::new(0));
    let engine = Arc::new(BlockingStub {
        started: Mutex::new(Some(started_tx)),
        release: Mutex::new(Some(release_rx)),
        calls: Arc::clone(&calls),
    });
    let app = app(engine, AdmissionLimits::default());
    let mut set = JoinSet::new();

    // One request occupies the worker; its engine call is the hold.
    set.spawn({
        let app = app.clone();
        async move { post(app, &[("model", "whisper-1")]).await }
    });
    started_rx.await.expect("the engine call starts");

    // Eight more fill the queue of 8; the ninth finds it full. The
    // submissions are spaced so each request clears the intake slots before
    // the next arrives — the 429 is the queue's, not the intake's.
    for _ in 0..9 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        set.spawn({
            let app = app.clone();
            async move { post(app, &[("model", "whisper-1")]).await }
        });
    }

    // The overflow refusal is immediate: it arrives while the engine is
    // still held, and the engine has been called exactly once.
    let (status, headers, _body) = set
        .join_next()
        .await
        .expect("the refused request answers")
        .expect("the request completes");
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(headers.get(RETRY_AFTER).expect("a retry hint"), "30");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "the refused request never reached the engine"
    );

    // The nine admitted requests are served once the worker is released.
    release_tx.send(()).expect("the worker is held");
    let mut served = 0;
    while let Some(result) = set.join_next().await {
        let (status, _headers, _body) = result.expect("the request completes");
        assert_eq!(status, StatusCode::OK);
        served += 1;
    }
    assert_eq!(served, 9);
}

#[tokio::test]
async fn queue_wait_timeout_is_429() {
    let (started_tx, started_rx) = oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let engine = Arc::new(BlockingStub {
        started: Mutex::new(Some(started_tx)),
        release: Mutex::new(Some(release_rx)),
        calls: Arc::new(AtomicUsize::new(0)),
    });
    let limits = AdmissionLimits {
        max_queue_wait: Duration::from_millis(500),
        ..AdmissionLimits::default()
    };
    let app = app(engine, limits);
    let mut set = JoinSet::new();

    set.spawn({
        let app = app.clone();
        async move { post(app, &[("model", "whisper-1")]).await }
    });
    started_rx.await.expect("the engine call starts");

    // The second request clears intake while the first holds the worker,
    // then waits in the queue past the shortened queue-wait deadline.
    set.spawn({
        let app = app.clone();
        async move { post(app, &[("model", "whisper-1")]).await }
    });
    let (status, headers, body) = set
        .join_next()
        .await
        .expect("the over-wait answers")
        .expect("the request completes");
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(headers.get(RETRY_AFTER).expect("a retry hint"), "30");
    let body: Value = serde_json::from_slice(&body).expect("an error envelope");
    assert_eq!(body["error"]["type"], "rate_limit_error");

    release_tx.send(()).expect("the worker is held");
    let (status, _headers, _body) = set
        .join_next()
        .await
        .expect("the held request answers")
        .expect("the request completes");
    assert_eq!(status, StatusCode::OK);
}

/// The engine behind the inference-deadline test: a slow composition that
/// records its completion.
struct SleepingStub {
    delay: Duration,
    completed: Arc<AtomicBool>,
}

impl Transcriber for SleepingStub {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        std::thread::sleep(self.delay);
        self.completed.store(true, Ordering::SeqCst);
        Ok(vec![segment(0.0, 1.0, "slow")])
    }
}

#[tokio::test]
async fn inference_deadline_is_503() {
    let completed = Arc::new(AtomicBool::new(false));
    let engine = Arc::new(SleepingStub {
        delay: Duration::from_millis(2_500),
        completed: Arc::clone(&completed),
    });
    let limits = AdmissionLimits {
        max_inference: Duration::from_millis(300),
        ..AdmissionLimits::default()
    };
    let app = app(engine, limits);

    let started = Instant::now();
    let (status, headers, _body) = post(app, &[("model", "whisper-1")]).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(headers.get(RETRY_AFTER).expect("a retry hint"), "30");
    assert!(
        started.elapsed() < Duration::from_millis(1_500),
        "the request is answered at its deadline, not held to the composition's end"
    );

    // The in-flight composition still runs to completion; the next request
    // queues behind it.
    for _ in 0..50 {
        if completed.load(Ordering::SeqCst) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("the composition must run to completion after the deadline answers");
}

/// The engine behind the fault-latch test: every call fails.
struct FailingStub {
    calls: Arc<AtomicUsize>,
}

impl Transcriber for FailingStub {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(ApiError::internal())
    }
}

#[tokio::test]
async fn fault_latches_503() {
    let calls = Arc::new(AtomicUsize::new(0));
    let engine = Arc::new(FailingStub {
        calls: Arc::clone(&calls),
    });
    let app = app(engine, AdmissionLimits::default());

    // Before the fault a loaded, healthy server answers both probes healthy
    // and ready.
    let (status, body) = probe(app.clone(), "/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_ref(), b"healthy");
    let (status, body) = probe(app.clone(), "/ready").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_ref(), b"ready");

    let (status, _headers, body) = post(app.clone(), &[("model", "whisper-1")]).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    let body: Value = serde_json::from_slice(&body).expect("an error envelope");
    assert_eq!(body["error"]["type"], "server_error");

    // The fault is visible on both probes while the server stays running.
    let (status, body) = probe(app.clone(), "/health").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body.as_ref(), b"unhealthy");
    let (status, body) = probe(app.clone(), "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body.as_ref(), b"unhealthy");

    // The latch answers every later request 503 without calling the engine;
    // no recovery is attempted.
    let (status, headers, body) = post(app, &[("model", "whisper-1")]).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(headers.get(RETRY_AFTER).expect("a retry hint"), "30");
    let body: Value = serde_json::from_slice(&body).expect("an error envelope");
    assert_eq!(body["error"]["type"], "service_unavailable_error");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "the latched server never calls the engine again"
    );
}

/// The engine behind the pickup-refusal test: the first call signals its
/// start, holds until the test releases it, then fails; every call counts
/// itself, so a call after the fault is visible.
struct FaultOnceStub {
    started: Mutex<Option<oneshot::Sender<()>>>,
    release: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    calls: Arc<AtomicUsize>,
}

impl Transcriber for FaultOnceStub {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            if let Some(started) = self.started.lock().expect("started").take() {
                let _ = started.send(());
            }
            self.release
                .lock()
                .expect("release")
                .take()
                .expect("the first call holds the worker")
                .recv()
                .expect("the test releases the worker");
            return Err(ApiError::internal());
        }
        Ok(vec![segment(0.0, 1.0, "late")])
    }
}

#[tokio::test]
async fn a_fault_refuses_queued_work_at_pickup() {
    let (started_tx, started_rx) = oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let calls = Arc::new(AtomicUsize::new(0));
    let engine = Arc::new(FaultOnceStub {
        started: Mutex::new(Some(started_tx)),
        release: Mutex::new(Some(release_rx)),
        calls: Arc::clone(&calls),
    });
    let app = app(engine, AdmissionLimits::default());
    let mut set = JoinSet::new();

    // The first request occupies the worker; its engine call faults when the
    // test releases it.
    set.spawn({
        let app = app.clone();
        async move { post(app, &[("model", "whisper-1")]).await }
    });
    started_rx.await.expect("the engine call starts");

    // Two requests arrive while the first is in flight: both clear admission
    // before the latch and wait in the queue.
    for _ in 0..2 {
        set.spawn({
            let app = app.clone();
            async move { post(app, &[("model", "whisper-1")]).await }
        });
    }
    tokio::time::sleep(Duration::from_millis(200)).await;

    release_tx.send(()).expect("the worker is held");

    let mut statuses = Vec::new();
    while let Some(result) = set.join_next().await {
        let (status, _headers, _body) = result.expect("the request completes");
        statuses.push(status);
    }
    statuses.sort_by_key(|status| status.as_u16());
    assert_eq!(
        statuses,
        vec![
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::SERVICE_UNAVAILABLE,
        ],
        "the failing request answers 500 and the queued requests the latched 503"
    );

    // A later request is refused at admission and never queues.
    let (status, headers, _body) = post(app, &[("model", "whisper-1")]).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(headers.get(RETRY_AFTER).expect("a retry hint"), "30");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "the latched engine is never called again"
    );
}

/// The engine behind the validation-latch test: answers every call and counts
/// it.
struct CountingStub {
    calls: Arc<AtomicUsize>,
}

impl Transcriber for CountingStub {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(vec![segment(0.0, 1.0, "served")])
    }
}

#[tokio::test]
async fn validation_and_decode_failures_do_not_latch() {
    let calls = Arc::new(AtomicUsize::new(0));
    let app = app(
        Arc::new(CountingStub {
            calls: Arc::clone(&calls),
        }),
        AdmissionLimits::default(),
    );

    // A model id the server does not serve keeps its 404 and never reaches
    // the engine.
    let (status, _headers, body) = post(app.clone(), &[("model", "not-served")]).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let body: Value = serde_json::from_slice(&body).expect("an error envelope");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "model_not_found");

    // An upload that is not audio keeps its 4xx and never reaches the engine.
    let (status, _headers, body) = post_audio(
        app.clone(),
        &[("model", "whisper-1")],
        b"this is not an audio file",
    )
    .await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    let body: Value = serde_json::from_slice(&body).expect("an error envelope");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    // Neither refusal latched: the next valid requests are served.
    for expected in 1..=2 {
        let (status, _headers, _body) = post(app.clone(), &[("model", "whisper-1")]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(calls.load(Ordering::SeqCst), expected);
    }
}

/// The engine behind the write-deadline test: streams the given windows,
/// pausing before each so the stream's total life is configurable.
struct WindowStub {
    windows: Vec<Vec<TranscribedSegment>>,
    pause: Duration,
}

impl Transcriber for WindowStub {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        Ok(self.windows.iter().flatten().cloned().collect())
    }

    fn transcribe_streaming(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
        sink: &mut dyn FnMut(&[TranscribedSegment]),
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        for window in &self.windows {
            std::thread::sleep(self.pause);
            sink(window);
        }
        Ok(self.windows.iter().flatten().cloned().collect())
    }
}

fn events(body: &[u8]) -> Vec<Value> {
    std::str::from_utf8(body)
        .expect("the stream is utf-8 text")
        .split("\n\n")
        .filter(|frame| !frame.is_empty())
        .map(|frame| {
            serde_json::from_str::<Value>(frame.strip_prefix("data: ").expect("an SSE data frame"))
                .expect("a JSON event payload")
        })
        .collect()
}

#[tokio::test]
async fn write_deadline_is_per_write() {
    // A healthy stream whose total life (eight windows, a pause before each)
    // far exceeds the per-write deadline while every write completes: it is
    // served to completion.
    let healthy = WindowStub {
        windows: (0..8)
            .map(|index| vec![segment(index as f64, index as f64 + 1.0, "delta")])
            .collect(),
        pause: Duration::from_millis(150),
    };
    let limits = AdmissionLimits {
        max_write: Duration::from_millis(250),
        max_inference: Duration::from_secs(15),
        ..AdmissionLimits::default()
    };
    let (status, _headers, body) = post(
        app(Arc::new(healthy), limits),
        &[("model", "whisper-1"), ("stream", "true")],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let frames = events(&body);
    assert_eq!(
        frames.len(),
        9,
        "eight deltas precede the done event: the stream outlives one write deadline"
    );
    assert_eq!(
        frames.last().expect("the done event")["type"],
        "transcript.text.done"
    );

    // One stalled write is abandoned at the deadline: the client stops
    // reading, the stream ends without a done event once the write stalls,
    // and the frames already accepted stay delivered.
    let stalled = WindowStub {
        windows: (0..64)
            .map(|index| vec![segment(index as f64, index as f64 + 1.0, "delta")])
            .collect(),
        pause: Duration::from_millis(0),
    };
    let limits = AdmissionLimits {
        max_write: Duration::from_millis(250),
        max_inference: Duration::from_secs(15),
        ..AdmissionLimits::default()
    };
    let app = app(Arc::new(stalled), limits);
    let (content_type, body) = multipart_body(&[("model", "whisper-1"), ("stream", "true")]);
    let response = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(axum::http::header::CONTENT_TYPE, content_type)
                .body(Body::from(body))
                .expect("the request is well formed"),
        )
        .await
        .expect("the router responds");
    assert_eq!(response.status(), StatusCode::OK);

    // The client reads nothing for well past the per-write deadline while
    // the writer's next frame has nowhere to go.
    tokio::time::sleep(Duration::from_millis(1_500)).await;
    let started = Instant::now();
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the abandoned stream ends");
    assert!(
        started.elapsed() < Duration::from_millis(1_000),
        "the abandoned stream ends without waiting on another deadline"
    );
    let frames = events(&body);
    assert!(
        !frames.is_empty(),
        "the frames accepted before the stall stay delivered"
    );
    assert!(
        frames
            .iter()
            .all(|event| event["type"] == "transcript.text.delta"),
        "the stalled write is abandoned: no done event follows"
    );
}
