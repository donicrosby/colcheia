//! Probe proofs: `GET /health` and `GET /ready` over the shared serving
//! state, through the `Transcriber` seam and without a device.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::{to_bytes, Body, Bytes};
use axum::http::header::{HeaderName, CACHE_CONTROL, CONTENT_TYPE};
use axum::http::{HeaderMap, Method, Request, StatusCode};
use colcheia_audio_server::admit::{Admission, AdmissionLimits};
use colcheia_audio_server::auth::Auth;
use colcheia_audio_server::error::ApiError;
use colcheia_audio_server::intake::DecodedAudio;
use colcheia_audio_server::probes::ServingState;
use colcheia_audio_server::validate::TranscriptionOptions;
use colcheia_audio_server::{router_with_admission, Transcriber};
use colcheia_executor::TranscribedSegment;
use tower::ServiceExt as _;

const BOUNDARY: &str = "colcheia-probes-boundary";

fn tiny_wav() -> Vec<u8> {
    let samples: Vec<i16> = (0..1600).map(|index| (index % 64) as i16 * 100).collect();
    let data_len = (samples.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + samples.len() * 2);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&16000u32.to_le_bytes());
    wav.extend_from_slice(&32000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(
        &samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    wav
}

fn multipart_body(fields: &[(&str, &str)]) -> (String, Vec<u8>) {
    let mut body = Vec::new();
    body.extend_from_slice(
        format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"tiny.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes(),
    );
    body.extend_from_slice(&tiny_wav());
    body.extend_from_slice(b"\r\n");
    for (name, value) in fields {
        body.extend_from_slice(
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(value.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={BOUNDARY}"), body)
}

struct Stub {
    calls: AtomicUsize,
}

impl Transcriber for Stub {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(vec![TranscribedSegment {
            start: 0.0,
            end: 1.0,
            text: "ok".to_owned(),
        }])
    }
}

fn stub() -> Arc<dyn Transcriber> {
    Arc::new(Stub {
        calls: AtomicUsize::new(0),
    })
}

fn app(serving: ServingState) -> axum::Router {
    router_with_admission(
        stub(),
        Auth::unauthed(),
        Admission::with_serving_state(AdmissionLimits::default(), serving),
    )
}

async fn request(
    app: &axum::Router,
    method: Method,
    path: &str,
    headers: &[(&str, &str)],
    body: Body,
) -> (StatusCode, HeaderMap, Bytes) {
    let mut builder = Request::builder().method(method).uri(path);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let response = app
        .clone()
        .oneshot(builder.body(body).expect("the request is well formed"))
        .await
        .expect("the router responds");
    let status = response.status();
    let headers = response.headers().clone();
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the body collects");
    (status, headers, body)
}

async fn get(app: &axum::Router, path: &str) -> (StatusCode, HeaderMap, Bytes) {
    request(app, Method::GET, path, &[], Body::empty()).await
}

fn text<'a>(headers: &'a HeaderMap, name: &HeaderName) -> Option<&'a str> {
    headers.get(name).and_then(|value| value.to_str().ok())
}

#[tokio::test]
async fn health_is_healthy_when_ready() {
    let app = app(ServingState::ready());
    let (status, headers, body) = get(&app, "/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_ref(), b"healthy");
    assert_eq!(
        text(&headers, &CONTENT_TYPE),
        Some("text/plain; charset=utf-8")
    );
}

#[tokio::test]
async fn ready_is_ready_when_loaded() {
    let app = app(ServingState::ready());
    let (status, headers, body) = get(&app, "/ready").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_ref(), b"ready");
    assert_eq!(
        text(&headers, &CONTENT_TYPE),
        Some("text/plain; charset=utf-8")
    );
}

#[tokio::test]
async fn health_carries_no_store() {
    let app = app(ServingState::ready());
    let (_, headers, _) = get(&app, "/health").await;
    assert_eq!(text(&headers, &CACHE_CONTROL), Some("no-store"));
}

#[tokio::test]
async fn ready_carries_no_store() {
    let app = app(ServingState::ready());
    let (_, headers, _) = get(&app, "/ready").await;
    assert_eq!(text(&headers, &CACHE_CONTROL), Some("no-store"));
}

#[tokio::test]
async fn probe_methods_are_405() {
    let app = app(ServingState::ready());
    for path in ["/health", "/ready"] {
        for method in [Method::POST, Method::PUT, Method::DELETE, Method::PATCH] {
            let (status, _, _) = request(&app, method.clone(), path, &[], Body::empty()).await;
            assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED, "{method} {path}");
        }
        // HEAD answers as GET does, with the body stripped.
        let (status, _, body) = request(&app, Method::HEAD, path, &[], Body::empty()).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.is_empty());
    }
}

#[tokio::test]
async fn probes_answer_without_a_token() {
    let app = router_with_admission(
        stub(),
        Auth::authed("probe-token".into()),
        Admission::with_serving_state(AdmissionLimits::default(), ServingState::ready()),
    );
    for (path, word) in [("/health", "healthy"), ("/ready", "ready")] {
        let (status, _, body) = get(&app, path).await;
        assert_eq!(status, StatusCode::OK, "{path}");
        assert_eq!(body.as_ref(), word.as_bytes());
    }
    // Every served path keeps the token requirement.
    let (status, _, _) = get(&app, "/v1/models").await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, _, _) = request(
        &app,
        Method::GET,
        "/v1/models",
        &[("authorization", "Bearer probe-token")],
        Body::empty(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

/// The engine behind the load test: the first call signals its start and
/// holds until the test releases it, occupying the single worker.
struct BlockingStub {
    started: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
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
        Ok(vec![TranscribedSegment {
            start: 0.0,
            end: 1.0,
            text: "held".to_owned(),
        }])
    }
}

#[tokio::test]
async fn load_does_not_change_readiness() {
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let engine: Arc<dyn Transcriber> = Arc::new(BlockingStub {
        started: Mutex::new(Some(started_tx)),
        release: Mutex::new(Some(release_rx)),
        calls: Arc::new(AtomicUsize::new(0)),
    });
    let app = router_with_admission(
        engine,
        Auth::unauthed(),
        Admission::with_serving_state(AdmissionLimits::default(), ServingState::ready()),
    );

    let (content_type, body) = multipart_body(&[("model", "whisper-1")]);
    let in_flight = tokio::spawn({
        let app = app.clone();
        async move {
            request(
                &app,
                Method::POST,
                "/v1/audio/transcriptions",
                &[("content-type", content_type.as_str())],
                Body::from(body),
            )
            .await
        }
    });
    started_rx.await.expect("the request reached the engine");

    // A request is in flight on the single worker; readiness is unchanged.
    let (status, _, body) = get(&app, "/ready").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_ref(), b"ready");

    release_tx.send(()).expect("the worker is released");
    let (status, _, _) = in_flight.await.expect("the request task finishes");
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn the_models_list_names_no_probe_path() {
    let app = app(ServingState::ready());
    let (status, _, body) = get(&app, "/v1/models").await;
    assert_eq!(status, StatusCode::OK);
    let list = String::from_utf8(body.to_vec()).expect("the listing is UTF-8");
    assert!(!list.contains("/health"), "{list}");
    assert!(!list.contains("/ready"), "{list}");
}

#[tokio::test]
async fn latched_health_is_unhealthy() {
    let serving = ServingState::ready();
    serving.latch();
    let app = app(serving);
    let (status, headers, body) = get(&app, "/health").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body.as_ref(), b"unhealthy");
    assert_eq!(text(&headers, &CACHE_CONTROL), Some("no-store"));
}

#[tokio::test]
async fn latched_ready_is_unhealthy() {
    let serving = ServingState::ready();
    serving.latch();
    let app = app(serving);
    let (status, headers, body) = get(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body.as_ref(), b"unhealthy");
    assert_eq!(text(&headers, &CACHE_CONTROL), Some("no-store"));
}

#[tokio::test]
async fn starting_readiness_waits_for_the_load() {
    let serving = ServingState::starting();
    let app = app(serving.clone());

    // During the load liveness is healthy and readiness is starting.
    let (status, _, body) = get(&app, "/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_ref(), b"healthy");
    let (status, _, body) = get(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body.as_ref(), b"starting");

    // The same instance becomes ready once its engine is loaded.
    serving.mark_ready();
    let (status, _, body) = get(&app, "/ready").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_ref(), b"ready");
}

#[tokio::test]
async fn stopping_readiness_is_stopping() {
    let serving = ServingState::ready();
    let app = app(serving.clone());
    serving.begin_shutdown();

    let (status, _, body) = get(&app, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body.as_ref(), b"stopping");
    // Liveness stays healthy while the server drains.
    let (status, _, body) = get(&app, "/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_ref(), b"healthy");
}
