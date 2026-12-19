use std::sync::{Arc, Mutex};

use axum::body::{to_bytes, Body};
use axum::http::header::CONTENT_TYPE;
use axum::http::{Method, Request, StatusCode};
use colcheia_audio_server::encode;
use colcheia_audio_server::error::ApiError;
use colcheia_audio_server::intake::{DecodedAudio, IntakeLimits};
use colcheia_audio_server::models::model_list;
use colcheia_audio_server::validate::TranscriptionOptions;
use colcheia_audio_server::{router, Transcriber};
use colcheia_whisper::TranscribedSegment;
use serde_json::Value;
use tower::ServiceExt;

const BOUNDARY: &str = "colcheia-endpoint-boundary";

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/tests/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("the committed audio fixture is readable")
}

struct StubTranscriber {
    _calls: Arc<Mutex<usize>>,
    segments: Vec<TranscribedSegment>,
    fail: bool,
}

impl StubTranscriber {
    fn new() -> Self {
        Self {
            _calls: Arc::new(Mutex::new(0)),
            segments: vec![
                TranscribedSegment {
                    start: 0.12,
                    end: 0.76,
                    text: "Good morning.".to_owned(),
                },
                TranscribedSegment {
                    start: 0.81,
                    end: 1.54,
                    text: "How are you?".to_owned(),
                },
            ],
            fail: false,
        }
    }

    fn failing() -> Self {
        Self {
            fail: true,
            ..Self::new()
        }
    }
}

impl Transcriber for StubTranscriber {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        *self._calls.lock().expect("stub call counter") += 1;
        if self.fail {
            Err(ApiError::internal())
        } else {
            Ok(self.segments.clone())
        }
    }
}

fn multipart_body(format: &str) -> (String, Vec<u8>) {
    multipart_body_with_file(format, &fixture("passage.wav"))
}

fn multipart_body_with_file(format: &str, audio: &[u8]) -> (String, Vec<u8>) {
    let mut body = Vec::new();
    let mut field = |name: &str, value: &str| {
        body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(value.as_bytes());
        body.extend_from_slice(b"\r\n");
    };
    field("model", "whisper-1");
    field("response_format", format);
    body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"passage.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
    );
    body.extend_from_slice(audio);
    body.extend_from_slice(b"\r\n");
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={BOUNDARY}"), body)
}

async fn post_request(
    content_type: &str,
    body: Vec<u8>,
    stub: StubTranscriber,
) -> axum::response::Response {
    router(Arc::new(stub))
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(CONTENT_TYPE, content_type)
                .body(Body::from(body))
                .expect("the request is well formed"),
        )
        .await
        .expect("the router responds")
}

async fn post_format(format: &str, stub: StubTranscriber) -> axum::response::Response {
    let (content_type, body) = multipart_body(format);
    post_request(&content_type, body, stub).await
}

async fn assert_error_envelope(
    response: axum::response::Response,
    status: StatusCode,
    error_type: &str,
    code: Option<&str>,
    param: Option<&str>,
) {
    assert_eq!(response.status(), status);
    assert_eq!(response.headers()[CONTENT_TYPE], "application/json");
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the response body is readable");
    let actual: Value = serde_json::from_slice(&body).expect("the error envelope is JSON");
    assert_eq!(
        actual,
        serde_json::json!({
            "error": {
                "message": actual["error"]["message"].clone(),
                "type": error_type,
                "code": code,
                "param": param,
            }
        })
    );
    assert!(
        actual["error"]["message"]
            .as_str()
            .is_some_and(|message| !message.is_empty()),
        "error message should be present"
    );
}

#[tokio::test]
async fn missing_file_is_400() {
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"model\"\r\n\r\n");
    body.extend_from_slice(b"whisper-1\r\n");
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    let response = post_request(
        &format!("multipart/form-data; boundary={BOUNDARY}"),
        body,
        StubTranscriber::new(),
    )
    .await;
    assert_error_envelope(
        response,
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        None,
        Some("file"),
    )
    .await;
}

#[tokio::test]
async fn undecodable_upload_is_415() {
    let bytes = fixture("passage.opus");
    assert!(!bytes.is_empty(), "the committed refused fixture exists");
    let (content_type, body) = multipart_body_with_file("json", &bytes);
    let response = post_request(&content_type, body, StubTranscriber::new()).await;
    assert_error_envelope(
        response,
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        "invalid_request_error",
        Some("unsupported_audio_format"),
        Some("file"),
    )
    .await;
}

#[tokio::test]
async fn unknown_model_is_404() {
    let (content_type, mut body) = multipart_body("json");
    let model_start = body
        .windows(b"whisper-1".len())
        .position(|window| window == b"whisper-1")
        .expect("the model field is present");
    body.splice(
        model_start..model_start + b"whisper-1".len(),
        b"no-such-model".iter().copied(),
    );
    let response = post_request(&content_type, body, StubTranscriber::new()).await;
    assert_error_envelope(
        response,
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        Some("model_not_found"),
        Some("model"),
    )
    .await;
}

#[tokio::test]
async fn unsupported_response_format_is_400() {
    let (content_type, body) = multipart_body("unsupported");
    let response = post_request(&content_type, body, StubTranscriber::new()).await;
    assert_error_envelope(
        response,
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        None,
        Some("response_format"),
    )
    .await;
}

#[tokio::test]
async fn oversize_body_is_413_in_the_envelope() {
    let audio = fixture("passage.wav");
    let repeated = audio.repeat((IntakeLimits::DEFAULT_MAX_BODY_BYTES + 8192) / audio.len() + 1);
    let (content_type, body) = multipart_body_with_file("json", &repeated);
    let response = post_request(&content_type, body, StubTranscriber::new()).await;
    assert_error_envelope(
        response,
        StatusCode::PAYLOAD_TOO_LARGE,
        "invalid_request_error",
        Some("payload_too_large"),
        Some("file"),
    )
    .await;
}

#[tokio::test]
async fn unknown_path_is_404() {
    let response = router(Arc::new(StubTranscriber::new()))
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/missing")
                .body(Body::empty())
                .expect("the request is well formed"),
        )
        .await
        .expect("the router responds");
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the response body is readable");
    assert!(body.is_empty(), "the router's 404 response has no body");
}

#[tokio::test]
async fn wrong_method_is_405() {
    let response = router(Arc::new(StubTranscriber::new()))
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/audio/transcriptions")
                .body(Body::empty())
                .expect("the request is well formed"),
        )
        .await
        .expect("the router responds");
    assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the response body is readable");
    assert!(body.is_empty(), "the router's 405 response has no body");
}

#[tokio::test]
async fn engine_failure_is_500_in_the_envelope() {
    let response = post_format("json", StubTranscriber::failing()).await;
    assert_error_envelope(
        response,
        StatusCode::INTERNAL_SERVER_ERROR,
        "server_error",
        None,
        None,
    )
    .await;
}

#[tokio::test]
async fn json_response_carries_the_transcript() {
    let stub = StubTranscriber::new();
    let expected = encode::json_body(&stub.segments).expect("the stub transcript serializes");
    let response = post_format("json", stub).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[CONTENT_TYPE], "application/json");
    assert!(response.headers().get("x-request-id").is_none());
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the response body is readable");
    assert_eq!(body.as_ref(), expected.as_bytes());
}

#[tokio::test]
async fn text_srt_vtt_responses() {
    for (format, content_type) in [
        ("text", "text/plain; charset=utf-8"),
        ("srt", "application/x-subrip"),
        ("vtt", "text/vtt"),
    ] {
        let response = post_format(format, StubTranscriber::new()).await;
        assert_eq!(response.status(), StatusCode::OK, "{format}");
        assert_eq!(response.headers()[CONTENT_TYPE], content_type, "{format}");
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the response body is readable");
        let body = std::str::from_utf8(&body).expect("the encoded response is UTF-8");
        match format {
            "text" => assert_eq!(body, "Good morning.How are you?"),
            "srt" => assert!(body.starts_with("1\n00:00:00,120 --> 00:00:00,760\nGood morning.")),
            "vtt" => assert!(
                body.starts_with("WEBVTT\n\n1\n00:00:00.120 --> 00:00:00.760\nGood morning.")
            ),
            _ => unreachable!(),
        }
    }
}

#[tokio::test]
async fn models_route_lists_the_models() {
    let response = router(Arc::new(StubTranscriber::new()))
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/models")
                .body(Body::empty())
                .expect("the request is well formed"),
        )
        .await
        .expect("the router responds");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[CONTENT_TYPE], "application/json");
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the response body is readable");
    let actual: Value = serde_json::from_slice(&body).expect("the model list is JSON");
    assert_eq!(
        actual,
        serde_json::to_value(model_list()).expect("the model list serializes")
    );
}
