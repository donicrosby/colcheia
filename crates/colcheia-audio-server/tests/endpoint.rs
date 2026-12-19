use std::sync::{Arc, Mutex};

use axum::body::{to_bytes, Body};
use axum::http::header::CONTENT_TYPE;
use axum::http::{Method, Request, StatusCode};
use colcheia_audio_server::encode;
use colcheia_audio_server::error::ApiError;
use colcheia_audio_server::intake::DecodedAudio;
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
        Ok(self.segments.clone())
    }
}

fn multipart_body(format: &str) -> (String, Vec<u8>) {
    let audio = fixture("passage.wav");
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
    body.extend_from_slice(&audio);
    body.extend_from_slice(b"\r\n");
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={BOUNDARY}"), body)
}

async fn post_format(format: &str, stub: StubTranscriber) -> axum::response::Response {
    let (content_type, body) = multipart_body(format);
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
