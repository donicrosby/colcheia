//! The bearer-token gate over every route: when the gate is armed, a request
//! without the token or with a wrong token is answered 401 and never reaches
//! a route, and a request with the matching token is served.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use colcheia_audio_server::auth::AuthGate;
use colcheia_audio_server::error::ApiError;
use colcheia_audio_server::intake::DecodedAudio;
use colcheia_audio_server::validate::TranscriptionOptions;
use colcheia_audio_server::{router_with_auth, Transcriber};
use colcheia_executor::TranscribedSegment;
use tower::ServiceExt;

const TOKEN: &str = "the-configured-bearer-token";

struct StubTranscriber;

impl Transcriber for StubTranscriber {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        Ok(Vec::new())
    }
}

fn armed_app() -> axum::Router {
    router_with_auth(
        Arc::new(StubTranscriber),
        colcheia_audio_server::log::RequestLogger::to_stderr(),
        AuthGate::armed(TOKEN.into()),
    )
}

async fn get(app: axum::Router, authorization: Option<&str>) -> axum::response::Response {
    let mut request = Request::builder().uri("/v1/models");
    if let Some(authorization) = authorization {
        request = request.header("Authorization", authorization);
    }
    app.oneshot(
        request
            .body(Body::empty())
            .expect("the request is well formed"),
    )
    .await
    .expect("the router responds")
}

#[tokio::test]
async fn token_required_when_configured() {
    let app = armed_app();

    let missing = get(app.clone(), None).await;
    assert_eq!(missing.status(), StatusCode::UNAUTHORIZED);

    let answered = get(app, Some(&format!("Bearer {TOKEN}"))).await;
    assert_eq!(answered.status(), StatusCode::OK);
}

#[tokio::test]
async fn wrong_token_is_401() {
    let app = armed_app();

    let wrong = "a-token-that-is-not-the-configured-one";
    let answered = get(app, Some(&format!("Bearer {wrong}"))).await;
    assert_eq!(answered.status(), StatusCode::UNAUTHORIZED);
    let body = axum::body::to_bytes(answered.into_body(), usize::MAX)
        .await
        .expect("the refusal body is readable");
    let body = String::from_utf8(body.to_vec()).expect("the refusal body is text");
    assert!(!body.contains(wrong));
    assert!(!body.contains(TOKEN));
}

#[tokio::test]
async fn transcription_route_is_behind_the_gate() {
    let app = armed_app();

    let answered = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .body(Body::empty())
                .expect("the request is well formed"),
        )
        .await
        .expect("the router responds");
    assert_eq!(answered.status(), StatusCode::UNAUTHORIZED);
}
