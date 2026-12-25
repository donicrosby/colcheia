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

/// A wrong token of the same length as the configured one is refused
/// through the same 401 path as a missing token.
#[tokio::test]
async fn wrong_token_is_401() {
    let response = armed_app()
        .oneshot(
            Request::post("/v1/audio/transcriptions")
                .header(
                    axum::http::header::AUTHORIZATION,
                    "Bearer correct-horse-battery-staplx",
                )
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body = response.into_body();
    let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(
        !text.contains(TOKEN),
        "the 401 body must not echo the presented token: {text}"
    );
}

/// A wrong token of a different length than the configured one is refused
/// through the same 401 path, so the gate answers the same to every wrong
/// token whatever its length.
#[tokio::test]
async fn wrong_length_token_is_401() {
    let response = armed_app()
        .oneshot(
            Request::post("/v1/audio/transcriptions")
                .header(axum::http::header::AUTHORIZATION, "Bearer wrong")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body = response.into_body();
    let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(
        !text.contains(TOKEN),
        "the 401 body must not echo the presented token: {text}"
    );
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
