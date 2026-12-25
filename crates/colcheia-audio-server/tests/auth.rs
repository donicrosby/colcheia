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

async fn unauthorized_body(app: axum::Router, authorization: Option<&str>) -> axum::body::Bytes {
    let mut request = Request::builder()
        .method("POST")
        .uri("/v1/audio/transcriptions");
    if let Some(authorization) = authorization {
        request = request.header("Authorization", authorization);
    }
    let response = app
        .oneshot(
            request
                .body(Body::empty())
                .expect("the request is well formed"),
        )
        .await
        .expect("the router responds");
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the 401 body reads")
}

#[tokio::test]
async fn token_required_when_configured() {
    let app = armed_app();

    let missing = get(app.clone(), None).await;
    assert_eq!(missing.status(), StatusCode::UNAUTHORIZED);

    let answered = get(app, Some(&format!("Bearer {TOKEN}"))).await;
    assert_eq!(answered.status(), StatusCode::OK);
}

/// A wrong token of the same length as the configured one is refused with
/// the same 401 body as a missing token: the two bodies are byte-identical,
/// so the gate's answer carries nothing of what was presented.
#[tokio::test]
async fn wrong_token_is_401() {
    let missing = unauthorized_body(armed_app(), None).await;
    let same_length =
        unauthorized_body(armed_app(), Some("Bearer the-configured-bearer-tokeX")).await;
    assert_eq!(
        missing, same_length,
        "the 401 body must be byte-identical for a missing token and a same-length wrong token: {same_length:?}"
    );
}

/// A wrong token of a different length than the configured one is refused
/// with the same 401 body as a wrong token of the same length: the bodies
/// are byte-identical whatever the presented token's length, so the gate's
/// answer carries nothing of what was presented.
#[tokio::test]
async fn wrong_length_token_is_401() {
    let same_length =
        unauthorized_body(armed_app(), Some("Bearer the-configured-bearer-tokeX")).await;
    let different_length = unauthorized_body(armed_app(), Some("Bearer wrong")).await;
    assert_eq!(
        same_length, different_length,
        "the 401 body must be byte-identical for a same-length wrong token and a different-length wrong token: {different_length:?}"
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
