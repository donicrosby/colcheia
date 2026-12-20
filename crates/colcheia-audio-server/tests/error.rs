use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use colcheia_audio_server::error::ApiError;
use colcheia_audio_server::intake::IntakeError;
use serde_json::Value;

async fn response_envelope(response: Response) -> Value {
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the envelope body is readable");
    serde_json::from_slice(&body).expect("a JSON error envelope")
}

async fn assert_conversion_matches_intake(make_error: impl Fn() -> IntakeError) {
    let error = make_error();
    let intake_status = error.status();
    let api_error = ApiError::from(error);
    assert_eq!(api_error.status(), intake_status);

    let intake_envelope = response_envelope(make_error().into_response()).await;
    let api_envelope = response_envelope(api_error.into_response()).await;
    assert_eq!(api_envelope, intake_envelope);
}

#[tokio::test]
async fn malformed_multipart_conversion_matches_intake_error() {
    assert_conversion_matches_intake(|| IntakeError::MalformedMultipart).await;
}

#[tokio::test]
async fn missing_file_conversion_matches_intake_error() {
    assert_conversion_matches_intake(|| IntakeError::MissingFile).await;
}

#[tokio::test]
async fn repeated_file_conversion_matches_intake_error() {
    assert_conversion_matches_intake(|| IntakeError::SecondFile).await;
}

#[tokio::test]
async fn too_many_fields_conversion_matches_intake_error() {
    assert_conversion_matches_intake(|| IntakeError::TooManyFields {
        field: "language".to_owned(),
        limit: 2,
    })
    .await;
}

#[tokio::test]
async fn non_file_field_over_cap_conversion_matches_intake_error() {
    assert_conversion_matches_intake(|| IntakeError::FieldTooLarge {
        field: "language".to_owned(),
        limit: 32,
    })
    .await;
}

#[tokio::test]
async fn body_over_cap_conversion_matches_intake_error() {
    assert_conversion_matches_intake(|| IntakeError::BodyTooLarge { limit_bytes: 1024 }).await;
}

#[tokio::test]
async fn too_long_conversion_matches_intake_error() {
    assert_conversion_matches_intake(|| IntakeError::TooLong {
        seconds: 12.3,
        limit_seconds: 10.0,
        packets_consumed: 7,
    })
    .await;
}

#[tokio::test]
async fn too_slow_conversion_matches_intake_error() {
    assert_conversion_matches_intake(|| IntakeError::TooSlow { seconds: 60.0 }).await;
}

#[tokio::test]
async fn unsupported_conversion_matches_intake_error() {
    assert_conversion_matches_intake(|| IntakeError::Unsupported {
        detail: "decoder detail".to_owned(),
    })
    .await;
}

#[tokio::test]
async fn capacity_exceeded_conversion_matches_intake_error() {
    assert_conversion_matches_intake(|| IntakeError::CapacityExceeded).await;
}

#[tokio::test]
async fn resample_failed_conversion_matches_intake_error() {
    assert_conversion_matches_intake(|| IntakeError::ResampleFailed).await;
}

#[test]
fn intake_timeout_has_the_documented_error_fields() {
    let error = ApiError::intake_timeout(60.0);
    assert_eq!(error.status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(error.error_type(), "invalid_request_error");
    assert_eq!(error.code(), None);
    assert_eq!(error.param(), Some("file"));
    assert_eq!(error.message(), "the upload did not finish within 60 s");
}
