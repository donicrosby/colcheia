//! Tests for the intake module's multipart reading and request-shape caps.

#[path = "../src/intake.rs"]
mod intake;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart};
use axum::http::{header::CONTENT_TYPE, Request, StatusCode};
use axum::response::IntoResponse;
use intake::{read_upload, IntakeError, IntakeLimits};

const BOUNDARY: &str = "colcheia-intake-test-boundary";

struct Part<'a> {
    name: &'a str,
    file_name: Option<&'a str>,
    content: &'a [u8],
}

fn field<'a>(name: &'a str, content: &'a [u8]) -> Part<'a> {
    Part {
        name,
        file_name: None,
        content,
    }
}

fn file_part<'a>(content: &'a [u8]) -> Part<'a> {
    Part {
        name: "file",
        file_name: Some("audio.wav"),
        content,
    }
}

fn multipart_body(parts: &[Part<'_>]) -> Vec<u8> {
    let mut body = Vec::new();
    for part in parts {
        body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        match part.file_name {
            Some(file_name) => body.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{}\"; filename=\"{file_name}\"\r\n\
                     Content-Type: application/octet-stream\r\n\r\n",
                    part.name
                )
                .as_bytes(),
            ),
            None => body.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{}\"\r\n\r\n",
                    part.name
                )
                .as_bytes(),
            ),
        }
        body.extend_from_slice(part.content);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    body
}

async fn read(parts: &[Part<'_>], limits: &IntakeLimits) -> Result<Vec<u8>, IntakeError> {
    let mut request = Request::builder()
        .header(
            CONTENT_TYPE,
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .body(Body::from(multipart_body(parts)))
        .expect("the test request is well formed");
    // The module enforces the body cap itself; the test request carries no
    // wire-level limit of its own.
    DefaultBodyLimit::disable().apply(&mut request);
    let multipart = Multipart::from_request(request, &())
        .await
        .expect("the test body is a well-formed multipart body");
    read_upload(multipart, limits).await
}

async fn assert_refusal(
    error: IntakeError,
    expected_status: StatusCode,
    expected_code: Option<&str>,
    expected_param: Option<&str>,
) {
    let response = error.into_response();
    assert_eq!(response.status(), expected_status);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the envelope body is readable");
    let envelope: serde_json::Value =
        serde_json::from_slice(&body).expect("the envelope body is JSON");
    assert_eq!(envelope["error"]["type"], "invalid_request_error");
    assert!(
        envelope["error"]["message"].is_string(),
        "the envelope carries a message"
    );
    match expected_code {
        Some(code) => assert_eq!(envelope["error"]["code"], code),
        None => assert!(
            envelope["error"]["code"].is_null(),
            "the design names no code for this refusal"
        ),
    }
    match expected_param {
        Some(param) => assert_eq!(envelope["error"]["param"], param),
        None => assert!(
            envelope["error"]["param"].is_null(),
            "the refusal names no parameter"
        ),
    }
}

#[tokio::test]
async fn oversize_upload_is_413() {
    let content = vec![0u8; IntakeLimits::DEFAULT_MAX_BODY_BYTES + 1];
    let error = read(&[file_part(&content)], &IntakeLimits::default())
        .await
        .expect_err("a body past the cap is refused");
    assert_refusal(
        error,
        StatusCode::PAYLOAD_TOO_LARGE,
        Some("payload_too_large"),
        Some("file"),
    )
    .await;
}

#[tokio::test]
async fn field_caps_are_400() {
    let limits = IntakeLimits::default();
    let audio = b"RIFF\x00\x00\x00\x00WAVEfmt ".as_slice();

    let error = read(&[field("language", b"en")], &limits)
        .await
        .expect_err("a request without a file part is refused");
    assert_refusal(error, StatusCode::BAD_REQUEST, None, Some("file")).await;

    let error = read(&[file_part(audio), file_part(audio)], &limits)
        .await
        .expect_err("a request with two file parts is refused");
    assert_refusal(error, StatusCode::BAD_REQUEST, None, Some("file")).await;

    let names: Vec<String> = (0..=IntakeLimits::DEFAULT_MAX_NON_FILE_FIELDS)
        .map(|index| format!("field-{index}"))
        .collect();
    let mut parts: Vec<Part<'_>> = names.iter().map(|name| field(name, b"x")).collect();
    parts.push(file_part(audio));
    let error = read(&parts, &limits)
        .await
        .expect_err("a request past the field-count cap is refused");
    assert_refusal(error, StatusCode::BAD_REQUEST, None, Some("field-32")).await;

    let long = vec![b'x'; IntakeLimits::DEFAULT_MAX_FIELD_BYTES + 1];
    let error = read(&[field("prompt", &long), file_part(audio)], &limits)
        .await
        .expect_err("a field past the field-size cap is refused");
    assert_refusal(error, StatusCode::BAD_REQUEST, None, Some("prompt")).await;
}
