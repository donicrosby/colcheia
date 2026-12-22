use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{Request, StatusCode};
use colcheia_audio_server::error::ApiError;
use colcheia_audio_server::intake::DecodedAudio;
use colcheia_audio_server::log::RequestLogger;
use colcheia_audio_server::validate::TranscriptionOptions;
use colcheia_audio_server::{router_with_logger, Transcriber};
use colcheia_whisper::TranscribedSegment;
use serde_json::Value;
use tower::ServiceExt;

const BOUNDARY: &str = "colcheia-log-boundary";
const TRANSCRIPT_SENTINEL: &str = "SENTINEL-TRANSCRIPT-7f3a9c1e";
const PROMPT_SENTINEL: &str = "SENTINEL-PROMPT-4b82d6f0";
const TOKEN_SENTINEL: &str = "SENTINEL-TOKEN-9c05a3b7";
const FILENAME_SENTINEL: &str = "SENTINEL-FILENAME-2e64b8f1";

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/tests/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("the committed audio fixture is readable")
}

struct Part<'a> {
    name: &'a str,
    value: &'a str,
}

struct FilePart<'a> {
    name: &'a str,
    filename: String,
    content_type: &'a str,
    bytes: &'a [u8],
}

fn multipart_body(parts: &[Part<'_>], files: &[FilePart<'_>]) -> Vec<u8> {
    let mut body = Vec::new();
    for part in parts {
        body.extend_from_slice(
            format!(
                "--{BOUNDARY}\r\ncontent-disposition: form-data; name=\"{}\"\r\n\r\n{}\r\n",
                part.name, part.value
            )
            .as_bytes(),
        );
    }
    for file in files {
        body.extend_from_slice(
            format!(
                "--{BOUNDARY}\r\ncontent-disposition: form-data; name=\"{}\"; filename=\"{}\"\r\ncontent-type: {}\r\n\r\n",
                file.name, file.filename, file.content_type
            )
            .as_bytes(),
        );
        body.extend_from_slice(file.bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    body
}

/// A transcriber whose transcript text carries the transcript sentinel, so a
/// response proves the sentinel really crossed the handler.
struct SentinelTranscriber;

impl Transcriber for SentinelTranscriber {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        Ok(vec![TranscribedSegment {
            start: 0.0,
            end: 1.25,
            text: format!("the caller hears {TRANSCRIPT_SENTINEL}"),
        }])
    }
}

fn request(body: Vec<u8>) -> Request<Body> {
    Request::post("/v1/audio/transcriptions")
        .header(
            CONTENT_TYPE,
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        // The token's own carrier: a request carries its credential in an
        // Authorization header, and no header value may reach the line.
        .header(AUTHORIZATION, format!("Bearer {TOKEN_SENTINEL}"))
        .body(Body::from(body))
        .expect("the test request is well formed")
}

#[tokio::test]
async fn log_lines_carry_no_content() {
    let (logger, capture) = RequestLogger::to_memory();
    let app = router_with_logger(Arc::new(SentinelTranscriber), logger);
    let wav = fixture("passage.wav");
    // The fixture's container magic: any verbatim dump of the uploaded audio
    // into a log line would carry it.
    let wav_magic = String::from_utf8(wav[..4].to_vec()).expect("the fixture magic is ascii");

    // A request whose transcript and unrecognized token field carry
    // sentinels, whose Authorization header carries the token's sentinel
    // and whose uploaded filename carries its own, answered 200.
    let ok_body = multipart_body(
        &[
            Part {
                name: "model",
                value: "whisper-1",
            },
            // The endpoint has no authentication yet; an unrecognized token
            // field is ignored by validation, and its content must stay out of
            // the log all the same.
            Part {
                name: "token",
                value: TOKEN_SENTINEL,
            },
        ],
        &[FilePart {
            name: "file",
            filename: format!("passage-{FILENAME_SENTINEL}.wav"),
            content_type: "audio/wav",
            bytes: &wav,
        }],
    );
    let response = app.clone().oneshot(request(ok_body)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the response body is readable");
    let body = String::from_utf8(body.to_vec()).expect("the json body is utf-8");
    assert!(
        body.contains(TRANSCRIPT_SENTINEL),
        "the transcript sentinel really crossed the response"
    );

    // A request whose prompt field carries a sentinel; validation refuses a
    // non-empty prompt with a 400, and the failure is logged too.
    let refused_body = multipart_body(
        &[
            Part {
                name: "model",
                value: "whisper-1",
            },
            Part {
                name: "prompt",
                value: PROMPT_SENTINEL,
            },
        ],
        &[FilePart {
            name: "file",
            filename: format!("passage-{FILENAME_SENTINEL}.wav"),
            content_type: "audio/wav",
            bytes: &wav,
        }],
    );
    let response = app.oneshot(request(refused_body)).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    let lines = capture.lines();
    assert_eq!(lines.len(), 2, "one log line per request");
    for line in &lines {
        assert!(
            line.is_ascii(),
            "a log line is pure ascii; audio bytes would break that: {line}"
        );
        assert!(
            !line.contains(&wav_magic),
            "no audio byte may appear in a log line: {line}"
        );
        for sentinel in [
            TRANSCRIPT_SENTINEL,
            PROMPT_SENTINEL,
            TOKEN_SENTINEL,
            FILENAME_SENTINEL,
        ] {
            assert!(
                !line.contains(sentinel),
                "the log line leaked content ({sentinel}): {line}"
            );
        }
    }

    // The success line carries the metadata fields, the composition wall
    // among them — the measurement client pairs by request order.
    let line: Value = serde_json::from_str(&lines[0]).expect("the log line is one json object");
    for field in [
        "ts",
        "req",
        "status",
        "duration_ms",
        "queue_wait_ms",
        "uploaded_bytes",
        "decoded_seconds",
        "model",
        "response_format",
        "stream",
        "composition_wall_ms",
    ] {
        assert!(line.get(field).is_some(), "missing field `{field}`");
    }
    assert_eq!(line["req"], 1);
    assert_eq!(line["status"], 200);
    assert_eq!(line["uploaded_bytes"], wav.len());
    assert!(
        line["decoded_seconds"].as_f64().expect("a number") > 0.0,
        "the decoded length is logged"
    );
    assert_eq!(line["model"], "whisper-1");
    assert_eq!(line["response_format"], "json");
    assert_eq!(line["stream"], false);
    assert!(
        line["composition_wall_ms"].as_u64().is_some(),
        "the composition wall is logged"
    );
    assert!(
        line.get("error_class").is_none() || line["error_class"].is_null(),
        "a success carries no error class"
    );

    // The failure line carries the status and the error class, and no
    // validated options — the request never reached validation.
    let line: Value = serde_json::from_str(&lines[1]).expect("the log line is one json object");
    assert_eq!(line["req"], 2);
    assert_eq!(line["status"], 400);
    assert_eq!(line["error_class"], "invalid_request_error");
    assert!(line["model"].is_null(), "no options were validated");
}
