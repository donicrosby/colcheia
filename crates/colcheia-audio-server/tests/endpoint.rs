use std::sync::{Arc, Mutex};

use axum::body::{to_bytes, Body};
use axum::http::header::CONTENT_TYPE;
use axum::http::{Method, Request, StatusCode};
use colcheia_audio_server::admit::Admission;
use colcheia_audio_server::encode;
use colcheia_audio_server::error::ApiError;
use colcheia_audio_server::intake::{DecodedAudio, IntakeLimits};
use colcheia_audio_server::log::FaultLog;
use colcheia_audio_server::models::model_list;
use colcheia_audio_server::validate::{ResponseFormat, TranscriptionOptions};
use colcheia_audio_server::{router, Transcriber};
use colcheia_executor::TranscribedSegment;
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
    /// When set with `fail`, the internal error carries a two-level cause.
    cause: bool,
    /// When set, the transcriber panics, so the worker's blocking task fails
    /// to join.
    panicking: bool,
}

/// An error whose display text is `text` and whose source is `source`, so a
/// test can build a cause chain of whatever depth it needs.
#[derive(Debug)]
struct Cause {
    text: &'static str,
    source: Option<Box<Cause>>,
}

impl std::fmt::Display for Cause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.text)
    }
}

impl std::error::Error for Cause {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source
            .as_deref()
            .map(|source| source as &(dyn std::error::Error + 'static))
    }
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
            cause: false,
            panicking: false,
        }
    }

    fn failing() -> Self {
        Self {
            fail: true,
            ..Self::new()
        }
    }

    fn failing_with_cause() -> Self {
        Self {
            fail: true,
            cause: true,
            ..Self::new()
        }
    }

    fn panicking() -> Self {
        Self {
            panicking: true,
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
        if self.panicking {
            panic!("the transcriber failed");
        }
        if !self.fail {
            return Ok(self.segments.clone());
        }
        if self.cause {
            Err(ApiError::internal_with_source(Cause {
                text: "the decoder failed",
                source: Some(Box::new(Cause {
                    text: "the encoder refused the frame",
                    source: None,
                })),
            }))
        } else {
            Err(ApiError::internal())
        }
    }
}

/// A sink the test's subscriber appends every emitted event into.
#[derive(Clone, Default)]
struct LogBuffer(std::sync::Arc<Mutex<Vec<u8>>>);

impl LogBuffer {
    fn text(&self) -> String {
        String::from_utf8(self.0.lock().expect("the log buffer").clone()).expect("utf-8 log")
    }
}

impl std::io::Write for LogBuffer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .expect("the log buffer")
            .extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Capture the `error`-level events emitted while `emit` runs, so a test reads
/// a fault line the way an operator would.
fn captured(emit: impl FnOnce()) -> String {
    let buffer = LogBuffer::default();
    let writer = buffer.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(move || writer.clone())
        .with_max_level(tracing::Level::ERROR)
        .with_ansi(false)
        .finish();
    tracing::subscriber::with_default(subscriber, emit);
    buffer.text()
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
    assert_error_envelope(
        response,
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        None,
        None,
    )
    .await;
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

/// The encoder's refusal is carried into the boundary's fault line. Every field
/// of both JSON bodies is serializable, so this pins the mapping the encode
/// site applies to a `serde_json::Error` rather than driving the encoder
/// itself.
#[test]
fn an_encoding_refusal_reaches_the_fault_line() {
    let refused =
        serde_json::to_string(&std::collections::BTreeMap::from([((1_u32, 2_u32), 3_u32)]))
            .expect_err("a map whose key is not a string is refused");
    let error = ApiError::internal_with_source(refused);

    let fault = FaultLog::for_fault(1, 0.0, &error).expect("a 500 is a fault");
    let text = captured(|| fault.emit());
    assert!(
        text.contains("key must be a string"),
        "the fault line names the encoder's refusal: {text}"
    );
}

/// A worker that panics mid-inference still answers the generic internal-fault
/// envelope, and the fault line names the failed join.
#[tokio::test]
async fn a_worker_panic_reaches_the_fault_line() {
    let response = post_format("json", StubTranscriber::panicking()).await;
    assert_error_envelope(
        response,
        StatusCode::INTERNAL_SERVER_ERROR,
        "server_error",
        None,
        None,
    )
    .await;

    // The same failure read off the fault line, driven through the queue so no
    // subscriber is held across an await.
    let error = Admission::default()
        .compose(
            Arc::new(StubTranscriber::panicking()),
            DecodedAudio {
                samples: vec![0.0; 16_000],
                rate: 16_000,
            },
            TranscriptionOptions {
                model: "whisper-1".to_owned(),
                response_format: ResponseFormat::Json,
                stream: false,
            },
        )
        .await
        .expect_err("a panicking engine fails the request");

    let fault = FaultLog::for_fault(1, 0.0, &error).expect("a 500 is a fault");
    let text = captured(|| fault.emit());
    assert!(
        text.contains("panicked"),
        "the fault line names the failed join: {text}"
    );
}

/// A fault whose cause chain is two levels deep still answers the generic
/// internal-fault envelope: the cause is kept for the fault line and never
/// reaches the client.
#[tokio::test]
async fn a_caused_engine_failure_answers_the_generic_envelope() {
    let response = post_format("json", StubTranscriber::failing_with_cause()).await;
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

#[cfg(feature = "engine")]
#[tokio::test]
async fn end_to_end_librispeech_fixture_json() {
    use axum::body::to_bytes;
    use colcheia_audio_server::transcriber::LongFormTranscriber;
    use std::path::PathBuf;

    const GOLDEN_SET: &str = "librispeech-scarlet-letter";
    const GOLDEN_DIR_VAR: &str = "COLCHEIA_GOLDEN_DIR";
    let golden_dir = std::env::var_os(GOLDEN_DIR_VAR)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../colcheia-whisper/golden/voice")
                .join(GOLDEN_SET)
        });
    let audio_path = golden_dir.join("1221-135767-0000.flac");
    let reference_path = golden_dir.join("transcript.txt");
    let Some(model_dir) = std::env::var_os("MODEL").map(PathBuf::from) else {
        eprintln!(
            "skipping end_to_end_librispeech_fixture_json: set MODEL to the committed checkpoint directory"
        );
        return;
    };
    let Some(detector_weights) =
        std::env::var_os("VOICE_ACTIVITY_BASELINE_WEIGHTS").map(PathBuf::from)
    else {
        eprintln!(
            "skipping end_to_end_librispeech_fixture_json: set VOICE_ACTIVITY_BASELINE_WEIGHTS to the detector weights"
        );
        return;
    };
    let detector_weights = colcheia::DetectorWeights::from(
        std::fs::read(&detector_weights).expect("the detector weights file is readable"),
    );
    if !audio_path.is_file() || !reference_path.is_file() {
        eprintln!(
            "skipping end_to_end_librispeech_fixture_json: set {GOLDEN_DIR_VAR} to the LibriSpeech fixture directory"
        );
        return;
    }
    let audio = std::fs::read(&audio_path).expect("read the committed LibriSpeech fixture");
    let reference = std::fs::read_to_string(&reference_path).expect("read the fixture transcript");
    let backend = colcheia_test_backends::report("end_to_end_librispeech_fixture_json");
    let device = backend.device();
    let mut startup =
        colcheia_executor::EngineStartup::new().expect("the environment resolves a model home");
    let id = colcheia::architecture::whisper::WhisperArchitecture::architecture_id();
    startup
        .register(colcheia::architecture::whisper::WhisperArchitecture::new(
            device.clone(),
            detector_weights.clone(),
        ))
        .expect("register the Whisper architecture");
    let source = colcheia_executor::CheckpointSource::Local {
        path: model_dir.clone(),
    };
    startup
        .start::<colcheia::architecture::whisper::WhisperArchitecture>(&id, &source)
        .expect("load the committed checkpoint and detector weights");
    let real = LongFormTranscriber::new(startup, id, None);

    let boundary = "colcheia-librispeech-boundary";
    let mut body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"1221-135767-0000.flac\"\r\nContent-Type: audio/flac\r\n\r\n"
    )
    .into_bytes();
    body.extend_from_slice(&audio);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let response = router(Arc::new(real))
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(
                    CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .expect("build the multipart request"),
        )
        .await
        .expect("the in-process router serves the request");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[CONTENT_TYPE], "application/json");
    let response_body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("read the JSON response");
    let response_json: Value =
        serde_json::from_slice(&response_body).expect("decode the JSON response");
    let decoded = response_json["text"]
        .as_str()
        .expect("the JSON response has transcript text");

    // Voice fixtures: greedy acceptance (`crates/colcheia-whisper-harness/results/conformance.md`, "Voice fixtures: greedy acceptance").
    assert_transcript_accepted(&reference, decoded);
}

#[cfg(feature = "engine")]
fn normalize_words(text: &str) -> Vec<String> {
    const NUMBER_WORDS: &[&str] = &[
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
        "hundred",
        "thousand",
        "million",
        "billion",
        "trillion",
    ];
    let characters: Vec<char> = text.to_lowercase().chars().collect();
    let mut normalized = String::new();
    let mut index = 0;
    while index < characters.len() {
        let unit = match characters[index] {
            '$' => Some("dollars"),
            '£' => Some("pounds"),
            '€' => Some("euros"),
            '%' => Some("percent"),
            _ => None,
        };
        if let Some(unit) = unit {
            if characters.get(index + 1).is_some_and(char::is_ascii_digit) {
                index += 1;
                while index < characters.len() {
                    if characters[index].is_ascii_digit() {
                        normalized.push(characters[index]);
                        index += 1;
                        continue;
                    }
                    if matches!(characters[index], '.' | ',')
                        && characters.get(index + 1).is_some_and(char::is_ascii_digit)
                    {
                        normalized.push(characters[index]);
                        index += 1;
                        continue;
                    }
                    break;
                }
                normalized.push(' ');
                normalized.push_str(unit);
                normalized.push(' ');
                continue;
            }
        }
        normalized.push(characters[index]);
        index += 1;
    }

    let mut words = Vec::new();
    let mut current = String::new();
    for character in normalized.chars().chain(std::iter::once(' ')) {
        if character.is_ascii_lowercase() || character.is_ascii_digit() {
            current.push(character);
        } else if !current.is_empty() {
            words.push(std::mem::take(&mut current));
        }
    }

    let mut folded = Vec::new();
    let mut in_number = false;
    for word in words {
        let is_number = word.chars().any(|character| character.is_ascii_digit())
            || NUMBER_WORDS.contains(&word.as_str());
        if is_number {
            if !in_number {
                folded.push("<num>".to_owned());
                in_number = true;
            }
        } else {
            folded.push(word);
            in_number = false;
        }
    }
    folded
}

#[cfg(feature = "engine")]
fn assert_transcript_accepted(reference: &str, decoded: &str) {
    let reference_words = normalize_words(reference);
    let decoded_words = normalize_words(decoded);
    let rows = reference_words.len();
    let columns = decoded_words.len();
    let mut scores = vec![vec![0_i32; columns + 1]; rows + 1];
    for (row, score_row) in scores.iter_mut().enumerate().take(rows + 1).skip(1) {
        score_row[0] = -(row as i32);
    }
    for (column, score) in scores[0].iter_mut().enumerate().take(columns + 1).skip(1) {
        *score = -(column as i32);
    }
    for row in 1..=rows {
        for column in 1..=columns {
            let diagonal = scores[row - 1][column - 1]
                + i32::from(reference_words[row - 1] == decoded_words[column - 1]);
            scores[row][column] = diagonal
                .max(scores[row - 1][column] - 1)
                .max(scores[row][column - 1] - 1);
        }
    }

    let (mut row, mut column) = (rows, columns);
    let mut uncovered = 0;
    while row != 0 || column != 0 {
        if row != 0 && column != 0 {
            let diagonal = scores[row - 1][column - 1]
                + i32::from(reference_words[row - 1] == decoded_words[column - 1]);
            if scores[row][column] == diagonal {
                row -= 1;
                column -= 1;
                continue;
            }
        }
        if row != 0 && scores[row][column] == scores[row - 1][column] - 1 {
            uncovered += 1;
            row -= 1;
            continue;
        }
        if column != 0 && scores[row][column] == scores[row][column - 1] - 1 {
            column -= 1;
            continue;
        }
        panic!("transcript coverage alignment traceback is inconsistent");
    }

    let closing_matches = reference_words.len() >= 3
        && decoded_words.len() >= 3
        && reference_words[reference_words.len() - 3..] == decoded_words[decoded_words.len() - 3..];
    assert_eq!(uncovered, 0, "transcript has uncovered reference words");
    assert!(closing_matches, "transcript's final three words differ");
}
