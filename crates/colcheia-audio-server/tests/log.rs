use std::future::Future as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{Request, StatusCode};
use colcheia_audio_server::error::ApiError;
use colcheia_audio_server::intake::DecodedAudio;
use colcheia_audio_server::log::RequestLogger;
use colcheia_audio_server::validate::TranscriptionOptions;
use colcheia_audio_server::{router_with_logger, Transcriber};
use colcheia_executor::TranscribedSegment;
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

/// Set by the test to release the held engine call and the decoy blocking
/// task that pins the spare blocking-pool thread.
static RELEASED: AtomicBool = AtomicBool::new(false);

/// Park the current blocking-pool thread until [`RELEASED`] is set.
fn hold_until_released() {
    while !RELEASED.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A transcriber whose first call signals `entered` and then holds its
/// blocking-pool thread until release, standing in for the engine while a
/// request arrives and queues behind it.
struct HeldEngineTranscriber {
    entered: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
}

impl Transcriber for HeldEngineTranscriber {
    fn transcribe(
        &self,
        _audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        let entered = self.entered.lock().expect("the entered slot").take();
        if let Some(entered) = entered {
            let _ = entered.send(());
            hold_until_released();
        }
        Ok(vec![TranscribedSegment {
            start: 0.0,
            end: 1.25,
            text: "served after the hold".to_owned(),
        }])
    }
}

/// A waker that signals through a channel, so a test can drive one request
/// future by hand: each manual poll runs the future until it parks, and each
/// wake queues the signal for the next poll.
struct ChannelWaker(std::sync::mpsc::Sender<()>);

impl std::task::Wake for ChannelWaker {
    fn wake(self: Arc<Self>) {
        let _ = self.0.send(());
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
            // The router under test has no token configured; an unrecognized
            // token field is ignored by validation, and its content must stay
            // out of the log all the same.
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

/// Queue wait spans the intake permit's release to the engine call's start.
#[test]
fn queue_wait_spans_permit_release_to_engine_call() {
    // Two blocking threads: one carries the held first engine call, one the
    // second request's intake decode; a decoy pins the thread the decode
    // frees, so the second engine call queues in the pool until the hold
    // releases.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .max_blocking_threads(2)
        .enable_all()
        .build()
        .expect("the test runtime builds");
    runtime.block_on(queue_wait_spans_permit_release_to_engine_call_inner());
}

/// A short synthetic wav of silence, so the intake decode is fast and the
/// queue-wait proof is not dominated by fixture decode time.
fn short_wav(seconds: u32) -> Vec<u8> {
    const RATE: u32 = 16_000;
    let data_len = RATE * seconds * 2;
    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&RATE.to_le_bytes());
    bytes.extend_from_slice(&(RATE * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    bytes.resize(44 + data_len as usize, 0);
    bytes
}

async fn queue_wait_spans_permit_release_to_engine_call_inner() {
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let transcriber: Arc<dyn Transcriber> = Arc::new(HeldEngineTranscriber {
        entered: Mutex::new(Some(entered_tx)),
    });
    let (logger, capture) = RequestLogger::to_memory();
    let app = router_with_logger(Arc::clone(&transcriber), logger);
    let wav = short_wav(5);
    let body = multipart_body(
        &[Part {
            name: "model",
            value: "whisper-1",
        }],
        &[FilePart {
            name: "file",
            filename: "proof.wav".to_string(),
            content_type: "audio/wav",
            bytes: &wav,
        }],
    );

    // The first request's engine call takes the entered slot, signals and
    // holds its blocking-pool thread — the engine is busy.
    let first = tokio::spawn({
        let app = app.clone();
        let body = body.clone();
        async move { app.oneshot(request(body)).await }
    });
    entered_rx
        .await
        .expect("the first engine call started and holds the engine");

    // The second request is driven by hand: polling it once runs its intake
    // as far as its decode submission — the in-memory body never yields to
    // the executor — so the decode claims the pool's free blocking thread
    // before anything else can.
    let (wake_tx, wake_rx) = std::sync::mpsc::channel();
    let waker = std::task::Waker::from(Arc::new(ChannelWaker(wake_tx)));
    let mut second_fut = std::pin::pin!(app.clone().oneshot(request(body)));
    {
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(
            second_fut.as_mut().poll(&mut cx).is_pending(),
            "one poll runs the intake to its decode submission and parks"
        );
    }

    // The decoy queues behind the running decode — the pool's two blocking
    // threads carry the held engine call and that decode. When the decode
    // finishes, the decoy takes the freed thread and pins it; the second
    // request's engine call, submitted on the next poll, queues in the pool
    // behind the decoy — the interval the queue wait names.
    let (decoy_tx, decoy_rx) = tokio::sync::oneshot::channel();
    tokio::task::spawn_blocking(move || {
        let _ = decoy_tx.send(());
        hold_until_released();
    });
    decoy_rx
        .await
        .expect("the decoy started, so the second intake's decode finished");

    // The next poll runs the handler from its decoded audio to its engine
    // call: it drops the intake permit and submits the engine call behind
    // the decoy, then parks.
    while wake_rx.try_recv().is_ok() {}
    {
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(
            second_fut.as_mut().poll(&mut cx).is_pending(),
            "the handler submitted its engine call and parked on it"
        );
    }

    // Hold the engine past the permit's release so the queue wait is
    // measurable, then release the hold and the decoy.
    tokio::time::sleep(Duration::from_millis(100)).await;
    RELEASED.store(true, Ordering::Relaxed);

    // Drive the second request to its answer.
    let second = loop {
        {
            let mut cx = std::task::Context::from_waker(&waker);
            if let std::task::Poll::Ready(response) = second_fut.as_mut().poll(&mut cx) {
                break response;
            }
        }
        wake_rx.recv().expect("the parked request is woken");
    };
    let second = second.unwrap();
    assert_eq!(second.status(), StatusCode::OK);

    let first = first.await.expect("the first task joined").unwrap();
    assert_eq!(first.status(), StatusCode::OK);

    let lines = capture.lines();
    assert_eq!(lines.len(), 2, "one log line per request");
    let line = |req: u64| -> Value {
        lines
            .iter()
            .map(|line| serde_json::from_str::<Value>(line).expect("one json object"))
            .find(|line| line["req"] == req)
            .expect("a line for the request")
    };
    let first_wait = line(1)["queue_wait_ms"]
        .as_u64()
        .expect("the first queue wait is a number");
    let second_wait = line(2)["queue_wait_ms"]
        .as_u64()
        .expect("the second queue wait is a number");
    assert!(
        second_wait > 0,
        "the queued request waited for the engine, first {first_wait} ms, second {second_wait} ms"
    );
    assert!(
        first_wait < second_wait,
        "the unqueued request waited less: first {first_wait} ms, second {second_wait} ms"
    );
}
