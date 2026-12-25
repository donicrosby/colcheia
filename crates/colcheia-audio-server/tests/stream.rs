use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::header::CONTENT_TYPE;
use axum::http::{Method, Request, StatusCode};
use colcheia_audio_server::error::ApiError;
use colcheia_audio_server::intake::DecodedAudio;
use colcheia_audio_server::validate::TranscriptionOptions;
use colcheia_audio_server::{router, Transcriber};
use colcheia_executor::TranscribedSegment;
use serde_json::{json, Value};
use tokio_stream::StreamExt as _;
use tower::ServiceExt;

const BOUNDARY: &str = "colcheia-stream-boundary";

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/tests/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .expect("the committed audio fixture is readable")
}

fn segment(start: f64, end: f64, text: &str) -> TranscribedSegment {
    TranscribedSegment {
        start,
        end,
        text: text.to_owned(),
    }
}

/// A stubbed multi-window composition: reports each window's segments through
/// the sink as its window completes, optionally holding after the first
/// window until the test has observed the first delta, optionally reporting
/// how many windows it sank after that hold, and records the duration the
/// engine was asked to transcribe.
struct StreamingStub {
    windows: Vec<Vec<TranscribedSegment>>,
    hold: Option<Arc<Mutex<Receiver<()>>>>,
    report: Option<Sender<usize>>,
    observed_seconds: Arc<Mutex<Option<f64>>>,
}

impl StreamingStub {
    fn new(windows: Vec<Vec<TranscribedSegment>>) -> (Self, Arc<Mutex<Option<f64>>>) {
        let observed_seconds = Arc::new(Mutex::new(None));
        (
            Self {
                windows,
                hold: None,
                report: None,
                observed_seconds: Arc::clone(&observed_seconds),
            },
            observed_seconds,
        )
    }

    fn holding(
        windows: Vec<Vec<TranscribedSegment>>,
    ) -> (Self, Sender<()>, Arc<Mutex<Option<f64>>>) {
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let observed_seconds = Arc::new(Mutex::new(None));
        (
            Self {
                windows,
                hold: Some(Arc::new(Mutex::new(release_rx))),
                report: None,
                observed_seconds: Arc::clone(&observed_seconds),
            },
            release_tx,
            observed_seconds,
        )
    }

    fn disconnecting(windows: Vec<Vec<TranscribedSegment>>) -> (Self, Sender<()>, Receiver<usize>) {
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (report_tx, report_rx) = mpsc::channel::<usize>();
        let observed_seconds = Arc::new(Mutex::new(None));
        (
            Self {
                windows,
                hold: Some(Arc::new(Mutex::new(release_rx))),
                report: Some(report_tx),
                observed_seconds,
            },
            release_tx,
            report_rx,
        )
    }

    fn composed(&self) -> Vec<TranscribedSegment> {
        self.windows.iter().flatten().cloned().collect()
    }

    fn record_seconds(&self, audio: &DecodedAudio) {
        *self.observed_seconds.lock().expect("observed seconds") =
            Some(audio.samples.len() as f64 / f64::from(audio.rate));
    }
}

impl Transcriber for StreamingStub {
    fn transcribe(
        &self,
        audio: &DecodedAudio,
        _options: &TranscriptionOptions,
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        self.record_seconds(audio);
        Ok(self.composed())
    }

    fn transcribe_streaming(
        &self,
        audio: &DecodedAudio,
        _options: &TranscriptionOptions,
        sink: &mut dyn FnMut(&[TranscribedSegment]),
    ) -> Result<Vec<TranscribedSegment>, ApiError> {
        self.record_seconds(audio);
        for (index, window) in self.windows.iter().enumerate() {
            sink(window);
            if index == 0 {
                if let Some(hold) = &self.hold {
                    hold.lock()
                        .expect("the stub's hold on the next window")
                        .recv_timeout(Duration::from_secs(5))
                        .expect("the first delta must arrive while the composition runs");
                }
            }
        }
        if let Some(report) = &self.report {
            let _ = report.send(self.windows.len().saturating_sub(1));
        }
        Ok(self.composed())
    }
}

fn multipart_body(fields: &[(&str, &str)]) -> (String, Vec<u8>) {
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(value.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"passage.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
    );
    body.extend_from_slice(&fixture("passage.wav"));
    body.extend_from_slice(b"\r\n");
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={BOUNDARY}"), body)
}

async fn post(fields: &[(&str, &str)], stub: StreamingStub) -> axum::response::Response {
    let (content_type, body) = multipart_body(fields);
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

fn event_of(frame: &[u8]) -> Value {
    let frame = std::str::from_utf8(frame).expect("the frame is utf-8 text");
    let data = frame.strip_prefix("data: ").expect("an SSE data frame");
    serde_json::from_str(data.trim_end()).expect("a JSON event payload")
}

#[tokio::test]
async fn stream_deltas_arrive_per_window() {
    let windows = vec![
        vec![segment(0.12, 0.76, "Good morning.")],
        vec![
            segment(0.81, 1.54, "How are you?"),
            segment(1.60, 2.20, "Fine, thanks."),
        ],
    ];
    let (stub, release, _observed) = StreamingStub::holding(windows.clone());
    let response = post(&[("model", "whisper-1"), ("stream", "true")], stub).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(CONTENT_TYPE)
            .expect("a content type"),
        "text/event-stream"
    );
    let mut stream = response.into_body().into_data_stream();

    // The stub is still mid-composition after its first window: this frame
    // must already be that window's delta, not a buffered whole recording.
    let first = event_of(
        &stream
            .next()
            .await
            .expect("the first delta arrives while the composition runs")
            .expect("the frame is a data frame"),
    );
    release
        .send(())
        .expect("the stub is holding for the release");

    let mut rest = Vec::new();
    while let Some(frame) = stream.next().await {
        rest.push(event_of(&frame.expect("the frame is a data frame")));
    }
    let events = std::iter::once(first).chain(rest).collect::<Vec<_>>();

    let expected = windows
        .iter()
        .flatten()
        .map(|segment| segment.text.as_str())
        .collect::<Vec<_>>();
    let deltas = events
        .iter()
        .filter(|event| event["type"] == "transcript.text.delta")
        .map(|event| event["delta"].as_str().expect("a delta payload"))
        .collect::<Vec<_>>();
    assert_eq!(deltas, expected, "one delta per segment, in composed order");
    assert_eq!(
        events.len(),
        expected.len() + 1,
        "every delta precedes the single done event"
    );
    assert_eq!(
        events.last().expect("the done event")["type"],
        "transcript.text.done"
    );
}

#[tokio::test]
async fn stream_done_carries_full_text() {
    let windows = vec![
        vec![segment(0.12, 0.76, "Good morning.")],
        vec![segment(0.81, 1.54, "How are you?")],
    ];
    let (stub, observed) = StreamingStub::new(windows.clone());
    let response = post(&[("model", "whisper-1"), ("stream", "true")], stub).await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the stream collects");
    let body = std::str::from_utf8(&bytes).expect("the stream is utf-8 text");
    let events = body
        .split("\n\n")
        .filter(|frame| !frame.is_empty())
        .map(|frame| {
            serde_json::from_str::<Value>(frame.strip_prefix("data: ").expect("an SSE data frame"))
                .expect("a JSON event payload")
        })
        .collect::<Vec<_>>();

    let done = events.last().expect("the done event");
    assert_eq!(done["type"], "transcript.text.done");
    assert_eq!(done["languages"], json!([{ "code": "en" }]));
    assert_eq!(done["usage"]["type"], "duration");
    assert_eq!(
        done["usage"]["seconds"].as_f64().expect("a duration"),
        observed
            .lock()
            .expect("observed seconds")
            .expect("the stub recorded its audio duration"),
    );

    // The done text is the segments' concatenation and equals the
    // non-streaming body's text for the same composition.
    let expected_text: String = windows
        .iter()
        .flatten()
        .map(|segment| segment.text.clone())
        .collect();
    assert_eq!(done["text"], json!(expected_text));
    let (stub, _observed) = StreamingStub::new(windows);
    let response = post(&[("model", "whisper-1")], stub).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(
        &to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the body collects"),
    )
    .expect("a JSON body");
    assert_eq!(done["text"], body["text"]);

    // Two windows of one segment each: exactly two deltas precede the done event.
    assert_eq!(events.len(), 3);
}

#[tokio::test]
async fn client_disconnect_stops_the_sink() {
    let windows = vec![
        vec![segment(0.12, 0.76, "Good morning.")],
        vec![segment(0.81, 1.54, "How are you?")],
        vec![segment(1.60, 2.20, "Fine, thanks.")],
    ];
    let (stub, release, completion) = StreamingStub::disconnecting(windows);
    let response = post(&[("model", "whisper-1"), ("stream", "true")], stub).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut stream = response.into_body().into_data_stream();

    // The stub is mid-composition after its first window: read that window's
    // delta, then disconnect while the composition is still held.
    let first = event_of(
        &stream
            .next()
            .await
            .expect("the first delta arrives while the composition runs")
            .expect("the frame is a data frame"),
    );
    assert_eq!(first["type"], "transcript.text.delta");
    drop(stream);

    // With the client gone the sink's sends into the dropped response fail and
    // the sink stops; the composition still runs to completion on its own
    // audio, and the stub reports every window it sank after the disconnect.
    // A server that hung on the dead client or failed the composition on the
    // disconnect never sends that report.
    release
        .send(())
        .expect("the stub is holding for the release");
    let sank_after_disconnect = completion
        .recv_timeout(Duration::from_secs(5))
        .expect("the composition completes after the client disconnect");
    assert_eq!(
        sank_after_disconnect, 2,
        "both remaining windows passed the sink after the disconnect"
    );
}
