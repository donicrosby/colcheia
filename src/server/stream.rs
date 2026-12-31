//! Server-sent-event streaming for `stream=true` transcription requests.
//!
//! A streaming request answers `text/event-stream`: one
//! `transcript.text.delta` event per segment as its window completes, then a
//! `transcript.text.done` event carrying the full transcript text, the served
//! language and the observed duration. An engine error mid-stream ends the
//! stream without a done event; a client disconnect stops the sink while the
//! composition runs to completion. The admission module owns the queue the
//! composition waits in and the deadlines bounding each response write and
//! the stream's total life.

use std::sync::Arc;

use axum::body::Body;
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE};
use axum::http::HeaderValue;
use axum::response::{IntoResponse, Response};
use colcheia_executor::TranscribedSegment;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt as _;

use crate::server::encode;
use crate::server::error::ApiError;
use crate::server::intake::DecodedAudio;
use crate::server::validate::TranscriptionOptions;
use crate::server::Transcriber;

/// One item of a streaming composition, in arrival order.
pub(crate) enum StreamItem {
    /// The framed `transcript.text.delta` payload of one completed segment.
    Delta(String),
    /// The framed `transcript.text.done` payload ending the stream.
    Done(String),
    /// The composition failed; the stream ends without a done event.
    Failed,
}

/// Build the response and the frame channel a streaming answer writes to.
///
/// The body applies backpressure: its channel stalls the writer once the
/// transport stops draining, so the admission module's per-write deadline
/// can bind a single stalled write.
pub(crate) fn response_and_frames() -> (Response, mpsc::Sender<String>) {
    let (frames_tx, frames_rx) = mpsc::channel::<String>(1);
    let response = (
        [
            (CONTENT_TYPE, HeaderValue::from_static("text/event-stream")),
            (CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        Body::from_stream(
            ReceiverStream::new(frames_rx).map(Ok::<String, std::convert::Infallible>),
        ),
    )
        .into_response();
    (response, frames_tx)
}

/// One SSE data frame carrying the payload, as the wire spells it.
pub(crate) fn data_frame(payload: &str) -> String {
    format!("data: {payload}\n\n")
}

/// Run the streaming composition on the admission worker's blocking thread,
/// reporting each segment's delta through `events` as its window completes.
///
/// Returns the engine outcome so the caller can latch a fault. The sends
/// fail once the writer is gone — a client disconnect, a deadline — and the
/// composition still runs to completion on its own audio.
pub(crate) fn run_streaming(
    engine: Arc<dyn Transcriber>,
    audio: DecodedAudio,
    options: TranscriptionOptions,
    events: mpsc::UnboundedSender<StreamItem>,
) -> Result<(), ApiError> {
    let mut sink = |segments: &[TranscribedSegment]| {
        for segment in segments {
            // A failed send means the writer is gone: the sink stops and
            // the composition runs to completion on its own audio.
            let _ = events.send(StreamItem::Delta(delta_event(&segment.text)));
        }
    };
    let seconds = audio.samples.len() as f64 / f64::from(audio.rate);
    match engine.transcribe_streaming(&audio, &options, &mut sink) {
        Ok(segments) => {
            let _ = events.send(StreamItem::Done(done_event(&segments, seconds)));
            Ok(())
        }
        Err(error) => {
            let _ = events.send(StreamItem::Failed);
            Err(error)
        }
    }
}

fn delta_event(text: &str) -> String {
    serde_json::json!({
        "type": "transcript.text.delta",
        "delta": text,
    })
    .to_string()
}

fn done_event(segments: &[TranscribedSegment], seconds: f64) -> String {
    serde_json::json!({
        "type": "transcript.text.done",
        "text": encode::transcript_text(segments),
        "languages": [{"code": "en"}],
        "usage": {"type": "duration", "seconds": seconds},
    })
    .to_string()
}
