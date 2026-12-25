//! Server-sent-event streaming for `stream=true` transcription requests.
//!
//! A streaming request answers `text/event-stream`: one
//! `transcript.text.delta` event per segment as its window completes, then a
//! `transcript.text.done` event carrying the full transcript text, the served
//! language list, and the request's duration usage. A composition that fails
//! mid-stream ends the stream without a done event; a client disconnect stops
//! the sink (its sends fail) and the composition runs to completion.

use std::convert::Infallible;
use std::sync::Arc;

use axum::response::sse::Event;
use axum::response::{IntoResponse, Response, Sse};
use colcheia_executor::TranscribedSegment;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt as _;

use crate::encode;
use crate::intake::DecodedAudio;
use crate::validate::TranscriptionOptions;
use crate::Transcriber;

/// One item of a streaming composition, in arrival order.
enum StreamItem {
    /// The framed `transcript.text.delta` payload of one completed segment.
    Delta(String),
    /// The framed `transcript.text.done` payload ending the stream.
    Done(String),
    /// The composition failed; the stream ends without a done event.
    Failed,
}

/// Answer a streaming transcription request: run the engine on the blocking
/// pool with a sink that emits one delta per segment, and stream the framed
/// events to the client as they arrive.
pub fn serve_streaming(
    engine: Arc<dyn Transcriber>,
    audio: DecodedAudio,
    options: TranscriptionOptions,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::task::spawn_blocking(move || run_streaming(engine, audio, options, tx));
    let events = UnboundedReceiverStream::new(rx).filter_map(|item| match item {
        StreamItem::Delta(payload) | StreamItem::Done(payload) => {
            Some(Ok::<Event, Infallible>(Event::default().data(payload)))
        }
        StreamItem::Failed => None,
    });
    Sse::new(events).into_response()
}

fn run_streaming(
    engine: Arc<dyn Transcriber>,
    audio: DecodedAudio,
    options: TranscriptionOptions,
    tx: mpsc::UnboundedSender<StreamItem>,
) {
    let mut sink = |segments: &[TranscribedSegment]| {
        for segment in segments {
            // A failed send means the client disconnected: the sink stops and
            // the composition runs to completion on its own audio.
            let _ = tx.send(StreamItem::Delta(delta_event(&segment.text)));
        }
    };
    let seconds = audio.samples.len() as f64 / f64::from(audio.rate);
    let item = match engine.transcribe_streaming(&audio, &options, &mut sink) {
        Ok(segments) => StreamItem::Done(done_event(&segments, seconds)),
        Err(_) => StreamItem::Failed,
    };
    let _ = tx.send(item);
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
