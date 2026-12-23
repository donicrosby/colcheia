//! Response body encoders for the transcription formats.
//!
//! Segment data is borrowed for the duration of encoding; transcript text is
//! assembled once, without cloning the segment strings.

use std::fmt::Write as FmtWrite;

use colcheia_executor::TranscribedSegment;
use serde::Serialize;

/// Return the transcript formed by concatenating the engine's segment text.
#[must_use]
pub fn transcript_text(segments: &[TranscribedSegment]) -> String {
    let capacity = segments.iter().fold(0usize, |total, segment| {
        total.saturating_add(segment.text.len())
    });
    let mut text = String::with_capacity(capacity);
    for segment in segments {
        text.push_str(&segment.text);
    }
    text
}

/// Encode the JSON response body.
///
/// # Errors
///
/// Returns a serialization error if the response cannot be encoded as JSON.
pub fn json_body(segments: &[TranscribedSegment]) -> Result<String, serde_json::Error> {
    let text = transcript_text(segments);
    serde_json::to_string(&JsonResponse { text: &text })
}

/// Encode the plain-text response body.
#[must_use]
pub fn text_body(segments: &[TranscribedSegment]) -> String {
    transcript_text(segments)
}

/// Encode the supported verbose JSON response fields.
///
/// # Errors
///
/// Returns a serialization error if the response cannot be encoded as JSON.
pub fn verbose_json_body(
    segments: &[TranscribedSegment],
    duration_seconds: f64,
) -> Result<String, serde_json::Error> {
    let text = transcript_text(segments);
    serde_json::to_string(&VerboseResponse {
        task: "transcribe",
        language: "english",
        duration: duration_seconds,
        text: &text,
        segments: VerboseSegments(segments),
    })
}

/// Encode the segments as SubRip subtitles.
#[must_use]
pub fn srt_body(segments: &[TranscribedSegment]) -> String {
    format_subtitles(segments, ',', false)
}

/// Encode the segments as WebVTT subtitles.
#[must_use]
pub fn vtt_body(segments: &[TranscribedSegment]) -> String {
    format_subtitles(segments, '.', true)
}

#[derive(Serialize)]
struct JsonResponse<'a> {
    text: &'a str,
}

#[derive(Serialize)]
struct VerboseResponse<'a> {
    task: &'static str,
    language: &'static str,
    duration: f64,
    text: &'a str,
    segments: VerboseSegments<'a>,
}

struct VerboseSegments<'a>(&'a [TranscribedSegment]);

impl Serialize for VerboseSegments<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeSeq;

        let mut sequence = serializer.serialize_seq(Some(self.0.len()))?;
        for (id, segment) in self.0.iter().enumerate() {
            sequence.serialize_element(&VerboseSegment {
                id,
                start: segment.start,
                end: segment.end,
                text: &segment.text,
                temperature: 0.0,
            })?;
        }
        sequence.end()
    }
}

#[derive(Serialize)]
struct VerboseSegment<'a> {
    id: usize,
    start: f64,
    end: f64,
    text: &'a str,
    temperature: f32,
}

fn format_subtitles(
    segments: &[TranscribedSegment],
    millisecond_separator: char,
    webvtt: bool,
) -> String {
    let mut output = String::new();
    if webvtt {
        output.push_str("WEBVTT\n\n");
    }
    for (index, segment) in segments.iter().enumerate() {
        let start_ms = floor_milliseconds(segment.start);
        let end_ms = floor_milliseconds(segment.end).max(start_ms);
        writeln!(&mut output, "{}", index + 1).expect("writing to a String cannot fail");
        writeln!(
            &mut output,
            "{} --> {}",
            format_timestamp(start_ms, millisecond_separator),
            format_timestamp(end_ms, millisecond_separator)
        )
        .expect("writing to a String cannot fail");
        output.push_str(&segment.text);
        output.push_str("\n\n");
    }
    output
}

fn floor_milliseconds(seconds: f64) -> u64 {
    if !seconds.is_finite() || seconds <= 0.0 {
        return 0;
    }
    (seconds * 1_000.0).floor() as u64
}

fn format_timestamp(milliseconds: u64, millisecond_separator: char) -> String {
    let hours = milliseconds / 3_600_000;
    let minutes = (milliseconds / 60_000) % 60;
    let seconds = (milliseconds / 1_000) % 60;
    let millis = milliseconds % 1_000;
    format!("{hours:02}:{minutes:02}:{seconds:02}{millisecond_separator}{millis:03}")
}
