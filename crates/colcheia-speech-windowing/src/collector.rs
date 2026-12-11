//! The chunk collector: whole speech chunks, joined in order up to a caller's
//! maximum.
//!
//! [`collect_windows`] is the speed baseline library's `collect_chunks`
//! (v1.2.1, commit `65882eee9f5cdbeeb2d877f1131d48cf241b327d`,
//! `vad.py:186-243`). The ordered rules:
//!
//! * no speech chunks: one empty window with zero offset, duration and
//!   segments (`:193-199`);
//! * a chunk is appended to the current window while the current speech
//!   length plus the chunk's length stays at or under `max_duration *
//!   sampling_rate`; otherwise the current window flushes and the triggering
//!   chunk opens the next window alone (`:209-233`). The library starts the
//!   new window's segment list empty, so the triggering chunk's audio is
//!   carried but the chunk itself is not listed in that window's segments;
//! * a chunk longer than the maximum is therefore never split: it occupies a
//!   window of its own that exceeds the maximum (`:210-226`);
//! * `offset` is the seconds of speech in the windows flushed before this one,
//!   `duration` the seconds of speech in this one, `segments` the chunks that
//!   were appended to it (`:237-242`). Silence between chunks is dropped from
//!   the audio.

use crate::SpeechChunk;

/// The collector's default maximum window: thirty seconds of speech.
pub const DEFAULT_MAX_WINDOW_SECONDS: f64 = 30.0;

/// One collected window: the speech it carries and the metadata the library
/// records for it.
#[derive(Debug, Clone, PartialEq)]
pub struct Window {
    /// The window's audio length in samples: the summed length of every chunk
    /// placed in it.
    pub audio_length_samples: usize,
    /// Seconds of speech in the windows before this one.
    pub offset_seconds: f64,
    /// Seconds of speech in this window.
    pub duration_seconds: f64,
    /// The chunks the library lists in this window's segment list.
    pub segments: Vec<SpeechChunk>,
}

/// Joins whole speech chunks into windows of at most `max_duration_s` seconds
/// of speech, in order.
///
/// The audio itself is not needed: a window's `audio_length_samples` is the
/// sum of the sample lengths of the chunks it carries. A chunk whose bounds
/// are inverted is a caller bug and panics.
///
/// # Panics
///
/// Panics when a chunk's `end` is before its `start`.
#[must_use]
pub fn collect_windows(
    chunks: &[SpeechChunk],
    sampling_rate: usize,
    max_duration_s: f64,
) -> Vec<Window> {
    if chunks.is_empty() {
        return vec![Window {
            audio_length_samples: 0,
            offset_seconds: 0.0,
            duration_seconds: 0.0,
            segments: Vec::new(),
        }];
    }

    let max_samples = max_duration_s * sampling_rate as f64;
    let mut windows: Vec<Window> = Vec::new();
    let mut current_segments: Vec<SpeechChunk> = Vec::new();
    let mut current_duration = 0usize;
    let mut total_duration = 0usize;

    for &chunk in chunks {
        let chunk_samples = chunk
            .end
            .checked_sub(chunk.start)
            .expect("a speech chunk's end is not before its start");
        if (current_duration + chunk_samples) as f64 > max_samples {
            // Flush the current window. The triggering chunk opens the next
            // one alone, and the library does not add it to that window's
            // segment list.
            windows.push(Window {
                audio_length_samples: current_duration,
                offset_seconds: total_duration as f64 / sampling_rate as f64,
                duration_seconds: current_duration as f64 / sampling_rate as f64,
                segments: std::mem::take(&mut current_segments),
            });
            total_duration += current_duration;
            current_duration = chunk_samples;
        } else {
            current_segments.push(chunk);
            current_duration += chunk_samples;
        }
    }

    windows.push(Window {
        audio_length_samples: current_duration,
        offset_seconds: total_duration as f64 / sampling_rate as f64,
        duration_seconds: current_duration as f64 / sampling_rate as f64,
        segments: current_segments,
    });
    windows
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: usize = 16000;

    fn chunk(start: usize, end: usize) -> SpeechChunk {
        SpeechChunk { start, end }
    }

    // Two chunks totalling 200 samples fit under a 30 s maximum (480000
    // samples): one window, offset 0, duration 200 / 16000, both segments.
    #[test]
    fn joins_whole_chunks_up_to_the_maximum() {
        let chunks = vec![chunk(0, 100), chunk(200, 300)];
        let windows = collect_windows(&chunks, RATE, DEFAULT_MAX_WINDOW_SECONDS);
        assert_eq!(
            windows,
            vec![Window {
                audio_length_samples: 200,
                offset_seconds: 0.0,
                duration_seconds: 200.0 / 16000.0,
                segments: chunks.clone(),
            }]
        );
    }

    // At a 0.125 s maximum (2000 samples), chunks of 1000 samples join until
    // the third would make 3000 > 2000: the first window flushes with chunks
    // 0 and 1, and chunk 2 opens the second window alone. The library starts
    // the second window's segment list empty, so its segments are [] while
    // its audio is chunk 2's 1000 samples; its offset is the 2000 samples of
    // speech flushed before it, 0.125 s.
    #[test]
    fn flushes_before_a_chunk_that_would_exceed_the_maximum() {
        let chunks = vec![chunk(0, 1000), chunk(2000, 3000), chunk(4000, 5000)];
        let windows = collect_windows(&chunks, RATE, 0.125);
        assert_eq!(windows.len(), 2);
        assert_eq!(windows[0].audio_length_samples, 2000);
        assert_eq!(windows[0].offset_seconds, 0.0);
        assert_eq!(windows[0].duration_seconds, 0.125);
        assert_eq!(windows[0].segments, vec![chunk(0, 1000), chunk(2000, 3000)]);
        assert_eq!(windows[1].audio_length_samples, 1000);
        assert_eq!(windows[1].offset_seconds, 0.125);
        assert_eq!(windows[1].duration_seconds, 1000.0 / 16000.0);
        assert!(windows[1].segments.is_empty());
    }

    // One chunk of 600000 samples at a 30 s maximum (480000 samples): the
    // flush fires before it is added, so the library first records the empty
    // window it had, then carries the oversized chunk unsplit in a window of
    // its own (37.5 s).
    #[test]
    fn a_chunk_longer_than_the_maximum_is_never_split() {
        let chunks = vec![chunk(0, 600000)];
        let windows = collect_windows(&chunks, RATE, DEFAULT_MAX_WINDOW_SECONDS);
        assert_eq!(windows.len(), 2);
        assert_eq!(windows[0].audio_length_samples, 0);
        assert_eq!(windows[0].offset_seconds, 0.0);
        assert_eq!(windows[0].duration_seconds, 0.0);
        assert!(windows[0].segments.is_empty());
        assert_eq!(windows[1].audio_length_samples, 600000);
        assert_eq!(windows[1].duration_seconds, 37.5);
        assert!(windows[1].segments.is_empty());
    }

    // No speech chunks: one empty window with zero offset, duration and
    // segments (`vad.py:193-199`).
    #[test]
    fn no_speech_yields_one_empty_window() {
        let windows = collect_windows(&[], RATE, DEFAULT_MAX_WINDOW_SECONDS);
        assert_eq!(
            windows,
            vec![Window {
                audio_length_samples: 0,
                offset_seconds: 0.0,
                duration_seconds: 0.0,
                segments: Vec::new(),
            }]
        );
    }
}
