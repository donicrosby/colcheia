//! The chunk collector: whole speech chunks, joined in order up to a caller's
//! maximum.
//!
//! [`collect_window_cuts`] is the speed baseline library's `collect_chunks`
//! (v1.2.1, commit `65882eee9f5cdbeeb2d877f1131d48cf241b327d`,
//! `vad.py:186-243`) reduced to each window's cut: a chunk that overflows the
//! running window supplies the next window's audio and is never listed in
//! that window's segments, and when the running window is empty and the next
//! chunk overflows it, an empty window is flushed first. [`collect_windows`]
//! derives the library's metadata records from the same cuts, so the join rule
//! has one implementation.
//!
//! The ordered rules:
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

use crate::{SpeechChunk, WindowingError};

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

/// The chunks each window's audio is cut from, in window order.
///
/// An empty window — the no-speech window, and the empty window flushed before
/// a first chunk that alone exceeds the maximum — contributes an empty list.
/// The library's join rule has this one implementation; [`collect_windows`]
/// builds its [`Window`] records from the result, so every window's
/// `audio_length_samples` is the sum of its chunks' lengths by construction.
///
/// A chunk whose bounds are inverted is refused with a typed error.
pub fn collect_window_cuts(
    chunks: &[SpeechChunk],
    sampling_rate: usize,
    max_duration_s: f64,
) -> Result<Vec<Vec<SpeechChunk>>, WindowingError> {
    if chunks.is_empty() {
        return Ok(vec![Vec::new()]);
    }

    let max_samples = max_duration_s * sampling_rate as f64;
    let mut cuts: Vec<Vec<SpeechChunk>> = Vec::new();
    let mut current: Vec<SpeechChunk> = Vec::new();
    let mut current_duration = 0usize;

    for &chunk in chunks {
        let chunk_samples = chunk
            .end
            .checked_sub(chunk.start)
            .ok_or(WindowingError::InvertedChunk)?;
        if (current_duration + chunk_samples) as f64 > max_samples {
            // Flush the running window; the triggering chunk opens the next
            // one alone, and the library does not list it in that window's
            // segments.
            cuts.push(std::mem::take(&mut current));
            current.push(chunk);
            current_duration = chunk_samples;
        } else {
            current.push(chunk);
            current_duration += chunk_samples;
        }
    }
    cuts.push(current);
    Ok(cuts)
}

/// Joins whole speech chunks into windows of at most `max_duration_s` seconds
/// of speech, in order.
///
/// The audio itself is not needed: a window's `audio_length_samples` is the
/// sum of the sample lengths of the chunks it carries. A chunk whose bounds
/// are inverted is refused with a typed error.
///
/// # Errors
///
/// Returns [`WindowingError::InvertedChunk`] when a chunk's `end` is before
/// its `start`.
pub fn collect_windows(
    chunks: &[SpeechChunk],
    sampling_rate: usize,
    max_duration_s: f64,
) -> Result<Vec<Window>, WindowingError> {
    let cuts = collect_window_cuts(chunks, sampling_rate, max_duration_s)?;
    let mut windows: Vec<Window> = Vec::with_capacity(cuts.len());
    let mut total_duration = 0usize;

    for (index, cut) in cuts.iter().enumerate() {
        let audio_length_samples: usize = cut
            .iter()
            .map(|chunk| chunk.end - chunk.start)
            .sum::<usize>();
        let segments = if index == 0 {
            cut.clone()
        } else {
            // The chunk that opened the window carries its audio but is not
            // in the library's segment list.
            cut.iter().skip(1).copied().collect()
        };
        windows.push(Window {
            audio_length_samples,
            offset_seconds: total_duration as f64 / sampling_rate as f64,
            duration_seconds: audio_length_samples as f64 / sampling_rate as f64,
            segments,
        });
        total_duration += audio_length_samples;
    }
    Ok(windows)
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
        let windows = collect_windows(&chunks, RATE, DEFAULT_MAX_WINDOW_SECONDS)
            .expect("the test chunks are valid");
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
        let windows = collect_windows(&chunks, RATE, 0.125).expect("the test chunks are valid");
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
        let windows = collect_windows(&chunks, RATE, DEFAULT_MAX_WINDOW_SECONDS)
            .expect("the test chunks are valid");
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
        let windows = collect_windows(&[], RATE, DEFAULT_MAX_WINDOW_SECONDS)
            .expect("empty chunks still produce an empty window");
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

    // The cut behind `a_chunk_longer_than_the_maximum_is_never_split`: the
    // flush fires before the oversized first chunk, so the empty window is
    // recorded first and the chunk's own window carries it alone
    // (`vad.py:210-226`).
    #[test]
    fn an_oversized_first_chunk_is_an_empty_window_then_the_chunk() {
        let chunks = vec![chunk(0, 600_000)];
        let cuts = collect_window_cuts(&chunks, RATE, DEFAULT_MAX_WINDOW_SECONDS)
            .expect("the test chunks are valid");
        assert_eq!(cuts, vec![Vec::new(), chunks]);
    }

    // Two consecutive chunks each longer than a 0.125 s maximum (2000
    // samples): the first flushes the empty window and opens its own window;
    // the second overflows that running window, so it takes a window alone and
    // is not listed in it (`vad.py:210-233`).
    #[test]
    fn two_consecutive_oversized_chunks_each_take_their_own_window() {
        let chunks = vec![chunk(0, 5000), chunk(6000, 11000)];
        let cuts = collect_window_cuts(&chunks, RATE, 0.125).expect("the test chunks are valid");
        assert_eq!(
            cuts,
            vec![Vec::new(), vec![chunk(0, 5000)], vec![chunk(6000, 11000)],]
        );
    }

    // The multi-window shape: three 1000-sample chunks under a 0.125 s maximum
    // (2000 samples) — the first two join one window, the third overflows the
    // running window and opens its own (`vad.py:209-233`).
    #[test]
    fn the_multi_window_cut_keeps_each_windows_chunks() {
        let chunks = vec![chunk(0, 1000), chunk(2000, 3000), chunk(4000, 5000)];
        let cuts = collect_window_cuts(&chunks, RATE, 0.125).expect("the test chunks are valid");
        assert_eq!(
            cuts,
            vec![
                vec![chunk(0, 1000), chunk(2000, 3000)],
                vec![chunk(4000, 5000)],
            ]
        );
    }
}
