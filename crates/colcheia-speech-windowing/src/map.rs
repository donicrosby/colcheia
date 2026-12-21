//! The silence map: from a window-relative segment time back to recording
//! time.
//!
//! [`SilenceMap`] is the speed baseline library's `SpeechTimestampsMap`
//! (v1.2.1, commit `65882eee9f5cdbeeb2d877f1131d48cf241b327d`,
//! `vad.py:246-285`):
//!
//! * the dropped silence before each chunk accumulates into
//!   `total_silence_before` (`:255-263`);
//! * a chunk's end in the concatenated-speech timeline is its recording end
//!   less that accumulated silence (`:262`);
//! * [`SilenceMap::chunk_index`] resolves a time by bisecting the
//!   concatenated ends — the first end strictly greater than the time's
//!   sample, clamped to the last chunk; an END time landing exactly on a
//!   boundary belongs to the chunk that ends there (`:277-285`);
//! * [`SilenceMap::original_time`] adds the silence before the resolved chunk
//!   back and rounds to two decimals (`:265-275`).

use crate::{SpeechChunk, WindowingError};

/// Restores window-relative segment times to recording time.
#[derive(Debug, Clone)]
pub struct SilenceMap {
    /// Each chunk's end in the concatenated-speech timeline, in samples.
    chunk_end_sample: Vec<usize>,
    /// Seconds of dropped silence before each chunk.
    total_silence_before: Vec<f64>,
    sampling_rate: usize,
}

impl SilenceMap {
    /// Builds the map from a recording's speech chunks in order.
    ///
    /// # Errors
    ///
    /// Returns [`WindowingError::EmptyChunks`] when `chunks` is empty: like
    /// the library's, the map needs at least one chunk to resolve a time
    /// against; [`WindowingError::ZeroSamplingRate`] when `sampling_rate` is
    /// zero; [`WindowingError::UnorderedChunks`] when a chunk starts before
    /// the previous chunk ends; and [`WindowingError::InvertedChunk`] when a
    /// chunk's `end` is before its `start`.
    pub fn new(chunks: &[SpeechChunk], sampling_rate: usize) -> Result<Self, WindowingError> {
        if chunks.is_empty() {
            return Err(WindowingError::EmptyChunks);
        }
        if sampling_rate == 0 {
            return Err(WindowingError::ZeroSamplingRate);
        }
        let mut chunk_end_sample = Vec::with_capacity(chunks.len());
        let mut total_silence_before = Vec::with_capacity(chunks.len());
        let mut previous_end = 0usize;
        let mut silent_samples = 0usize;
        for chunk in chunks {
            if chunk.end < chunk.start {
                return Err(WindowingError::InvertedChunk);
            }
            silent_samples += chunk
                .start
                .checked_sub(previous_end)
                .ok_or(WindowingError::UnorderedChunks)?;
            previous_end = chunk.end;
            chunk_end_sample.push(chunk.end - silent_samples);
            total_silence_before.push(silent_samples as f64 / sampling_rate as f64);
        }
        Ok(Self {
            chunk_end_sample,
            total_silence_before,
            sampling_rate,
        })
    }

    /// The index of the chunk a window-relative `time` belongs to.
    ///
    /// With `is_end`, a time whose sample lands exactly on a concatenated
    /// chunk end belongs to the chunk that ends there; otherwise it belongs to
    /// the first chunk whose end is beyond it, clamped to the last chunk
    /// (`vad.py:277-285`).
    pub fn chunk_index(&self, time: f64, is_end: bool) -> usize {
        let sample = (time * self.sampling_rate as f64) as usize;
        if is_end {
            if let Some(index) = self.chunk_end_sample.iter().position(|&end| end == sample) {
                return index;
            }
        }
        let last = self.chunk_end_sample.len() - 1;
        // `bisect` is a right bisect: the insertion point after every end at
        // or below the sample (`vad.py:282-285`).
        self.chunk_end_sample
            .partition_point(|&end| end <= sample)
            .min(last)
    }

    /// A window-relative `time` in recording time: the dropped silence before
    /// the chunk that owns the time is added back and the sum is rounded to
    /// two decimals (`vad.py:265-275`).
    pub fn original_time(&self, time: f64, chunk_index: Option<usize>, is_end: bool) -> f64 {
        let index = chunk_index.unwrap_or_else(|| self.chunk_index(time, is_end));
        round_to_two_decimals(self.total_silence_before[index] + time)
    }
}

/// Rounds to two decimals as the library's `round(value, 2)` does.
///
/// A non-finite value has no two-decimal rendering and is returned unchanged.
fn round_to_two_decimals(value: f64) -> f64 {
    if !value.is_finite() {
        return value;
    }
    format!("{value:.2}").parse().unwrap_or(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{collect_window_cuts, DEFAULT_MAX_WINDOW_SECONDS};

    const RATE: usize = 16000;

    fn chunk(start: usize, end: usize) -> SpeechChunk {
        SpeechChunk { start, end }
    }

    #[test]
    fn empty_silence_map_is_a_typed_error() {
        let error = SilenceMap::new(&[], RATE).expect_err("an empty silence map is refused");
        assert_eq!(error, WindowingError::EmptyChunks);
    }

    #[test]
    fn out_of_order_chunks_are_typed_errors() {
        let chunks = [chunk(100, 200), chunk(150, 250)];
        let error = SilenceMap::new(&chunks, RATE).expect_err("overlapping chunks are refused");
        assert_eq!(error, WindowingError::UnorderedChunks);

        let inverted = [chunk(200, 100)];
        let error = collect_window_cuts(&inverted, RATE, DEFAULT_MAX_WINDOW_SECONDS)
            .expect_err("an inverted chunk is refused");
        assert_eq!(error, WindowingError::InvertedChunk);
    }

    #[test]
    fn zero_sampling_rate_is_a_typed_error() {
        let error =
            SilenceMap::new(&[chunk(0, 1)], 0).expect_err("a zero sampling rate is refused");
        assert_eq!(error, WindowingError::ZeroSamplingRate);
    }

    #[test]
    fn nonfinite_values_pass_through_rounding() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let rounded = round_to_two_decimals(value);
            if value.is_nan() {
                assert!(rounded.is_nan());
            } else {
                assert_eq!(rounded, value);
            }
        }
    }

    #[test]
    fn restores_a_time_in_the_first_chunk() {
        let map = SilenceMap::new(&[chunk(3328, 397600)], RATE)
            .expect("the test chunks and sampling rate are valid");
        assert_eq!(map.original_time(1.2, None, false), 1.41);
        assert_eq!(map.chunk_index(1.2, false), 0);
    }

    // Two chunks [3328, 397600) and [448928, 843200): the silence before the
    // first is 3328 samples, the gap between them is 448928 - 397600 = 51328
    // samples, so the silence before the second is 54656 samples (3.416 s).
    // The concatenated ends are 397600 - 3328 = 394272 and 843200 - 54656 =
    // 788544.
    //
    // A time at sample 394272 (24.642 s) lands on the first chunk's
    // concatenated end: as an END it belongs to chunk 0 (0.208 + 24.642 =
    // 24.85); as a start the right bisect places it after the equal end,
    // chunk 1 (3.416 + 24.642 = 28.058 -> 28.06).
    #[test]
    fn boundary_exact_end_belongs_to_the_chunk_that_ends_there() {
        let chunks = [chunk(3328, 397600), chunk(448928, 843200)];
        let map =
            SilenceMap::new(&chunks, RATE).expect("the test chunks and sampling rate are valid");
        assert_eq!(map.chunk_index(24.642, true), 0);
        assert_eq!(map.chunk_index(24.642, false), 1);
        assert_eq!(map.original_time(24.642, None, true), 24.85);
        assert_eq!(map.original_time(24.642, None, false), 28.06);
    }

    // A time past the last concatenated end clamps to the last chunk: sample
    // 900000 bisects past 788544, and the clamp keeps chunk 1; the restored
    // time adds its 3.416 s of silence: 3.416 + 56.25 = 59.666 -> 59.67.
    #[test]
    fn clamps_to_the_last_chunk() {
        let chunks = [chunk(3328, 397600), chunk(448928, 843200)];
        let map =
            SilenceMap::new(&chunks, RATE).expect("the test chunks and sampling rate are valid");
        assert_eq!(map.chunk_index(900000.0 / 16000.0, false), 1);
        assert_eq!(map.original_time(900000.0 / 16000.0, None, false), 59.67);
    }

    // The restored sum rounds to two decimals: 0.208 + 1.201 = 1.409
    // restores to 1.41.
    #[test]
    fn restored_times_round_to_two_decimals() {
        let map = SilenceMap::new(&[chunk(3328, 397600)], RATE)
            .expect("the test chunks and sampling rate are valid");
        assert_eq!(map.original_time(1.201, None, false), 1.41);
    }
}
