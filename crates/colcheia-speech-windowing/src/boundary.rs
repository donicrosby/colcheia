//! The speech-boundary machine.
//!
//! [`speech_chunks`] is the speed baseline library's `get_speech_timestamps`
//! (v1.2.1, commit `65882eee9f5cdbeeb2d877f1131d48cf241b327d`,
//! `vad.py:45-183`) over a caller-supplied probability sequence. The ordered
//! rules, as the source applies them:
//!
//! 1. Derived quantities (`:74-80`): the negative threshold defaults to
//!    `max(threshold - 0.15, 0.01)` (`:94-95`); `max_speech_samples` is
//!    `sampling_rate * max_speech_duration_s - 512 - 2 * speech_pad_samples`;
//!    the silence that tracks a maximum-speech cut is hardcoded at 98 ms.
//! 2. Input padding (`:86-88`): `512 - length % 512` zeros, a FULL extra
//!    512-sample frame when the length is already a multiple of 512. The
//!    machine consumes the probabilities of the padded audio, so this rule
//!    fixes how many frames the sequence must hold ([`frame_count`]).
//! 3. The frame loop (`:96-159`): a speech start at the first frame at or
//!    above the threshold; speech returning after a tentative end clears it
//!    and may advance the next start; the legacy maximum-speech cut, whose
//!    first branch cuts at a tracked `prev_end` and whose second branch cuts
//!    at the current frame; `prev_end` tracked once a silence passes 98 ms;
//!    a silence below the negative threshold that passes the minimum ends the
//!    chunk; the tail rule keeps trailing speech to the unpadded length.
//! 4. The pad pass (`:161-181`): the first start and the last end take a pad
//!    clamped to the audio; adjacent chunks closer than two pads split the
//!    gap in half with integer arithmetic, otherwise each takes a full pad.
//!
//! The output is sample boundaries only.

use crate::{SpeechChunk, WindowingError};

/// Samples per speech-probability frame (the machine's frame size).
pub const FRAME_SAMPLES: usize = 512;

/// The machine's options. Every option is an explicit input; the defaults
/// are the speed baseline library's `VadOptions` (`vad.py:14-42`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundaryOptions {
    /// A probability at or above this value is speech.
    pub threshold: f64,
    /// The silence threshold; `None` means [`Self::resolved_negative_threshold`].
    pub neg_threshold: Option<f64>,
    /// Speech chunks shorter than this many milliseconds are dropped.
    pub min_speech_duration_ms: u32,
    /// The maximum speech-chunk duration in seconds; infinite means no cut.
    pub max_speech_duration_s: f64,
    /// Silence this many milliseconds long ends a speech chunk.
    pub min_silence_duration_ms: u32,
    /// Padding each finished chunk takes on each side, in milliseconds.
    pub speech_pad_ms: u32,
}

impl Default for BoundaryOptions {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            neg_threshold: None,
            min_speech_duration_ms: 0,
            max_speech_duration_s: f64::INFINITY,
            min_silence_duration_ms: 2000,
            speech_pad_ms: 400,
        }
    }
}

impl BoundaryOptions {
    /// The negative threshold the machine uses: the explicit value when one
    /// is set, else `max(threshold - 0.15, 0.01)` (`vad.py:94-95`).
    pub fn resolved_negative_threshold(&self) -> f64 {
        self.neg_threshold
            .unwrap_or_else(|| (self.threshold - 0.15).max(0.01))
    }
}

/// The padded sample count the machine's frame loop runs over: the input
/// length plus `512 - length % 512` zeros, a full extra frame when the length
/// is already a multiple of 512 (`vad.py:86-88`).
pub fn padded_length(audio_length_samples: usize) -> usize {
    audio_length_samples + (FRAME_SAMPLES - audio_length_samples % FRAME_SAMPLES)
}

/// The number of probability frames [`speech_chunks`] takes for an input of
/// `audio_length_samples` samples.
pub fn frame_count(audio_length_samples: usize) -> usize {
    padded_length(audio_length_samples) / FRAME_SAMPLES
}

/// Turns per-frame speech probabilities into speech chunks.
///
/// `probabilities` holds one probability per frame of the padded audio
/// ([`frame_count`] entries); `audio_length_samples` is the unpadded
/// recording length the tail rule and the pads clamp to.
///
/// # Errors
///
/// Returns [`WindowingError::FrameCountMismatch`] when `probabilities.len()`
/// is not [`frame_count`] of `audio_length_samples`.
pub fn speech_chunks(
    probabilities: &[f32],
    audio_length_samples: usize,
    sampling_rate: usize,
    options: &BoundaryOptions,
) -> Result<Vec<SpeechChunk>, WindowingError> {
    let frames = frame_count(audio_length_samples);
    if probabilities.len() != frames {
        return Err(WindowingError::FrameCountMismatch {
            frames,
            audio_length_samples,
        });
    }

    let threshold = options.threshold;
    let neg_threshold = options.resolved_negative_threshold();
    let min_speech_samples =
        millis_to_samples(sampling_rate, options.min_speech_duration_ms as f64);
    let speech_pad_samples = millis_to_samples(sampling_rate, options.speech_pad_ms as f64);
    let min_silence_samples =
        millis_to_samples(sampling_rate, options.min_silence_duration_ms as f64);
    let min_silence_samples_at_max_speech = millis_to_samples(sampling_rate, 98.0);
    let max_speech_samples = sampling_rate as f64 * options.max_speech_duration_s
        - FRAME_SAMPLES as f64
        - 2.0 * speech_pad_samples;

    let mut speeches: Vec<SpeechChunk> = Vec::new();
    let mut current: Option<SpeechChunk> = None;
    // A tentative segment end (the first silence frame), 0 when unset.
    let mut temp_end = 0usize;
    // A potential segment limit recorded when a silence passes 98 ms, 0 when
    // unset.
    let mut prev_end = 0usize;
    // Where a chunk restarts after a maximum-speech cut, 0 when unset.
    let mut next_start = 0usize;

    for (index, probability) in probabilities.iter().enumerate() {
        let probability = f64::from(*probability);
        let frame_start = FRAME_SAMPLES * index;

        // Speech returning after a tentative end clears it; once the
        // tentative end is beyond the 98 ms tracking point, the next chunk's
        // start advances here (`:103-106`).
        if probability >= threshold && temp_end != 0 {
            temp_end = 0;
            if next_start < prev_end {
                next_start = frame_start;
            }
        }

        // Speech start at the first frame at or above the threshold
        // (`:108-111`).
        if probability >= threshold && current.is_none() {
            current = Some(SpeechChunk {
                start: frame_start,
                end: 0,
            });
            continue;
        }

        // The legacy maximum-speech cut (`:113-133`).
        if let Some(chunk) = current {
            if (frame_start as f64 - chunk.start as f64) > max_speech_samples {
                if prev_end != 0 {
                    // Cut at the tracked silence, then continue from the
                    // tracked next start; stop when that start precedes the
                    // cut (`:117-126`).
                    speeches.push(SpeechChunk {
                        start: chunk.start,
                        end: prev_end,
                    });
                    current = if next_start < prev_end {
                        None
                    } else {
                        Some(SpeechChunk {
                            start: next_start,
                            end: 0,
                        })
                    };
                    prev_end = 0;
                    next_start = 0;
                    temp_end = 0;
                } else {
                    // No tracked silence: cut at the current frame and wait
                    // for a new speech start (`:127-133`).
                    speeches.push(SpeechChunk {
                        start: chunk.start,
                        end: frame_start,
                    });
                    current = None;
                    prev_end = 0;
                    next_start = 0;
                    temp_end = 0;
                    continue;
                }
            }
        }

        // Silence below the negative threshold: a tentative end, the 98 ms
        // `prev_end` tracking, and the minimum-silence end (`:135-152`).
        if probability < neg_threshold {
            if let Some(chunk) = current {
                if temp_end == 0 {
                    temp_end = frame_start;
                }
                if (frame_start - temp_end) as f64 > min_silence_samples_at_max_speech {
                    prev_end = temp_end;
                }
                if ((frame_start - temp_end) as f64) < min_silence_samples {
                    continue;
                }
                current = None;
                let ended = SpeechChunk {
                    start: chunk.start,
                    end: temp_end,
                };
                if (ended.end - ended.start) as f64 > min_speech_samples {
                    speeches.push(ended);
                }
                prev_end = 0;
                next_start = 0;
                temp_end = 0;
            }
        }
    }

    // The tail rule: trailing speech runs to the unpadded length (`:154-159`).
    if let Some(chunk) = current {
        if (audio_length_samples - chunk.start) as f64 > min_speech_samples {
            speeches.push(SpeechChunk {
                start: chunk.start,
                end: audio_length_samples,
            });
        }
    }

    pad_speeches(&mut speeches, audio_length_samples, speech_pad_samples);
    Ok(speeches)
}

/// `sampling_rate * milliseconds / 1000`, in the order the source computes it
/// (`vad.py:72-80`).
fn millis_to_samples(sampling_rate: usize, milliseconds: f64) -> f64 {
    sampling_rate as f64 * milliseconds / 1000.0
}

/// The pad pass (`vad.py:161-181`).
fn pad_speeches(
    speeches: &mut [SpeechChunk],
    audio_length_samples: usize,
    speech_pad_samples: f64,
) {
    let two_pads = 2.0 * speech_pad_samples;
    for index in 0..speeches.len() {
        if index == 0 {
            speeches[index].start =
                (speeches[index].start as f64 - speech_pad_samples).max(0.0) as usize;
        }
        if index + 1 != speeches.len() {
            let end = speeches[index].end as i64;
            let next_start = speeches[index + 1].start as i64;
            let silence_duration = next_start - end;
            if (silence_duration as f64) < two_pads {
                // A gap shorter than two pads: split it in half with integer
                // floor division, so the two pads meet.
                let half = silence_duration.div_euclid(2);
                speeches[index].end = (end + half) as usize;
                speeches[index + 1].start = (next_start - half).max(0) as usize;
            } else {
                // A gap at least two pads wide: each side takes a full pad.
                speeches[index].end =
                    ((end as f64 + speech_pad_samples).min(audio_length_samples as f64)) as usize;
                speeches[index + 1].start =
                    (next_start as f64 - speech_pad_samples).max(0.0) as usize;
            }
        } else {
            speeches[index].end = ((speeches[index].end as f64 + speech_pad_samples)
                .min(audio_length_samples as f64)) as usize;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: usize = 16000;

    fn defaults() -> BoundaryOptions {
        BoundaryOptions::default()
    }

    fn repeat(probability: f32, frames: usize) -> Vec<f32> {
        vec![probability; frames]
    }

    fn chain(parts: &[(f32, usize)]) -> Vec<f32> {
        let mut out = Vec::new();
        for &(probability, frames) in parts {
            out.extend(repeat(probability, frames));
        }
        out
    }

    fn chunk(start: usize, end: usize) -> SpeechChunk {
        SpeechChunk { start, end }
    }

    // Hand-computed sequence: frames 0-1 silence, 2-4 speech, 2560 samples.
    // The machine starts the chunk at frame 2 = sample 1024 (`:108-111`); the
    // tail rule ends it at the unpadded length 2560 (`:154-159`); the first
    // start's pad 6400 clamps to 0 and the last end's pad clamps to 2560.
    #[test]
    fn speech_start_and_tail_rule() {
        let probabilities = chain(&[(0.0, 2), (0.9, 3), (0.0, 1)]);
        let chunks = speech_chunks(&probabilities, 5 * FRAME_SAMPLES, RATE, &defaults())
            .expect("the test input has the recorded frame count");
        assert_eq!(chunks, vec![chunk(0, 2560)]);
    }

    // Frames 0-1 speech (start 0), frames 2-3 silence begin a tentative end at
    // sample 1024 (`:135-137`, 512 and 1024 samples of silence stay under the
    // 2000 ms minimum so the chunk is not cut), frame 4 speech clears it
    // (`:103-104`). Frames 5-65 are a second silence of 61 * 512 = 31232
    // samples, under the 32000-sample minimum, so the chunk is not cut; at
    // frame 9 the silence is 9 * 512 - 2560 = 2048 > 1568 (98 ms), so
    // `prev_end` records the second tentative end 2560 (`:139-140`). Frames
    // 66-67 speech clear it and move `next_start` to 33792 (`:105-106`); the
    // tail rule ends the chunk at 68 * 512 = 34816.
    //
    // The expectation depends on the clearing: without it `temp_end` stays
    // 1024, so at frame 65 the second silence measures 65 * 512 - 1024 =
    // 32256 >= 32000 and ends the chunk at 1024; frames 66-67 then start a
    // new chunk at 33792, the tail rule ends it at 34816, and the pad pass
    // splits the 32768-sample gap with full pads into [(0, 7424), (27392,
    // 34816)] instead of the one chunk below.
    #[test]
    fn returning_speech_clears_a_tentative_end() {
        let probabilities = chain(&[(0.9, 2), (0.1, 2), (0.9, 1), (0.1, 61), (0.9, 2), (0.0, 1)]);
        let chunks = speech_chunks(&probabilities, 68 * FRAME_SAMPLES, RATE, &defaults())
            .expect("the test input has the recorded frame count");
        assert_eq!(chunks, vec![chunk(0, 34816)]);
    }

    // Frames 0-1 speech, frames 2-64 silence: at frame 6 the silence is
    // 4 * 512 = 2048 samples > 1568 (98 ms), so `prev_end` records the
    // tentative end 1024 (`:139-140`); the last silence frame is 62 * 512 =
    // 31744 < 32000 (2000 ms), so the chunk is not cut (`:141-142`); frames
    // 65-66 speech clear the tentative end and move the next start to
    // 33280 (`:105-106`). The tail rule ends the chunk at 67 * 512 = 34304.
    #[test]
    fn silence_shorter_than_the_minimum_does_not_end_the_chunk() {
        let probabilities = chain(&[(0.9, 2), (0.1, 63), (0.9, 2), (0.0, 1)]);
        let chunks = speech_chunks(&probabilities, 67 * FRAME_SAMPLES, RATE, &defaults())
            .expect("the test input has the recorded frame count");
        assert_eq!(chunks, vec![chunk(0, 34304)]);
    }

    // The same start, but frames 2-65 are silence: at frame 65 the silence is
    // 63 * 512 = 32256 ≥ 32000, so the chunk ends at the tentative end 1024
    // (`:144-149`); frames 66-67 speech start a new chunk at 33792; the tail
    // rule ends it at 34816. The raw gap 33792 - 1024 = 32768 is at least two
    // pads (12800), so each side takes a full pad (`:171-177`): 1024 + 6400 =
    // 7424 and 33792 - 6400 = 27392.
    #[test]
    fn silence_past_the_minimum_ends_the_chunk_and_full_pads_apply() {
        let probabilities = chain(&[(0.9, 2), (0.1, 64), (0.9, 2), (0.0, 1)]);
        let chunks = speech_chunks(&probabilities, 68 * FRAME_SAMPLES, RATE, &defaults())
            .expect("the test input has the recorded frame count");
        assert_eq!(chunks, vec![chunk(0, 7424), chunk(27392, 34816)]);
    }

    // A maximum-speech cut with a tracked `prev_end` (`:117-126`). Speech runs
    // from frame 0; frames 10-19 are silence, so at frame 14 the silence is
    // 4 * 512 = 2048 > 1568 and `prev_end` records 5120; at frame 20 speech
    // returns and moves the next start to 10240. `max_speech_duration_s` 2.0
    // gives `max_speech_samples` = 32000 - 512 - 12800 = 18688, and frame 37
    // starts at 18944 > 18688: the chunk is cut at `prev_end` = 5120 and a new
    // chunk starts at 10240; the tail rule ends it at 20992. The raw gap
    // 10240 - 5120 = 5120 is under two pads, so the pad pass splits it
    // (5120 // 2 = 2560): 5120 + 2560 = 7680 and 10240 - 2560 = 7680.
    #[test]
    fn legacy_cut_lands_at_a_tracked_prev_end() {
        let mut options = defaults();
        options.max_speech_duration_s = 2.0;
        let probabilities = chain(&[(0.9, 10), (0.1, 10), (0.9, 21), (0.0, 1)]);
        let chunks = speech_chunks(&probabilities, 41 * FRAME_SAMPLES, RATE, &options)
            .expect("the test input has the recorded frame count");
        assert_eq!(chunks, vec![chunk(0, 7680), chunk(7680, 20992)]);
    }

    // The same cut without a tracked `prev_end` (`:127-133`). Frames 10-11 are
    // silence (512 and 1024 samples, never past the 1568-sample tracking
    // point), so `prev_end` stays 0; frame 37 starts at 18944 > 18688 and the
    // chunk is cut at the current frame 18944, not at a silence. Frames 38-40
    // speech start a new chunk at 19456; the tail rule ends it at 20992. The
    // raw gap 512 is under two pads, so the pad pass splits it (512 // 2 =
    // 256): 18944 + 256 = 19200 and 19456 - 256 = 19200.
    #[test]
    fn legacy_cut_trims_at_the_current_frame_without_prev_end() {
        let mut options = defaults();
        options.max_speech_duration_s = 2.0;
        let probabilities = chain(&[(0.9, 10), (0.1, 2), (0.9, 29), (0.0, 1)]);
        let chunks = speech_chunks(&probabilities, 41 * FRAME_SAMPLES, RATE, &options)
            .expect("the test input has the recorded frame count");
        assert_eq!(chunks, vec![chunk(0, 19200), chunk(19200, 20992)]);
    }

    // A minimum silence of 300 ms (4800 samples) with frames 5-15 silence: at
    // frame 15 the silence is 10 * 512 = 5120 ≥ 4800, so the chunk ends at the
    // tentative end 2560; frames 16-17 speech start a new chunk at 8192; the
    // tail rule ends it at 9216. The raw gap 8192 - 2560 = 5632 is under two
    // pads (12800), so the pad pass splits it (5632 // 2 = 2816): 2560 + 2816 =
    // 5376 and 8192 - 2816 = 5376.
    #[test]
    fn splits_a_gap_shorter_than_two_pads() {
        let mut options = defaults();
        options.min_silence_duration_ms = 300;
        let probabilities = chain(&[(0.9, 5), (0.1, 11), (0.9, 2), (0.0, 1)]);
        let chunks = speech_chunks(&probabilities, 18 * FRAME_SAMPLES, RATE, &options)
            .expect("the test input has the recorded frame count");
        assert_eq!(chunks, vec![chunk(0, 5376), chunk(5376, 9216)]);
    }

    // An input whose length is already a multiple of 512 takes a FULL extra
    // frame (`:86-88`): 1024 samples pad to 1536, three frames, the last of
    // which covers samples 1024..1536 beyond the audio. Frame 0 is silence,
    // frames 1-2 speech start the chunk at 512; the tail rule and the pads
    // clamp it to 0..1024.
    #[test]
    fn already_framed_audio_takes_a_full_extra_frame() {
        assert_eq!(padded_length(1024), 1536);
        assert_eq!(frame_count(1024), 3);
        assert_eq!(padded_length(1000), 1024);
        assert_eq!(frame_count(1000), 2);
        assert_eq!(padded_length(0), 512);
        let probabilities = chain(&[(0.0, 1), (0.9, 2)]);
        let chunks = speech_chunks(&probabilities, 1024, RATE, &defaults())
            .expect("the test input has the recorded frame count");
        assert_eq!(chunks, vec![chunk(0, 1024)]);
    }

    // The negative threshold defaults to max(threshold - 0.15, 0.01)
    // (`:94-95`): 0.4 - 0.15 = 0.25, and 0.1 - 0.15 floors at 0.01. With the
    // 0.25 rule, the 0.3 frames at 6-16 are NOT below the negative threshold,
    // so no tentative end opens and the chunk runs to 9216; a threshold used
    // as the negative threshold would cut it at 2560.
    #[test]
    fn negative_threshold_defaults_to_the_rule() {
        let mut options = defaults();
        options.threshold = 0.4;
        options.min_silence_duration_ms = 300;
        assert_eq!(options.resolved_negative_threshold(), 0.25);
        let mut floored = defaults();
        floored.threshold = 0.1;
        assert_eq!(floored.resolved_negative_threshold(), 0.01);
        let probabilities = chain(&[(0.9, 5), (0.3, 11), (0.9, 2), (0.0, 1)]);
        let chunks = speech_chunks(&probabilities, 18 * FRAME_SAMPLES, RATE, &options)
            .expect("the test input has the recorded frame count");
        assert_eq!(chunks, vec![chunk(0, 9216)]);
    }

    // The same 18-frame sequence under the default 2000 ms minimum silence:
    // the 11 silence frames (5120 samples) stay under 32000, so speech
    // returning at frame 16 keeps one chunk 0..9216. With the 300 ms override
    // the same input yields two chunks (see
    // `splits_a_gap_shorter_than_two_pads`).
    #[test]
    fn minimum_silence_override_moves_the_boundaries() {
        let probabilities = chain(&[(0.9, 5), (0.1, 11), (0.9, 2), (0.0, 1)]);
        let default = speech_chunks(&probabilities, 18 * FRAME_SAMPLES, RATE, &defaults())
            .expect("the test input has the recorded frame count");
        assert_eq!(default, vec![chunk(0, 9216)]);
        let mut shortened = defaults();
        shortened.min_silence_duration_ms = 300;
        let overridden = speech_chunks(&probabilities, 18 * FRAME_SAMPLES, RATE, &shortened)
            .expect("the test input has the recorded frame count");
        assert_eq!(overridden, vec![chunk(0, 5376), chunk(5376, 9216)]);
    }

    // Frames 0-4 silence, 5-8 speech (start 2560), 9-19 silence: the 300 ms
    // minimum (4800 samples) ends the chunk at the tentative end 4608 at frame
    // 19 (10 * 512 = 5120 ≥ 4800). With the default 400 ms pad (6400) the
    // start clamps to 0 and the end to 10240; with a 100 ms pad (1600) the
    // chunk is 2560 - 1600 = 960 to 4608 + 1600 = 6208.
    #[test]
    fn speech_pad_override_moves_the_boundaries() {
        let mut options = defaults();
        options.min_silence_duration_ms = 300;
        let probabilities = chain(&[(0.1, 5), (0.9, 4), (0.1, 11), (0.0, 1)]);
        let default = speech_chunks(&probabilities, 20 * FRAME_SAMPLES, RATE, &options)
            .expect("the test input has the recorded frame count");
        assert_eq!(default, vec![chunk(0, 10240)]);
        let mut narrowed = options;
        narrowed.speech_pad_ms = 100;
        let overridden = speech_chunks(&probabilities, 20 * FRAME_SAMPLES, RATE, &narrowed)
            .expect("the test input has the recorded frame count");
        assert_eq!(overridden, vec![chunk(960, 6208)]);
    }

    // Three frames at 0.4: under the default threshold 0.5 they are silence
    // and the machine returns no chunks; under 0.3 they are speech and the
    // whole 1536-sample input is one chunk.
    #[test]
    fn threshold_override_moves_the_boundaries() {
        let probabilities = chain(&[(0.4, 3), (0.0, 1)]);
        let default = speech_chunks(&probabilities, 3 * FRAME_SAMPLES, RATE, &defaults())
            .expect("the test input has the recorded frame count");
        assert!(default.is_empty());
        let mut lowered = defaults();
        lowered.threshold = 0.3;
        let overridden = speech_chunks(&probabilities, 3 * FRAME_SAMPLES, RATE, &lowered)
            .expect("the test input has the recorded frame count");
        assert_eq!(overridden, vec![chunk(0, 1536)]);
    }

    #[test]
    fn frame_count_mismatch_is_a_typed_error() {
        let error = speech_chunks(&repeat(0.9, 2), 1024, RATE, &defaults())
            .expect_err("a short probability sequence is refused");
        assert!(matches!(error, WindowingError::FrameCountMismatch { .. }));
    }
}
