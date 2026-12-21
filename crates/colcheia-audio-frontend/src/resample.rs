//! Resampling to the engine rate: a sinc resampler fed chunk by chunk, and
//! the whole-clip variant for callers that already hold the audio.
//!
//! A resampler that fails on audio that decoded is an error, not a refusal.

use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::audioadapter_buffers::owned::InterleavedOwned;
use rubato::{
    Async, FixedAsync, Indexing, Resampler, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};

use crate::decode::{DecodeError, DecodedAudio};

/// The rate the engine runs at, in Hz: every upload is resampled to it.
pub const ENGINE_RATE: u32 = 16_000;

/// The resampler's input chunk, in source frames: the largest amount of
/// source-rate audio the request path holds at once besides one packet.
const RESAMPLE_CHUNK_FRAMES: usize = 1024;

/// A sinc downsampler fed chunk by chunk, holding one input chunk and the
/// resampler's state — never the whole clip.
pub struct StreamingResampler {
    resampler: Async<f32>,
    input: Vec<f32>,
    /// The resampler's filter delay in output frames: trimmed from the start
    /// of the output across chunks, and the mark the raw output must reach
    /// before the tail is flushed.
    delay: usize,
    frames_to_trim: usize,
    output_frames_so_far: usize,
    /// Every source frame fed so far, and the output rate over the input rate.
    input_frames_so_far: usize,
    ratio: f64,
}

impl StreamingResampler {
    /// Build the resampler for one source rate.
    pub fn new(source_rate: u32) -> Result<Self, DecodeError> {
        let ratio = f64::from(ENGINE_RATE) / f64::from(source_rate);
        // The crate's own documented starting points: a 256-tap Blackman-Harris
        // sinc with the cutoff it picks for that length, cubic interpolation
        // between the oversampled filter points.
        let parameters = SincInterpolationParameters {
            sinc_len: 256,
            f_cutoff: None,
            oversampling_factor: 256,
            interpolation: SincInterpolationType::Cubic,
            window: WindowFunction::BlackmanHarris,
        };
        // The ratio never varies; a wide bound keeps the resampler permissive.
        let resampler = Async::<f32>::new_sinc(
            ratio,
            1.0,
            &parameters,
            RESAMPLE_CHUNK_FRAMES,
            1,
            FixedAsync::Input,
        )
        .map_err(|_| DecodeError::ResampleFailed)?;
        let frames_to_trim = resampler.output_delay();
        Ok(Self {
            resampler,
            input: Vec::with_capacity(RESAMPLE_CHUNK_FRAMES),
            delay: frames_to_trim,
            frames_to_trim,
            output_frames_so_far: 0,
            input_frames_so_far: 0,
            ratio,
        })
    }

    /// Feed one packet's mono frames; whole chunks are resampled as they
    /// fill, and their output appended to `out`.
    pub fn push(&mut self, mono: &[f32], out: &mut Vec<f32>) -> Result<(), DecodeError> {
        self.input_frames_so_far += mono.len();
        self.input.extend_from_slice(mono);
        while self.input.len() >= RESAMPLE_CHUNK_FRAMES {
            let (produced, data) = self.process(RESAMPLE_CHUNK_FRAMES, false)?;
            self.emit(produced, &data, out);
            self.input.drain(..RESAMPLE_CHUNK_FRAMES);
        }
        Ok(())
    }

    /// Resample the remainder, then flush the resampler's tail with zero
    /// chunks until the raw output reaches the whole clip's account — the
    /// ceiling of the input frames times the ratio, plus the delay trimmed
    /// from the start — and cut the output to it. A sinc needs half a filter
    /// of input ahead of a frame to emit it, so the last frames only come out
    /// once more input follows; the zeros are that input, and the whole-clip
    /// pass pumps the same way.
    pub fn finish(&mut self, out: &mut Vec<f32>) -> Result<(), DecodeError> {
        let frames = self.input.len();
        if frames > 0 {
            let (produced, data) = self.process(frames, true)?;
            self.emit(produced, &data, out);
            self.input.clear();
        }
        let expected = (self.input_frames_so_far as f64 * self.ratio).ceil() as usize;
        while self.output_frames_so_far < expected + self.delay {
            let (produced, data) = self.process(0, true)?;
            self.emit(produced, &data, out);
        }
        if out.len() > expected {
            out.truncate(expected);
        }
        Ok(())
    }

    /// Resample the next `frames` source frames of the input buffer. A full
    /// chunk is a chunk; the input's remainder, and the zeros past the end of
    /// the input, go through as a partial length, as a whole-clip pass does.
    fn process(&mut self, frames: usize, partial: bool) -> Result<(usize, Vec<f32>), DecodeError> {
        let indexing = partial.then_some(Indexing {
            input_offset: 0,
            output_offset: 0,
            active_channels_mask: None,
            partial_len: Some(frames),
        });
        let input = InterleavedSlice::new(&self.input, 1, self.input.len())
            .map_err(|_| DecodeError::ResampleFailed)?;
        let mut buffer = InterleavedOwned::new(0.0, 1, self.resampler.output_frames_max());
        let (_, produced) = self
            .resampler
            .process_into_buffer(&input, &mut buffer, indexing.as_ref())
            .map_err(|_| DecodeError::ResampleFailed)?;
        Ok((produced, buffer.take_data()))
    }

    /// Append one chunk's output, less the filter delay still to trim.
    fn emit(&mut self, produced: usize, data: &[f32], out: &mut Vec<f32>) {
        let skip = self
            .frames_to_trim
            .saturating_sub(self.output_frames_so_far)
            .min(produced);
        self.output_frames_so_far += produced;
        out.extend_from_slice(&data[skip..produced]);
    }
}

/// Resample audio already in memory to [`ENGINE_RATE`].
///
/// This holds the whole clip, and exists for callers that already do; the
/// request path uses [`decode_and_resample`], which never does. Audio at the
/// engine's rate is returned as it came.
///
/// # Errors
///
/// - [`DecodeError::ResampleFailed`] when the resampler cannot be built for
///   the source rate or fails while processing.
pub fn resample(audio: DecodedAudio) -> Result<DecodedAudio, DecodeError> {
    if audio.rate == ENGINE_RATE {
        return Ok(audio);
    }
    let DecodedAudio { samples, rate } = audio;
    let mut resampler = StreamingResampler::new(rate)?;
    let mut out = Vec::new();
    for chunk in samples.chunks(RESAMPLE_CHUNK_FRAMES) {
        resampler.push(chunk, &mut out)?;
    }
    resampler.finish(&mut out)?;
    Ok(DecodedAudio {
        samples: out,
        rate: ENGINE_RATE,
    })
}
