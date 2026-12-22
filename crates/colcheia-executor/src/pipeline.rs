//! The long-form pipeline stages: speech-activity scoring, windowing, audio
//! cut, the caller's frontend, encode and decode, the segment build and the
//! silence map, with the timing events each boundary reports.
//!
//! The pipeline is model-independent: it runs over caller-supplied seams —
//! the speech-activity scoring closure, the frontend run, the per-window
//! encode-and-decode closure and the [`TranscriptText`] tokenizer — and the
//! caller resolves the model's timestamped prefix, timestamp range, decode
//! length default and end token from its configuration record. A model
//! crate's glue owns that resolution and the seam closures that run its
//! frontend, encoder and decoder.

use burn::tensor::{Device, Tensor, TensorData};
use colcheia_speech_windowing::{
    collect_window_cuts, speech_chunks, BoundaryOptions, SilenceMap, SpeechChunk,
    DEFAULT_MAX_WINDOW_SECONDS,
};

use crate::decode::{build_timestamped_segments, TimestampedDecodeEvent, TranscriptText};

/// The recording rate the detector, the boundary machine and the frontend
/// share.
pub const SAMPLING_RATE: usize = 16_000;

/// The reference's timestamp time precision, in seconds
/// (`models/whisper/generation_whisper.py:407` at transformers 4.57.3 in the
/// pinned reference image).
const TIME_PRECISION: f64 = 0.02;

/// A window's length in timestamp units: the frontend's three thousand frames
/// times its 0.01 s frame precision divided by the 0.02 s timestamp precision
/// (`models/whisper/generation_whisper.py:2075`).
const WINDOW_TIMESTAMP_UNITS: f64 = 1500.0;

/// One transcribed segment in recording time.

/// One transcribed segment in recording time.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscribedSegment {
    /// Segment start in seconds from the recording's start.
    pub start: f64,
    /// Segment end in seconds from the recording's start.
    pub end: f64,
    /// The segment's text.
    pub text: String,
}

/// The long-form entry point's explicit options, with the library's defaults
/// except the maximum-speech cut.
///
/// [`BoundaryOptions::default`] carries no maximum-speech cut; this path sets
/// it to thirty seconds so an unbroken speech run is cut at the machine's
/// tracked silence (or at the current frame when no silence is tracked) before
/// it can become a window the frontend refuses. Every other default is the
/// library's.

/// library's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongFormOptions {
    /// The boundary machine's options, with the maximum-speech cut at thirty
    /// seconds by default.
    pub boundary: BoundaryOptions,
    /// The largest speech duration one window may hold, in seconds.
    pub max_window_seconds: f64,
    /// The decode's total length bound, the prefix included; `None` uses the
    /// generation record's `max_length`.
    pub decode_length: Option<usize>,
}

impl Default for LongFormOptions {
    fn default() -> Self {
        Self {
            boundary: BoundaryOptions {
                max_speech_duration_s: 30.0,
                ..BoundaryOptions::default()
            },
            max_window_seconds: DEFAULT_MAX_WINDOW_SECONDS,
            decode_length: None,
        }
    }
}

/// One boundary in the long-form composition, reported to an installed
/// observer.
///
/// Each stage opens with its `Start` variant before the work is queued and
/// closes with the matching `…Complete` when it has returned, so an observer
/// that synchronizes the device at every event can attribute the interval
/// between one stage's complete event and the next stage's start to the host.
/// The composition's stages are the per-call setup, the detector, the
/// windowing machine, each window's audio cut and upload, its frontend, its
/// encoder, its decode, its segment pairing and its silence map; the
/// timestamped loop's own boundaries arrive through
/// [`LongFormTimingEvent::Decode`]. The encoder and the loop are told apart by
/// [`LongFormTimingEvent::EncoderStart`] and
/// [`LongFormTimingEvent::EncoderComplete`] against
/// [`LongFormTimingEvent::DecodeStart`] and
/// [`LongFormTimingEvent::DecodeComplete`] inside the observed decode closure.
///
/// A stage whose work returns an error ends the composition: no measurement
/// is taken from a failed pass, and the breakdown's expected boundary count
/// refuses a short sequence.

/// refuses a short sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LongFormTimingEvent {
    /// The per-call setup begins: the timestamped prefix, the timestamp range,
    /// the length bound and its check, and the tokenizer build.
    CallSetupStart,
    /// The per-call setup is complete.
    CallSetupComplete,
    /// The detector scores the recording.
    DetectorStart,
    /// The detector's scoring is complete.
    DetectorComplete,
    /// The windowing machine cuts speech chunks and joins window cuts.
    WindowingStart,
    /// The windowing machine is complete.
    WindowingComplete,
    /// One window's stages begin.
    WindowStart { index: usize },
    /// One window's audio cut and its upload begin.
    WindowAudioStart,
    /// One window's audio cut and its upload are complete.
    WindowAudioComplete,
    /// The frontend's log-mel forward begins.
    FrontendStart,
    /// The frontend's log-mel forward is complete.
    FrontendComplete,
    /// The encoder forward begins, inside the observed decode closure.
    EncoderStart,
    /// The encoder forward is complete.
    EncoderComplete,
    /// The timestamped decode loop begins, after the encoder.
    DecodeStart,
    /// The timestamped decode loop is complete.
    DecodeComplete,
    /// The segment builder's timestamp pairing and text begin.
    SegmentsStart,
    /// The segment builder is complete.
    SegmentsComplete,
    /// The silence map's construction and time restoration begin.
    SilenceMapStart,
    /// The silence map's construction and time restoration are complete.
    SilenceMapComplete,
    /// One window's stages are complete.
    WindowComplete { index: usize },
    /// One boundary inside the timestamped decode loop.
    Decode(TimestampedDecodeEvent),
}

impl LongFormTimingEvent {
    /// The boundaries one window's stages report, in the order the composition
    /// emits them, for a decode of `steps` generated steps.
    ///
    /// The decode's prefix prefill is nested inside the first step's device
    /// span: the loop's start, the first step's device start, the prefill's
    /// start and complete, then the first step's device complete and its host
    /// start and complete. Every later step carries its device and host spans
    /// without a prefill. This is the per-window sequence
    /// [`transcribe_long_form_windows_observed`] emits, and the breakdown's
    /// stage parser tests its boundaries against this one description rather
    /// than restating them.
    pub fn window_boundaries(index: usize, steps: usize) -> Vec<Self> {
        use TimestampedDecodeEvent::{
            CacheReady, CacheStart, LoopComplete, LoopStart, PrefixComplete, PrefixStart,
            StepDeviceComplete, StepDeviceStart, StepHostComplete, StepHostStart,
        };

        let mut boundaries = vec![
            Self::WindowStart { index },
            Self::WindowAudioStart,
            Self::WindowAudioComplete,
            Self::FrontendStart,
            Self::FrontendComplete,
            Self::EncoderStart,
            Self::EncoderComplete,
            Self::DecodeStart,
            Self::Decode(CacheStart),
            Self::Decode(CacheReady),
            Self::Decode(LoopStart),
        ];
        for step in 0..steps {
            boundaries.push(Self::Decode(StepDeviceStart { step }));
            if step == 0 {
                boundaries.push(Self::Decode(PrefixStart));
                boundaries.push(Self::Decode(PrefixComplete));
            }
            boundaries.push(Self::Decode(StepDeviceComplete { step }));
            boundaries.push(Self::Decode(StepHostStart { step }));
            boundaries.push(Self::Decode(StepHostComplete { step }));
        }
        boundaries.push(Self::Decode(LoopComplete));
        boundaries.push(Self::DecodeComplete);
        boundaries.push(Self::SegmentsStart);
        boundaries.push(Self::SegmentsComplete);
        boundaries.push(Self::SilenceMapStart);
        boundaries.push(Self::SilenceMapComplete);
        boundaries.push(Self::WindowComplete { index });
        boundaries
    }
}

/// Report one long-form boundary to the installed observer.
pub fn observe_long_form_event<O>(observer: &std::cell::RefCell<O>, event: LongFormTimingEvent)
where
    O: FnMut(LongFormTimingEvent),
{
    (observer.borrow_mut())(event);
}

/// The four pieces the long-form path composes, constructed on one device.
///
/// The device is configured for the checkpoint's F16 default before any tensor
/// is created on it; the detector loads its own F32 weights on that device, and
/// the encoder, the decoder and the frontend follow on the same one.

/// Reasons the long-form path cannot finish.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LongFormError {
    /// The detector refused the recording.
    Detector(String),
    /// The frontend refused a window.
    Frontend(String),
    /// The encoder, the decode or the segment builder failed.
    Decode(String),
    /// The generation record carries no `no_timestamps_token_id`, so the
    /// timestamp range has no start.
    TimestampRange,
    /// The decode's length bound leaves no room after the prefix.
    LengthBound {
        /// The requested total length.
        max_length: usize,
        /// The timestamped prefix's length.
        prefix: usize,
    },
}

impl std::fmt::Display for LongFormError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Detector(message) => write!(formatter, "the detector refused the recording: {message}"),
            Self::Frontend(message) => write!(formatter, "the frontend refused a window: {message}"),
            Self::Decode(message) => write!(formatter, "the decode failed: {message}"),
            Self::TimestampRange => write!(
                formatter,
                "no_timestamps_token_id: absent from generation_config.json, so the timestamp range has no start"
            ),
            Self::LengthBound { max_length, prefix } => write!(
                formatter,
                "the decode length {max_length} is shorter than the {prefix}-token prefix"
            ),
        }
    }
}

impl std::error::Error for LongFormError {}

/// is never decoded and never reported. `ids` is the window's decode after the
/// forced prefix, the end token included when the decode emitted one.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscribedWindow {
    /// The window's position in the collector's window list.
    pub index: usize,
    /// The chunks the window's audio was cut from, in order.
    pub chunks: Vec<SpeechChunk>,
    /// The window's audio length in samples: its chunks' summed lengths.
    pub audio_samples: usize,
    /// The decode's ids after the forced prefix, the end token included when
    /// emitted.
    pub ids: Vec<u32>,
    /// The window's segments at their window-relative times, before the
    /// silence map: the timeline the per-window conformance oracle carries.
    pub window_segments: Vec<TranscribedSegment>,
    /// The window's segments with their times restored to recording time.
    pub segments: Vec<TranscribedSegment>,
}

/// Transcribe a recording of any length into segments in recording time.
///
/// The flow and the options are [`transcribe_long_form_windows`]'s; this entry
/// point supplies the real pieces — the detector scores the recording, the
/// frontend and the encoder turn each window into encoder hidden states, and
/// the timestamped greedy loop decodes them with
/// [`greedy_decode_timestamped_with_timing_observer`](crate::decoder::greedy_decode_timestamped_with_timing_observer)
/// at the given length bound — and
/// returns the segments flattened in recording order.
///
/// The options default to the library's except the maximum-speech cut: it is
/// thirty seconds, where [`BoundaryOptions::default`] carries none, because
/// the engine builds no seek loop and the frontend refuses a window over
/// thirty seconds. An unbroken speech run is therefore cut at the machine's
/// tracked silence, or at the current frame when no silence is tracked, and
/// its pieces stay under the window bound (the constructed-long-run tests
/// measure both arms and the residual pauses). A window longer than the
/// configured sample window remains possible from an explicitly overridden
/// machine, and the frontend's refusal names the bound.
///
/// # Errors
///
/// Returns [`LongFormError::Detector`] when the detector fails,
/// [`LongFormError::Frontend`] when a window is refused, and
/// [`LongFormError::Decode`] when the encoder, the decode or the segment

/// The windows' segments flattened in recording order.
pub fn flatten_windows(windows: Vec<TranscribedWindow>) -> Vec<TranscribedSegment> {
    windows
        .into_iter()
        .flat_map(|window| window.segments)
        .collect()
}

/// The concatenation of `samples[start..end]` over `chunks` in order.
fn concatenate(samples: &[f32], chunks: &[SpeechChunk]) -> Vec<f32> {
    let mut audio = Vec::with_capacity(chunks.iter().map(|chunk| chunk.end - chunk.start).sum());
    for chunk in chunks {
        audio.extend_from_slice(&samples[chunk.start..chunk.end]);
    }
    audio
}

/// Run the long-form pipeline over caller-supplied seams, reporting each
/// stage boundary to `observer` and handing every finished window's segments
/// to `segment_sink` before the next window starts.
///
/// The speech-activity seam scores the recording, the boundary machine cuts
/// the score track into windows, and each window then runs the audio cut, the
/// caller's frontend run, the caller's encode-and-decode closure, the segment
/// builder over the caller's tokenizer, and the silence map that restores
/// recording time. The caller resolves `prefix`, `timestamp_begin`,
/// `default_max_length` and `eos_token_id` from the model's configuration
/// record.
///
/// # Errors
///
/// Returns [`LongFormError::Detector`] when the detector fails,
/// [`LongFormError::Frontend`] when a window is refused, and
/// [`LongFormError::Decode`] when the encoder, the decode or the segment
/// builder fails.
///
/// # Panics
///
/// Panics only when a window's sample range is not on the device after the
/// upload, which a backend defect would indicate.
#[allow(clippy::too_many_arguments)]
pub fn transcribe_long_form_composed<Score, Decode, Frontend, Text, O>(
    samples: &[f32],
    device: &Device,
    prefix: &[u32],
    timestamp_begin: u32,
    default_max_length: usize,
    eos_token_id: u32,
    options: LongFormOptions,
    mut score_recording: Score,
    mut run_frontend: Frontend,
    mut decode_window: Decode,
    tokenizer: &Text,
    segment_sink: &mut dyn FnMut(&[TranscribedSegment]),
    observer: &std::cell::RefCell<O>,
) -> Result<Vec<TranscribedWindow>, LongFormError>
where
    Score: FnMut(&[f32]) -> Result<Vec<f32>, LongFormError>,
    Frontend: FnMut(Tensor<2>) -> Result<Tensor<3>, LongFormError>,
    Decode: FnMut(&Tensor<3>, &[u32], usize) -> Result<Vec<u32>, LongFormError>,
    Text: TranscriptText + ?Sized,
    O: FnMut(LongFormTimingEvent),
{
    observe_long_form_event(observer, LongFormTimingEvent::CallSetupStart);
    let max_length = options.decode_length.unwrap_or(default_max_length);
    if max_length < prefix.len() {
        return Err(LongFormError::LengthBound {
            max_length,
            prefix: prefix.len(),
        });
    }
    observe_long_form_event(observer, LongFormTimingEvent::CallSetupComplete);

    observe_long_form_event(observer, LongFormTimingEvent::DetectorStart);
    let probabilities = score_recording(samples)?;
    observe_long_form_event(observer, LongFormTimingEvent::DetectorComplete);
    observe_long_form_event(observer, LongFormTimingEvent::WindowingStart);
    let chunks = speech_chunks(
        &probabilities,
        samples.len(),
        SAMPLING_RATE,
        &options.boundary,
    );
    let cuts = collect_window_cuts(&chunks, SAMPLING_RATE, options.max_window_seconds);
    observe_long_form_event(observer, LongFormTimingEvent::WindowingComplete);

    let mut windows: Vec<TranscribedWindow> = Vec::new();
    for (index, cut) in cuts.iter().enumerate() {
        if cut.is_empty() {
            // A zero-sample window — the no-speech window, and the empty
            // window flushed before an oversized chunk — is returned without
            // being decoded, and without a map: the silence map refuses an
            // empty chunk list.
            continue;
        }
        observe_long_form_event(observer, LongFormTimingEvent::WindowStart { index });
        observe_long_form_event(observer, LongFormTimingEvent::WindowAudioStart);
        let audio = concatenate(samples, cut);
        let count = audio.len();
        let window = Tensor::<2>::from_data(
            TensorData::new(audio, [1, count]),
            (device, burn::tensor::DType::F32),
        );
        observe_long_form_event(observer, LongFormTimingEvent::WindowAudioComplete);
        observe_long_form_event(observer, LongFormTimingEvent::FrontendStart);
        // The encoder's contract is an F16 log-mel, and its stem narrows each
        // convolution to the input dtype, so an F32 mel would meet the F16
        // parameters at the first LayerNorm; `forward` is `log_mel_f32` plus
        // that boundary cast, whatever the device's default float dtype is.
        let mel = run_frontend(window)?;
        observe_long_form_event(observer, LongFormTimingEvent::FrontendComplete);
        let ids = decode_window(&mel, &prefix, max_length)?;
        let decoded = ids.strip_prefix(prefix).ok_or_else(|| {
            LongFormError::Decode(
                "the window's decode does not start from its timestamped prefix".to_owned(),
            )
        })?;
        let ids = decoded.to_vec();
        let mut generated = ids.clone();
        if generated.last() == Some(&eos_token_id) {
            generated.pop();
        }
        observe_long_form_event(observer, LongFormTimingEvent::SegmentsStart);
        let window_segments: Vec<TranscribedSegment> = build_timestamped_segments(
            &generated,
            timestamp_begin,
            TIME_PRECISION,
            WINDOW_TIMESTAMP_UNITS,
            tokenizer,
        )
        .map_err(LongFormError::Decode)?
        .iter()
        .map(|segment| TranscribedSegment {
            start: segment.start,
            end: segment.end,
            text: segment.text.clone(),
        })
        .collect();
        observe_long_form_event(observer, LongFormTimingEvent::SegmentsComplete);

        observe_long_form_event(observer, LongFormTimingEvent::SilenceMapStart);
        let map = SilenceMap::new(cut, SAMPLING_RATE);
        let segments: Vec<TranscribedSegment> = window_segments
            .iter()
            .map(|segment| TranscribedSegment {
                start: map.original_time(segment.start, None, false),
                end: map.original_time(segment.end, None, true),
                text: segment.text.clone(),
            })
            .collect();
        observe_long_form_event(observer, LongFormTimingEvent::SilenceMapComplete);
        segment_sink(segments.as_slice());
        windows.push(TranscribedWindow {
            index,
            chunks: cut.clone(),
            audio_samples: count,
            ids,
            window_segments,
            segments,
        });
        observe_long_form_event(observer, LongFormTimingEvent::WindowComplete { index });
    }
    Ok(windows)
}
