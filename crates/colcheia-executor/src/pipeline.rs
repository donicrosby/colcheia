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
#[derive(Debug, Clone, PartialEq)]
pub struct LongFormOptions {
    /// The boundary machine's options, with the maximum-speech cut at thirty
    /// seconds by default.
    pub boundary: BoundaryOptions,
    /// The largest speech duration one window may hold, in seconds.
    pub max_window_seconds: f64,
    /// The decode's total length bound, the prefix included; `None` uses the
    /// generation record's `max_length`.
    pub decode_length: Option<usize>,
    /// The logit-margin capture file the timestamped decode appends one line
    /// per step to; `None` runs no capture.
    pub logit_margins: Option<std::path::PathBuf>,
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
            logit_margins: None,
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

/// Reasons the long-form path cannot finish.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LongFormError {
    /// A window cut or speech chunk was rejected by the windowing crate.
    Windowing(colcheia_speech_windowing::WindowingError),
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
            Self::Windowing(error) => write!(
                formatter,
                "the windowing operation was refused: {error}"
            ),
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

/// One transcribed window, with the decode detail the conformance comparison
/// reads beside the segments.
///
/// The windows are the collector's non-empty windows in order; an empty window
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

/// The parts an architecture composes into the long-form pipeline: the
/// speech-activity scoring, host-side window preparation, front-end run,
/// per-window encode-and-decode and tokenization seams a loaded engine hands
/// the pipeline.
///
/// A model crate's glue constructs the parts for its composition — the
/// pipeline never builds them — and hands them over whole; each field keeps
/// the closure the ungrouped composition took.
pub struct EngineParts<Score, Prepare, Frontend, Decode, Text> {
    /// The speech-activity scoring seam: the recording's samples in, one
    /// probability per frame out.
    pub score_recording: Score,
    /// The window preparation seam: one window's speech chunks, concatenated
    /// in order on the host, in; its waveform at the front end's fixed sample
    /// extent out.
    ///
    /// The seam zero-pads a short window on the host and refuses a window
    /// longer than the extent with the front end's own sample-bound error. The
    /// pipeline creates a window's device tensor from the prepared waveform,
    /// never from the raw audio.
    pub prepare_window: Prepare,
    /// The front-end run seam: one window's audio on the device in, its
    /// log-mel out.
    pub run_frontend: Frontend,
    /// The per-window encode-and-decode seam: the window's mel, its forced
    /// prefix and the length bound in, the generated ids out.
    pub decode_window: Decode,
    /// The tokenization seam the segment builder reads each window's ids
    /// through.
    pub tokenizer: Text,
}

/// The generation configuration's decoding constants: the forced
/// timestamped prefix, the timestamp-begin token, the default decode length
/// bound and the end-of-stream token.
///
/// A model crate's glue fills the constants from its own configuration
/// record; the composition reads them but never resolves them.
pub struct DecodeConstants {
    /// The forced timestamped decode prefix.
    pub prefix: Vec<u32>,
    /// The first timestamp token's id: tokens at or past it are timestamps.
    pub timestamp_begin: u32,
    /// The decode's total length bound, the prefix included, when the
    /// options name none.
    pub default_max_length: usize,
    /// The end-of-stream token's id.
    pub eos_token_id: u32,
}

/// Run the long-form pipeline over the architecture's parts, reporting each
/// stage boundary to `observer` and handing every finished window's segments
/// to `segment_sink` before the next window starts.
///
/// The speech-activity seam scores the recording, the boundary machine cuts
/// the score track into windows, and each window then runs the audio cut, the
/// parts' host-side preparation of its waveform to the front end's fixed
/// extent, their front-end run, their encode-and-decode seam, the segment
/// builder over their tokenizer, and the silence map that restores recording
/// time. `decode` carries the generation configuration's constants — the
/// forced prefix, the timestamp range's start, the default length bound and
/// the end token — which the caller resolved from its configuration record.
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
/// upload, which a backend defect would indicate; in debug builds it also
/// panics when the preparation seam returns a waveform shorter than the
/// window's own samples, which a seam defect would indicate.
pub fn transcribe_long_form_composed<Score, Prepare, Frontend, Decode, Text, E, O>(
    samples: &[f32],
    device: &Device,
    options: LongFormOptions,
    parts: EngineParts<Score, Prepare, Frontend, Decode, Text>,
    decode: &DecodeConstants,
    segment_sink: &mut dyn FnMut(&[TranscribedSegment]),
    observer: &std::cell::RefCell<O>,
) -> Result<Vec<TranscribedWindow>, LongFormError>
where
    Score: FnMut(&[f32]) -> Result<Vec<f32>, LongFormError>,
    Prepare: FnMut(Vec<f32>) -> Result<Vec<f32>, LongFormError>,
    Frontend: FnMut(Tensor<2>) -> Result<Tensor<3>, LongFormError>,
    Decode: FnMut(&Tensor<3>, &[u32], usize) -> Result<Vec<u32>, LongFormError>,
    Text: TranscriptText<E>,
    E: std::fmt::Display,
    O: FnMut(LongFormTimingEvent),
{
    let EngineParts {
        mut score_recording,
        mut prepare_window,
        mut run_frontend,
        mut decode_window,
        tokenizer,
    } = parts;
    observe_long_form_event(observer, LongFormTimingEvent::CallSetupStart);
    let max_length = options.decode_length.unwrap_or(decode.default_max_length);
    if max_length < decode.prefix.len() {
        return Err(LongFormError::LengthBound {
            max_length,
            prefix: decode.prefix.len(),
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
    )
    .map_err(LongFormError::Windowing)?;
    let cuts = collect_window_cuts(&chunks, SAMPLING_RATE, options.max_window_seconds)
        .map_err(LongFormError::Windowing)?;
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
        let waveform = prepare_window(audio)?;
        let extent = waveform.len();
        debug_assert!(
            extent >= count,
            "a prepared waveform holds at least the window's own samples"
        );
        let window = Tensor::<2>::from_data(
            TensorData::new(waveform, [1, extent]),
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
        let ids = decode_window(&mel, &decode.prefix, max_length)?;
        let decoded = ids.strip_prefix(&decode.prefix[..]).ok_or_else(|| {
            LongFormError::Decode(
                "the window's decode does not start from its timestamped prefix".to_owned(),
            )
        })?;
        let ids = decoded.to_vec();
        let mut generated = ids.clone();
        if generated.last() == Some(&decode.eos_token_id) {
            generated.pop();
        }
        observe_long_form_event(observer, LongFormTimingEvent::SegmentsStart);
        let window_segments: Vec<TranscribedSegment> = build_timestamped_segments(
            &generated,
            decode.timestamp_begin,
            TIME_PRECISION,
            WINDOW_TIMESTAMP_UNITS,
            &tokenizer,
        )
        .map_err(|error| LongFormError::Decode(error.to_string()))?
        .iter()
        .map(|segment| TranscribedSegment {
            start: segment.start,
            end: segment.end,
            text: segment.text.clone(),
        })
        .collect();
        observe_long_form_event(observer, LongFormTimingEvent::SegmentsComplete);

        observe_long_form_event(observer, LongFormTimingEvent::SilenceMapStart);
        let map = SilenceMap::new(cut, SAMPLING_RATE).map_err(LongFormError::Windowing)?;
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
