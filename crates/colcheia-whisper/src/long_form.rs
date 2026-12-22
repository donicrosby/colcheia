//! The long-form transcription entry point: a recording in, timed segments out.
//!
//! [`transcribe_long_form`] composes the model-independent pieces this crate
//! consumes with its own decode:
//!
//! 1. the voice-activity detector scores the recording, one probability per
//!    512-sample frame ([`VoiceActivityDetector::score_recording`]);
//! 2. the speech-windowing machine cuts speech chunks from the probabilities
//!    ([`speech_chunks`]) and joins whole chunks into windows of at most the
//!    configured maximum ([`collect_window_cuts`]);
//! 3. each window's audio — the concatenation of its chunks' samples in order,
//!    the collector's own cut — runs through the frontend (a window shorter
//!    than the sample window is zero-padded there) and the encoder, and the
//!    timestamped greedy loop decodes it from its own three-token prefix at
//!    batch one;
//! 4. the segment builder pairs the decode's timestamp tokens into
//!    window-relative segments, and the silence map built from that window's
//!    chunks restores each segment's start and end to recording time.
//!
//! Segments return in recording order with their start, end and text. No text
//! carries across windows, each window is one decode pass, and there is no
//! temperature fallback, no segment filter and no seek loop. A zero-sample
//! window — the no-speech window, and the empty window flushed before an
//! oversized chunk — is returned without a decode and without a silence map.
//!
//! The options are explicit inputs with the library's defaults except one
//! ([`LongFormOptions`]): the boundary machine's options (threshold 0.5, the
//! negative threshold by its rule, no minimum speech length, 2000 ms minimum
//! silence, 400 ms speech pad) with the maximum-speech cut at thirty seconds,
//! the window maximum (thirty seconds) and the decode length (the generation
//! record's `max_length`).
//!
//! The thirty-second maximum-speech cut is the one deviation:
//! [`BoundaryOptions::default`] carries no maximum-speech cut (`INFINITY`), and
//! this path sets one because the engine builds no seek loop and the frontend
//! refuses a window over thirty seconds. A speech run with no pause long
//! enough to end a chunk is therefore cut at the machine's tracked silence, or
//! at the current frame when no silence is tracked, so its pieces stay under
//! the window bound: the constructed-long-run tests measure both arms and the
//! two residual cases — on a 40 s run with one 160 ms pause at 30.208 s the
//! pieces are 471552 and 155392 samples, and a run with no frame below the
//! threshold for 35 s cuts to 467200 and 92800 samples; a pause shorter than
//! twice the speech pad (0.8 s) merges no pieces past the bound.

use burn::tensor::{Device, DeviceError, Tensor, TensorData};

use colcheia_speech_windowing::{
    collect_window_cuts, speech_chunks, BoundaryOptions, SilenceMap, SpeechChunk,
    DEFAULT_MAX_WINDOW_SECONDS,
};
use colcheia_voice_activity::{
    DetectorConfig, LoadError as DetectorLoadError, VoiceActivityDetector,
};

use crate::config::{WhisperCheckpointConfig, WhisperPreprocessorConfig};
use crate::decoder::{
    build_timestamped_segments, greedy_decode_timestamped_with_timing_observer,
    TimestampedDecodeEvent, WhisperDecoder, WhisperTokenizer,
};
use crate::encoder::WhisperEncoder;
use crate::loader::{device_configured_for_checkpoint, load_decoder, load_encoder};
use colcheia_audio_frontend::{FrontendError, WhisperFrontend};

/// The recording rate the detector, the boundary machine and the frontend
/// share.
const SAMPLING_RATE: usize = 16_000;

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
fn observe_long_form_event<O>(observer: &std::cell::RefCell<O>, event: LongFormTimingEvent)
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
#[derive(Debug)]
pub struct LongFormPieces {
    /// The voice-activity detector.
    pub detector: VoiceActivityDetector,
    /// The encoder.
    pub encoder: WhisperEncoder,
    /// The decoder.
    pub decoder: WhisperDecoder,
    /// The frontend.
    pub frontend: WhisperFrontend,
}

impl LongFormPieces {
    /// Construct the four pieces in the one order a device accepts.
    ///
    /// The first act is [`device_configured_for_checkpoint`]: it configures
    /// the device's default float dtype to F16 before any tensor exists on it,
    /// and every piece is constructed afterwards on the device that call
    /// returns, in this order — the detector (from `weights_file` with
    /// [`DetectorConfig::default`]), the encoder and the decoder (from
    /// `checkpoint_file`), and the frontend (from `preprocessor`). A caller
    /// therefore keeps no construction sequence of its own.
    ///
    /// # Errors
    ///
    /// Returns [`LongFormLoadError`], whose variant names the piece that
    /// failed and carries its error: the device's own when its settings were
    /// already initialized at another dtype, the detector's when its weights
    /// file does not prove its keys, the encoder's or the decoder's when the
    /// checkpoint does not apply, and the frontend's when the configuration
    /// record does not match the embedded filterbank.
    pub fn load(
        device: &Device,
        weights_file: impl AsRef<std::path::Path>,
        checkpoint_file: impl AsRef<std::path::Path>,
        record: &WhisperCheckpointConfig,
        preprocessor: &WhisperPreprocessorConfig,
    ) -> Result<Self, LongFormLoadError> {
        let device = device_configured_for_checkpoint(device).map_err(LongFormLoadError::Device)?;
        let detector =
            VoiceActivityDetector::from_file(weights_file, &device, &DetectorConfig::default())
                .map_err(LongFormLoadError::Detector)?;
        let encoder = load_encoder(checkpoint_file.as_ref(), &device, &record.model)
            .map_err(LongFormLoadError::Encoder)?;
        let decoder = load_decoder(checkpoint_file.as_ref(), &device, &record.model)
            .map_err(LongFormLoadError::Decoder)?;
        let frontend = WhisperFrontend::new(
            &device,
            record.model.num_mel_bins,
            preprocessor.n_fft,
            preprocessor.n_samples,
        )
        .map_err(LongFormLoadError::Frontend)?;
        Ok(Self {
            detector,
            encoder,
            decoder,
            frontend,
        })
    }
}

/// Reasons the long-form pieces cannot be constructed.
#[derive(Debug)]
pub enum LongFormLoadError {
    /// The device's default float dtype could not be configured for the
    /// checkpoint.
    Device(DeviceError),
    /// The detector refused its weights file.
    Detector(DetectorLoadError),
    /// The encoder refused the checkpoint.
    Encoder(burn_store::SafetensorsStoreError),
    /// The decoder refused the checkpoint.
    Decoder(burn_store::SafetensorsStoreError),
    /// The frontend refused the configuration record.
    Frontend(FrontendError),
}

impl std::fmt::Display for LongFormLoadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Device(error) => write!(
                formatter,
                "the device could not be configured for the checkpoint: {error}"
            ),
            Self::Detector(error) => write!(formatter, "the detector refused: {error}"),
            Self::Encoder(error) => {
                write!(formatter, "the encoder refused the checkpoint: {error}")
            }
            Self::Decoder(error) => {
                write!(formatter, "the decoder refused the checkpoint: {error}")
            }
            Self::Frontend(error) => {
                write!(formatter, "the frontend refused the record: {error}")
            }
        }
    }
}

impl std::error::Error for LongFormLoadError {}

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
/// builder fails.
pub fn transcribe_long_form(
    detector: &mut VoiceActivityDetector,
    encoder: &WhisperEncoder,
    decoder: &WhisperDecoder,
    frontend: &WhisperFrontend,
    config: &WhisperCheckpointConfig,
    samples: &[f32],
    options: LongFormOptions,
) -> Result<Vec<TranscribedSegment>, LongFormError> {
    Ok(flatten_windows(transcribe_long_form_windows(
        detector, encoder, decoder, frontend, config, samples, options,
    )?))
}

/// Transcribe a recording into its recording-time segments and report the
/// composition's boundaries to an observer.
///
/// [`transcribe_long_form`] with an observer installed: the two run the same
/// composition ([`transcribe_long_form_windows_observed`]) and
/// this one flattens the windows' segments as [`transcribe_long_form`] does.
///
/// # Errors
///
/// The errors of [`LongFormError`], as its variants name.
#[expect(
    clippy::too_many_arguments,
    reason = "the observer is additive to the existing composition arguments"
)]
pub fn transcribe_long_form_observed<O>(
    detector: &mut VoiceActivityDetector,
    encoder: &WhisperEncoder,
    decoder: &WhisperDecoder,
    frontend: &WhisperFrontend,
    config: &WhisperCheckpointConfig,
    samples: &[f32],
    options: LongFormOptions,
    observe: O,
) -> Result<Vec<TranscribedSegment>, LongFormError>
where
    O: FnMut(LongFormTimingEvent),
{
    Ok(flatten_windows(transcribe_long_form_windows_observed(
        detector, encoder, decoder, frontend, config, samples, options, observe,
    )?))
}

/// Transcribe a recording of any length into its windows' detail.
///
/// This is the one composition: the detector scores the recording
/// ([`VoiceActivityDetector::score_recording`]), the speech-windowing machine
/// cuts speech chunks ([`speech_chunks`]) and joins them into windows
/// ([`collect_window_cuts`]), each window's audio is the concatenation of its
/// chunks' samples, the frontend pads a short window to the sample window and
/// returns the whole log-mel, the encoder runs it, the timestamped greedy loop
/// decodes it from its own three-token prefix at batch one, the segment builder
/// pairs its timestamp tokens into window-relative segments, and the silence
/// map built from that window's chunks restores each segment's start and end
/// to recording time. [`transcribe_long_form`] returns the same composition's
/// segments flattened; this view adds each window's cut and its post-prefix
/// ids so a conformance comparison can read them.
///
/// # Errors
///
/// The errors of [`LongFormError`], as its variants name.
pub fn transcribe_long_form_windows(
    detector: &mut VoiceActivityDetector,
    encoder: &WhisperEncoder,
    decoder: &WhisperDecoder,
    frontend: &WhisperFrontend,
    config: &WhisperCheckpointConfig,
    samples: &[f32],
    options: LongFormOptions,
) -> Result<Vec<TranscribedWindow>, LongFormError> {
    transcribe_long_form_windows_observed(
        detector,
        encoder,
        decoder,
        frontend,
        config,
        samples,
        options,
        |_| {},
    )
}

/// Transcribe a recording into its windows' detail and report the
/// composition's boundaries to an observer.
///
/// This is [`transcribe_long_form_windows`]'s one body with an observer
/// installed: the production entry point keeps its signature and passes a
/// no-op observer here, so the instrumented and uninstrumented paths run the
/// same composition and the same decode closure and cannot drift apart. The
/// events name the per-call setup, the detector, the windowing machine, each
/// window's audio cut and upload, its frontend, its encoder, its decode, its
/// segment pairing and its silence map; the timestamped loop forwards its own
/// boundaries as [`LongFormTimingEvent::Decode`]. The encoder forward and the
/// decode loop sit in this entry point's decode closure: the first between
/// [`LongFormTimingEvent::EncoderStart`] and
/// [`LongFormTimingEvent::EncoderComplete`], the second between
/// [`LongFormTimingEvent::DecodeStart`] and
/// [`LongFormTimingEvent::DecodeComplete`]. That is how an observer tells them
/// apart.
///
/// # Errors
///
/// The errors of [`LongFormError`], as its variants name.
#[expect(
    clippy::too_many_arguments,
    reason = "the observer is additive to the existing composition arguments"
)]
pub fn transcribe_long_form_windows_observed<O>(
    detector: &mut VoiceActivityDetector,
    encoder: &WhisperEncoder,
    decoder: &WhisperDecoder,
    frontend: &WhisperFrontend,
    config: &WhisperCheckpointConfig,
    samples: &[f32],
    options: LongFormOptions,
    observe: O,
) -> Result<Vec<TranscribedWindow>, LongFormError>
where
    O: FnMut(LongFormTimingEvent),
{
    let observer = std::cell::RefCell::new(observe);
    transcribe_long_form_composed(
        samples,
        config,
        frontend,
        options,
        |samples| {
            detector
                .score_recording(samples)
                .map_err(|error| LongFormError::Detector(error.to_string()))
        },
        |mel, _prefix, max_length| {
            observe_long_form_event(&observer, LongFormTimingEvent::EncoderStart);
            let hidden = encoder.forward(mel.clone());
            observe_long_form_event(&observer, LongFormTimingEvent::EncoderComplete);
            observe_long_form_event(&observer, LongFormTimingEvent::DecodeStart);
            let ids = greedy_decode_timestamped_with_timing_observer(
                decoder,
                hidden,
                config,
                max_length,
                |event| observe_long_form_event(&observer, LongFormTimingEvent::Decode(event)),
            )
            .map_err(LongFormError::Decode);
            observe_long_form_event(&observer, LongFormTimingEvent::DecodeComplete);
            ids
        },
        &mut |_| {},
        &observer,
    )
}

/// Transcribe a recording through the entry point's own composition, with the
/// detector's scoring and each window's decode supplied by the caller.
///
/// `score_recording` receives the whole recording and returns one speech
/// probability per padded frame; `decode_window` receives a window's log-mel
/// `(1, 128, 3000)` in F16 — the dtype the encoder's contract states — the
/// three-token timestamped prefix and the decode's total length bound, and
/// returns the window's decoded ids, the prefix included.
/// The host tests drive this composition with stubbed pieces; the real entry
/// point ([`transcribe_long_form`]) supplies the detector and the
/// encoder-plus-timestamped-loop decode.
///
/// # Errors
///
/// The errors of [`LongFormError`], as its variants name.
pub fn transcribe_long_form_with<Score, Decode>(
    samples: &[f32],
    config: &WhisperCheckpointConfig,
    frontend: &WhisperFrontend,
    options: LongFormOptions,
    score_recording: Score,
    decode_window: Decode,
) -> Result<Vec<TranscribedSegment>, LongFormError>
where
    Score: FnMut(&[f32]) -> Result<Vec<f32>, LongFormError>,
    Decode: FnMut(&Tensor<3>, &[u32], usize) -> Result<Vec<u32>, LongFormError>,
{
    Ok(flatten_windows(transcribe_long_form_with_windows(
        samples,
        config,
        frontend,
        options,
        score_recording,
        decode_window,
    )?))
}

/// Transcribe a recording through the entry point's composition, reporting
/// each window's segments to a sink as the window completes.
///
/// The composition and the result are [`transcribe_long_form_with`]'s. The
/// sink is called exactly once per decoded window, in window order, with that
/// window's recording-relative segments after their silence-map restoration
/// and before the next window begins; a no-op sink leaves the composed
/// recording identical to the production call's. The sink adds no device work
/// and no synchronization: it runs on the calling thread, between one window's
/// silence map and the next window's audio.
///
/// # Errors
///
/// The errors of [`LongFormError`], as its variants name.
pub fn transcribe_long_form_reporting<Score, Decode>(
    samples: &[f32],
    config: &WhisperCheckpointConfig,
    frontend: &WhisperFrontend,
    options: LongFormOptions,
    score_recording: Score,
    decode_window: Decode,
    segment_sink: &mut dyn FnMut(&[TranscribedSegment]),
) -> Result<Vec<TranscribedSegment>, LongFormError>
where
    Score: FnMut(&[f32]) -> Result<Vec<f32>, LongFormError>,
    Decode: FnMut(&Tensor<3>, &[u32], usize) -> Result<Vec<u32>, LongFormError>,
{
    let observer = std::cell::RefCell::new(|_: LongFormTimingEvent| {});
    Ok(flatten_windows(transcribe_long_form_composed(
        samples,
        config,
        frontend,
        options,
        score_recording,
        decode_window,
        segment_sink,
        &observer,
    )?))
}

/// Transcribe a recording through the entry point's composition, returning
/// each window's detail as [`transcribe_long_form_windows`] does.
///
/// This is the shared body with a no-op observer; the production and observed
/// entry points both delegate here, so the composition exists once.
///
/// # Errors
///
/// The errors of [`LongFormError`], as its variants name.
pub fn transcribe_long_form_with_windows<Score, Decode>(
    samples: &[f32],
    config: &WhisperCheckpointConfig,
    frontend: &WhisperFrontend,
    options: LongFormOptions,
    score_recording: Score,
    decode_window: Decode,
) -> Result<Vec<TranscribedWindow>, LongFormError>
where
    Score: FnMut(&[f32]) -> Result<Vec<f32>, LongFormError>,
    Decode: FnMut(&Tensor<3>, &[u32], usize) -> Result<Vec<u32>, LongFormError>,
{
    let observer = std::cell::RefCell::new(|_: LongFormTimingEvent| {});
    transcribe_long_form_composed(
        samples,
        config,
        frontend,
        options,
        score_recording,
        decode_window,
        &mut |_| {},
        &observer,
    )
}

/// The composition's one body, with an observer installed.
///
/// The stages report themselves through `observer`: the per-call setup, the
/// detector's scoring, the windowing machine, each window's audio cut and
/// upload, its frontend, its decode (which carries the encoder and the
/// timestamped loop inside it), its segment pairing and its silence map. Each
/// window's restored segments reach `segment_sink` before the next window
/// begins.
#[allow(clippy::too_many_arguments)]
fn transcribe_long_form_composed<Score, Decode, O>(
    samples: &[f32],
    config: &WhisperCheckpointConfig,
    frontend: &WhisperFrontend,
    options: LongFormOptions,
    mut score_recording: Score,
    mut decode_window: Decode,
    segment_sink: &mut dyn FnMut(&[TranscribedSegment]),
    observer: &std::cell::RefCell<O>,
) -> Result<Vec<TranscribedWindow>, LongFormError>
where
    Score: FnMut(&[f32]) -> Result<Vec<f32>, LongFormError>,
    Decode: FnMut(&Tensor<3>, &[u32], usize) -> Result<Vec<u32>, LongFormError>,
    O: FnMut(LongFormTimingEvent),
{
    observe_long_form_event(observer, LongFormTimingEvent::CallSetupStart);
    let prefix = config
        .generation
        .timestamped_prefix()
        .map_err(|error| LongFormError::Decode(error.to_string()))?;
    let timestamp_begin = config
        .generation
        .timestamp_begin()
        .map_err(|_| LongFormError::TimestampRange)?;
    let max_length = options
        .decode_length
        .unwrap_or(config.generation.max_length as usize);
    if max_length < prefix.len() {
        return Err(LongFormError::LengthBound {
            max_length,
            prefix: prefix.len(),
        });
    }
    let tokenizer =
        WhisperTokenizer::from_config_shared(&config.model).map_err(LongFormError::Decode)?;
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

    let device: Device = frontend.mel_filters.device();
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
            (&device, burn::tensor::DType::F32),
        );
        observe_long_form_event(observer, LongFormTimingEvent::WindowAudioComplete);
        observe_long_form_event(observer, LongFormTimingEvent::FrontendStart);
        // The encoder's contract is an F16 log-mel, and its stem narrows each
        // convolution to the input dtype, so an F32 mel would meet the F16
        // parameters at the first LayerNorm; `forward` is `log_mel_f32` plus
        // that boundary cast, whatever the device's default float dtype is.
        let mel = frontend
            .forward(window)
            .map_err(|error| LongFormError::Frontend(error.to_string()))?;
        observe_long_form_event(observer, LongFormTimingEvent::FrontendComplete);
        let ids = decode_window(&mel, &prefix, max_length)?;
        let decoded = ids.strip_prefix(prefix.as_slice()).ok_or_else(|| {
            LongFormError::Decode(
                "the window's decode does not start from its timestamped prefix".to_owned(),
            )
        })?;
        let ids = decoded.to_vec();
        let mut generated = ids.clone();
        if generated.last() == Some(&config.generation.eos_token_id) {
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

/// The windows' segments flattened in recording order.
fn flatten_windows(windows: Vec<TranscribedWindow>) -> Vec<TranscribedSegment> {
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

#[cfg(test)]
mod tests {
    use super::*;

    use burn::tensor::Device;
    use colcheia_speech_windowing::frame_count;
    use std::path::{Path, PathBuf};

    use crate::config::{WhisperGenerationConfig, WhisperModelConfig, WhisperPreprocessorConfig};

    /// The committed checkpoint's `config.json`, verbatim.
    const COMMITTED_CONFIG_JSON: &str =
        include_str!("../tests/fixtures/whisper-large-v3-turbo/config.json");
    /// The committed checkpoint's `generation_config.json`, verbatim.
    const COMMITTED_GENERATION_JSON: &str =
        include_str!("../tests/fixtures/whisper-large-v3-turbo/generation_config.json");
    /// The committed checkpoint's `preprocessor_config.json`, verbatim.
    const COMMITTED_PREPROCESSOR_JSON: &str =
        include_str!("../tests/fixtures/whisper-large-v3-turbo/preprocessor_config.json");

    /// The committed record's timestamped decode of the composition tests:
    /// two pair-bounded segments covering 0.0-2.0 s and 2.0-4.0 s.
    const FIXED_IDS: [u32; 9] = [
        50_365, 15_947, 1_002, 50_465, 50_465, 220, 380, 50_565, 50_565,
    ];

    fn config() -> WhisperCheckpointConfig {
        WhisperCheckpointConfig {
            model: WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
                .expect("the committed config parses"),
            generation: WhisperGenerationConfig::from_json_str(COMMITTED_GENERATION_JSON)
                .expect("the committed generation config parses"),
        }
    }

    fn frontend() -> WhisperFrontend {
        let preprocessor = WhisperPreprocessorConfig::from_json_str(COMMITTED_PREPROCESSOR_JSON)
            .expect("the committed preprocessor record parses");
        WhisperFrontend::new(
            &Device::flex(),
            config().model.num_mel_bins,
            preprocessor.n_fft,
            preprocessor.n_samples,
        )
        .expect("the committed records build the frontend")
    }

    /// A probability sequence of `(probability, frames)` runs.
    fn chain(parts: &[(f32, usize)]) -> Vec<f32> {
        let mut out = Vec::new();
        for &(probability, frames) in parts {
            out.extend(std::iter::repeat_n(probability, frames));
        }
        out
    }

    /// The hand-computed recording of the boundary machine's own rule test
    /// (`silence_past_the_minimum_ends_the_chunk_and_full_pads_apply`): frames
    /// 0-1 speech, 2-65 silence, 66-67 speech and a final frame of silence give
    /// the chunks `[0, 7424)` and `[27392, 34816)`.
    fn two_chunk_recording() -> Vec<f32> {
        vec![0.0; 68 * 512]
    }

    fn two_chunk_probabilities(samples: &[f32]) -> Vec<f32> {
        assert_eq!(frame_count(samples.len()), 69);
        chain(&[(0.9, 2), (0.1, 64), (0.9, 2), (0.0, 1)])
    }

    /// One window's captured decode arguments.
    #[derive(Debug)]
    struct CapturedWindow {
        mel: Vec<f32>,
        dims: Vec<usize>,
        prefix: Vec<u32>,
        max_length: usize,
    }

    /// Read a mel tensor back as f32 values; an F16 mel reads as its values
    /// widened, the readback converting the dtype.
    fn mel_values(mel: &Tensor<3>) -> Vec<f32> {
        mel.clone()
            .into_data()
            .try_to_vec_as::<f32>()
            .expect("the mel reads back as f32")
    }

    fn expected_mel(frontend: &WhisperFrontend, audio: Vec<f32>) -> Vec<f32> {
        let count = audio.len();
        let tensor = Tensor::<2>::from_data(
            TensorData::new(audio, [1, count]),
            (&Device::flex(), burn::tensor::DType::F32),
        );
        mel_values(&frontend.forward(tensor).expect("the expected window runs"))
    }

    /// The composition on stubbed pieces: one window built from both chunks,
    /// one decode from the three-token prefix, the segments restored through
    /// the silence map of that window's chunks in recording order.
    ///
    /// Arithmetic: the chunks `[0, 7424)` and `[27392, 34816)` join one window
    /// of 14848 samples (both fit the thirty-second maximum). The decode's
    /// fixed ids give window-relative segments 0.0-2.0 and 2.0-4.0. The
    /// silence before the second chunk is 27392 − 7424 = 19968 samples =
    /// 1.248 s, so window-relative 0.0 restores to 0.0, 2.0 to round(1.248 +
    /// 2.0, 2) = 3.25 and 4.0 to round(1.248 + 4.0, 2) = 5.25.
    #[test]
    fn composition_on_stubbed_pieces() {
        let config = config();
        let frontend = frontend();
        let samples = two_chunk_recording();
        let mut captured: Vec<CapturedWindow> = Vec::new();

        let segments = transcribe_long_form_with(
            &samples,
            &config,
            &frontend,
            LongFormOptions::default(),
            |samples| Ok(two_chunk_probabilities(samples)),
            |mel, prefix, max_length| {
                captured.push(CapturedWindow {
                    mel: mel_values(mel),
                    dims: mel.dims().to_vec(),
                    prefix: prefix.to_vec(),
                    max_length,
                });
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&FIXED_IDS);
                Ok(ids)
            },
        )
        .expect("the composition runs");

        assert_eq!(captured.len(), 1, "one window");
        assert_eq!(captured[0].prefix, vec![50_258, 50_259, 50_360]);
        assert_eq!(captured[0].max_length, 448);
        assert_eq!(captured[0].dims, vec![1, 128, 3000]);
        let expected_audio: Vec<f32> = samples[0..7424]
            .iter()
            .chain(samples[27_392..34_816].iter())
            .copied()
            .collect();
        assert_eq!(
            captured[0].mel,
            expected_mel(&frontend, expected_audio),
            "the window's audio is the concatenation of its chunks' samples"
        );
        assert_eq!(
            segments,
            vec![
                TranscribedSegment {
                    start: 0.0,
                    end: 3.25,
                    text: "Hello world".to_owned(),
                },
                TranscribedSegment {
                    start: 3.25,
                    end: 5.25,
                    text: " 't".to_owned(),
                },
            ]
        );
    }

    /// The window detail keeps the decode's window-relative segments beside
    /// the restored ones: on the two-chunk recording the decode's 2.0 is
    /// restored to 3.25 by the 1.248 s of silence before its second chunk.
    ///
    /// Arithmetic as [`composition_on_stubbed_pieces`]: window-relative
    /// 0.0-2.0 and 2.0-4.0; the silence before the second chunk is
    /// 27392 − 7424 = 19968 samples = 1.248 s.
    #[test]
    fn the_window_keeps_its_window_relative_segments_beside_the_restored_ones() {
        let config = config();
        let frontend = frontend();
        let samples = two_chunk_recording();
        let windows = transcribe_long_form_with_windows(
            &samples,
            &config,
            &frontend,
            LongFormOptions::default(),
            |samples| Ok(two_chunk_probabilities(samples)),
            |_mel, prefix, _max_length| {
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&FIXED_IDS);
                Ok(ids)
            },
        )
        .expect("the composition runs");

        assert_eq!(windows.len(), 1, "one window");
        assert_eq!(
            windows[0].window_segments,
            vec![
                TranscribedSegment {
                    start: 0.0,
                    end: 2.0,
                    text: "Hello world".to_owned(),
                },
                TranscribedSegment {
                    start: 2.0,
                    end: 4.0,
                    text: " 't".to_owned(),
                },
            ],
            "the window-relative times are the decode's, before the silence map"
        );
        assert_eq!(
            windows[0].segments,
            vec![
                TranscribedSegment {
                    start: 0.0,
                    end: 3.25,
                    text: "Hello world".to_owned(),
                },
                TranscribedSegment {
                    start: 3.25,
                    end: 5.25,
                    text: " 't".to_owned(),
                },
            ],
            "the restored times carry the second chunk's silence"
        );
    }

    /// The reporting entry point is the production composition with a segment
    /// sink: on the same stubbed pieces and options, a no-op sink leaves the
    /// composed recording identical to the production call's.
    #[test]
    fn reporting_entry_point_matches_production_output() {
        let config = config();
        let frontend = frontend();
        let samples = two_chunk_recording();

        let production = transcribe_long_form_with(
            &samples,
            &config,
            &frontend,
            LongFormOptions::default(),
            |samples| Ok(two_chunk_probabilities(samples)),
            |_mel, prefix, _max_length| {
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&FIXED_IDS);
                Ok(ids)
            },
        )
        .expect("the production composition runs");

        let mut no_op = |_: &[TranscribedSegment]| {};
        let reported = transcribe_long_form_reporting(
            &samples,
            &config,
            &frontend,
            LongFormOptions::default(),
            |samples| Ok(two_chunk_probabilities(samples)),
            |_mel, prefix, _max_length| {
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&FIXED_IDS);
                Ok(ids)
            },
            &mut no_op,
        )
        .expect("the reporting composition runs");

        assert_eq!(
            reported, production,
            "the composed recording with a no-op sink is byte-identical to the production call's"
        );
    }

    /// The sink is called once per window, in window order, with that window's
    /// recording-relative segments after their silence-map restoration: on the
    /// two-chunk recording cut at a 0.4 s window maximum the composition makes
    /// two windows, and the calls equal the windows' restored segments exactly
    /// once each. The decode stub and the sink share one order log, so each
    /// window's sink call is pinned ahead of the next window's decode start.
    ///
    /// Arithmetic as [`windows_decode_independently`]: the chunks `[0, 7424)`
    /// and `[27392, 34816)` become two windows under the 0.4 s maximum. The
    /// first window's segments restore to 0.0-2.0 and 2.0-4.0; the second's
    /// restore through its 27392 samples = 1.712 s of offset to 1.71-3.71 and
    /// 3.71-5.71, the recording-relative times the sink must carry.
    #[test]
    fn reporting_sink_receives_each_window_once() {
        let config = config();
        let frontend = frontend();
        let samples = two_chunk_recording();
        let options = LongFormOptions {
            max_window_seconds: 0.4,
            ..LongFormOptions::default()
        };

        let windows = transcribe_long_form_with_windows(
            &samples,
            &config,
            &frontend,
            options,
            |samples| Ok(two_chunk_probabilities(samples)),
            |_mel, prefix, _max_length| {
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&FIXED_IDS);
                Ok(ids)
            },
        )
        .expect("the window composition runs");
        assert_eq!(windows.len(), 2, "the recording is cut into two windows");

        let mut calls: Vec<Vec<TranscribedSegment>> = Vec::new();
        let order = std::cell::RefCell::new(Vec::new());
        let reported = transcribe_long_form_reporting(
            &samples,
            &config,
            &frontend,
            options,
            |samples| Ok(two_chunk_probabilities(samples)),
            |_mel, prefix, _max_length| {
                order.borrow_mut().push("decode");
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&FIXED_IDS);
                Ok(ids)
            },
            &mut |segments| {
                order.borrow_mut().push("sink");
                calls.push(segments.to_vec());
            },
        )
        .expect("the reporting composition runs");

        assert_eq!(
            order.borrow().as_slice(),
            ["decode", "sink", "decode", "sink"].as_slice(),
            "each window's sink call runs before the next window's decode begins"
        );
        assert_eq!(calls.len(), windows.len(), "one call per window");
        for (call, window) in calls.iter().zip(&windows) {
            assert_eq!(
                call.as_slice(),
                window.segments.as_slice(),
                "each call carries its window's recording-relative segments, in window order, once"
            );
        }
        assert_eq!(
            reported,
            flatten_windows(windows),
            "the returned recording is the windows' segments in recording order"
        );
    }

    /// The composition hands the encoder the log-mel at the dtype the
    /// encoder's contract states: `decode_window` receives an F16 tensor, the
    /// boundary the frontend's own `forward` applies, whatever the device's
    /// default float dtype is.
    ///
    /// The encoder accepts an F16 log-mel (the whisper-encoder spec's
    /// requirement) and narrows each stem convolution to its input dtype, so
    /// an F32 mel would stay F32 into the block loop and meet the encoder's
    /// F16 parameters at the first LayerNorm it reaches.
    #[test]
    fn the_window_reaches_the_encoder_in_the_dtype_its_contract_states() {
        let config = config();
        let frontend = frontend();
        let samples = two_chunk_recording();
        let mut dtypes: Vec<burn::tensor::DType> = Vec::new();

        transcribe_long_form_with(
            &samples,
            &config,
            &frontend,
            LongFormOptions::default(),
            |samples| Ok(two_chunk_probabilities(samples)),
            |mel, prefix, _max_length| {
                dtypes.push(mel.dtype());
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&FIXED_IDS);
                Ok(ids)
            },
        )
        .expect("the composition runs");

        assert_eq!(
            dtypes,
            vec![burn::tensor::DType::F16],
            "the composition hands each window's mel to the decode at the encoder contract's F16"
        );
    }

    /// A multi-window recording decodes once per window, each from its own
    /// prefix, and its segments return in recording order.
    ///
    /// Arithmetic: at a 0.4 s window maximum (6400 samples) each 7424-sample
    /// chunk exceeds the maximum, so the empty window is flushed and each
    /// chunk takes a window alone. Window 0 is `[0, 7424)` (silence before it
    /// 0), window 1 `[27392, 34816)` (silence before it 1.712 s); the fixed
    /// window-relative times 0.0/2.0/4.0 restore to 0.0/2.0/4.0 in the first
    /// and 1.71/3.71/5.71 in the second.
    #[test]
    fn windows_decode_independently() {
        let config = config();
        let frontend = frontend();
        let samples = two_chunk_recording();
        let mut captured: Vec<CapturedWindow> = Vec::new();

        let options = LongFormOptions {
            max_window_seconds: 0.4,
            ..LongFormOptions::default()
        };
        let segments = transcribe_long_form_with(
            &samples,
            &config,
            &frontend,
            options,
            |samples| Ok(two_chunk_probabilities(samples)),
            |mel, prefix, _max_length| {
                captured.push(CapturedWindow {
                    mel: mel_values(mel),
                    dims: mel.dims().to_vec(),
                    prefix: prefix.to_vec(),
                    max_length: 0,
                });
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&FIXED_IDS);
                Ok(ids)
            },
        )
        .expect("the composition runs");

        assert_eq!(captured.len(), 2, "one decode per non-empty window");
        for window in &captured {
            assert_eq!(
                window.prefix,
                vec![50_258, 50_259, 50_360],
                "every window's decode starts from the three-token prefix"
            );
            assert_eq!(window.dims, vec![1, 128, 3000]);
        }
        assert_eq!(
            captured[0].mel,
            expected_mel(&frontend, samples[0..7424].to_vec()),
            "the first window carries its own chunk only"
        );
        assert_eq!(
            captured[1].mel,
            expected_mel(&frontend, samples[27_392..34_816].to_vec()),
            "the second window carries its own chunk only"
        );
        assert_eq!(
            segments,
            vec![
                TranscribedSegment {
                    start: 0.0,
                    end: 2.0,
                    text: "Hello world".to_owned(),
                },
                TranscribedSegment {
                    start: 2.0,
                    end: 4.0,
                    text: " 't".to_owned(),
                },
                TranscribedSegment {
                    start: 1.71,
                    end: 3.71,
                    text: "Hello world".to_owned(),
                },
                TranscribedSegment {
                    start: 3.71,
                    end: 5.71,
                    text: " 't".to_owned(),
                },
            ],
            "the windows' segments return in recording order"
        );
    }

    /// Overridden options reach the machine while the defaults stay the
    /// library's.
    ///
    /// Arithmetic, on a 37-frame recording (`(0.9, 2), (0.1, 31), (0.9, 2),
    /// (0.0, 2)`, 18432 samples — a multiple of 512 takes the full extra
    /// frame): the 31-frame silence measures 512 × 32 − 1024 = 15360 samples
    /// at frame 32, under the default 2000 ms minimum, so one chunk
    /// `[0, 18432)` runs to the tail and one decode sees 18432 samples. At a
    /// 500 ms minimum (8000 samples) the chunk ends at 1024 on frame 19 and
    /// the returning speech starts at 16896, so the pads leave chunks
    /// `[0, 7424)` and `[10496, 18432)` — 15360 samples of speech, a different
    /// window. With a 0.5 s window maximum (8000 samples) the two chunks no
    /// longer join, so two decodes run.
    #[test]
    fn an_overridden_option_reaches_the_machine() {
        let config = config();
        let frontend = frontend();
        let samples = vec![0.0_f32; 36 * 512];
        let probabilities = || chain(&[(0.9, 2), (0.1, 31), (0.9, 2), (0.0, 2)]);
        let run = |options: LongFormOptions| {
            let mut captured: Vec<CapturedWindow> = Vec::new();
            let segments = transcribe_long_form_with(
                &samples,
                &config,
                &frontend,
                options,
                |_| Ok(probabilities()),
                |mel, prefix, _max_length| {
                    captured.push(CapturedWindow {
                        mel: mel_values(mel),
                        dims: mel.dims().to_vec(),
                        prefix: prefix.to_vec(),
                        max_length: 0,
                    });
                    let mut ids = prefix.to_vec();
                    ids.extend_from_slice(&FIXED_IDS);
                    Ok(ids)
                },
            )
            .expect("the composition runs");
            (captured, segments)
        };

        assert_eq!(
            LongFormOptions::default().boundary.max_speech_duration_s,
            30.0,
            "the one deviation: the library's machine carries no maximum-speech cut"
        );
        let library = BoundaryOptions::default();
        let defaults = LongFormOptions::default();
        assert_eq!(defaults.boundary.threshold, library.threshold);
        assert_eq!(defaults.boundary.neg_threshold, library.neg_threshold);
        assert_eq!(
            defaults.boundary.min_speech_duration_ms,
            library.min_speech_duration_ms
        );
        assert_eq!(
            defaults.boundary.min_silence_duration_ms,
            library.min_silence_duration_ms
        );
        assert_eq!(defaults.boundary.speech_pad_ms, library.speech_pad_ms);
        assert_eq!(LongFormOptions::default().max_window_seconds, 30.0);
        assert_eq!(LongFormOptions::default().decode_length, None);

        let (default, _) = run(LongFormOptions::default());
        assert_eq!(default.len(), 1);
        assert_eq!(
            default[0].mel,
            expected_mel(&frontend, samples.clone()),
            "the default minimum silence keeps one chunk over the whole recording"
        );

        let overridden = LongFormOptions {
            boundary: BoundaryOptions {
                min_silence_duration_ms: 500,
                ..BoundaryOptions::default()
            },
            ..LongFormOptions::default()
        };
        let (shortened, _) = run(overridden);
        assert_eq!(shortened.len(), 1);
        let expected_audio: Vec<f32> = samples[0..7424]
            .iter()
            .chain(samples[10_496..18_432].iter())
            .copied()
            .collect();
        assert_eq!(
            shortened[0].mel,
            expected_mel(&frontend, expected_audio),
            "the 500 ms minimum ends the chunk and drops the silence"
        );

        let split = LongFormOptions {
            max_window_seconds: 0.5,
            ..overridden
        };
        let (windows, _) = run(split);
        assert_eq!(
            windows.len(),
            2,
            "the 0.5 s window maximum splits the two chunks"
        );
        let expected_first: Vec<f32> = samples[0..7424].to_vec();
        let expected_second: Vec<f32> = samples[10_496..18_432].to_vec();
        assert_eq!(
            windows[0].mel,
            expected_mel(&frontend, expected_first),
            "the first window carries the first chunk"
        );
        assert_eq!(
            windows[1].mel,
            expected_mel(&frontend, expected_second),
            "the second window carries the second chunk"
        );
    }

    /// A short window reaches the decoder as the whole three-thousand-frame
    /// log-mel: the frontend pads it to the record's sample window.
    #[test]
    fn a_short_window_reaches_the_decoder_padded() {
        let config = config();
        let frontend = frontend();
        let samples = two_chunk_recording();
        let mut dims: Vec<Vec<usize>> = Vec::new();
        transcribe_long_form_with(
            &samples,
            &config,
            &frontend,
            LongFormOptions::default(),
            |samples| Ok(two_chunk_probabilities(samples)),
            |mel, prefix, _| {
                dims.push(mel.dims().to_vec());
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&[50_365, 50_365]);
                Ok(ids)
            },
        )
        .expect("the composition runs");
        assert_eq!(dims, vec![vec![1, 128, 3000]]);
    }

    /// Zero-sample windows are not decoded and build no map: a recording with
    /// no speech, and a first chunk longer than the ten-second maximum (an
    /// empty window before an oversized one).
    #[test]
    fn zero_sample_windows_are_not_decoded() {
        let config = config();
        let frontend = frontend();

        // No speech: one probability per padded frame, every one silence. The
        // machine yields no chunks, the collector one empty window.
        let quiet = vec![0.0_f32; 2048];
        let mut calls = 0usize;
        let segments = transcribe_long_form_with(
            &quiet,
            &config,
            &frontend,
            LongFormOptions::default(),
            |samples| {
                assert_eq!(frame_count(samples.len()), 5);
                Ok(vec![0.0; 5])
            },
            |_mel, prefix, _| {
                calls += 1;
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&FIXED_IDS);
                Ok(ids)
            },
        )
        .expect("the composition runs");
        assert_eq!(calls, 0, "the no-speech window is not decoded");
        assert!(segments.is_empty());

        // The human clip's shape at a ten-second maximum: one 20 s chunk, over
        // the 160000-sample maximum, so the empty window is flushed first and
        // the chunk takes a window alone. `SilenceMap::new` would panic on the
        // empty window's chunk list; reaching one decode proves none was built
        // for it.
        let speech = vec![0.0_f32; 320_000];
        let mut calls = 0usize;
        let segments = transcribe_long_form_with(
            &speech,
            &config,
            &frontend,
            LongFormOptions {
                max_window_seconds: 10.0,
                ..LongFormOptions::default()
            },
            |samples| {
                let frames = frame_count(samples.len());
                Ok(vec![0.9; frames])
            },
            |mel, prefix, _| {
                calls += 1;
                assert_eq!(mel.dims(), [1, 128, 3000]);
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&[50_365, 50_365]);
                Ok(ids)
            },
        )
        .expect("the composition runs");
        assert_eq!(calls, 1, "only the oversized chunk's window is decoded");
        assert_eq!(
            segments,
            vec![TranscribedSegment {
                start: 0.0,
                end: 0.0,
                text: String::new(),
            }],
            "the empty window contributes no segment"
        );
    }

    /// The constructed long run the maximum-speech default is tested on: 40 s
    /// (640000 samples = 1250 whole frames, so the machine's full-extra-frame
    /// padding gives 1251 probability frames). Frames 0-37 are silence (1.216
    /// s); frames 38-943 speech; frames 944-948 a 160 ms pause at 30.208 s
    /// (under the 2000 ms minimum silence, over the 98 ms tracking point);
    /// frames 949-1250 speech.
    fn long_run() -> (Vec<f32>, Vec<f32>) {
        let samples = vec![0.0_f32; 640_000];
        let probabilities = chain(&[(0.0, 38), (0.9, 906), (0.0, 5), (0.9, 302)]);
        assert_eq!(probabilities.len(), frame_count(samples.len()));
        (samples, probabilities)
    }

    /// The maximum-speech default cuts a run over thirty seconds into pieces
    /// the frontend accepts, and the library's own default (no cut) refuses
    /// the same recording; a pause shorter than twice the speech pad merges no
    /// pieces past the window maximum.
    ///
    /// Arithmetic, the default arm: the chunk opens at frame 38 (19456
    /// samples); `frame_start − chunk.start > 466688` first holds at frame 950
    /// (486400 − 19456 = 466944), where the tracked `prev_end` is the pause's
    /// first frame 483328, so the cut is [19456, 483328) and the next chunk
    /// starts at 485888. The tail rule ends it at 640000. The 2560-sample gap
    /// is under two pads (12800), so the pad pass splits it 1280/1280: the
    /// chunks are [13056, 484608) = 471552 samples and [484608, 640000) =
    /// 155392 samples. Their sum 626944 exceeds the 480000-sample window
    /// maximum, so the collector keeps them in two windows, each under the
    /// maximum.
    ///
    /// The library-default arm (an explicit `INFINITY` override): no cut, the
    /// pause is under the minimum silence, one chunk [19456, 640000) whose pad
    /// gives [13056, 640000) = 626944 samples, over the 480000-sample frontend
    /// bound, so the entry point refuses it by that bound.
    #[test]
    fn the_maximum_speech_default_cuts_a_long_run_the_library_defaults_refuse() {
        let config = config();
        let frontend = frontend();
        let (samples, probabilities) = long_run();
        let decode = |mel: &Tensor<3>, prefix: &[u32], _max_length: usize| {
            assert_eq!(mel.dims(), [1, 128, 3000]);
            let mut ids = prefix.to_vec();
            ids.extend_from_slice(&FIXED_IDS);
            Ok(ids)
        };

        let windows = transcribe_long_form_with_windows(
            &samples,
            &config,
            &frontend,
            LongFormOptions::default(),
            |_| Ok(probabilities.clone()),
            decode,
        )
        .expect("the default maximum-speech cut leaves decodable windows");

        assert_eq!(windows.len(), 2, "two windows are decoded");
        assert_eq!(
            windows[0].chunks,
            vec![SpeechChunk {
                start: 13_056,
                end: 484_608,
            }]
        );
        assert_eq!(
            windows[1].chunks,
            vec![SpeechChunk {
                start: 484_608,
                end: 640_000,
            }]
        );
        assert_eq!(windows[0].audio_samples, 471_552);
        assert_eq!(windows[1].audio_samples, 155_392);
        for window in &windows {
            assert!(
                window.audio_samples <= 480_000,
                "window {} carries {} samples, over the 480000-sample frontend bound",
                window.index,
                window.audio_samples
            );
            assert_eq!(window.ids, FIXED_IDS.to_vec());
            assert_eq!(window.segments.len(), 2);
        }

        let overridden = LongFormOptions {
            boundary: BoundaryOptions {
                max_speech_duration_s: f64::INFINITY,
                ..BoundaryOptions::default()
            },
            ..LongFormOptions::default()
        };
        let error = transcribe_long_form_with_windows(
            &samples,
            &config,
            &frontend,
            overridden,
            |_| Ok(probabilities.clone()),
            |_mel, prefix, _| {
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&FIXED_IDS);
                Ok(ids)
            },
        )
        .expect_err("the library's no-cut default refuses the 626944-sample window");
        match error {
            LongFormError::Frontend(message) => {
                assert!(
                    message.contains("626944") && message.contains("480000"),
                    "the refusal names the window and the bound: {message}"
                );
            }
            other => panic!("expected the frontend's refusal, got {other}"),
        }
    }

    /// A run with no frame below the threshold for 35 s has no tracked silence
    /// to cut at; the machine cuts at the current frame instead, and the
    /// pieces stay under the window maximum, so the refusal does not stay.
    ///
    /// Arithmetic: 560000 samples (1094 probability frames, the last 34 a
    /// partial frame's padding). The chunk opens at 0 and `frame_start >
    /// 466688` first holds at frame 912 (466944), where no `prev_end` is
    /// tracked: the cut is [0, 466944) and the next chunk starts at 467456.
    /// The tail rule ends it at 560000. The 512-sample gap splits 256/256: the
    /// chunks are [0, 467200) = 467200 samples and [467200, 560000) = 92800
    /// samples, both under the 480000-sample maximum, in two windows.
    #[test]
    fn a_run_with_no_frame_below_the_threshold_cuts_at_the_current_frame() {
        let config = config();
        let frontend = frontend();
        let samples = vec![0.0_f32; 560_000];
        let probabilities = vec![0.9_f32; frame_count(samples.len())];
        let windows = transcribe_long_form_with_windows(
            &samples,
            &config,
            &frontend,
            LongFormOptions::default(),
            |_| Ok(probabilities.clone()),
            |mel, prefix, _| {
                assert_eq!(mel.dims(), [1, 128, 3000]);
                let mut ids = prefix.to_vec();
                ids.extend_from_slice(&FIXED_IDS);
                Ok(ids)
            },
        )
        .expect("the current-frame cut leaves decodable windows");

        assert_eq!(windows.len(), 2);
        assert_eq!(
            windows[0].chunks,
            vec![SpeechChunk {
                start: 0,
                end: 467_200,
            }]
        );
        assert_eq!(
            windows[1].chunks,
            vec![SpeechChunk {
                start: 467_200,
                end: 560_000,
            }]
        );
        assert_eq!(windows[0].audio_samples, 467_200);
        assert_eq!(windows[1].audio_samples, 92_800);
        for window in &windows {
            assert!(window.audio_samples <= 480_000);
        }
    }

    /// The windowing crate's golden directory and provenance.
    fn windowing_golden() -> (PathBuf, serde_json::Value) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../colcheia-speech-windowing/golden")
            .to_path_buf();
        let text = std::fs::read_to_string(root.join("PROVENANCE.json"))
            .expect("the windowing goldens' provenance reads");
        // The provenance is Python `json.dump` output, which writes a float
        // infinity as the bare literal `Infinity` — not strict JSON. The
        // reader takes only the dump paths, sample counts and frame counts, so
        // the non-finite literals are nulled before parsing; no string literal
        // in the file contains the word.
        let text = text.replace("Infinity", "null");
        let document: serde_json::Value =
            serde_json::from_str(&text).expect("the windowing provenance is JSON");
        (root, document)
    }

    /// One windowing golden input's committed probability dump and sample
    /// count, its bytes asserted against the provenance's sha256.
    fn windowing_probabilities(
        root: &Path,
        document: &serde_json::Value,
        name: &str,
    ) -> (Vec<f32>, usize) {
        let entry = &document["inputs"][name];
        let dump = entry["probability_dump"]
            .as_str()
            .unwrap_or_else(|| panic!("the provenance names {name}'s dump"));
        let frames = entry["frames"].as_u64().expect("frames") as usize;
        let samples = entry["samples"].as_u64().expect("samples") as usize;
        let raw = std::fs::read(root.join(dump)).expect("the probability dump reads");
        assert_eq!(
            crate::sha256_hex(&raw),
            entry["probability_dump_sha256"]
                .as_str()
                .expect("the provenance names the dump's sha256"),
            "{dump} holds the bytes the provenance names"
        );
        let (words, remainder) = raw.as_chunks::<4>();
        assert!(remainder.is_empty(), "{dump} holds whole f32 samples");
        let probabilities: Vec<f32> = words.iter().map(|word| f32::from_le_bytes(*word)).collect();
        assert_eq!(
            probabilities.len(),
            frames,
            "{dump} holds the recorded frames"
        );
        (probabilities, samples)
    }

    /// The three voice fixtures' chunk lists are the same under the
    /// thirty-second maximum-speech default as under the library's own
    /// defaults, so the per-window references cut under the library's defaults
    /// are the windows the long-form sub-test's default run decodes.
    #[test]
    fn the_voice_fixtures_chunk_lists_are_unaffected_by_the_maximum_speech_default() {
        let (root, document) = windowing_golden();
        let library = BoundaryOptions::default();
        let long_form = LongFormOptions::default().boundary;
        for name in ["human-clip", "window-cut", "synthesized-passage"] {
            let (probabilities, samples) = windowing_probabilities(&root, &document, name);
            let under_library = speech_chunks(&probabilities, samples, SAMPLING_RATE, &library)
                .expect("the committed fixture matches its recorded frame count");
            let under_default = speech_chunks(&probabilities, samples, SAMPLING_RATE, &long_form)
                .expect("the committed fixture matches its recorded frame count");
            let longest = under_library
                .iter()
                .map(|chunk| chunk.end - chunk.start)
                .max()
                .unwrap_or(0);
            println!(
                "{name}: longest speech run {longest} samples ({:.3} s); library defaults {under_library:?}; long-form default {under_default:?}",
                longest as f64 / SAMPLING_RATE as f64
            );
            assert!(
                (longest as f64) <= 30.0 * SAMPLING_RATE as f64,
                "{name}: the longest run {longest} is within the thirty-second cut"
            );
            assert_eq!(
                under_default, under_library,
                "{name}: the thirty-second maximum-speech cut changes no chunk"
            );
        }
    }

    /// The instrumented composition's boundaries, as one ordered sequence: the
    /// per-call setup, the detector, the windowing machine, and per window its
    /// audio cut, its frontend, its encoder, its decode — the cache, the prefix
    /// prefill and every generated step's device and host work — and its
    /// segment pairing and silence map.
    ///
    /// The detector is a zero-parameter network: `VoiceActivityNetwork::new`
    /// rebuilds every float parameter from zero data
    /// (`crates/colcheia-voice-activity/src/network.rs`, `with_f32_parameters`),
    /// so its sigmoid over a zero projection is `sigmoid(0)` and every frame
    /// scores 0.5, at the boundary machine's 0.5 threshold. The encoder, the
    /// decoder and the frontend are then built from the committed records with
    /// the checkpoint's weights left out: their widths are shrunk to the
    /// smallest shapes the stages accept, and the vocabulary, the mel bins and
    /// the position tables stay the checkpoint's because the tokenizer checks
    /// `vocab_size`, the embedded filterbank checks `num_mel_bins`, and the
    /// decode's id range is the checkpoint's.
    ///
    /// A 560000-sample recording of that constant speech is the constructed run
    /// [`a_run_with_no_frame_below_the_threshold_cuts_at_the_current_frame`]
    /// pins: no frame sits below the negative threshold, the maximum-speech cut
    /// has no tracked silence to end at and cuts at the current frame, and the
    /// collector keeps the two chunks in two windows. The decode's bound is the
    /// three-token prefix plus three steps and the end token is suppressed at
    /// every step, so each window's loop runs exactly three steps and the whole
    /// expected sequence is a constant. The assertion compares that ordered
    /// vector with what the composition reported, so an emission dropped or
    /// reordered at any boundary fails it.
    ///
    /// The body runs in a child process of this test: the device's default
    /// float dtype locks process-wide at its first tensor or its first
    /// `configure` (burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
    /// `crates/burn-tensor/src/device.rs`, `configure`), the composition
    /// configures the device for the checkpoint's F16 before the decoder is
    /// built, and the lib test binary's other tests create tensors on that same
    /// device first; the child is the process in which this test is the
    /// device's first user.
    #[test]
    fn the_instrumented_path_pins_its_boundaries() {
        use colcheia_voice_activity::{FramingConfig, VoiceActivityNetwork, WeightsFile};

        /// Set in the child process, where the device holds no tensors yet.
        const CHILD_VARIABLE: &str = "INSTRUMENTED_BOUNDARIES_CHILD";
        /// The generated steps each window's decode runs past the prefix.
        const STEPS: usize = 3;

        if std::env::var_os(CHILD_VARIABLE).is_none() {
            let output = std::process::Command::new(
                std::env::current_exe().expect("the test binary's own path"),
            )
            .args([
                "--exact",
                "long_form::tests::the_instrumented_path_pins_its_boundaries",
                "--nocapture",
            ])
            .env(CHILD_VARIABLE, "1")
            .output()
            .expect("spawn the child test process");
            assert!(
                output.status.success(),
                "the boundary sequence failed in the child process: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "the child process ran this one test: {}",
                String::from_utf8_lossy(&output.stdout)
            );
            return;
        }

        // One block and the smallest widths the attention splits accept (two
        // heads over a width of four); everything the tokenizer, the embedded
        // filterbank and the decode's ids are read from stays the committed
        // record's.
        let mut model = config().model;
        model.d_model = 4;
        model.encoder_ffn_dim = 8;
        model.decoder_ffn_dim = 8;
        model.encoder_attention_heads = 2;
        model.decoder_attention_heads = 2;
        model.encoder_layers = 1;
        model.decoder_layers = 1;

        // The end token joins the every-step suppression list, so the loop
        // stops at the length bound rather than at the model's own draw.
        let mut generation = config().generation;
        generation.suppress_tokens.push(generation.eos_token_id);
        let record = WhisperCheckpointConfig {
            model: model.clone(),
            generation,
        };

        let device = Device::flex();
        let device = device_configured_for_checkpoint(&device)
            .expect("a device with no tensors yet is configured for the checkpoint");

        // The stubbed detector: its zero-parameter network is the piece built
        // without weights, and every frame's probability is its zero logit's.
        let mut detector = VoiceActivityDetector::new(
            VoiceActivityNetwork::new(&device, FramingConfig::release()),
            WeightsFile::ReleaseSafetensors,
            device.clone(),
        );
        let encoder = WhisperEncoder::new(&device, &model);
        let decoder = WhisperDecoder::new(&device, &model).expect("the record builds the decoder");
        let preprocessor = WhisperPreprocessorConfig::from_json_str(COMMITTED_PREPROCESSOR_JSON)
            .expect("the committed preprocessor record parses");
        let frontend = WhisperFrontend::new(
            &device,
            model.num_mel_bins,
            preprocessor.n_fft,
            preprocessor.n_samples,
        )
        .expect("the committed filterbank serves the record's mel bins");

        let samples = vec![0.0_f32; 560_000];
        let probabilities = detector
            .score_recording(&samples)
            .expect("the stub detector scores the recording");
        assert_eq!(
            probabilities.len(),
            frame_count(samples.len()),
            "the detector scores one probability per padded frame"
        );
        assert!(
            probabilities.iter().all(|&probability| probability == 0.5),
            "the zero-parameter network scores sigmoid(0) on every frame"
        );

        let prefix = record
            .generation
            .timestamped_prefix()
            .expect("the committed record resolves the timestamped prefix");
        let events = std::cell::RefCell::new(Vec::new());
        let windows = transcribe_long_form_windows_observed(
            &mut detector,
            &encoder,
            &decoder,
            &frontend,
            &record,
            &samples,
            LongFormOptions {
                decode_length: Some(prefix.len() + STEPS),
                ..LongFormOptions::default()
            },
            |event| events.borrow_mut().push(event),
        )
        .expect("the instrumented composition runs on the host");

        assert_eq!(
            windows
                .iter()
                .map(|window| (window.index, window.audio_samples))
                .collect::<Vec<_>>(),
            vec![(0, 467_200), (1, 92_800)],
            "the current-frame cut leaves the two windows the sequence repeats over"
        );
        for window in &windows {
            assert_eq!(
                window.ids.len(),
                STEPS,
                "the suppressed end token holds window {} at the length bound",
                window.index
            );
        }

        let reported = events.into_inner();
        let count = |wanted: fn(&LongFormTimingEvent) -> bool| {
            reported.iter().filter(|event| wanted(event)).count()
        };
        assert_eq!(
            count(|event| matches!(event, LongFormTimingEvent::EncoderStart)),
            windows.len(),
            "one encoder forward per window"
        );
        assert_eq!(
            count(|event| matches!(
                event,
                LongFormTimingEvent::Decode(TimestampedDecodeEvent::CacheStart)
            )),
            windows.len(),
            "one cache allocation per window's decode"
        );
        assert_eq!(
            count(|event| matches!(
                event,
                LongFormTimingEvent::Decode(TimestampedDecodeEvent::PrefixStart)
            )),
            windows.len(),
            "one prefix prefill per window's decode"
        );
        assert_eq!(
            count(|event| matches!(
                event,
                LongFormTimingEvent::Decode(TimestampedDecodeEvent::StepDeviceStart { .. })
            )),
            windows.len() * STEPS,
            "one device span per generated step"
        );
        assert_eq!(
            count(|event| matches!(
                event,
                LongFormTimingEvent::Decode(TimestampedDecodeEvent::StepHostStart { .. })
            )),
            windows.len() * STEPS,
            "one host span per generated step"
        );

        let mut expected = vec![
            LongFormTimingEvent::CallSetupStart,
            LongFormTimingEvent::CallSetupComplete,
            LongFormTimingEvent::DetectorStart,
            LongFormTimingEvent::DetectorComplete,
            LongFormTimingEvent::WindowingStart,
            LongFormTimingEvent::WindowingComplete,
        ];
        for window in &windows {
            expected.extend(LongFormTimingEvent::window_boundaries(window.index, STEPS));
        }
        assert_eq!(
            reported, expected,
            "the composition reports every boundary exactly at its place in the sequence"
        );
    }
}
