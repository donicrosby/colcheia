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
//! The pipeline stages themselves — windowing, audio cut, frontend, encode
//! and decode, the segment build and the silence map — live in the engine
//! crate ([`colcheia_executor::pipeline`]). This module keeps the pieces'
//! loading and the model-bound entries that resolve the checkpoint's
//! configuration record into the composition's plain parameters and bind the
//! frontend, encoder and decoder closures.

use burn::tensor::{Device, DeviceError, Tensor};

use colcheia_audio_frontend::{FrontendError, WhisperFrontend};
use colcheia_executor::pipeline::{
    self, observe_long_form_event, LongFormError, LongFormOptions, LongFormTimingEvent,
    TranscribedSegment, TranscribedWindow,
};
use colcheia_voice_activity::{
    DetectorConfig, LoadError as DetectorLoadError, VoiceActivityDetector,
};

use crate::config::{WhisperCheckpointConfig, WhisperPreprocessorConfig};
use crate::decoder::{
    greedy_decode_timestamped_with_timing_observer, WhisperDecoder, WhisperTokenizer,
};
use crate::encoder::WhisperEncoder;
use crate::loader::{device_configured_for_checkpoint, load_decoder, load_encoder};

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

/// Resolve the composition's decode setup from the checkpoint record: the
/// timestamped prefix, the timestamp range's start and the shared tokenizer.
fn resolve_decode_setup(
    config: &WhisperCheckpointConfig,
) -> Result<(Vec<u32>, u32, &'static WhisperTokenizer), colcheia_executor::LongFormError> {
    let prefix = config
        .generation
        .timestamped_prefix()
        .map_err(|error| colcheia_executor::LongFormError::Decode(error.to_string()))?;
    let timestamp_begin = config
        .generation
        .timestamp_begin()
        .map_err(|_| colcheia_executor::LongFormError::TimestampRange)?;
    let tokenizer = WhisperTokenizer::from_config_shared(&config.model)
        .map_err(colcheia_executor::LongFormError::Decode)?;
    Ok((prefix, timestamp_begin, tokenizer))
}

pub fn transcribe_long_form(
    detector: &mut VoiceActivityDetector,
    encoder: &WhisperEncoder,
    decoder: &WhisperDecoder,
    frontend: &WhisperFrontend,
    config: &WhisperCheckpointConfig,
    samples: &[f32],
    options: LongFormOptions,
) -> Result<Vec<TranscribedSegment>, LongFormError> {
    Ok(pipeline::flatten_windows(transcribe_long_form_windows(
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
    Ok(pipeline::flatten_windows(
        transcribe_long_form_windows_observed(
            detector, encoder, decoder, frontend, config, samples, options, observe,
        )?,
    ))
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
    let (prefix, timestamp_begin, tokenizer) = resolve_decode_setup(config)?;
    let device = frontend.mel_filters.device();
    pipeline::transcribe_long_form_composed(
        samples,
        &device,
        &prefix,
        timestamp_begin,
        config.generation.max_length as usize,
        config.generation.eos_token_id,
        options,
        |samples| {
            detector
                .score_recording(samples)
                .map_err(|error| LongFormError::Detector(error.to_string()))
        },
        |window| {
            frontend
                .forward(window)
                .map_err(|error| LongFormError::Frontend(error.to_string()))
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
        tokenizer,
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
    Ok(pipeline::flatten_windows(
        transcribe_long_form_with_windows(
            samples,
            config,
            frontend,
            options,
            score_recording,
            decode_window,
        )?,
    ))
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
    let (prefix, timestamp_begin, tokenizer) = resolve_decode_setup(config)?;
    let device = frontend.mel_filters.device();
    Ok(pipeline::flatten_windows(
        pipeline::transcribe_long_form_composed(
            samples,
            &device,
            &prefix,
            timestamp_begin,
            config.generation.max_length as usize,
            config.generation.eos_token_id,
            options,
            score_recording,
            |window| {
                frontend
                    .forward(window)
                    .map_err(|error| LongFormError::Frontend(error.to_string()))
            },
            decode_window,
            tokenizer,
            segment_sink,
            &observer,
        )?,
    ))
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
    let (prefix, timestamp_begin, tokenizer) = resolve_decode_setup(config)?;
    let device = frontend.mel_filters.device();
    pipeline::transcribe_long_form_composed(
        samples,
        &device,
        &prefix,
        timestamp_begin,
        config.generation.max_length as usize,
        config.generation.eos_token_id,
        options,
        score_recording,
        |window| {
            frontend
                .forward(window)
                .map_err(|error| LongFormError::Frontend(error.to_string()))
        },
        decode_window,
        tokenizer,
        &mut |_| {},
        &observer,
    )
}
