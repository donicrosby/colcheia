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
//! The options are explicit inputs with the library's defaults
//! ([`LongFormOptions`]): the boundary machine's options (threshold 0.5, the
//! negative threshold by its rule, no minimum speech length, no maximum-speech
//! cut, 2000 ms minimum silence, 400 ms speech pad), the window maximum (thirty
//! seconds) and the decode length (the generation record's `max_length`).

use burn::tensor::{Device, Tensor, TensorData};

use colcheia_speech_windowing::{
    collect_window_cuts, speech_chunks, BoundaryOptions, SilenceMap, SpeechChunk,
    DEFAULT_MAX_WINDOW_SECONDS,
};
use colcheia_voice_activity::VoiceActivityDetector;

use crate::config::WhisperCheckpointConfig;
use crate::decoder::{
    build_timestamped_segments, greedy_decode_timestamped_with_length, WhisperDecoder,
    WhisperTokenizer,
};
use crate::encoder::WhisperEncoder;
use crate::frontend::WhisperFrontend;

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

/// The long-form entry point's explicit options, with the library's defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongFormOptions {
    /// The boundary machine's options.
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
            boundary: BoundaryOptions::default(),
            max_window_seconds: DEFAULT_MAX_WINDOW_SECONDS,
            decode_length: None,
        }
    }
}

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

/// Transcribe a recording of any length into segments in recording time.
///
/// The flow and the options are [`transcribe_long_form_with`]'s; this entry
/// point supplies the real pieces: the detector scores the recording, the
/// frontend and the encoder turn each window into encoder hidden states, and
/// the timestamped greedy loop decodes them with [`greedy_decode_timestamped_with_length`]
/// at the given length bound.
///
/// A window longer than the configured sample window is refused, which is what
/// speech running past it with no pause long enough to cut leaves: the
/// boundary machine's defaults carry no maximum-speech cut, so the window is
/// one oversized chunk. This entry point builds no seek loop — the speed
/// baseline's decoder slides such a run through in thirty-second pieces — so
/// the frontend's refusal names the bound instead.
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
    transcribe_long_form_with(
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
            let hidden = encoder.forward(mel.clone());
            greedy_decode_timestamped_with_length(decoder, hidden, config, max_length)
                .map_err(LongFormError::Decode)
        },
    )
}

/// Transcribe a recording through the entry point's own composition, with the
/// detector's scoring and each window's decode supplied by the caller.
///
/// `score_recording` receives the whole recording and returns one speech
/// probability per padded frame; `decode_window` receives a window's log-mel
/// `(1, 128, 3000)`, the three-token timestamped prefix and the decode's total
/// length bound, and returns the window's decoded ids, the prefix included.
/// The host tests drive this composition with stubbed pieces; the real entry
/// point ([`transcribe_long_form`]) supplies the detector and the
/// encoder-plus-timestamped-loop decode.
///
/// # Errors
///
/// The errors of [`LongFormError`], as its variants name.
#[allow(clippy::too_many_arguments)]
pub fn transcribe_long_form_with<Score, Decode>(
    samples: &[f32],
    config: &WhisperCheckpointConfig,
    frontend: &WhisperFrontend,
    options: LongFormOptions,
    mut score_recording: Score,
    mut decode_window: Decode,
) -> Result<Vec<TranscribedSegment>, LongFormError>
where
    Score: FnMut(&[f32]) -> Result<Vec<f32>, LongFormError>,
    Decode: FnMut(&Tensor<3>, &[u32], usize) -> Result<Vec<u32>, LongFormError>,
{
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
    let tokenizer = WhisperTokenizer::from_config(&config.model).map_err(LongFormError::Decode)?;

    let probabilities = score_recording(samples)?;
    let chunks = speech_chunks(
        &probabilities,
        samples.len(),
        SAMPLING_RATE,
        &options.boundary,
    );
    let cuts = collect_window_cuts(&chunks, SAMPLING_RATE, options.max_window_seconds);

    let device: Device = frontend.mel_filters.device();
    let mut segments: Vec<TranscribedSegment> = Vec::new();
    for cut in &cuts {
        if cut.is_empty() {
            // A zero-sample window — the no-speech window, and the empty
            // window flushed before an oversized chunk — is returned without
            // being decoded, and without a map: the silence map refuses an
            // empty chunk list.
            continue;
        }
        let audio = concatenate(samples, cut);
        let count = audio.len();
        let window = Tensor::<2>::from_data(
            TensorData::new(audio, [1, count]),
            (&device, burn::tensor::DType::F32),
        );
        let mel = frontend
            .log_mel_f32(window)
            .map_err(|error| LongFormError::Frontend(error.to_string()))?;
        let ids = decode_window(&mel, &prefix, max_length)?;
        let decoded = ids.strip_prefix(prefix.as_slice()).ok_or_else(|| {
            LongFormError::Decode(
                "the window's decode does not start from its timestamped prefix".to_owned(),
            )
        })?;
        let mut generated = decoded.to_vec();
        if generated.last() == Some(&config.generation.eos_token_id) {
            generated.pop();
        }
        let window_segments = build_timestamped_segments(
            &generated,
            timestamp_begin,
            TIME_PRECISION,
            WINDOW_TIMESTAMP_UNITS,
            &tokenizer,
        )
        .map_err(LongFormError::Decode)?;

        let map = SilenceMap::new(cut, SAMPLING_RATE);
        for segment in window_segments {
            segments.push(TranscribedSegment {
                start: map.original_time(segment.start, None, false),
                end: map.original_time(segment.end, None, true),
                text: segment.text,
            });
        }
    }
    Ok(segments)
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
        WhisperFrontend::new(&Device::flex(), &config().model, &preprocessor)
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

    /// Read a mel tensor back as f32 values.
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
        mel_values(
            &frontend
                .log_mel_f32(tensor)
                .expect("the expected window runs"),
        )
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
            LongFormOptions::default().boundary,
            BoundaryOptions::default(),
            "the boundary defaults are the library's"
        );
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
}
