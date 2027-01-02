//! Warm-up of the fixed-shape served path.
//!
//! The buckets are the fixed device extents the served path can reach: the
//! detector's one row extent, the one waveform and encoder bucket, and every
//! decoder position bucket the checkpoint's positional capacity derives.
//! [`served_shapes`] enumerates them; [`run`] runs one bucket through the
//! production path once.
//!
//! The decoder bucket drives the real incremental loop — the same prefix,
//! suppression lists, timestamp rules, logits readback and cache writes the
//! server runs — through every position up to its bound. The end token joins
//! the every-position suppression list for the pass so the loop cannot stop
//! on EOS before the bound: the forced continuation is test input to the real
//! per-step path, never an alternative decoder.

use std::time::{Duration, Instant};

use burn::tensor::{DType, Tensor, TensorData};
use colcheia_executor::decode::{
    greedy_decode_timestamped_captured_observed, token_tensor, validate_request,
    TimestampedDecodeConstants, TimestampedDecodeEvent,
};
use colcheia_executor::{DecodeError, RequestError, WarmupShape};
use colcheia_layers::cache::{position_bucket_ends, CacheError, KVCache};
use colcheia_voice_activity::{DetectorConfig, DetectorError};

use crate::config::{
    ConfigError, WhisperCheckpointConfig, WhisperGenerationConfig, WhisperPreprocessorConfig,
};
use crate::frontend::FrontendError;
use crate::long_form::LongFormPieces;

/// What refused a warm-up bucket.
#[derive(Debug, thiserror::Error)]
pub enum WarmupError {
    /// The checkpoint's generation record cannot resolve the decode's prefix
    /// or the timestamp range.
    #[error("the checkpoint record cannot resolve the warm-up decode's constants")]
    Config {
        /// The model crate's configuration error.
        #[source]
        source: ConfigError,
    },
    /// The decode request the bucket builds is refused.
    #[error("the warm-up decode request is refused: {0}")]
    Request(#[from] RequestError),
    /// The detector refused a row.
    #[error("the detector refused a warm-up row")]
    Detector {
        /// The detector's typed refusal.
        #[source]
        source: DetectorError,
    },
    /// The front-end refused the prepared waveform or its log-mel.
    #[error("the front-end refused the warm-up window")]
    Frontend {
        /// The front-end's typed refusal.
        #[source]
        source: FrontendError,
    },
    /// The decoder cache refused a step or the reset.
    #[error("the decoder cache refused a warm-up step")]
    Cache {
        /// The cache's typed refusal.
        #[source]
        source: CacheError,
    },
    /// The decode loop refused a step.
    #[error("the warm-up decode refused a step")]
    Decode {
        /// The loop's typed refusal.
        #[source]
        source: DecodeError<StepError>,
    },
    /// The shape is not one the checkpoint serves.
    #[error("the warm-up shape `{shape}` is not served")]
    UnknownShape {
        /// The refused shape.
        shape: WarmupShape,
    },
}

/// What refused a warm-up decode step's device work.
#[derive(Debug, thiserror::Error)]
pub enum StepError {
    /// The decoder refused the step's forward pass.
    #[error("the decoder refused the step: {0}")]
    Forward(CacheError),
    /// The cache refused the step's advance.
    #[error("the cache refused the step's advance: {0}")]
    Advance(CacheError),
    /// The step's logits readback failed.
    #[error("logits readback: {0}")]
    Readback(String),
}

/// The warm-up buckets the checkpoint's served path can reach, in the order
/// the served path runs them.
///
/// The detector bucket names its fixed row extent; the encoder bucket names
/// the mel frame count the waveform's front-end run produces; each decoder
/// bucket names one position-bucket end derived from the positional capacity,
/// ascending through the capacity.
pub fn served_shapes(checkpoint: &WhisperCheckpointConfig) -> Vec<WarmupShape> {
    let model = &checkpoint.model;
    let mut shapes = vec![
        WarmupShape::new(format!(
            "detector:{}",
            DetectorConfig::default().framing().frame_samples()
        )),
        WarmupShape::new(format!("encoder:{}", model.max_source_positions * 2)),
    ];
    for end in position_bucket_ends(model.max_target_positions as usize) {
        shapes.push(WarmupShape::new(format!("decoder:{end}")));
    }
    shapes
}

/// Run one warm-up bucket through the production path and return its wall
/// duration.
///
/// Every bucket reads its device work back to the host and leaves the state
/// it touched reset: the detector's context, the decoder cache's committed
/// length, unfilled positions and cross-attention cache.
///
/// # Errors
///
/// Returns [`WarmupError::UnknownShape`] when `shape` is not one of
/// [`served_shapes`], and the typed refusal of the stage that failed.
pub fn run(
    pieces: &mut LongFormPieces,
    checkpoint: &WhisperCheckpointConfig,
    preprocessor: &WhisperPreprocessorConfig,
    cache: &mut KVCache,
    shape: &WarmupShape,
) -> Result<Duration, WarmupError> {
    let (family, length) =
        shape
            .as_str()
            .split_once(':')
            .ok_or_else(|| WarmupError::UnknownShape {
                shape: shape.clone(),
            })?;
    let length: usize = length.parse().map_err(|_| WarmupError::UnknownShape {
        shape: shape.clone(),
    })?;

    let started = Instant::now();
    match family {
        "detector" if length == pieces.detector.framing().frame_samples() => {
            warm_detector(pieces)?;
        }
        "encoder" if length == checkpoint.model.max_source_positions as usize * 2 => {
            warm_encoder(pieces, preprocessor)?;
        }
        "decoder"
            if position_bucket_ends(checkpoint.model.max_target_positions as usize)
                .contains(&length) =>
        {
            warm_decoder(pieces, checkpoint, cache, length)?;
        }
        _ => {
            return Err(WarmupError::UnknownShape {
                shape: shape.clone(),
            })
        }
    }
    Ok(started.elapsed())
}

/// A deterministic synthetic waveform of `samples` samples.
fn synthetic_waveform(samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|index| (index % 101) as f32 / 101.0 - 0.5)
        .collect()
}

/// Score a recording whose last row is partial: two whole detector frames and
/// a half frame, so both the full row and the zero-padded final row run.
fn warm_detector(pieces: &mut LongFormPieces) -> Result<(), WarmupError> {
    let new_samples = pieces.detector.framing().new_samples();
    let samples = synthetic_waveform(new_samples * 2 + new_samples / 2);
    let _ = pieces
        .detector
        .score_recording(&samples)
        .map_err(|source| WarmupError::Detector { source })?;
    // The scored recording's trailing context is the next recording's
    // prefix; the warm-up leaves the detector at its zero state.
    pieces.detector.reset();
    Ok(())
}

/// Prepare a fixed-length synthetic waveform on the host, run the front-end
/// over it and run the encoder over the log-mel, reading the encoder output
/// back.
fn warm_encoder(
    pieces: &mut LongFormPieces,
    preprocessor: &WhisperPreprocessorConfig,
) -> Result<(), WarmupError> {
    let samples = preprocessor.n_samples as usize;
    let prepared = pieces
        .frontend
        .prepare_window(synthetic_waveform(samples))
        .map_err(|source| WarmupError::Frontend { source })?;
    let device = pieces.frontend.mel_filters.device();
    let audio = Tensor::<2>::from_data(
        TensorData::new(prepared, [1, samples]),
        (&device, DType::F32),
    );
    let mel = pieces
        .frontend
        .forward(audio)
        .map_err(|source| WarmupError::Frontend { source })?;
    let hidden = pieces.encoder.forward(mel);
    let _ = hidden.to_data();
    Ok(())
}

/// The decode constants of a warm-up bucket: the served constants with the
/// end token appended to the every-position suppression list, so the real
/// loop cannot stop on EOS before its length bound.
struct ForcedContinuation<'a> {
    suppress_tokens: Vec<u32>,
    forced_prefix: &'a [u32],
    max_length: usize,
    eos_token: u32,
    begin_suppress_tokens: &'a [u32],
    timestamp_begin: u32,
    max_initial_timestamp_index: Option<u32>,
}

impl<'a> ForcedContinuation<'a> {
    fn new(
        generation: &'a WhisperGenerationConfig,
        forced_prefix: &'a [u32],
        max_length: usize,
        timestamp_begin: u32,
    ) -> Self {
        let mut suppress_tokens = generation.suppress_tokens.clone();
        if !suppress_tokens.contains(&generation.eos_token_id) {
            suppress_tokens.push(generation.eos_token_id);
        }
        Self {
            suppress_tokens,
            forced_prefix,
            max_length,
            eos_token: generation.eos_token_id,
            begin_suppress_tokens: &generation.begin_suppress_tokens,
            timestamp_begin,
            max_initial_timestamp_index: generation.max_initial_timestamp_index,
        }
    }

    fn constants(&self) -> TimestampedDecodeConstants<'_> {
        TimestampedDecodeConstants {
            forced_prefix: self.forced_prefix,
            max_length: self.max_length,
            eos_token: self.eos_token,
            suppress_tokens: &self.suppress_tokens,
            begin_suppress_tokens: self.begin_suppress_tokens,
            timestamp_begin: self.timestamp_begin,
            max_initial_timestamp_index: self.max_initial_timestamp_index,
        }
    }
}

/// Drive the production timestamped greedy loop through `positions` positions
/// of the real incremental decoder path, then reset the cache slot.
///
/// The first step runs the prefix prefill the served decode runs; every step
/// forwards one token through the decoder, advances the cache, and reads the
/// logits back to the host. The end token is suppressed at every position so
/// the forced warm-up continuation cannot stop on EOS before the bound.
fn warm_decoder(
    pieces: &mut LongFormPieces,
    checkpoint: &WhisperCheckpointConfig,
    cache: &mut KVCache,
    positions: usize,
) -> Result<(), WarmupError> {
    let model = &checkpoint.model;
    let generation = &checkpoint.generation;
    let device = pieces.frontend.mel_filters.device();

    let prefix = generation
        .timestamped_prefix()
        .map_err(|source| WarmupError::Config { source })?;
    let timestamp_begin = generation
        .timestamp_begin()
        .map_err(|source| WarmupError::Config { source })?;
    validate_request(
        &prefix,
        positions,
        model.vocab_size,
        model.max_target_positions,
    )
    .map_err(WarmupError::Request)?;

    let continuation = ForcedContinuation::new(generation, &prefix, positions, timestamp_begin);
    let constants = continuation.constants();

    let encoder_hidden_states = Tensor::<3>::zeros(
        [
            1,
            model.max_source_positions as usize,
            model.d_model as usize,
        ],
        (&device, DType::F16),
    );

    cache
        .reset()
        .map_err(|source| WarmupError::Cache { source })?;
    let observer = std::cell::RefCell::new(|_: TimestampedDecodeEvent| {});
    let decoder = &pieces.decoder;
    let mut prefix_prefilled = false;
    let tokens = greedy_decode_timestamped_captured_observed(
        &constants,
        None,
        &observer,
        |_step, input_token| {
            if !prefix_prefilled {
                for token in prefix.iter().take(prefix.len() - 1) {
                    decoder
                        .forward(
                            token_tensor(*token, &device),
                            encoder_hidden_states.clone(),
                            Some(cache),
                        )
                        .map_err(StepError::Forward)?;
                    cache.advance().map_err(StepError::Advance)?;
                }
                prefix_prefilled = true;
            }
            let hidden = decoder
                .forward(
                    token_tensor(input_token, &device),
                    encoder_hidden_states.clone(),
                    Some(cache),
                )
                .map_err(StepError::Forward)?;
            cache.advance().map_err(StepError::Advance)?;
            let logits = decoder.logits(hidden);
            // The blocking readback is the step's one device synchronization
            // boundary, as in the served decode.
            logits
                .try_to_vec_as::<f32>()
                .map_err(|error| StepError::Readback(error.to_string()))
        },
    )
    .map_err(|source| WarmupError::Decode { source })?;
    debug_assert_eq!(
        tokens.len(),
        positions,
        "the forced continuation ran the loop to its length bound"
    );

    cache
        .reset()
        .map_err(|source| WarmupError::Cache { source })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use burn::tensor::Device;
    use colcheia_voice_activity::{
        FramingConfig, VoiceActivityDetector, VoiceActivityNetwork, WeightsFile,
    };

    use super::*;
    use crate::config::WhisperModelConfig;
    use crate::decoder::WhisperDecoder;
    use crate::encoder::WhisperEncoder;
    use crate::frontend::WhisperFrontend;
    use crate::new_cache;

    const CONFIG_JSON: &str = include_str!("../tests/fixtures/whisper-large-v3-turbo/config.json");
    const GENERATION_JSON: &str =
        include_str!("../tests/fixtures/whisper-large-v3-turbo/generation_config.json");

    fn generation() -> WhisperGenerationConfig {
        WhisperGenerationConfig::from_json_str(GENERATION_JSON)
            .expect("the committed generation record parses")
    }

    fn checkpoint() -> WhisperCheckpointConfig {
        WhisperCheckpointConfig {
            model: WhisperModelConfig::from_json_str(CONFIG_JSON)
                .expect("the committed config parses"),
            generation: generation(),
        }
    }

    #[test]
    fn forced_continuation_cannot_stop_on_eos() {
        let generation = generation();
        let prefix = generation
            .timestamped_prefix()
            .expect("the timestamped prefix resolves");
        let timestamp_begin = generation
            .timestamp_begin()
            .expect("the timestamp range resolves");
        let vocab_size = checkpoint().model.vocab_size;
        let eos = generation.eos_token_id;
        let max_length = prefix.len() + 5;
        // A scorer that favours the end token at every position.
        let scorer = |_step: usize, _token: u32| -> Result<Vec<f32>, StepError> {
            let mut logits = vec![0.0_f32; vocab_size as usize];
            logits[eos as usize] = 10.0;
            Ok(logits)
        };
        let observer = RefCell::new(|_: TimestampedDecodeEvent| {});

        // The served constants let the loop stop on the end token.
        let served = TimestampedDecodeConstants {
            forced_prefix: &prefix,
            max_length,
            eos_token: eos,
            suppress_tokens: &generation.suppress_tokens,
            begin_suppress_tokens: &generation.begin_suppress_tokens,
            timestamp_begin,
            max_initial_timestamp_index: generation.max_initial_timestamp_index,
        };
        let stopped = greedy_decode_timestamped_captured_observed(&served, None, &observer, scorer)
            .expect("the served loop runs");
        assert!(
            stopped.contains(&eos),
            "the served loop stops on the end token: {stopped:?}"
        );
        assert!(stopped.len() < max_length);

        // The forced continuation suppresses the end token at every position:
        // the same loop cannot stop on EOS and reaches its length bound.
        let continuation =
            ForcedContinuation::new(&generation, &prefix, max_length, timestamp_begin);
        let forced = continuation.constants();
        let continued =
            greedy_decode_timestamped_captured_observed(&forced, None, &observer, scorer)
                .expect("the forced loop runs");
        assert_eq!(continued.len(), max_length);
        assert!(!continued.contains(&eos));
    }

    fn tiny_checkpoint() -> (WhisperCheckpointConfig, WhisperPreprocessorConfig) {
        let mut checkpoint = checkpoint();
        checkpoint.model.d_model = 4;
        checkpoint.model.encoder_ffn_dim = 8;
        checkpoint.model.decoder_ffn_dim = 8;
        checkpoint.model.encoder_attention_heads = 2;
        checkpoint.model.decoder_attention_heads = 2;
        checkpoint.model.encoder_layers = 1;
        checkpoint.model.decoder_layers = 1;
        checkpoint.model.max_source_positions = 64;
        checkpoint.model.max_target_positions = 48;
        let preprocessor = WhisperPreprocessorConfig {
            n_fft: 400,
            n_samples: 20_480,
        };
        (checkpoint, preprocessor)
    }

    fn tiny_pieces(
        checkpoint: &WhisperCheckpointConfig,
        preprocessor: &WhisperPreprocessorConfig,
    ) -> (LongFormPieces, Device) {
        let device = Device::flex();
        let device = crate::loader::device_configured_for_checkpoint(&device)
            .expect("a device with no tensors yet is configured for the checkpoint");
        let detector = VoiceActivityDetector::new(
            VoiceActivityNetwork::new(&device, FramingConfig::release()),
            WeightsFile::ReleaseSafetensors,
            device.clone(),
        );
        let encoder = WhisperEncoder::new(&device, &checkpoint.model);
        let decoder = WhisperDecoder::new(&device, &checkpoint.model)
            .expect("the tiny record builds the decoder");
        let frontend = WhisperFrontend::new(
            &device,
            checkpoint.model.num_mel_bins,
            preprocessor.n_fft,
            preprocessor.n_samples,
        )
        .expect("the committed filterbank serves the record's mel bins");
        (
            LongFormPieces {
                detector,
                encoder,
                decoder,
                frontend,
            },
            device,
        )
    }

    #[test]
    fn every_served_bucket_runs_once_and_leaves_its_state_reset() {
        // The device's default float dtype locks process-wide at its first
        // tensor or its first configure, and the lib test binary's other tests
        // create tensors on the flex device first; the child is the process in
        // which this test is the device's first user.
        const CHILD_VARIABLE: &str = "WARMUP_BUCKETS_CHILD";
        if std::env::var_os(CHILD_VARIABLE).is_none() {
            let output = std::process::Command::new(
                std::env::current_exe().expect("the test binary's own path"),
            )
            .args([
                "--exact",
                "warmup::tests::every_served_bucket_runs_once_and_leaves_its_state_reset",
                "--nocapture",
            ])
            .env(CHILD_VARIABLE, "1")
            .output()
            .expect("spawn the child test process");
            assert!(
                output.status.success(),
                "the bucket warm-up failed in the child process: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "the child process ran this one test: {}",
                String::from_utf8_lossy(&output.stdout)
            );
            return;
        }

        let (checkpoint, preprocessor) = tiny_checkpoint();
        let (mut pieces, device) = tiny_pieces(&checkpoint, &preprocessor);
        let mut cache = new_cache(1, &device, &checkpoint.model);
        let shapes = served_shapes(&checkpoint);
        assert_eq!(
            shapes.iter().map(WarmupShape::as_str).collect::<Vec<_>>(),
            vec![
                "detector:576",
                "encoder:128",
                "decoder:16",
                "decoder:32",
                "decoder:48",
            ]
        );

        for shape in &shapes {
            run(&mut pieces, &checkpoint, &preprocessor, &mut cache, shape)
                .unwrap_or_else(|error| panic!("the `{shape}` bucket warms: {error}"));
            assert_eq!(cache.len(), 0, "the slot is reset after `{shape}`");
            assert!(
                cache
                    .cross(0)
                    .expect("the slot has the decoder's one layer")
                    .is_none(),
                "the cross-attention cache is dropped after `{shape}`"
            );
            assert!(
                pieces.detector.context().iter().all(|&value| value == 0.0),
                "the detector context is reset after `{shape}`"
            );
        }

        let unknown = WarmupShape::new("decoder:7");
        assert!(matches!(
            run(&mut pieces, &checkpoint, &preprocessor, &mut cache, &unknown),
            Err(WarmupError::UnknownShape { shape }) if shape == unknown
        ));
    }
}
