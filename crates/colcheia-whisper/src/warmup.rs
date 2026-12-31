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

use crate::config::{ConfigError, WhisperCheckpointConfig, WhisperPreprocessorConfig};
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

    let mut suppress_tokens = generation.suppress_tokens.clone();
    if !suppress_tokens.contains(&generation.eos_token_id) {
        suppress_tokens.push(generation.eos_token_id);
    }
    let constants = TimestampedDecodeConstants {
        forced_prefix: &prefix,
        max_length: positions,
        eos_token: generation.eos_token_id,
        suppress_tokens: &suppress_tokens,
        begin_suppress_tokens: &generation.begin_suppress_tokens,
        timestamp_begin,
        max_initial_timestamp_index: generation.max_initial_timestamp_index,
    };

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
