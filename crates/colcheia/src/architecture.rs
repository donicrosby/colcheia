//! The Whisper architecture: the executor's [`Architecture`] over the model
//! crate's loader, decoder cache and warm-up.
//!
//! The model crate stays the only place that reads the checkpoint's records,
//! cross-checks the weight headers and loads the pieces; this module maps the
//! executor's checkpoint source onto those calls and carries the model crate's
//! own error whole.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use colcheia_executor::{Architecture, ArchitectureId, CheckpointSource, WarmupShape};
use colcheia_layers::cache::{CacheError, KVCache};
use colcheia_whisper::{
    new_cache, ConfigError, FrontendError, LongFormLoadError, LongFormPieces,
    WhisperCheckpointConfig, WhisperPreprocessorConfig,
};

/// The batch size of the decoder cache slot: one window is decoded at a time.
const CACHE_BATCH: usize = 1;

/// The loaded Whisper engine: the model pieces beside the records they were
/// loaded against.
pub struct WhisperEngine {
    /// The voice-activity detector, encoder, decoder and front-end.
    pub pieces: LongFormPieces,
    /// The checkpoint's model and generation records.
    pub checkpoint: WhisperCheckpointConfig,
    /// The checkpoint's preprocessor record.
    pub preprocessor: WhisperPreprocessorConfig,
}

/// The Whisper architecture: the executor's handle on the checkpoint loader,
/// the decoder cache slot and the warm-up shapes of the served checkpoint.
pub struct WhisperArchitecture {
    device: Device,
    detector_weights: PathBuf,
}

impl WhisperArchitecture {
    /// Create the architecture that loads a checkpoint onto `device` and reads
    /// the detector's weights from `detector_weights`.
    pub fn new(device: Device, detector_weights: PathBuf) -> Self {
        Self {
            device,
            detector_weights,
        }
    }

    /// The identifier the registry keys the Whisper architecture on.
    pub fn architecture_id() -> ArchitectureId {
        ArchitectureId::new(colcheia_whisper::ARCHITECTURE_ID)
    }

    /// Allocate the decoder cache slot for `checkpoint` on this
    /// architecture's device.
    ///
    /// The slot's self-attention buffers span the checkpoint's decoder layer
    /// count at its `max_target_positions` positions, in the device's
    /// configured float dtype.
    pub fn allocate_slot(
        &self,
        checkpoint: &WhisperCheckpointConfig,
    ) -> Result<KVCache, WhisperLoadError> {
        Ok(new_cache(CACHE_BATCH, &self.device, &checkpoint.model))
    }

    /// The warm-up shapes the checkpoint's records declare.
    ///
    /// The front-end runs over one audio window of `n_samples` samples; the
    /// encoder runs over that window's mel, `2 * max_source_positions` frames
    /// because its convolutional stem halves the frame count into the
    /// position table; the decoder takes one step over a slot of
    /// `max_target_positions` positions.
    pub fn served_shapes(
        checkpoint: &WhisperCheckpointConfig,
        preprocessor: &WhisperPreprocessorConfig,
    ) -> Vec<WarmupShape> {
        let model = &checkpoint.model;
        vec![
            WarmupShape::new(format!("frontend:{}", preprocessor.n_samples)),
            WarmupShape::new(format!("encoder:{}", model.max_source_positions * 2)),
            WarmupShape::new(format!("decoder:{}", model.max_target_positions)),
        ]
    }
}

/// What the Whisper architecture refuses.
///
/// Each configuration and loader failure rides as the error it was produced
/// as; the messages name a file by its role, never by a path.
#[derive(Debug)]
pub enum WhisperLoadError {
    /// The checkpoint's configuration record is invalid.
    CheckpointConfig {
        /// The model crate's configuration error.
        source: ConfigError,
    },
    /// The checkpoint's preprocessor record is invalid.
    PreprocessorConfig {
        /// The model crate's configuration error.
        source: ConfigError,
    },
    /// The model pieces could not be loaded from the weights.
    Pieces {
        /// The model crate's loader error.
        source: LongFormLoadError,
    },
    /// A remote checkpoint source was given and no resolver fetches it.
    RemoteUnresolved,
    /// The front-end refused the warm-up window.
    Frontend {
        /// The model crate's front-end error.
        source: FrontendError,
    },
    /// The decoder cache refused the warm-up step.
    Cache {
        /// The model crate's cache error.
        source: CacheError,
    },
    /// The shape is not one the served checkpoint declares.
    UnknownWarmupShape {
        /// The shape the caller asked to warm.
        shape: WarmupShape,
    },
}

impl std::fmt::Display for WhisperLoadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CheckpointConfig { .. } => {
                formatter.write_str("the checkpoint configuration is invalid")
            }
            Self::PreprocessorConfig { .. } => {
                formatter.write_str("the preprocessor configuration is invalid")
            }
            Self::Pieces { .. } => formatter.write_str("the model weights could not be loaded"),
            Self::RemoteUnresolved => {
                formatter.write_str("a remote checkpoint source is not resolved by this build")
            }
            Self::Frontend { .. } => {
                formatter.write_str("the front-end refused the warm-up window")
            }
            Self::Cache { .. } => formatter.write_str("the decoder cache refused the warm-up step"),
            Self::UnknownWarmupShape { shape } => {
                write!(
                    formatter,
                    "the warm-up shape `{}` is not served",
                    shape.as_str()
                )
            }
        }
    }
}

impl std::error::Error for WhisperLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CheckpointConfig { source } => Some(source),
            Self::PreprocessorConfig { source } => Some(source),
            Self::Pieces { source } => Some(source),
            Self::Frontend { source } => Some(source),
            Self::Cache { source } => Some(source),
            Self::RemoteUnresolved | Self::UnknownWarmupShape { .. } => None,
        }
    }
}

impl Architecture for WhisperArchitecture {
    type Engine = WhisperEngine;
    type Cache = KVCache;
    type Error = WhisperLoadError;

    fn id(&self) -> ArchitectureId {
        Self::architecture_id()
    }

    fn load(&self, source: &CheckpointSource) -> Result<WhisperEngine, WhisperLoadError> {
        // A local source names the checkpoint directory itself: its two
        // configuration records and its weights file.
        let path = match source {
            CheckpointSource::Local { path } => path,
            CheckpointSource::Remote { .. } => return Err(WhisperLoadError::RemoteUnresolved),
        };
        let checkpoint = WhisperCheckpointConfig::from_checkpoint_dir(path)
            .map_err(|source| WhisperLoadError::CheckpointConfig { source })?;
        let preprocessor = WhisperPreprocessorConfig::from_checkpoint_dir(path)
            .map_err(|source| WhisperLoadError::PreprocessorConfig { source })?;
        let pieces = LongFormPieces::load(
            &self.device,
            &self.detector_weights,
            path.join("model.safetensors"),
            &checkpoint,
            &preprocessor,
        )
        .map_err(|source| WhisperLoadError::Pieces { source })?;
        Ok(WhisperEngine {
            pieces,
            checkpoint,
            preprocessor,
        })
    }

    fn allocate_cache(&self, engine: &WhisperEngine) -> Result<KVCache, WhisperLoadError> {
        self.allocate_slot(&engine.checkpoint)
    }

    fn reset_cache(&self, cache: &mut KVCache) -> Result<(), WhisperLoadError> {
        cache
            .reset()
            .map_err(|source| WhisperLoadError::Cache { source })
    }

    fn warmup_shapes(&self, engine: &WhisperEngine) -> Result<Vec<WarmupShape>, WhisperLoadError> {
        Ok(Self::served_shapes(
            &engine.checkpoint,
            &engine.preprocessor,
        ))
    }

    fn warmup(
        &self,
        engine: &mut WhisperEngine,
        cache: &mut KVCache,
        shape: &WarmupShape,
    ) -> Result<Duration, WhisperLoadError> {
        let model = &engine.checkpoint.model;
        let (family, length) =
            shape
                .as_str()
                .split_once(':')
                .ok_or_else(|| WhisperLoadError::UnknownWarmupShape {
                    shape: shape.clone(),
                })?;
        let length: u32 = length
            .parse()
            .map_err(|_| WhisperLoadError::UnknownWarmupShape {
                shape: shape.clone(),
            })?;

        let started = Instant::now();
        match (family, length) {
            ("frontend", samples) if samples == engine.preprocessor.n_samples => {
                let audio = Tensor::<2>::zeros([1, samples as usize], (&self.device, DType::F32));
                let mel = engine
                    .pieces
                    .frontend
                    .forward(audio)
                    .map_err(|source| WhisperLoadError::Frontend { source })?;
                let _ = mel.to_data();
            }
            ("encoder", frames) if frames == model.max_source_positions * 2 => {
                let mel = Tensor::<3>::zeros(
                    [1, model.num_mel_bins as usize, frames as usize],
                    (&self.device, DType::F16),
                );
                let hidden = engine.pieces.encoder.forward(mel);
                let _ = hidden.to_data();
            }
            ("decoder", positions) if positions == model.max_target_positions => {
                let token = Tensor::<2, Int>::from_data(
                    TensorData::new(
                        vec![i64::from(
                            engine.checkpoint.generation.decoder_start_token_id,
                        )],
                        [1, 1],
                    ),
                    &self.device,
                );
                let hidden = Tensor::<3>::zeros(
                    [
                        1,
                        model.max_source_positions as usize,
                        model.d_model as usize,
                    ],
                    (&self.device, DType::F16),
                );
                let logits = engine
                    .pieces
                    .decoder
                    .forward(token, hidden, Some(cache))
                    .map_err(|source| WhisperLoadError::Cache { source })?;
                let _ = logits.to_data();
                // The step wrote the slot's first position: a fresh slot keeps
                // warm-up state out of the first request.
                *cache = new_cache(CACHE_BATCH, &self.device, model);
            }
            _ => {
                return Err(WhisperLoadError::UnknownWarmupShape {
                    shape: shape.clone(),
                })
            }
        }
        Ok(started.elapsed())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use colcheia_whisper::{WhisperGenerationConfig, WhisperModelConfig};

    #[test]
    fn architecture_id_pins_the_value_the_models_list_returns_and_the_registry_keys_on() {
        // The literal, never the engine constant the adapter is built from: a
        // comparison through the constant is a tautology and pins nothing a
        // client sees.
        assert_eq!(
            WhisperArchitecture::architecture_id(),
            ArchitectureId::new("whisper")
        );
    }

    fn checkpoint_config(
        max_source_positions: u32,
        max_target_positions: u32,
    ) -> WhisperCheckpointConfig {
        WhisperCheckpointConfig {
            model: WhisperModelConfig {
                d_model: 1280,
                encoder_layers: 1,
                decoder_layers: 1,
                encoder_attention_heads: 1,
                decoder_attention_heads: 1,
                encoder_ffn_dim: 20,
                decoder_ffn_dim: 20,
                vocab_size: 64,
                max_source_positions,
                max_target_positions,
                num_mel_bins: 128,
                decoder_start_token_id: 1,
                eos_token_id: 2,
                scale_embedding: false,
                tie_word_embeddings: true,
                activation_function: "gelu".to_owned(),
                use_weighted_layer_sum: false,
                num_hidden_layers: None,
            },
            generation: WhisperGenerationConfig {
                decoder_start_token_id: 1,
                eos_token_id: 2,
                begin_suppress_tokens: Vec::new(),
                suppress_tokens: Vec::new(),
                forced_decoder_ids: Vec::new(),
                max_length: 32,
                no_timestamps_token_id: None,
                max_initial_timestamp_index: None,
                lang_to_id: Default::default(),
                task_to_id: Default::default(),
            },
        }
    }

    fn preprocessor_config(n_samples: u32) -> WhisperPreprocessorConfig {
        WhisperPreprocessorConfig {
            n_fft: 400,
            n_samples,
        }
    }

    #[test]
    fn served_shapes_follow_the_checkpoint_configuration() {
        let shapes = WhisperArchitecture::served_shapes(
            &checkpoint_config(1500, 448),
            &preprocessor_config(480_000),
        );
        assert_eq!(
            shapes,
            vec![
                WarmupShape::new("frontend:480000"),
                WarmupShape::new("encoder:3000"),
                WarmupShape::new("decoder:448"),
            ]
        );

        let other = WhisperArchitecture::served_shapes(
            &checkpoint_config(750, 224),
            &preprocessor_config(240_000),
        );
        assert_eq!(
            other,
            vec![
                WarmupShape::new("frontend:240000"),
                WarmupShape::new("encoder:1500"),
                WarmupShape::new("decoder:224"),
            ]
        );
    }
}
