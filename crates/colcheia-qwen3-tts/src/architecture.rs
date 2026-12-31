//! The Qwen3-TTS architecture the executor serves.
//!
//! The architecture loads the talker and the text tokenizer from a checkpoint
//! directory, allocates one fixed-size cache slot per synthesis stream, and
//! warms the position buckets the record's positional capacity derives.

use std::time::{Duration, Instant};

use burn::tensor::{Device, Tensor};
use colcheia_executor::{Architecture, ArchitectureId, CheckpointSource, WarmupShape};
use colcheia_layers::cache::{CacheError, KVCache};

use crate::checkpoint::{Qwen3TtsCheckpoint, TALKER_WEIGHTS_FILE, TOKENIZER_WEIGHTS_FILE};
use crate::config::{Qwen3TtsConfig, CONFIG_FILE, GENERATION_FILE, TOKENIZER_FILE};
use crate::error::Qwen3TtsError;
use crate::frame_loop::FrameLoopSettings;
use crate::talker::{position_rows, TalkerDecoder};
use crate::text_tokenizer::{
    Qwen3TtsTextTokenizer, MERGES_FILE, TOKENIZER_CONFIG_FILE, VOCAB_FILE,
};

/// The architecture identifier the executor registers the Qwen3-TTS engine
/// under.
pub const ARCHITECTURE_ID: &str = "qwen3-tts";

/// One batch row per cache slot: a slot carries one synthesis stream.
const CACHE_BATCH: usize = 1;

/// The position bucket ends strictly below the record's positional capacity.
const POSITION_BUCKETS: [usize; 5] = [16, 32, 64, 128, 256];

/// The checkpoint files the architecture reads, in the order the load reads
/// them: the record's configuration files, the two weights files, and the
/// text tokenizer's tables.
pub const CHECKPOINT_FILES: &[&str] = &[
    CONFIG_FILE,
    GENERATION_FILE,
    TOKENIZER_FILE,
    TALKER_WEIGHTS_FILE,
    TOKENIZER_WEIGHTS_FILE,
    VOCAB_FILE,
    MERGES_FILE,
    TOKENIZER_CONFIG_FILE,
];

/// The Qwen3-TTS architecture: loads a checkpoint onto a device and builds
/// the engine's cache slots.
#[derive(Debug, Clone)]
pub struct Qwen3TtsArchitecture {
    device: Device,
}

impl Qwen3TtsArchitecture {
    /// Create the architecture that loads a checkpoint onto `device`.
    pub fn new(device: Device) -> Self {
        Self { device }
    }

    /// The identifier the registry keys the Qwen3-TTS architecture on.
    pub fn architecture_id() -> ArchitectureId {
        ArchitectureId::new(ARCHITECTURE_ID)
    }

    /// The warm-up shapes the record's positional capacity derives: one
    /// `talker:<positions>` bucket per served cache length.
    pub fn served_shapes(config: &Qwen3TtsConfig) -> Vec<WarmupShape> {
        position_buckets(config.checkpoint.talker.max_position_embeddings)
            .into_iter()
            .map(|end| WarmupShape::new(format!("talker:{end}")))
            .collect()
    }
}

/// The served cache lengths of one positional capacity: every bucket end
/// strictly below the capacity, then the capacity itself, sorted and
/// deduplicated.
fn position_buckets(capacity: usize) -> Vec<usize> {
    let mut ends: Vec<usize> = POSITION_BUCKETS
        .into_iter()
        .filter(|end| *end < capacity)
        .collect();
    ends.push(capacity);
    ends.sort_unstable();
    ends.dedup();
    ends
}

/// The position count one warm-up shape names, when the shape is served.
fn warmup_positions(shape: &WarmupShape, capacity: usize) -> Option<usize> {
    let end: usize = shape.as_str().strip_prefix("talker:")?.parse().ok()?;
    position_buckets(capacity).contains(&end).then_some(end)
}

/// The loaded Qwen3-TTS engine: the checkpoint record and header index, the
/// talker decoder, the text tokenizer, and the frame loop's controls.
pub struct Qwen3TtsEngine {
    /// The checkpoint record and the two weights header indexes.
    pub checkpoint: Qwen3TtsCheckpoint,
    /// The talker decoder with its loaded weights.
    pub talker: TalkerDecoder,
    /// The text tokenizer built from the checkpoint's tables.
    pub tokenizer: Qwen3TtsTextTokenizer,
    /// The frame loop's record-derived controls.
    pub settings: FrameLoopSettings,
}

/// What the Qwen3-TTS architecture refuses.
#[derive(Debug, thiserror::Error)]
pub enum Qwen3TtsArchitectureError {
    /// The checkpoint could not be loaded from its directory.
    #[error("the checkpoint could not be loaded")]
    Checkpoint {
        /// The crate's checkpoint refusal.
        #[source]
        source: Qwen3TtsError,
    },
    /// The talker decoder's weights could not be loaded.
    #[error("the talker decoder could not be loaded")]
    Decoder {
        /// The crate's weights-loading refusal.
        #[source]
        source: Qwen3TtsError,
    },
    /// The text tokenizer could not be built from the checkpoint's tables.
    #[error("the text tokenizer could not be built from the checkpoint")]
    Tokenizer {
        /// The crate's tokenizer refusal.
        #[source]
        source: Qwen3TtsError,
    },
    /// A remote source reached the load unsettled: a remote source is settled
    /// into a directory through the checkpoint loader before the load runs.
    #[error("the checkpoint source is remote and was not settled into a directory")]
    RemoteUnresolved,
    /// The cache slot refused an operation.
    #[error("the cache slot refused an operation")]
    Cache {
        /// The cache's typed refusal.
        #[source]
        source: CacheError,
    },
    /// The warm-up shape is not one the record's positional capacity serves.
    #[error("the warm-up shape `{}` is not served", shape.as_str())]
    UnknownWarmupShape {
        /// The refused shape.
        shape: WarmupShape,
    },
}

impl Architecture for Qwen3TtsArchitecture {
    type Engine = Qwen3TtsEngine;
    type Cache = KVCache;
    type Error = Qwen3TtsArchitectureError;

    fn id(&self) -> ArchitectureId {
        Self::architecture_id()
    }

    fn checkpoint_files(&self) -> &'static [&'static str] {
        CHECKPOINT_FILES
    }

    fn load(&self, source: &CheckpointSource) -> Result<Self::Engine, Self::Error> {
        let path = match source {
            CheckpointSource::Local { path } => path,
            CheckpointSource::Remote { .. } => {
                return Err(Qwen3TtsArchitectureError::RemoteUnresolved)
            }
        };
        let checkpoint = Qwen3TtsCheckpoint::load(path)
            .map_err(|source| Qwen3TtsArchitectureError::Checkpoint { source })?;
        let talker = TalkerDecoder::from_checkpoint(&checkpoint, &self.device)
            .map_err(|source| Qwen3TtsArchitectureError::Decoder { source })?;
        let tokenizer = Qwen3TtsTextTokenizer::from_pretrained(path)
            .map_err(|source| Qwen3TtsArchitectureError::Tokenizer { source })?;
        let settings = FrameLoopSettings::from_record(checkpoint.config());
        Ok(Qwen3TtsEngine {
            checkpoint,
            talker,
            tokenizer,
            settings,
        })
    }

    fn allocate_cache(&self, engine: &Self::Engine) -> Result<Self::Cache, Self::Error> {
        let talker = &engine.checkpoint.config().checkpoint.talker;
        Ok(KVCache::new(
            CACHE_BATCH,
            talker.num_hidden_layers,
            talker.num_key_value_heads,
            talker.max_position_embeddings,
            talker.head_dim,
            &self.device,
        ))
    }

    fn reset_cache(&self, cache: &mut Self::Cache) -> Result<(), Self::Error> {
        cache
            .reset()
            .map_err(|source| Qwen3TtsArchitectureError::Cache { source })
    }

    fn warmup_shapes(&self, engine: &Self::Engine) -> Result<Vec<WarmupShape>, Self::Error> {
        Ok(Self::served_shapes(engine.checkpoint.config()))
    }

    fn warmup(
        &self,
        engine: &mut Self::Engine,
        cache: &mut Self::Cache,
        shape: &WarmupShape,
    ) -> Result<Duration, Self::Error> {
        let capacity = engine
            .checkpoint
            .config()
            .checkpoint
            .talker
            .max_position_embeddings;
        let Some(positions) = warmup_positions(shape, capacity) else {
            return Err(Qwen3TtsArchitectureError::UnknownWarmupShape {
                shape: shape.clone(),
            });
        };
        let started = Instant::now();
        self.reset_cache(cache)?;
        for _ in 0..positions - 1 {
            cache
                .advance()
                .map_err(|source| Qwen3TtsArchitectureError::Cache { source })?;
        }
        let input = Tensor::zeros([1, 1, engine.talker.hidden_size], &self.device);
        let positions = position_rows(&[positions - 1], 1, &self.device);
        let logits = engine
            .talker
            .forward(input, &positions, Some(cache))
            .map_err(|source| Qwen3TtsArchitectureError::Cache { source })?;
        // The read-back is the warm-up's device work.
        let _ = logits.to_data();
        self.reset_cache(cache)?;
        Ok(started.elapsed())
    }
}
