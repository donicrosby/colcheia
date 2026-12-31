use std::path::PathBuf;

use safetensors::tensor::Dtype;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("could not read {file}: {message}")]
    Io { file: &'static str, message: String },
    #[error("invalid JSON in {file}: {message}")]
    Json { file: &'static str, message: String },
    #[error("unsupported value in {file} at {key}: {value} ({reason})")]
    Unsupported {
        file: &'static str,
        key: String,
        value: String,
        reason: &'static str,
    },
    #[error("missing required value in {file} at {key}")]
    Missing { file: &'static str, key: String },
}

impl ConfigError {
    pub(crate) fn unsupported(
        file: &'static str,
        key: impl Into<String>,
        value: impl ToString,
        reason: &'static str,
    ) -> Self {
        Self::Unsupported {
            file,
            key: key.into(),
            value: value.to_string(),
            reason,
        }
    }

    pub(crate) fn missing(file: &'static str, key: impl Into<String>) -> Self {
        Self::Missing {
            file,
            key: key.into(),
        }
    }
}

pub(crate) fn io_error(file: &'static str, error: std::io::Error) -> ConfigError {
    ConfigError::Io {
        file,
        message: error.to_string(),
    }
}

pub(crate) fn json_error(file: &'static str, error: serde_json::Error) -> ConfigError {
    ConfigError::Json {
        file,
        message: error.to_string(),
    }
}

/// A failure to load a checkpoint.
///
/// Every variant names the file the entry was read from and, where a tensor
/// is what disagreed, the tensor itself, so a refused checkpoint is
/// diagnosable from the error alone.
#[derive(Debug, Error)]
pub enum Qwen3TtsError {
    /// The checkpoint directory's configuration files could not be read, or
    /// describe a model this crate does not support.
    #[error("configuration: {0}")]
    Config(#[from] ConfigError),
    /// A weights file the checkpoint names is not there.
    #[error("could not read {file}: {message}")]
    MissingFile { file: PathBuf, message: String },
    /// A weights file's header is not a safetensors header.
    #[error("unreadable header in {file}: {message}")]
    UnreadableHeader { file: PathBuf, message: String },
    /// A header entry matches no module of the tensor inventory.
    #[error("unexpected tensor in {file}: {name}")]
    UnplacedTensor { file: PathBuf, name: String },
    /// A header entry sits under a module of the inventory, but the record
    /// derives no tensor of that name.
    #[error("unknown tensor in {file}: {name}")]
    UnknownTensor { file: PathBuf, name: String },
    /// The record derives a tensor the header does not carry.
    #[error("missing tensor in {file}: {name}")]
    MissingTensor { file: PathBuf, name: String },
    /// A tensor's header shape is not the shape the record derives for it.
    #[error("tensor {file}/{name}: expected shape {expected:?}, got {actual:?}")]
    ShapeMismatch {
        file: PathBuf,
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// A tensor's header dtype is not the dtype the inventory fixes for its
    /// file.
    #[error("tensor {file}/{name}: expected dtype {expected:?}, got {actual:?}")]
    DtypeMismatch {
        file: PathBuf,
        name: String,
        expected: Dtype,
        actual: Dtype,
    },
    /// The text tokenizer could not be built from the checkpoint's files.
    #[error("could not build the tokenizer: {message}")]
    TokenizerBuild { message: String },
    /// The tokenizer the checkpoint ships does not spell the record's text ids.
    #[error("tokenizer {token}: the record says {record}, the tokenizer has {tokenizer:?}")]
    TokenizerVocabularyMismatch {
        token: String,
        record: usize,
        tokenizer: Option<u32>,
    },
    /// The text to tokenize is empty.
    #[error("no text to tokenize")]
    EmptyText,
    /// The composed prompt is longer than the record's position limit.
    #[error("the prompt is {tokens} tokens; the record's position limit is {limit}")]
    TextTooLong { limit: usize, tokens: usize },
    /// The composed prompt's byte length is more than the record's position
    /// limit can hold, so it is refused before the tokenizer runs.
    #[error("the prompt is {bytes} bytes; {limit} tokens cannot hold it")]
    TextTooLongBytes { limit: usize, bytes: usize },
    /// The named speaker is not in the record's speaker table.
    #[error("unknown speaker: {speaker}")]
    UnknownSpeaker { speaker: String },
    /// The named language is not in the record's codec language table.
    #[error("unknown language: {language}")]
    UnknownLanguage { language: String },
    /// The prompt's text track is shorter than the assistant prefix, one text
    /// token and the closing suffix the composer slices it into.
    #[error(
        "the prompt text track has {tokens} ids; the assistant prefix, text and closing suffix need at least {minimum}"
    )]
    PromptTooShort { tokens: usize, minimum: usize },
    /// The checkpoint's talker weights could not be applied to the decoder's
    /// module tree.
    #[error("could not load the talker weights from {file}: {source}")]
    WeightsLoad {
        file: PathBuf,
        #[source]
        source: burn_store::SafetensorsStoreError,
    },
    /// The decoder cache refused a step of the frame loop.
    #[error("{0}")]
    Cache(#[from] colcheia_layers::cache::CacheError),
    /// A frame's logits could not be read back from the device to the host.
    #[error("could not read the frame logits back to the host: {message}")]
    LogitsReadback { message: String },
    /// The sampling pipeline left no finite score to draw from.
    #[error("the sampling pipeline left no finite score to draw from")]
    NoSamplingCandidate,
}
