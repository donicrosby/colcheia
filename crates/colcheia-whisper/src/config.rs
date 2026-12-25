//! The checkpoint's configuration record.
//!
//! The engine builds one record from the checkpoint directory: [`WhisperModelConfig`]
//! carries the model dimensions and construction flags read from `config.json`,
//! and [`WhisperGenerationConfig`] carries the token lists and tables read from
//! `generation_config.json`. [`WhisperCheckpointConfig`] pairs the two, reading
//! both files beside `model.safetensors` and validating them before any tensor
//! moves. When the two files disagree on a field the generation file wins, and
//! the start and end tokens are cross-checked and refused on mismatch.
//!
//! The record also cross-checks the safetensors header: the loader's two fixed
//! counts are formulas of the record, and every top-level tensor's shape is
//! verified against a configured dimension before any tensor is read.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::Deserialize;

/// The language token the production forced prefix resolves.
const PRODUCTION_LANGUAGE: &str = "<|en|>";
/// The task token the production forced prefix resolves.
const PRODUCTION_TASK: &str = "transcribe";

fn default_true() -> bool {
    true
}

fn default_gelu() -> String {
    "gelu".to_owned()
}

/// The reference default for `max_length` at transformers 4.57.3.
///
/// `GenerationConfig.__init__` pops the key with a default of 20:
/// `self.max_length = kwargs.pop("max_length", 20)`.
fn default_max_length() -> u32 {
    20
}

/// The model dimensions and construction flags a checkpoint's `config.json` names.
///
/// Required fields carry the checkpoint's types; optional fields take the
/// reference's defaults at transformers 4.57.3 (`configuration_whisper.py`,
/// `WhisperConfig.__init__`): `scale_embedding` false, `tie_word_embeddings`
/// true, `activation_function` `"gelu"`, `use_weighted_layer_sum` false. Fields
/// the engine does not consume (`architectures`, `torch_dtype`, …) are ignored.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct WhisperModelConfig {
    /// Model width.
    pub d_model: u32,
    /// Encoder block count.
    pub encoder_layers: u32,
    /// Decoder block count.
    pub decoder_layers: u32,
    /// Encoder attention heads.
    pub encoder_attention_heads: u32,
    /// Decoder attention heads.
    pub decoder_attention_heads: u32,
    /// Encoder feed-forward width.
    pub encoder_ffn_dim: u32,
    /// Decoder feed-forward width.
    pub decoder_ffn_dim: u32,
    /// Vocabulary entries.
    pub vocab_size: u32,
    /// Encoder positions.
    pub max_source_positions: u32,
    /// Decoder positions.
    pub max_target_positions: u32,
    /// Mel bins the frontend produces.
    pub num_mel_bins: u32,
    /// Start-of-transcript token.
    pub decoder_start_token_id: u32,
    /// End-of-sequence token.
    pub eos_token_id: u32,
    /// Whether the embedding is scaled; the engine builds the unscaled form.
    #[serde(default)]
    pub scale_embedding: bool,
    /// Whether the output projection is tied to the token embedding.
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    /// Feed-forward activation; the engine builds the exact GELU.
    #[serde(default = "default_gelu")]
    pub activation_function: String,
    /// Whether layer outputs are summed with learned weights.
    #[serde(default)]
    pub use_weighted_layer_sum: bool,
    /// Mirror of `encoder_layers` the reference sets equal; gated when present.
    #[serde(default)]
    pub num_hidden_layers: Option<u32>,
}

impl WhisperModelConfig {
    /// Parse and validate a record from a `config.json` string.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Json`] when a required field is missing or a value
    /// has the wrong type, and the refusal errors from [`Self::validate`].
    pub fn from_json_str(json: &str) -> Result<Self, ConfigError> {
        parse_model_config(json, Path::new("<inline>"))
    }

    /// Parse and validate a record from a `config.json` file.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Io`] when the file cannot be read, and the errors
    /// of [`Self::from_json_str`] otherwise.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let json = fs::read_to_string(path).map_err(|error| ConfigError::Io {
            path: path.to_path_buf(),
            message: error.to_string(),
        })?;
        parse_model_config(&json, path)
    }

    /// Parse the record from `config.json` inside a checkpoint directory.
    ///
    /// # Errors
    ///
    /// As [`Self::from_json_file`].
    pub fn from_checkpoint_dir(dir: impl AsRef<Path>) -> Result<Self, ConfigError> {
        Self::from_json_file(dir.as_ref().join("config.json"))
    }

    /// Refuse the fields the engine does not build and assert exact division.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Unsupported`] for a field set to a value the engine
    /// does not build, [`ConfigError::NumHiddenLayersMismatch`] when
    /// `num_hidden_layers` disagrees with `encoder_layers`, and
    /// [`ConfigError::HeadDimension`] when a head count does not divide
    /// `d_model` exactly.
    pub fn validate(&self) -> Result<(), ConfigError> {
        expect_false("scale_embedding", self.scale_embedding)?;
        expect_true("tie_word_embeddings", self.tie_word_embeddings)?;
        if self.activation_function != default_gelu() {
            return Err(ConfigError::Unsupported {
                field: "activation_function",
                expected: "\"gelu\"".to_owned(),
                configured: format!("\"{}\"", self.activation_function),
            });
        }
        expect_false("use_weighted_layer_sum", self.use_weighted_layer_sum)?;
        if let Some(num_hidden_layers) = self.num_hidden_layers {
            if num_hidden_layers != self.encoder_layers {
                return Err(ConfigError::NumHiddenLayersMismatch {
                    encoder_layers: self.encoder_layers,
                    num_hidden_layers,
                });
            }
        }
        self.check_head_dimension("encoder_attention_heads", self.encoder_attention_heads)?;
        self.check_head_dimension("decoder_attention_heads", self.decoder_attention_heads)?;
        Ok(())
    }

    /// Encoder head width, `d_model / encoder_attention_heads`.
    ///
    /// The division is exact by construction: [`Self::validate`] refuses a record
    /// whose head count does not divide `d_model`.
    pub fn head_dim(&self) -> usize {
        (self.d_model / self.encoder_attention_heads) as usize
    }

    /// Decoder head width, `d_model / decoder_attention_heads`.
    pub fn decoder_head_dim(&self) -> usize {
        (self.d_model / self.decoder_attention_heads) as usize
    }

    fn check_head_dimension(&self, field: &'static str, heads: u32) -> Result<(), ConfigError> {
        if heads == 0 || !self.d_model.is_multiple_of(heads) {
            return Err(ConfigError::HeadDimension {
                field,
                d_model: self.d_model,
                heads,
            });
        }
        Ok(())
    }
}

/// The token lists and tables a checkpoint's `generation_config.json` names.
///
/// Values read from this file are the effective ones: when it and `config.json`
/// disagree, the generation file wins, matching the reference's
/// `GenerationConfig.from_pretrained`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct WhisperGenerationConfig {
    /// Start-of-transcript token, cross-checked against `config.json`.
    pub decoder_start_token_id: u32,
    /// End-of-sequence token, cross-checked against `config.json`.
    pub eos_token_id: u32,
    /// Tokens suppressed at the first generated position.
    #[serde(default)]
    pub begin_suppress_tokens: Vec<u32>,
    /// Tokens suppressed throughout generation.
    #[serde(default)]
    pub suppress_tokens: Vec<u32>,
    /// Position-to-token pairs forced at the start of generation.
    #[serde(default)]
    pub forced_decoder_ids: Vec<(i64, Option<i64>)>,
    /// Maximum generated length.
    ///
    /// Absent from the file, the reference default at transformers 4.57.3
    /// (`GenerationConfig.__init__`) is 20:
    /// `self.max_length = kwargs.pop("max_length", 20)`.
    #[serde(default = "default_max_length")]
    pub max_length: u32,
    /// The token that disables timestamp output, as the file carries it.
    ///
    /// The reference default at transformers 4.57.3
    /// (`GenerationConfig.__init__`) sets this attribute only when the file
    /// carries the key (a plain `setattr` of the remaining kwargs, no
    /// default), so its absence is modelled as `None`: [`Self::forced_prefix`]
    /// refuses rather than fabricating a token id.
    #[serde(default)]
    pub no_timestamps_token_id: Option<u32>,
    /// The largest initial timestamp index the first generated position may
    /// carry, as the file carries it.
    ///
    /// The reference reads this attribute only when the file sets it —
    /// `getattr(generate_config, "max_initial_timestamp_index", None)`
    /// (`generation/logits_process.py:2005` at transformers 4.57.3 in the
    /// pinned reference image) — so its absence is modelled as `None`, and
    /// with `None` the first position carries no upper bound (`:2048`). The
    /// committed record carries 50, so its first timestamp is at most
    /// [`Self::timestamp_begin`] plus 50.
    #[serde(default)]
    pub max_initial_timestamp_index: Option<u32>,
    /// Language token to id.
    #[serde(default)]
    pub lang_to_id: BTreeMap<String, u32>,
    /// Task token to id.
    #[serde(default)]
    pub task_to_id: BTreeMap<String, u32>,
}

impl WhisperGenerationConfig {
    /// Parse a record from a `generation_config.json` string.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Json`] when a required field is missing or a value
    /// has the wrong type.
    pub fn from_json_str(json: &str) -> Result<Self, ConfigError> {
        serde_json::from_str(json).map_err(|error| ConfigError::Json {
            path: PathBuf::from("<inline>"),
            message: error.to_string(),
        })
    }

    /// Parse a record from a `generation_config.json` file.
    ///
    /// # Errors
    ///
    /// As [`Self::from_json_str`], plus [`ConfigError::Io`] when the file cannot
    /// be read.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let json = fs::read_to_string(path).map_err(|error| ConfigError::Io {
            path: path.to_path_buf(),
            message: error.to_string(),
        })?;
        serde_json::from_str(&json).map_err(|error| ConfigError::Json {
            path: path.to_path_buf(),
            message: error.to_string(),
        })
    }

    /// Parse the record from `generation_config.json` inside a checkpoint directory.
    ///
    /// # Errors
    ///
    /// As [`Self::from_json_file`].
    pub fn from_checkpoint_dir(dir: impl AsRef<Path>) -> Result<Self, ConfigError> {
        Self::from_json_file(dir.as_ref().join("generation_config.json"))
    }

    /// The production forced prefix `[start, language, task, no-timestamps]`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Prefix`] when the language or task table lacks the
    /// token the production prefix needs, and
    /// [`ConfigError::NoTimestampsTokenAbsent`] when the file carries no
    /// `no_timestamps_token_id`.
    pub fn forced_prefix(&self) -> Result<Vec<u32>, ConfigError> {
        let language = self.lookup(&self.lang_to_id, PRODUCTION_LANGUAGE, "lang_to_id")?;
        let task = self.lookup(&self.task_to_id, PRODUCTION_TASK, "task_to_id")?;
        let no_timestamps = self
            .no_timestamps_token_id
            .ok_or(ConfigError::NoTimestampsTokenAbsent)?;
        Ok(vec![
            self.decoder_start_token_id,
            language,
            task,
            no_timestamps,
        ])
    }

    /// The timestamped prefix `[start, language, task]`: the production prefix
    /// without the no-timestamps token.
    ///
    /// The reference builds it the same way when `return_timestamps` is true —
    /// the no-timestamps token is appended only when it is not
    /// (`models/whisper/generation_whisper.py:1603-1608` at transformers
    /// 4.57.3 in the pinned reference image) — so on the committed record it
    /// reads `[50258, 50259, 50360]`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Prefix`] when the language or task table lacks the
    /// token the prefix needs.
    pub fn timestamped_prefix(&self) -> Result<Vec<u32>, ConfigError> {
        let language = self.lookup(&self.lang_to_id, PRODUCTION_LANGUAGE, "lang_to_id")?;
        let task = self.lookup(&self.task_to_id, PRODUCTION_TASK, "task_to_id")?;
        Ok(vec![self.decoder_start_token_id, language, task])
    }

    /// The first id of the timestamp range: `no_timestamps_token_id + 1`.
    ///
    /// The reference sets `timestamp_begin = no_timestamps_token_id + 1`
    /// (`generation/logits_process.py:1988` at transformers 4.57.3 in the
    /// pinned reference image), so on the committed record it is 50365.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::NoTimestampsTokenAbsent`] when the file carries
    /// no `no_timestamps_token_id`.
    pub fn timestamp_begin(&self) -> Result<u32, ConfigError> {
        self.no_timestamps_token_id
            .map(|token| token + 1)
            .ok_or(ConfigError::NoTimestampsTokenAbsent)
    }

    fn lookup(
        &self,
        table: &BTreeMap<String, u32>,
        key: &str,
        table_name: &'static str,
    ) -> Result<u32, ConfigError> {
        table.get(key).copied().ok_or_else(|| ConfigError::Prefix {
            table: table_name,
            key: key.to_owned(),
        })
    }
}

/// The preprocessor parameters a checkpoint's `preprocessor_config.json` names.
///
/// The engine embeds a fixed 400-point STFT window and a `(128, 201)` mel
/// filterbank; construction cross-checks the configured `n_fft` against the
/// embedded window length and `config.num_mel_bins` against the filterbank's
/// first dimension. Only the fields the engine cross-checks are carried.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct WhisperPreprocessorConfig {
    /// The STFT size the checkpoint's feature extractor uses.
    pub n_fft: u32,
    /// The sample window the feature extractor pads each waveform to.
    ///
    /// The reference derives it once as `chunk_length × sampling_rate`
    /// (`models/whisper/feature_extraction_whisper.py:94` at transformers
    /// 4.57.3 in the pinned reference image) and writes it into every record
    /// it saves, so a record without the key is refused when the record is
    /// parsed rather than assumed.
    pub n_samples: u32,
}

impl WhisperPreprocessorConfig {
    /// Parse a record from a `preprocessor_config.json` string.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Json`] when a required field is missing or a value
    /// has the wrong type.
    pub fn from_json_str(json: &str) -> Result<Self, ConfigError> {
        serde_json::from_str(json).map_err(|error| ConfigError::Json {
            path: PathBuf::from("<inline>"),
            message: error.to_string(),
        })
    }

    /// Parse a record from a `preprocessor_config.json` file.
    ///
    /// # Errors
    ///
    /// As [`Self::from_json_str`], plus [`ConfigError::Io`] when the file cannot
    /// be read.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let json = fs::read_to_string(path).map_err(|error| ConfigError::Io {
            path: path.to_path_buf(),
            message: error.to_string(),
        })?;
        serde_json::from_str(&json).map_err(|error| ConfigError::Json {
            path: path.to_path_buf(),
            message: error.to_string(),
        })
    }

    /// Parse the record from `preprocessor_config.json` inside a checkpoint directory.
    ///
    /// # Errors
    ///
    /// As [`Self::from_json_file`].
    pub fn from_checkpoint_dir(dir: impl AsRef<Path>) -> Result<Self, ConfigError> {
        Self::from_json_file(dir.as_ref().join("preprocessor_config.json"))
    }
}

/// The engine's configuration record: the model and generation files together.
///
/// Built once from a checkpoint directory and validated before any tensor moves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhisperCheckpointConfig {
    /// Dimensions and construction flags from `config.json`.
    pub model: WhisperModelConfig,
    /// Token lists and tables from `generation_config.json`.
    pub generation: WhisperGenerationConfig,
}

impl WhisperCheckpointConfig {
    /// Read `config.json` and `generation_config.json` beside `model.safetensors`.
    ///
    /// The model record is validated and refused on any field the engine does not
    /// build; the generation record supplies the effective token lists, and the
    /// start and end tokens are cross-checked between the two files.
    ///
    /// # Errors
    ///
    /// The errors of [`WhisperModelConfig::from_json_file`] and
    /// [`WhisperGenerationConfig::from_json_file`], plus
    /// [`ConfigError::TokenMismatch`] when the files name different start or end
    /// tokens.
    pub fn from_checkpoint_dir(dir: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let dir = dir.as_ref();
        let model = WhisperModelConfig::from_json_file(dir.join("config.json"))?;
        let generation =
            WhisperGenerationConfig::from_json_file(dir.join("generation_config.json"))?;
        validate_token_agreement(&model, &generation)?;
        Ok(Self { model, generation })
    }
}

/// The parsed header of a safetensors file: a key to entry map.
pub type SafetensorsHeader = serde_json::Map<String, serde_json::Value>;

/// Read the header of a safetensors file: an 8-byte little-endian length then JSON.
///
/// No tensor data is read.
///
/// # Errors
///
/// Returns [`ConfigError::Header`] when the file cannot be opened, the length
/// cannot be read, or the header bytes are not a JSON object.
pub fn read_safetensors_header(path: impl AsRef<Path>) -> Result<SafetensorsHeader, ConfigError> {
    let path = path.as_ref();
    let file = fs::File::open(path)
        .map_err(|error| ConfigError::Header(format!("open {}: {error}", path.display())))?;
    let mut reader = std::io::BufReader::new(file);
    let mut length_bytes = [0u8; 8];
    reader.read_exact(&mut length_bytes).map_err(|error| {
        ConfigError::Header(format!(
            "read header length from {}: {error}",
            path.display()
        ))
    })?;
    let header_length = u64::from_le_bytes(length_bytes);
    let length = usize::try_from(header_length).map_err(|_| {
        ConfigError::Header(format!(
            "header length {header_length} in {} exceeds usize",
            path.display()
        ))
    })?;
    let mut buffer = vec![0u8; length];
    reader.read_exact(&mut buffer).map_err(|error| {
        ConfigError::Header(format!(
            "read header bytes from {}: {error}",
            path.display()
        ))
    })?;
    let value: serde_json::Value = serde_json::from_slice(&buffer).map_err(|error| {
        ConfigError::Header(format!("parse header of {}: {error}", path.display()))
    })?;
    match value {
        serde_json::Value::Object(map) => Ok(map),
        _ => Err(ConfigError::Header(format!(
            "header of {} is not a JSON object",
            path.display()
        ))),
    }
}

/// Cross-check a safetensors header against a configuration record.
///
/// Verifies the encoder key count `7 + encoder_layers × 15`, the decoder key
/// count `4 + decoder_layers × 24`, and the shape of every top-level tensor.
/// The loader calls this before any tensor moves.
///
/// # Errors
///
/// Returns [`ConfigError::HeaderKeyCount`] or [`ConfigError::HeaderShape`], each
/// naming the field, the configured value and the header's.
pub fn cross_check_safetensors_header(
    config: &WhisperModelConfig,
    path: impl AsRef<Path>,
) -> Result<(), ConfigError> {
    let header = read_safetensors_header(path)?;
    cross_check_header(config, &header)
}

/// Cross-check an already-parsed safetensors header against a record.
///
/// # Errors
///
/// As [`cross_check_safetensors_header`].
pub fn cross_check_header(
    config: &WhisperModelConfig,
    header: &SafetensorsHeader,
) -> Result<(), ConfigError> {
    let mut encoder_keys = 0usize;
    let mut decoder_keys = 0usize;
    for key in header.keys() {
        if key.starts_with("model.encoder.") {
            encoder_keys += 1;
        } else if key.starts_with("model.decoder.") {
            decoder_keys += 1;
        }
    }
    let expected_encoder = 7 + config.encoder_layers as usize * 15;
    let expected_decoder = 4 + config.decoder_layers as usize * 24;
    if encoder_keys != expected_encoder {
        return Err(ConfigError::HeaderKeyCount {
            group: "encoder",
            field: "encoder_layers",
            base: 7,
            per_layer: 15,
            layers: config.encoder_layers,
            actual: encoder_keys,
        });
    }
    if decoder_keys != expected_decoder {
        return Err(ConfigError::HeaderKeyCount {
            group: "decoder",
            field: "decoder_layers",
            base: 4,
            per_layer: 24,
            layers: config.decoder_layers,
            actual: decoder_keys,
        });
    }

    let d_model = u64::from(config.d_model);
    let num_mel_bins = u64::from(config.num_mel_bins);
    let max_source_positions = u64::from(config.max_source_positions);
    let max_target_positions = u64::from(config.max_target_positions);
    let vocab_size = u64::from(config.vocab_size);

    let expected: [(&str, [u64; 3], usize); 11] = [
        ("model.encoder.conv1.weight", [d_model, num_mel_bins, 3], 3),
        ("model.encoder.conv1.bias", [d_model, 0, 0], 1),
        ("model.encoder.conv2.weight", [d_model, d_model, 3], 3),
        ("model.encoder.conv2.bias", [d_model, 0, 0], 1),
        (
            "model.encoder.embed_positions.weight",
            [max_source_positions, d_model, 0],
            2,
        ),
        ("model.encoder.layer_norm.weight", [d_model, 0, 0], 1),
        ("model.encoder.layer_norm.bias", [d_model, 0, 0], 1),
        (
            "model.decoder.embed_tokens.weight",
            [vocab_size, d_model, 0],
            2,
        ),
        (
            "model.decoder.embed_positions.weight",
            [max_target_positions, d_model, 0],
            2,
        ),
        ("model.decoder.layer_norm.weight", [d_model, 0, 0], 1),
        ("model.decoder.layer_norm.bias", [d_model, 0, 0], 1),
    ];
    for (key, shape, rank) in expected {
        expect_shape(header, key, &shape[..rank])?;
    }
    Ok(())
}

fn expect_shape(
    header: &SafetensorsHeader,
    key: &str,
    expected: &[u64],
) -> Result<(), ConfigError> {
    let actual = header.get(key).and_then(header_shape);
    if actual.as_deref() == Some(expected) {
        return Ok(());
    }
    Err(ConfigError::HeaderShape {
        key: key.to_owned(),
        expected: expected.to_vec(),
        actual,
    })
}

fn header_shape(entry: &serde_json::Value) -> Option<Vec<u64>> {
    entry
        .get("shape")?
        .as_array()?
        .iter()
        .map(|v| v.as_u64())
        .collect()
}

fn parse_model_config(json: &str, origin: &Path) -> Result<WhisperModelConfig, ConfigError> {
    let config: WhisperModelConfig =
        serde_json::from_str(json).map_err(|error| ConfigError::Json {
            path: origin.to_path_buf(),
            message: error.to_string(),
        })?;
    config.validate()?;
    Ok(config)
}

/// Refuse when the model and generation records name different start or end tokens.
///
/// # Errors
///
/// [`ConfigError::TokenMismatch`] for the first start or end token that differs.
fn validate_token_agreement(
    model: &WhisperModelConfig,
    generation: &WhisperGenerationConfig,
) -> Result<(), ConfigError> {
    if model.decoder_start_token_id != generation.decoder_start_token_id {
        return Err(ConfigError::TokenMismatch {
            field: "decoder_start_token_id",
            model: model.decoder_start_token_id,
            generation: generation.decoder_start_token_id,
        });
    }
    if model.eos_token_id != generation.eos_token_id {
        return Err(ConfigError::TokenMismatch {
            field: "eos_token_id",
            model: model.eos_token_id,
            generation: generation.eos_token_id,
        });
    }
    Ok(())
}

fn expect_false(field: &'static str, value: bool) -> Result<(), ConfigError> {
    if value {
        Err(ConfigError::Unsupported {
            field,
            expected: "false".to_owned(),
            configured: "true".to_owned(),
        })
    } else {
        Ok(())
    }
}

fn expect_true(field: &'static str, value: bool) -> Result<(), ConfigError> {
    if value {
        Ok(())
    } else {
        Err(ConfigError::Unsupported {
            field,
            expected: "true".to_owned(),
            configured: "false".to_owned(),
        })
    }
}

/// Reasons a configuration record cannot be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// A configuration file could not be read.
    Io {
        /// The file that could not be read.
        path: PathBuf,
        /// The underlying error.
        message: String,
    },
    /// A configuration file is not valid JSON or a field has the wrong type.
    Json {
        /// The file that failed to parse.
        path: PathBuf,
        /// The underlying error.
        message: String,
    },
    /// A field carries a value the engine does not build.
    Unsupported {
        /// The field name.
        field: &'static str,
        /// The value the engine expects.
        expected: String,
        /// The value the configuration carries.
        configured: String,
    },
    /// `num_hidden_layers` disagrees with `encoder_layers`.
    NumHiddenLayersMismatch {
        /// The configured encoder layer count.
        encoder_layers: u32,
        /// The configured `num_hidden_layers`.
        num_hidden_layers: u32,
    },
    /// A head count does not divide `d_model` exactly.
    HeadDimension {
        /// The head-count field name.
        field: &'static str,
        /// The configured model width.
        d_model: u32,
        /// The configured head count.
        heads: u32,
    },
    /// The model and generation files name different start or end tokens.
    TokenMismatch {
        /// The token field name.
        field: &'static str,
        /// The value from `config.json`.
        model: u32,
        /// The value from `generation_config.json`.
        generation: u32,
    },
    /// The production prefix cannot be resolved from the generation tables.
    Prefix {
        /// The table the token is missing from.
        table: &'static str,
        /// The token key that is absent.
        key: String,
    },
    /// The generation config carries no `no_timestamps_token_id`.
    NoTimestampsTokenAbsent,
    /// The safetensors header could not be read.
    Header(String),
    /// The safetensors header key count differs from the formula.
    HeaderKeyCount {
        /// The tensor group, `"encoder"` or `"decoder"`.
        group: &'static str,
        /// The configured layer-count field, `"encoder_layers"` or `"decoder_layers"`.
        field: &'static str,
        /// The fixed top-level key count in the group's formula.
        base: usize,
        /// The per-layer key count in the group's formula.
        per_layer: usize,
        /// The configured layer count.
        layers: u32,
        /// The count the header holds.
        actual: usize,
    },
    /// A safetensors tensor's shape differs from the configured dimension.
    HeaderShape {
        /// The tensor key.
        key: String,
        /// The shape the configuration implies.
        expected: Vec<u64>,
        /// The header's shape, or `None` when the tensor is absent.
        actual: Option<Vec<u64>>,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => {
                write!(f, "read {}: {message}", path.display())
            }
            Self::Json { path, message } => {
                write!(f, "parse {}: {message}", path.display())
            }
            Self::Unsupported {
                field,
                expected,
                configured,
            } => write!(f, "{field}: expected {expected}, got {configured}"),
            Self::NumHiddenLayersMismatch {
                encoder_layers,
                num_hidden_layers,
            } => write!(
                f,
                "num_hidden_layers: expected {encoder_layers} (encoder_layers), got {num_hidden_layers}"
            ),
            Self::HeadDimension {
                field,
                d_model,
                heads,
            } => write!(
                f,
                "{field}: d_model {d_model} is not divisible by {heads} heads"
            ),
            Self::TokenMismatch {
                field,
                model,
                generation,
            } => write!(
                f,
                "{field}: config.json has {model}, generation_config.json has {generation}"
            ),
            Self::Prefix { table, key } => {
                write!(f, "{table}: missing the {key:?} entry")
            }
            Self::NoTimestampsTokenAbsent => {
                write!(
                    f,
                    "no_timestamps_token_id: absent from generation_config.json"
                )
            }
            Self::Header(message) => write!(f, "safetensors header: {message}"),
            Self::HeaderKeyCount {
                group,
                field,
                base,
                per_layer,
                layers,
                actual,
            } => {
                let expected = *base + *layers as usize * *per_layer;
                write!(
                    f,
                    "safetensors header: {group} keys expected {base} + {layers} × {per_layer} = {expected} ({field} {layers}), got {actual}"
                )
            }
            Self::HeaderShape {
                key,
                expected,
                actual,
            } => match actual {
                Some(actual) => write!(
                    f,
                    "safetensors header: {key} expected {expected:?}, header has {actual:?}"
                ),
                None => write!(
                    f,
                    "safetensors header: {key} expected {expected:?}, header has no such tensor"
                ),
            },
        }
    }
}

impl std::error::Error for ConfigError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// The committed checkpoint's `config.json`, verbatim (sha256
    /// `c5b526b3e3cd64cd8940dabb45e8ba726629e22d8ed389c29b552f9140daf04a`).
    const COMMITTED_CONFIG_JSON: &str =
        include_str!("../tests/fixtures/whisper-large-v3-turbo/config.json");
    /// The committed checkpoint's `generation_config.json`, verbatim (sha256
    /// `cce11bfe3aaa6ae9e072ea2637caaec8795e68d9b67e655a5af16ee509681a4c`).
    const COMMITTED_GENERATION_JSON: &str =
        include_str!("../tests/fixtures/whisper-large-v3-turbo/generation_config.json");
    /// The committed checkpoint's `preprocessor_config.json`, verbatim (sha256
    /// `7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711`).
    const COMMITTED_PREPROCESSOR_JSON: &str =
        include_str!("../tests/fixtures/whisper-large-v3-turbo/preprocessor_config.json");

    #[test]
    fn committed_records_build_the_frontend() {
        let model = WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses");
        let preprocessor = WhisperPreprocessorConfig::from_json_str(COMMITTED_PREPROCESSOR_JSON)
            .expect("the committed preprocessor record parses");
        let frontend = crate::WhisperFrontend::new(
            &burn::tensor::Device::flex(),
            model.num_mel_bins,
            preprocessor.n_fft,
            preprocessor.n_samples,
        )
        .expect("the committed record builds the frontend");
        assert_eq!(frontend.n_samples, 480_000);
    }

    /// The preprocessor record's sample window is part of the record, not a
    /// built-in: the committed record carries it and a record without the key
    /// is refused naming the field.
    #[test]
    fn preprocessor_record_carries_the_sample_window() {
        let preprocessor = WhisperPreprocessorConfig::from_json_str(COMMITTED_PREPROCESSOR_JSON)
            .expect("the committed preprocessor record parses");
        assert_eq!(preprocessor.n_samples, 480_000);

        let mut value: serde_json::Value =
            serde_json::from_str(COMMITTED_PREPROCESSOR_JSON).expect("the record parses");
        value
            .as_object_mut()
            .expect("the preprocessor record is an object")
            .remove("n_samples");
        let error = WhisperPreprocessorConfig::from_json_str(&value.to_string())
            .expect_err("a record without n_samples is refused");
        assert!(
            error.to_string().contains("n_samples"),
            "the refusal names the missing field: {error}"
        );
    }

    fn mutated_config(
        mutate: impl FnOnce(&mut serde_json::Value),
    ) -> Result<WhisperModelConfig, ConfigError> {
        let mut value: serde_json::Value =
            serde_json::from_str(COMMITTED_CONFIG_JSON).expect("committed config parses");
        mutate(&mut value);
        WhisperModelConfig::from_json_str(&serde_json::to_string(&value).expect("re-serialize"))
    }

    #[test]
    fn valid_config_is_parsed() {
        let config = WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses");
        assert_eq!(config.d_model, 1280);
        assert_eq!(config.encoder_layers, 32);
        assert_eq!(config.decoder_layers, 4);
        assert_eq!(config.encoder_attention_heads, 20);
        assert_eq!(config.decoder_attention_heads, 20);
        assert_eq!(config.encoder_ffn_dim, 5120);
        assert_eq!(config.decoder_ffn_dim, 5120);
        assert_eq!(config.vocab_size, 51866);
        assert_eq!(config.max_source_positions, 1500);
        assert_eq!(config.max_target_positions, 448);
        assert_eq!(config.num_mel_bins, 128);
        assert_eq!(config.decoder_start_token_id, 50258);
        assert_eq!(config.eos_token_id, 50257);
        assert!(!config.scale_embedding);
        assert!(config.tie_word_embeddings);
        assert_eq!(config.activation_function, "gelu");
        assert!(!config.use_weighted_layer_sum);
        assert_eq!(config.head_dim(), 64);
        assert_eq!(config.decoder_head_dim(), 64);
    }

    #[test]
    fn missing_required_field_is_refused() {
        let mut value: serde_json::Value =
            serde_json::from_str(COMMITTED_CONFIG_JSON).expect("committed config parses");
        value
            .as_object_mut()
            .expect("config is an object")
            .remove("d_model");
        let error = WhisperModelConfig::from_json_str(&value.to_string())
            .expect_err("a config without d_model is refused");
        assert!(
            matches!(error, ConfigError::Json { .. }),
            "expected a serde error, got {error}"
        );
        assert!(
            error.to_string().contains("d_model"),
            "the error names the missing field: {error}"
        );
    }

    #[test]
    fn generation_precedence_on_committed_checkpoint() {
        let model_value: serde_json::Value =
            serde_json::from_str(COMMITTED_CONFIG_JSON).expect("committed config parses");
        let config_begin: Vec<u64> = model_value["begin_suppress_tokens"]
            .as_array()
            .expect("config.json has begin_suppress_tokens")
            .iter()
            .map(|v| v.as_u64().expect("integer token"))
            .collect();
        assert_eq!(config_begin, vec![220, 50256]);

        let generation = WhisperGenerationConfig::from_json_str(COMMITTED_GENERATION_JSON)
            .expect("the committed generation config parses");
        assert_eq!(generation.begin_suppress_tokens, vec![220, 50257]);
        assert_ne!(
            generation.begin_suppress_tokens,
            config_begin.iter().map(|v| *v as u32).collect::<Vec<u32>>(),
            "the two files disagree, and the generation file's value is the effective one"
        );
    }

    #[test]
    fn prefix_matches_committed_config() {
        let generation = WhisperGenerationConfig::from_json_str(COMMITTED_GENERATION_JSON)
            .expect("the committed generation config parses");
        assert_eq!(
            generation.forced_prefix().expect("prefix resolves"),
            vec![50258, 50259, 50360, 50364]
        );
    }

    /// The timestamped prefix drops the no-timestamps token the production
    /// prefix ends with; both resolve from the same committed tables.
    #[test]
    fn timestamped_prefix_matches_committed_config() {
        let generation = WhisperGenerationConfig::from_json_str(COMMITTED_GENERATION_JSON)
            .expect("the committed generation config parses");
        assert_eq!(
            generation
                .timestamped_prefix()
                .expect("the timestamped prefix resolves"),
            vec![50258, 50259, 50360]
        );
        assert_eq!(
            generation
                .forced_prefix()
                .expect("the production prefix resolves"),
            vec![50258, 50259, 50360, 50364],
            "the production prefix still carries the no-timestamps token"
        );
        assert_eq!(
            generation.timestamp_begin().expect("timestamp range"),
            50365
        );
    }

    #[test]
    fn timestamped_prefix_missing_task_entry_is_refused() {
        let generation = mutated_generation(|value| {
            value["task_to_id"]
                .as_object_mut()
                .expect("task_to_id is an object")
                .remove("transcribe");
        })
        .expect("the generation config parses without the transcribe entry");
        let error = generation
            .timestamped_prefix()
            .expect_err("the timestamped prefix refuses when the task table lacks an entry");
        assert_eq!(
            error,
            ConfigError::Prefix {
                table: "task_to_id",
                key: "transcribe".to_owned(),
            }
        );
    }

    /// The committed record carries the checkpoint's initial-timestamp bound;
    /// a record without the key is modelled as `None`, which the reference
    /// reads as "no upper bound at the first position".
    #[test]
    fn max_initial_timestamp_index_reads_the_committed_record() {
        let generation = WhisperGenerationConfig::from_json_str(COMMITTED_GENERATION_JSON)
            .expect("the committed generation config parses");
        assert_eq!(generation.max_initial_timestamp_index, Some(50));

        let without = mutated_generation(|value| {
            value
                .as_object_mut()
                .expect("generation config is an object")
                .remove("max_initial_timestamp_index");
        })
        .expect("the generation config parses without the bound");
        assert_eq!(without.max_initial_timestamp_index, None);
    }

    /// A generation config parsed from the committed file with `mutate` applied.
    fn mutated_generation(
        mutate: impl FnOnce(&mut serde_json::Value),
    ) -> Result<WhisperGenerationConfig, ConfigError> {
        let mut value: serde_json::Value = serde_json::from_str(COMMITTED_GENERATION_JSON)
            .expect("committed generation config parses");
        mutate(&mut value);
        WhisperGenerationConfig::from_json_str(
            &serde_json::to_string(&value).expect("re-serialize"),
        )
    }

    #[test]
    fn missing_max_length_defaults_to_20() {
        let generation = mutated_generation(|value| {
            value
                .as_object_mut()
                .expect("generation config is an object")
                .remove("max_length");
        })
        .expect("the generation config parses without max_length");
        assert_eq!(generation.max_length, 20);
    }

    #[test]
    fn missing_no_timestamps_token_id_is_refused_at_prefix() {
        let generation = mutated_generation(|value| {
            value
                .as_object_mut()
                .expect("generation config is an object")
                .remove("no_timestamps_token_id");
        })
        .expect("the generation config parses without the no-timestamps token");
        assert_eq!(generation.no_timestamps_token_id, None);
        let error = generation
            .forced_prefix()
            .expect_err("the prefix refuses when the no-timestamps token is absent");
        assert_eq!(error, ConfigError::NoTimestampsTokenAbsent);
        assert!(
            error.to_string().contains("no_timestamps_token_id"),
            "{error}"
        );
    }

    #[test]
    fn prefix_missing_task_entry_is_refused() {
        let generation = mutated_generation(|value| {
            value["task_to_id"]
                .as_object_mut()
                .expect("task_to_id is an object")
                .remove("transcribe");
        })
        .expect("the generation config parses without the transcribe entry");
        let error = generation
            .forced_prefix()
            .expect_err("the prefix refuses when the task table lacks an entry");
        assert_eq!(
            error,
            ConfigError::Prefix {
                table: "task_to_id",
                key: "transcribe".to_owned(),
            }
        );
        let message = error.to_string();
        assert!(message.contains("task_to_id"), "{message}");
        assert!(message.contains("transcribe"), "{message}");
    }

    #[test]
    fn generation_token_mismatch_is_refused() {
        let model = WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses");
        let generation = mutated_generation(|value| {
            value["eos_token_id"] = serde_json::Value::from(1u32);
        })
        .expect("the generation config parses with a changed eos token");
        let error = validate_token_agreement(&model, &generation)
            .expect_err("differing tokens are refused");
        assert_eq!(
            error,
            ConfigError::TokenMismatch {
                field: "eos_token_id",
                model: 50257,
                generation: 1,
            }
        );
        let message = error.to_string();
        assert!(message.contains("eos_token_id"), "{message}");
        assert!(message.contains("50257"), "{message}");
        assert!(message.contains("1"), "{message}");
    }

    #[test]
    fn scale_embedding_true_is_refused() {
        let error =
            mutated_config(|value| value["scale_embedding"] = serde_json::Value::Bool(true))
                .expect_err("scale_embedding true is refused");
        assert_eq!(
            error.to_string(),
            "scale_embedding: expected false, got true"
        );
    }

    #[test]
    fn tie_word_embeddings_false_is_refused() {
        let error =
            mutated_config(|value| value["tie_word_embeddings"] = serde_json::Value::Bool(false))
                .expect_err("tie_word_embeddings false is refused");
        assert_eq!(
            error.to_string(),
            "tie_word_embeddings: expected true, got false"
        );
    }

    #[test]
    fn activation_function_not_gelu_is_refused() {
        let error = mutated_config(|value| {
            value["activation_function"] = serde_json::Value::String("relu".to_owned())
        })
        .expect_err("activation_function other than gelu is refused");
        assert_eq!(
            error.to_string(),
            "activation_function: expected \"gelu\", got \"relu\""
        );
    }

    #[test]
    fn use_weighted_layer_sum_true_is_refused() {
        let error =
            mutated_config(|value| value["use_weighted_layer_sum"] = serde_json::Value::Bool(true))
                .expect_err("use_weighted_layer_sum true is refused");
        assert_eq!(
            error.to_string(),
            "use_weighted_layer_sum: expected false, got true"
        );
    }

    #[test]
    fn encoder_layers_must_equal_num_hidden_layers() {
        let error =
            mutated_config(|value| value["num_hidden_layers"] = serde_json::Value::from(30u32))
                .expect_err("num_hidden_layers differing from encoder_layers is refused");
        let message = error.to_string();
        assert!(message.contains("num_hidden_layers"), "{message}");
        assert!(message.contains("32"), "{message}");
        assert!(message.contains("30"), "{message}");
    }

    /// One synthetic tensor entry with the given shape.
    fn tensor(shape: &[u64]) -> serde_json::Value {
        serde_json::json!({"dtype": "F16", "shape": shape, "data_offsets": [0, 0]})
    }

    /// A full synthetic header for `config`, overriding the layer counts so a
    /// mismatching layer count can be exercised.
    fn synthetic_header(
        config: &WhisperModelConfig,
        encoder_layers: u32,
        decoder_layers: u32,
    ) -> SafetensorsHeader {
        let d = u64::from(config.d_model);
        let mel = u64::from(config.num_mel_bins);
        let ffn_e = u64::from(config.encoder_ffn_dim);
        let ffn_d = u64::from(config.decoder_ffn_dim);
        let mut header = SafetensorsHeader::new();
        header.insert(
            "model.encoder.conv1.weight".to_owned(),
            tensor(&[d, mel, 3]),
        );
        header.insert("model.encoder.conv1.bias".to_owned(), tensor(&[d]));
        header.insert("model.encoder.conv2.weight".to_owned(), tensor(&[d, d, 3]));
        header.insert("model.encoder.conv2.bias".to_owned(), tensor(&[d]));
        header.insert(
            "model.encoder.embed_positions.weight".to_owned(),
            tensor(&[u64::from(config.max_source_positions), d]),
        );
        header.insert("model.encoder.layer_norm.weight".to_owned(), tensor(&[d]));
        header.insert("model.encoder.layer_norm.bias".to_owned(), tensor(&[d]));
        header.insert(
            "model.decoder.embed_tokens.weight".to_owned(),
            tensor(&[u64::from(config.vocab_size), d]),
        );
        header.insert(
            "model.decoder.embed_positions.weight".to_owned(),
            tensor(&[u64::from(config.max_target_positions), d]),
        );
        header.insert("model.decoder.layer_norm.weight".to_owned(), tensor(&[d]));
        header.insert("model.decoder.layer_norm.bias".to_owned(), tensor(&[d]));
        for i in 0..encoder_layers {
            let prefix = format!("model.encoder.layers.{i}.");
            header.insert(format!("{prefix}self_attn.k_proj.weight"), tensor(&[d, d]));
            header.insert(format!("{prefix}self_attn.q_proj.weight"), tensor(&[d, d]));
            header.insert(format!("{prefix}self_attn.q_proj.bias"), tensor(&[d]));
            header.insert(format!("{prefix}self_attn.v_proj.weight"), tensor(&[d, d]));
            header.insert(format!("{prefix}self_attn.v_proj.bias"), tensor(&[d]));
            header.insert(
                format!("{prefix}self_attn.out_proj.weight"),
                tensor(&[d, d]),
            );
            header.insert(format!("{prefix}self_attn.out_proj.bias"), tensor(&[d]));
            header.insert(format!("{prefix}self_attn_layer_norm.weight"), tensor(&[d]));
            header.insert(format!("{prefix}self_attn_layer_norm.bias"), tensor(&[d]));
            header.insert(format!("{prefix}final_layer_norm.weight"), tensor(&[d]));
            header.insert(format!("{prefix}final_layer_norm.bias"), tensor(&[d]));
            header.insert(format!("{prefix}fc1.weight"), tensor(&[ffn_e, d]));
            header.insert(format!("{prefix}fc1.bias"), tensor(&[ffn_e]));
            header.insert(format!("{prefix}fc2.weight"), tensor(&[d, ffn_e]));
            header.insert(format!("{prefix}fc2.bias"), tensor(&[d]));
        }
        for i in 0..decoder_layers {
            let prefix = format!("model.decoder.layers.{i}.");
            header.insert(format!("{prefix}self_attn.k_proj.weight"), tensor(&[d, d]));
            header.insert(format!("{prefix}self_attn.q_proj.weight"), tensor(&[d, d]));
            header.insert(format!("{prefix}self_attn.q_proj.bias"), tensor(&[d]));
            header.insert(format!("{prefix}self_attn.v_proj.weight"), tensor(&[d, d]));
            header.insert(format!("{prefix}self_attn.v_proj.bias"), tensor(&[d]));
            header.insert(
                format!("{prefix}self_attn.out_proj.weight"),
                tensor(&[d, d]),
            );
            header.insert(format!("{prefix}self_attn.out_proj.bias"), tensor(&[d]));
            header.insert(format!("{prefix}self_attn_layer_norm.weight"), tensor(&[d]));
            header.insert(format!("{prefix}self_attn_layer_norm.bias"), tensor(&[d]));
            header.insert(
                format!("{prefix}encoder_attn.k_proj.weight"),
                tensor(&[d, d]),
            );
            header.insert(
                format!("{prefix}encoder_attn.q_proj.weight"),
                tensor(&[d, d]),
            );
            header.insert(format!("{prefix}encoder_attn.q_proj.bias"), tensor(&[d]));
            header.insert(
                format!("{prefix}encoder_attn.v_proj.weight"),
                tensor(&[d, d]),
            );
            header.insert(format!("{prefix}encoder_attn.v_proj.bias"), tensor(&[d]));
            header.insert(
                format!("{prefix}encoder_attn.out_proj.weight"),
                tensor(&[d, d]),
            );
            header.insert(format!("{prefix}encoder_attn.out_proj.bias"), tensor(&[d]));
            header.insert(
                format!("{prefix}encoder_attn_layer_norm.weight"),
                tensor(&[d]),
            );
            header.insert(
                format!("{prefix}encoder_attn_layer_norm.bias"),
                tensor(&[d]),
            );
            header.insert(format!("{prefix}final_layer_norm.weight"), tensor(&[d]));
            header.insert(format!("{prefix}final_layer_norm.bias"), tensor(&[d]));
            header.insert(format!("{prefix}fc1.weight"), tensor(&[ffn_d, d]));
            header.insert(format!("{prefix}fc1.bias"), tensor(&[ffn_d]));
            header.insert(format!("{prefix}fc2.weight"), tensor(&[d, ffn_d]));
            header.insert(format!("{prefix}fc2.bias"), tensor(&[d]));
        }
        header
    }

    #[test]
    fn header_cross_check_passes_on_synthetic_config() {
        let config = WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses");
        let header = synthetic_header(&config, config.encoder_layers, config.decoder_layers);
        cross_check_header(&config, &header).expect("the synthetic header matches the record");
    }

    #[test]
    fn header_mismatching_layer_count_is_refused() {
        let config = WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses");
        let header = synthetic_header(&config, config.encoder_layers - 2, config.decoder_layers);
        let error = cross_check_header(&config, &header).expect_err("a short header is refused");
        assert_eq!(
            error,
            ConfigError::HeaderKeyCount {
                group: "encoder",
                field: "encoder_layers",
                base: 7,
                per_layer: 15,
                layers: 32,
                actual: 457,
            }
        );
        let message = error.to_string();
        assert!(message.contains("encoder_layers"), "{message}");
        assert!(message.contains("32"), "{message}");
        assert!(message.contains("7 + 32 × 15 = 487"), "{message}");
        assert!(message.contains("got 457"), "{message}");
    }

    #[test]
    fn header_mismatching_decoder_layer_count_is_refused() {
        let config = WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses");
        let header = synthetic_header(&config, config.encoder_layers, config.decoder_layers - 1);
        let error =
            cross_check_header(&config, &header).expect_err("a short decoder header is refused");
        assert_eq!(
            error,
            ConfigError::HeaderKeyCount {
                group: "decoder",
                field: "decoder_layers",
                base: 4,
                per_layer: 24,
                layers: 4,
                actual: 76,
            }
        );
        let message = error.to_string();
        assert!(message.contains("decoder_layers"), "{message}");
        assert!(message.contains("4 + 4 × 24 = 100"), "{message}");
        assert!(message.contains("got 76"), "{message}");
    }

    #[test]
    fn header_mismatching_embed_shape_is_refused() {
        let config = WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses");
        let mut header = synthetic_header(&config, config.encoder_layers, config.decoder_layers);
        header.insert(
            "model.decoder.embed_tokens.weight".to_owned(),
            tensor(&[u64::from(config.vocab_size) - 1, u64::from(config.d_model)]),
        );
        let error =
            cross_check_header(&config, &header).expect_err("a wrong embed shape is refused");
        assert_eq!(
            error,
            ConfigError::HeaderShape {
                key: "model.decoder.embed_tokens.weight".to_owned(),
                expected: vec![51866, 1280],
                actual: Some(vec![51865, 1280]),
            }
        );
    }

    #[test]
    #[ignore = "reads the committed model.safetensors; set MODEL to the checkpoint directory and run with --ignored"]
    fn header_cross_check_passes_on_committed_checkpoint() {
        use colcheia_executor::test_support;
        let Some(dir) =
            test_support::checkpoint_directory_from_env().expect("the model input resolves")
        else {
            eprintln!(
                "set {} to the checkpoint directory; ignoring",
                test_support::MODEL_VAR
            );
            return;
        };
        let config =
            WhisperModelConfig::from_checkpoint_dir(&dir).expect("the committed config parses");
        cross_check_safetensors_header(&config, dir.join("model.safetensors"))
            .expect("the committed header matches the record");
    }
}
