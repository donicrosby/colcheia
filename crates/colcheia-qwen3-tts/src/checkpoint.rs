//! The checkpoint loader: the configuration record, both safetensors
//! headers, and the tensor-name-to-module map the record derives.
//!
//! Loading reads the record from the checkpoint directory and the two
//! safetensors headers, and checks every header entry against the shape the
//! record derives for it. No tensor data is read: the returned checkpoint
//! holds the file paths and the header indexes, and the payload is mapped at
//! first use.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use safetensors::tensor::Dtype;
use serde::Deserialize;

use crate::config::Qwen3TtsConfig;
use crate::error::Qwen3TtsError;

/// The weights file at the checkpoint root, which the talker reads.
pub const TALKER_WEIGHTS_FILE: &str = "model.safetensors";

/// The tokenizer's weights file, beside the tokenizer's configuration.
pub const TOKENIZER_WEIGHTS_FILE: &str = "speech_tokenizer/model.safetensors";

/// The header key that carries free-form metadata rather than a tensor.
///
/// The entry is neither checked nor placed: it belongs to no module.
const METADATA_KEY: &str = "__metadata__";

/// The greatest header this loader will read.
///
/// A length field beyond it describes a corrupt or hostile file, which is
/// refused rather than allocated.
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// The stride-convolution kernel schedule of the tokenizer's encoder.
///
/// The kernel of stage `s` is a property of the tokenizer's topology — the
/// checkpoint's own files do not carry it — so it is a constant here. Every
/// channel count the derivation mixes it with is read from the record.
const STRIDE_KERNEL_SIZES: [usize; 5] = [7, 8, 10, 12, 16];

/// The encoder's downsampling kernel width, a topology constant like the
/// stride schedule above.
const ENCODER_DOWNSAMPLE_KERNEL_SIZE: usize = 4;

/// The kernel width of the decoder's plain convolutions, a topology constant
/// like the stride schedule above.
const DECODER_KERNEL_SIZE: usize = 7;

/// The module a header entry belongs to.
///
/// The loader places every name in a header under exactly one of these; a
/// name that matches none is an unplaced tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TensorModule {
    /// The talker's transformer: `talker.model.`.
    TalkerModel,
    /// The talker's codec head: `talker.codec_head.`.
    TalkerCodecHead,
    /// The talker's code predictor: `talker.code_predictor.`.
    TalkerCodePredictor,
    /// The talker's text projection: `talker.text_projection.`.
    TalkerTextProjection,
    /// The tokenizer decoder's pre-convolution: `decoder.pre_conv.`.
    DecoderPreConv,
    /// The tokenizer decoder's transformer: `decoder.pre_transformer.`.
    DecoderPreTransformer,
    /// A numbered tokenizer decoder block: `decoder.{block}.`.
    DecoderBlock,
    /// The tokenizer decoder's residual vector quantizer:
    /// `decoder.quantizer.`.
    DecoderQuantizer,
    /// The tokenizer decoder's upsampling stages: `decoder.upsample.`.
    DecoderUpsample,
    /// The tokenizer encoder's downsampling convolution:
    /// `encoder.downsample.`.
    EncoderDownsample,
    /// The tokenizer encoder's convolution stack: `encoder.encoder.layers.`.
    EncoderLayers,
    /// The tokenizer encoder's transformer:
    /// `encoder.encoder_transformer.`.
    EncoderTransformer,
    /// The tokenizer encoder's acoustic quantizer:
    /// `encoder.quantizer.acoustic_residual_vector_quantizer.`.
    EncoderAcousticQuantizer,
    /// The tokenizer encoder's semantic quantizer:
    /// `encoder.quantizer.semantic_residual_vector_quantizer.`.
    EncoderSemanticQuantizer,
}

impl TensorModule {
    /// The module a tensor name belongs to, or `None` where no prefix of the
    /// inventory matches it.
    #[must_use]
    pub fn of(name: &str) -> Option<Self> {
        const PREFIXED: &[(&str, TensorModule)] = &[
            ("talker.model.", TensorModule::TalkerModel),
            ("talker.codec_head.", TensorModule::TalkerCodecHead),
            ("talker.code_predictor.", TensorModule::TalkerCodePredictor),
            (
                "talker.text_projection.",
                TensorModule::TalkerTextProjection,
            ),
            ("decoder.pre_conv.", TensorModule::DecoderPreConv),
            (
                "decoder.pre_transformer.",
                TensorModule::DecoderPreTransformer,
            ),
            ("decoder.quantizer.", TensorModule::DecoderQuantizer),
            ("decoder.upsample.", TensorModule::DecoderUpsample),
            ("encoder.downsample.", TensorModule::EncoderDownsample),
            ("encoder.encoder.layers.", TensorModule::EncoderLayers),
            (
                "encoder.encoder_transformer.",
                TensorModule::EncoderTransformer,
            ),
            (
                "encoder.quantizer.acoustic_residual_vector_quantizer.",
                TensorModule::EncoderAcousticQuantizer,
            ),
            (
                "encoder.quantizer.semantic_residual_vector_quantizer.",
                TensorModule::EncoderSemanticQuantizer,
            ),
        ];

        for (prefix, module) in PREFIXED {
            if name.starts_with(prefix) {
                return Some(*module);
            }
        }

        // The decoder's upsampling blocks are numbered: `decoder.{block}.…`.
        if let Some(rest) = name.strip_prefix("decoder.") {
            if let Some(block) = rest.split('.').next() {
                if !block.is_empty() && block.bytes().all(|byte| byte.is_ascii_digit()) {
                    return Some(TensorModule::DecoderBlock);
                }
            }
        }

        None
    }
}

/// One tensor's header entry: its dtype and shape, never its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    /// The dtype the header declares.
    pub dtype: Dtype,
    /// The shape the header declares.
    pub shape: Vec<usize>,
}

/// One weights file's header: where it is, and what it holds.
#[derive(Debug)]
pub struct HeaderIndex {
    path: PathBuf,
    entries: BTreeMap<String, TensorEntry>,
    modules: BTreeMap<String, TensorModule>,
}

impl HeaderIndex {
    /// The file this index was read from.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The number of tensors the header declares.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the header declares no tensor.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The tensor names the header declares, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// The header entry of one tensor, or `None` where the header omits it.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&TensorEntry> {
        self.entries.get(name)
    }

    /// The module one tensor belongs to, or `None` where the header omits it.
    #[must_use]
    pub fn module(&self, name: &str) -> Option<TensorModule> {
        self.modules.get(name).copied()
    }
}

/// A checkpoint: the configuration record the directory holds, and the
/// header of each of its two weights files.
#[derive(Debug)]
pub struct Qwen3TtsCheckpoint {
    config: Qwen3TtsConfig,
    talker: HeaderIndex,
    tokenizer: HeaderIndex,
}

impl Qwen3TtsCheckpoint {
    /// Read the configuration record and both safetensors headers from a
    /// checkpoint directory, checking every header entry against the shape
    /// and dtype the record derives for it.
    ///
    /// No tensor is materialized: the header indexes are what the load
    /// returns, and a caller maps the payload at first use.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen3TtsError::Config`] where the directory's configuration
    /// files cannot be read or describe an unsupported model, and a refusal
    /// naming the file and the tensor where a weights file is missing, its
    /// header unreadable, or its contents disagree with the record.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self, Qwen3TtsError> {
        let directory = directory.as_ref();
        let config = Qwen3TtsConfig::from_checkpoint_dir(directory)?;

        let talker = index_file(
            &directory.join(TALKER_WEIGHTS_FILE),
            &expected_talker(&config),
        )?;
        let tokenizer = index_file(
            &directory.join(TOKENIZER_WEIGHTS_FILE),
            &expected_tokenizer(&config),
        )?;

        Ok(Self {
            config,
            talker,
            tokenizer,
        })
    }

    /// The configuration record this checkpoint was loaded with.
    #[must_use]
    pub fn config(&self) -> &Qwen3TtsConfig {
        &self.config
    }

    /// The talker's header.
    #[must_use]
    pub fn talker(&self) -> &HeaderIndex {
        &self.talker
    }

    /// The tokenizer's header.
    #[must_use]
    pub fn tokenizer(&self) -> &HeaderIndex {
        &self.tokenizer
    }

    /// The inventory the record derives for each weights file: every tensor
    /// the loader expects, with the module, dtype and shape it derives.
    ///
    /// The inventory is the rule set the header validation applies, in the
    /// order the derivation produces it; a caller that builds or inspects a
    /// header reads it here rather than restating the derivation.
    #[must_use]
    pub fn inventory(config: &Qwen3TtsConfig) -> (Vec<DerivedTensor>, Vec<DerivedTensor>) {
        let convert = |expected: Vec<Expected>| {
            expected
                .into_iter()
                .map(|expected| DerivedTensor {
                    name: expected.name,
                    module: expected.module,
                    dtype: expected.dtype,
                    shape: expected.shape,
                    identity: expected.identity,
                })
                .collect()
        };
        (
            convert(expected_talker(config)),
            convert(expected_tokenizer(config)),
        )
    }
}

/// One tensor of the inventory a record derives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerivedTensor {
    /// The tensor's name in the weights file.
    pub name: String,
    /// The module the inventory places the tensor in.
    pub module: TensorModule,
    /// The dtype the file's inventory fixes.
    pub dtype: Dtype,
    /// The shape the record derives.
    pub shape: Vec<usize>,
    /// Whether the tensor is an initialization-only constant, whose leading
    /// unit axes a σ-slice collapses.
    pub identity: bool,
}

/// One tensor the record's derivation expects to find in a header.
#[derive(Clone, Debug)]
struct Expected {
    name: String,
    module: TensorModule,
    dtype: Dtype,
    shape: Vec<usize>,
    /// Whether the tensor is an initialization-only constant, whose leading
    /// unit axes collapse.
    identity: bool,
}

impl Expected {
    fn new(name: impl Into<String>, module: TensorModule, dtype: Dtype, shape: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            module,
            dtype,
            shape,
            identity: false,
        }
    }

    /// The same entry, marked as an initialization-only constant.
    fn identity(mut self) -> Self {
        self.identity = true;
        self
    }
}

/// Read one weights file's header and check it against the derived index.
fn index_file(path: &Path, expected: &[Expected]) -> Result<HeaderIndex, Qwen3TtsError> {
    let entries = read_header(path)?;
    let derived: BTreeMap<&str, &Expected> = expected
        .iter()
        .map(|expected| (expected.name.as_str(), expected))
        .collect();

    let mut modules = BTreeMap::new();
    for (name, entry) in &entries {
        if TensorModule::of(name).is_none() {
            return Err(Qwen3TtsError::UnplacedTensor {
                file: path.to_path_buf(),
                name: name.clone(),
            });
        }
        let expected = derived
            .get(name.as_str())
            .ok_or_else(|| Qwen3TtsError::UnknownTensor {
                file: path.to_path_buf(),
                name: name.clone(),
            })?;

        if entry.dtype != expected.dtype {
            return Err(Qwen3TtsError::DtypeMismatch {
                file: path.to_path_buf(),
                name: name.clone(),
                expected: expected.dtype,
                actual: entry.dtype,
            });
        }
        if !shape_matches(&expected.shape, &entry.shape, expected.identity) {
            return Err(Qwen3TtsError::ShapeMismatch {
                file: path.to_path_buf(),
                name: name.clone(),
                expected: expected.shape.clone(),
                actual: entry.shape.clone(),
            });
        }

        modules.insert(name.clone(), expected.module);
    }

    for expected in expected {
        if !entries.contains_key(&expected.name) {
            return Err(Qwen3TtsError::MissingTensor {
                file: path.to_path_buf(),
                name: expected.name.clone(),
            });
        }
    }

    Ok(HeaderIndex {
        path: path.to_path_buf(),
        entries,
        modules,
    })
}

/// Whether a header shape satisfies a derived shape.
///
/// An exact match always does. An initialization-only constant is also
/// satisfied by any view whose unit axes collapse onto the expected shape,
/// which is how a rank-3 constant like `[1, 1, channels]` reads as
/// `[channels]`.
fn shape_matches(expected: &[usize], actual: &[usize], identity: bool) -> bool {
    if expected == actual {
        return true;
    }
    identity && collapse_unit_axes(expected) == collapse_unit_axes(actual)
}

/// The shape with every axis of extent one removed.
fn collapse_unit_axes(shape: &[usize]) -> Vec<usize> {
    shape
        .iter()
        .copied()
        .filter(|&extent| extent != 1)
        .collect()
}

/// The tensor entry as the header states it.
#[derive(Deserialize)]
struct RawEntry {
    dtype: Dtype,
    shape: Vec<usize>,
}

/// Read a safetensors header: the little-endian length of the JSON header,
/// then the header itself. No tensor byte is read.
fn read_header(path: &Path) -> Result<BTreeMap<String, TensorEntry>, Qwen3TtsError> {
    let mut file = File::open(path).map_err(|error| Qwen3TtsError::MissingFile {
        file: path.to_path_buf(),
        message: error.to_string(),
    })?;

    let mut length = [0_u8; 8];
    file.read_exact(&mut length)
        .map_err(|error| Qwen3TtsError::UnreadableHeader {
            file: path.to_path_buf(),
            message: error.to_string(),
        })?;

    let header_bytes = u64::from_le_bytes(length);
    if header_bytes == 0 || header_bytes > MAX_HEADER_BYTES {
        return Err(Qwen3TtsError::UnreadableHeader {
            file: path.to_path_buf(),
            message: format!("the header length {header_bytes} is not a plausible header"),
        });
    }

    let mut header = vec![0_u8; header_bytes as usize];
    file.read_exact(&mut header)
        .map_err(|error| Qwen3TtsError::UnreadableHeader {
            file: path.to_path_buf(),
            message: error.to_string(),
        })?;

    let text = std::str::from_utf8(&header).map_err(|error| Qwen3TtsError::UnreadableHeader {
        file: path.to_path_buf(),
        message: error.to_string(),
    })?;

    let raw: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(text).map_err(|error| Qwen3TtsError::UnreadableHeader {
            file: path.to_path_buf(),
            message: error.to_string(),
        })?;

    let mut entries = BTreeMap::new();
    for (name, value) in raw {
        if name == METADATA_KEY {
            continue;
        }
        let entry: RawEntry =
            serde_json::from_value(value).map_err(|error| Qwen3TtsError::UnreadableHeader {
                file: path.to_path_buf(),
                message: format!("the entry {name} is not a tensor entry: {error}"),
            })?;
        entries.insert(
            name,
            TensorEntry {
                dtype: entry.dtype,
                shape: entry.shape,
            },
        );
    }

    if entries.is_empty() {
        return Err(Qwen3TtsError::UnreadableHeader {
            file: path.to_path_buf(),
            message: "the header declares no tensor".to_owned(),
        });
    }

    Ok(entries)
}

/// The talker's tensors: the transformer, the codec head, the code
/// predictor and the text projection, all bf16.
fn expected_talker(config: &Qwen3TtsConfig) -> Vec<Expected> {
    let talker = &config.checkpoint.talker;
    let predictor = &talker.predictor;

    let hidden = talker.hidden_size;
    let intermediate = talker.intermediate_size;
    let layers = talker.num_hidden_layers;
    let heads = talker.num_attention_heads;
    let kv_heads = talker.num_key_value_heads;
    let head_dim = talker.head_dim;
    let vocab = talker.vocab_size;
    let text_vocab = talker.text_vocab_size;
    let text_hidden = talker.text_hidden_size;

    let predictor_hidden = predictor.hidden_size;
    let predictor_intermediate = predictor.intermediate_size;
    let predictor_layers = predictor.num_hidden_layers;
    let predictor_heads = predictor.num_attention_heads;
    let predictor_kv_heads = predictor.num_key_value_heads;
    let predictor_head_dim = predictor.head_dim;
    let predictor_vocab = talker.predictor_vocab_size;
    let code_groups = talker.num_code_groups.saturating_sub(1);

    let mut out = Vec::new();
    let model = TensorModule::TalkerModel;
    let bf16 = Dtype::BF16;

    out.push(Expected::new(
        "talker.model.norm.weight",
        model,
        bf16,
        vec![hidden],
    ));
    out.push(Expected::new(
        "talker.model.text_embedding.weight",
        model,
        bf16,
        vec![text_vocab, text_hidden],
    ));
    out.push(Expected::new(
        "talker.model.codec_embedding.weight",
        model,
        bf16,
        vec![vocab, hidden],
    ));

    for layer in 0..layers {
        let prefix = format!("talker.model.layers.{layer}");
        out.push(Expected::new(
            format!("{prefix}.input_layernorm.weight"),
            model,
            bf16,
            vec![hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.post_attention_layernorm.weight"),
            model,
            bf16,
            vec![hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.q_proj.weight"),
            model,
            bf16,
            vec![heads * head_dim, hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.k_proj.weight"),
            model,
            bf16,
            vec![kv_heads * head_dim, hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.v_proj.weight"),
            model,
            bf16,
            vec![kv_heads * head_dim, hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.o_proj.weight"),
            model,
            bf16,
            vec![hidden, heads * head_dim],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.q_norm.weight"),
            model,
            bf16,
            vec![head_dim],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.k_norm.weight"),
            model,
            bf16,
            vec![head_dim],
        ));
        out.push(Expected::new(
            format!("{prefix}.mlp.gate_proj.weight"),
            model,
            bf16,
            vec![intermediate, hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.mlp.up_proj.weight"),
            model,
            bf16,
            vec![intermediate, hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.mlp.down_proj.weight"),
            model,
            bf16,
            vec![hidden, intermediate],
        ));
    }

    out.push(Expected::new(
        "talker.codec_head.weight",
        TensorModule::TalkerCodecHead,
        bf16,
        vec![vocab, hidden],
    ));

    let predictor_module = TensorModule::TalkerCodePredictor;
    for group in 0..code_groups {
        out.push(Expected::new(
            format!("talker.code_predictor.lm_head.{group}.weight"),
            predictor_module,
            bf16,
            vec![predictor_vocab, predictor_hidden],
        ));
        out.push(Expected::new(
            format!("talker.code_predictor.model.codec_embedding.{group}.weight"),
            predictor_module,
            bf16,
            vec![predictor_vocab, predictor_hidden],
        ));
    }
    out.push(Expected::new(
        "talker.code_predictor.model.norm.weight",
        predictor_module,
        bf16,
        vec![predictor_hidden],
    ));

    for layer in 0..predictor_layers {
        let prefix = format!("talker.code_predictor.model.layers.{layer}");
        out.push(Expected::new(
            format!("{prefix}.input_layernorm.weight"),
            predictor_module,
            bf16,
            vec![predictor_hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.post_attention_layernorm.weight"),
            predictor_module,
            bf16,
            vec![predictor_hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.q_proj.weight"),
            predictor_module,
            bf16,
            vec![predictor_heads * predictor_head_dim, predictor_hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.k_proj.weight"),
            predictor_module,
            bf16,
            vec![predictor_kv_heads * predictor_head_dim, predictor_hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.v_proj.weight"),
            predictor_module,
            bf16,
            vec![predictor_kv_heads * predictor_head_dim, predictor_hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.o_proj.weight"),
            predictor_module,
            bf16,
            vec![predictor_hidden, predictor_heads * predictor_head_dim],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.q_norm.weight"),
            predictor_module,
            bf16,
            vec![predictor_head_dim],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.k_norm.weight"),
            predictor_module,
            bf16,
            vec![predictor_head_dim],
        ));
        out.push(Expected::new(
            format!("{prefix}.mlp.gate_proj.weight"),
            predictor_module,
            bf16,
            vec![predictor_intermediate, predictor_hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.mlp.up_proj.weight"),
            predictor_module,
            bf16,
            vec![predictor_intermediate, predictor_hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.mlp.down_proj.weight"),
            predictor_module,
            bf16,
            vec![predictor_hidden, predictor_intermediate],
        ));
    }

    let projection = TensorModule::TalkerTextProjection;
    out.push(Expected::new(
        "talker.text_projection.linear_fc1.weight",
        projection,
        bf16,
        vec![text_hidden, text_hidden],
    ));
    out.push(Expected::new(
        "talker.text_projection.linear_fc1.bias",
        projection,
        bf16,
        vec![text_hidden],
    ));
    out.push(Expected::new(
        "talker.text_projection.linear_fc2.weight",
        projection,
        bf16,
        vec![hidden, text_hidden],
    ));
    out.push(Expected::new(
        "talker.text_projection.linear_fc2.bias",
        projection,
        bf16,
        vec![hidden],
    ));

    out
}

/// The tokenizer's tensors: the decoder the synthesis reads and the encoder
/// it carries, all f32.
fn expected_tokenizer(config: &Qwen3TtsConfig) -> Vec<Expected> {
    let tokenizer = &config.checkpoint.speech_tokenizer;
    let mut out = Vec::new();
    expected_decoder(&tokenizer.decoder, &mut out);
    expected_encoder(&tokenizer.encoder, &mut out);
    out
}

/// The tokenizer decoder's tensors, which the synthesis pipeline reads.
fn expected_decoder(decoder: &crate::config::VocoderFields, out: &mut Vec<Expected>) {
    let module = TensorModule::DecoderPreConv;
    let f32_dtype = Dtype::F32;

    let decoder_dim = decoder.decoder_dim;
    let hidden = decoder.hidden_size;
    let latent = decoder.latent_dim;
    let heads = decoder.num_attention_heads;
    let head_dim = decoder.head_dim;
    let attn_dim = heads * head_dim;
    let intermediate = decoder.intermediate_size;
    let layers = decoder.num_hidden_layers;
    let quantizers = decoder.num_quantizers;
    let codebook_dim = decoder.codebook_dim;
    let vq_hidden = decoder.vq_hidden_dim;
    let codebook_size = decoder.codebook_size;

    out.push(Expected::new(
        "decoder.pre_conv.conv.weight",
        module,
        f32_dtype,
        vec![latent, hidden, 3],
    ));
    out.push(Expected::new(
        "decoder.pre_conv.conv.bias",
        module,
        f32_dtype,
        vec![latent],
    ));

    let pre_transformer = TensorModule::DecoderPreTransformer;
    out.push(Expected::new(
        "decoder.pre_transformer.input_proj.weight",
        pre_transformer,
        f32_dtype,
        vec![hidden, latent],
    ));
    out.push(Expected::new(
        "decoder.pre_transformer.input_proj.bias",
        pre_transformer,
        f32_dtype,
        vec![hidden],
    ));
    out.push(Expected::new(
        "decoder.pre_transformer.norm.weight",
        pre_transformer,
        f32_dtype,
        vec![hidden],
    ));
    out.push(Expected::new(
        "decoder.pre_transformer.output_proj.weight",
        pre_transformer,
        f32_dtype,
        vec![latent, hidden],
    ));
    out.push(Expected::new(
        "decoder.pre_transformer.output_proj.bias",
        pre_transformer,
        f32_dtype,
        vec![latent],
    ));

    for layer in 0..layers {
        let prefix = format!("decoder.pre_transformer.layers.{layer}");
        out.push(Expected::new(
            format!("{prefix}.input_layernorm.weight"),
            pre_transformer,
            f32_dtype,
            vec![hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.post_attention_layernorm.weight"),
            pre_transformer,
            f32_dtype,
            vec![hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.mlp.gate_proj.weight"),
            pre_transformer,
            f32_dtype,
            vec![intermediate, hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.mlp.up_proj.weight"),
            pre_transformer,
            f32_dtype,
            vec![intermediate, hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.mlp.down_proj.weight"),
            pre_transformer,
            f32_dtype,
            vec![hidden, intermediate],
        ));
        out.push(
            Expected::new(
                format!("{prefix}.mlp_layer_scale.scale"),
                pre_transformer,
                f32_dtype,
                vec![hidden],
            )
            .identity(),
        );
        out.push(Expected::new(
            format!("{prefix}.self_attn.q_proj.weight"),
            pre_transformer,
            f32_dtype,
            vec![attn_dim, hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.k_proj.weight"),
            pre_transformer,
            f32_dtype,
            vec![attn_dim, hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.v_proj.weight"),
            pre_transformer,
            f32_dtype,
            vec![attn_dim, hidden],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.o_proj.weight"),
            pre_transformer,
            f32_dtype,
            vec![hidden, attn_dim],
        ));
        out.push(
            Expected::new(
                format!("{prefix}.self_attn_layer_scale.scale"),
                pre_transformer,
                f32_dtype,
                vec![hidden],
            )
            .identity(),
        );
    }

    let block = TensorModule::DecoderBlock;
    let ratios = decoder.upsampling_ratios.as_slice();
    let rates = decoder.upsample_rates.as_slice();

    out.push(Expected::new(
        "decoder.0.conv.weight",
        block,
        f32_dtype,
        vec![decoder_dim, latent, DECODER_KERNEL_SIZE],
    ));
    out.push(Expected::new(
        "decoder.0.conv.bias",
        block,
        f32_dtype,
        vec![decoder_dim],
    ));

    for (index, rate) in rates.iter().enumerate().take(4) {
        let stage = index + 1;
        let channels_in = decoder_dim >> index;
        let channels = decoder_dim >> stage;
        let ratio = ratios
            .get(index)
            .or_else(|| ratios.last())
            .copied()
            .unwrap_or(1);

        out.push(
            Expected::new(
                format!("decoder.{stage}.block.0.alpha"),
                block,
                f32_dtype,
                vec![channels_in],
            )
            .identity(),
        );
        out.push(
            Expected::new(
                format!("decoder.{stage}.block.0.beta"),
                block,
                f32_dtype,
                vec![channels_in],
            )
            .identity(),
        );
        out.push(Expected::new(
            format!("decoder.{stage}.block.1.conv.weight"),
            block,
            f32_dtype,
            vec![channels_in, channels, rate * ratio],
        ));
        out.push(Expected::new(
            format!("decoder.{stage}.block.1.conv.bias"),
            block,
            f32_dtype,
            vec![channels],
        ));

        for stage_block in 2..=4 {
            let prefix = format!("decoder.{stage}.block.{stage_block}");
            out.push(
                Expected::new(
                    format!("{prefix}.act1.alpha"),
                    block,
                    f32_dtype,
                    vec![channels],
                )
                .identity(),
            );
            out.push(
                Expected::new(
                    format!("{prefix}.act1.beta"),
                    block,
                    f32_dtype,
                    vec![channels],
                )
                .identity(),
            );
            out.push(
                Expected::new(
                    format!("{prefix}.act2.alpha"),
                    block,
                    f32_dtype,
                    vec![channels],
                )
                .identity(),
            );
            out.push(
                Expected::new(
                    format!("{prefix}.act2.beta"),
                    block,
                    f32_dtype,
                    vec![channels],
                )
                .identity(),
            );
            out.push(Expected::new(
                format!("{prefix}.conv1.conv.weight"),
                block,
                f32_dtype,
                vec![channels, channels, DECODER_KERNEL_SIZE],
            ));
            out.push(Expected::new(
                format!("{prefix}.conv1.conv.bias"),
                block,
                f32_dtype,
                vec![channels],
            ));
            out.push(Expected::new(
                format!("{prefix}.conv2.conv.weight"),
                block,
                f32_dtype,
                vec![channels, channels, 1],
            ));
            out.push(Expected::new(
                format!("{prefix}.conv2.conv.bias"),
                block,
                f32_dtype,
                vec![channels],
            ));
        }
    }

    let narrow = decoder_dim >> 4;
    out.push(Expected::new("decoder.5.alpha", block, f32_dtype, vec![narrow]).identity());
    out.push(Expected::new("decoder.5.beta", block, f32_dtype, vec![narrow]).identity());
    out.push(Expected::new(
        "decoder.6.conv.weight",
        block,
        f32_dtype,
        vec![1, narrow, DECODER_KERNEL_SIZE],
    ));
    out.push(Expected::new(
        "decoder.6.conv.bias",
        block,
        f32_dtype,
        vec![1],
    ));

    let quantizer = TensorModule::DecoderQuantizer;
    out.push(Expected::new(
        "decoder.quantizer.rvq_first.input_proj.weight",
        quantizer,
        f32_dtype,
        vec![codebook_dim, vq_hidden, 1],
    ));
    out.push(Expected::new(
        "decoder.quantizer.rvq_first.output_proj.weight",
        quantizer,
        f32_dtype,
        vec![vq_hidden, codebook_dim, 1],
    ));
    out.push(
        Expected::new(
            "decoder.quantizer.rvq_first._codebook.cluster_usage",
            quantizer,
            f32_dtype,
            vec![codebook_size],
        )
        .identity(),
    );
    out.push(Expected::new(
        "decoder.quantizer.rvq_first._codebook.embedding_sum",
        quantizer,
        f32_dtype,
        vec![codebook_size, codebook_dim],
    ));
    out.push(Expected::new(
        "decoder.quantizer.rvq_rest.input_proj.weight",
        quantizer,
        f32_dtype,
        vec![codebook_dim, vq_hidden, 1],
    ));
    out.push(Expected::new(
        "decoder.quantizer.rvq_rest.output_proj.weight",
        quantizer,
        f32_dtype,
        vec![vq_hidden, codebook_dim, 1],
    ));
    for rest in 0..quantizers.saturating_sub(1) {
        out.push(
            Expected::new(
                format!("decoder.quantizer.rvq_rest.vq.layers.{rest}._codebook.cluster_usage"),
                quantizer,
                f32_dtype,
                vec![codebook_size],
            )
            .identity(),
        );
        out.push(Expected::new(
            format!("decoder.quantizer.rvq_rest.vq.layers.{rest}._codebook.embedding_sum"),
            quantizer,
            f32_dtype,
            vec![codebook_size, codebook_dim],
        ));
    }

    let upsample = TensorModule::DecoderUpsample;
    for stage in 0..2 {
        let prefix = format!("decoder.upsample.{stage}");
        out.push(Expected::new(
            format!("{prefix}.0.conv.weight"),
            upsample,
            f32_dtype,
            vec![latent, latent, 2],
        ));
        out.push(Expected::new(
            format!("{prefix}.0.conv.bias"),
            upsample,
            f32_dtype,
            vec![latent],
        ));
        out.push(Expected::new(
            format!("{prefix}.1.dwconv.conv.weight"),
            upsample,
            f32_dtype,
            vec![latent, 1, DECODER_KERNEL_SIZE],
        ));
        out.push(Expected::new(
            format!("{prefix}.1.dwconv.conv.bias"),
            upsample,
            f32_dtype,
            vec![latent],
        ));
        out.push(
            Expected::new(
                format!("{prefix}.1.gamma"),
                upsample,
                f32_dtype,
                vec![latent],
            )
            .identity(),
        );
        out.push(Expected::new(
            format!("{prefix}.1.norm.weight"),
            upsample,
            f32_dtype,
            vec![latent],
        ));
        out.push(Expected::new(
            format!("{prefix}.1.norm.bias"),
            upsample,
            f32_dtype,
            vec![latent],
        ));
        out.push(Expected::new(
            format!("{prefix}.1.pwconv1.weight"),
            upsample,
            f32_dtype,
            vec![latent * 4, latent],
        ));
        out.push(Expected::new(
            format!("{prefix}.1.pwconv1.bias"),
            upsample,
            f32_dtype,
            vec![latent * 4],
        ));
        out.push(Expected::new(
            format!("{prefix}.1.pwconv2.weight"),
            upsample,
            f32_dtype,
            vec![latent, latent * 4],
        ));
        out.push(Expected::new(
            format!("{prefix}.1.pwconv2.bias"),
            upsample,
            f32_dtype,
            vec![latent],
        ));
    }
}

/// The tokenizer encoder's tensors, which the checkpoint carries for the
/// encoders that share the tokenizer.
fn expected_encoder(encoder: &crate::config::EncoderFields, out: &mut Vec<Expected>) {
    let f32_dtype = Dtype::F32;

    // The channel rungs: `N_i = num_filters · 2^i`, one rung per stage plus
    // the rung the downsampling convolution ends on.
    let rung = |index: usize| encoder.num_filters * (1 << index);
    let rungs: Vec<usize> = (0..=STRIDE_KERNEL_SIZES.len()).map(rung).collect();
    let stride_in = |stage: usize| {
        if stage == 0 {
            1
        } else {
            rungs[stage - 1]
        }
    };

    let downsample = TensorModule::EncoderDownsample;
    out.push(Expected::new(
        "encoder.downsample.conv.weight",
        downsample,
        f32_dtype,
        vec![rungs[3], rungs[3], ENCODER_DOWNSAMPLE_KERNEL_SIZE],
    ));

    let layers = TensorModule::EncoderLayers;
    for (stage, kernel) in STRIDE_KERNEL_SIZES.iter().enumerate() {
        let index = stage * 3;
        out.push(Expected::new(
            format!("encoder.encoder.layers.{index}.conv.weight"),
            layers,
            f32_dtype,
            vec![rungs[stage], stride_in(stage), *kernel],
        ));
        out.push(Expected::new(
            format!("encoder.encoder.layers.{index}.conv.bias"),
            layers,
            f32_dtype,
            vec![rungs[stage]],
        ));
    }
    out.push(Expected::new(
        "encoder.encoder.layers.14.conv.weight",
        layers,
        f32_dtype,
        vec![rungs[3], rungs[4], encoder.last_kernel_size],
    ));
    out.push(Expected::new(
        "encoder.encoder.layers.14.conv.bias",
        layers,
        f32_dtype,
        vec![rungs[3]],
    ));

    for (residual, stage) in (0..4).enumerate() {
        let index = residual * 3 + 1;
        let channels = rungs[stage];
        out.push(Expected::new(
            format!("encoder.encoder.layers.{index}.block.1.conv.weight"),
            layers,
            f32_dtype,
            vec![channels / 2, channels, encoder.residual_kernel_size],
        ));
        out.push(Expected::new(
            format!("encoder.encoder.layers.{index}.block.1.conv.bias"),
            layers,
            f32_dtype,
            vec![channels / 2],
        ));
        out.push(Expected::new(
            format!("encoder.encoder.layers.{index}.block.3.conv.weight"),
            layers,
            f32_dtype,
            vec![channels, channels / 2, 1],
        ));
        out.push(Expected::new(
            format!("encoder.encoder.layers.{index}.block.3.conv.bias"),
            layers,
            f32_dtype,
            vec![channels],
        ));
    }

    let transformer = TensorModule::EncoderTransformer;
    for layer in 0..encoder.num_hidden_layers {
        let prefix = format!("encoder.encoder_transformer.layers.{layer}");
        out.push(Expected::new(
            format!("{prefix}.input_layernorm.weight"),
            transformer,
            f32_dtype,
            vec![encoder.hidden_size],
        ));
        out.push(Expected::new(
            format!("{prefix}.input_layernorm.bias"),
            transformer,
            f32_dtype,
            vec![encoder.hidden_size],
        ));
        out.push(Expected::new(
            format!("{prefix}.post_attention_layernorm.weight"),
            transformer,
            f32_dtype,
            vec![encoder.hidden_size],
        ));
        out.push(Expected::new(
            format!("{prefix}.post_attention_layernorm.bias"),
            transformer,
            f32_dtype,
            vec![encoder.hidden_size],
        ));
        out.push(Expected::new(
            format!("{prefix}.mlp.fc1.weight"),
            transformer,
            f32_dtype,
            vec![encoder.intermediate_size, encoder.hidden_size],
        ));
        out.push(Expected::new(
            format!("{prefix}.mlp.fc2.weight"),
            transformer,
            f32_dtype,
            vec![encoder.hidden_size, encoder.intermediate_size],
        ));
        out.push(
            Expected::new(
                format!("{prefix}.mlp_layer_scale.scale"),
                transformer,
                f32_dtype,
                vec![encoder.hidden_size],
            )
            .identity(),
        );
        out.push(Expected::new(
            format!("{prefix}.self_attn.q_proj.weight"),
            transformer,
            f32_dtype,
            vec![encoder.hidden_size, encoder.hidden_size],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.k_proj.weight"),
            transformer,
            f32_dtype,
            vec![encoder.hidden_size, encoder.hidden_size],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.v_proj.weight"),
            transformer,
            f32_dtype,
            vec![encoder.hidden_size, encoder.hidden_size],
        ));
        out.push(Expected::new(
            format!("{prefix}.self_attn.o_proj.weight"),
            transformer,
            f32_dtype,
            vec![encoder.hidden_size, encoder.hidden_size],
        ));
        out.push(
            Expected::new(
                format!("{prefix}.self_attn_layer_scale.scale"),
                transformer,
                f32_dtype,
                vec![encoder.hidden_size],
            )
            .identity(),
        );
    }

    let acoustic = TensorModule::EncoderAcousticQuantizer;
    let semantic = TensorModule::EncoderSemanticQuantizer;
    let projections: [(&str, TensorModule); 2] = [
        (
            "encoder.quantizer.acoustic_residual_vector_quantizer",
            acoustic,
        ),
        (
            "encoder.quantizer.semantic_residual_vector_quantizer",
            semantic,
        ),
    ];
    for (prefix, module) in projections {
        out.push(Expected::new(
            format!("{prefix}.input_proj.weight"),
            module,
            f32_dtype,
            vec![encoder.codebook_dim, encoder.hidden_size, 1],
        ));
        out.push(Expected::new(
            format!("{prefix}.output_proj.weight"),
            module,
            f32_dtype,
            vec![encoder.hidden_size, encoder.codebook_dim, 1],
        ));
    }

    for layer in 0..encoder.num_quantizers.saturating_sub(1) {
        out.push(
            Expected::new(
                format!(
                    "encoder.quantizer.acoustic_residual_vector_quantizer.layers.{layer}.codebook.cluster_usage"
                ),
                acoustic,
                f32_dtype,
                vec![encoder.codebook_size],
            )
            .identity(),
        );
        out.push(Expected::new(
            format!(
                "encoder.quantizer.acoustic_residual_vector_quantizer.layers.{layer}.codebook.embed_sum"
            ),
            acoustic,
            f32_dtype,
            vec![encoder.codebook_size, encoder.codebook_dim],
        ));
        out.push(Expected::new(
            format!(
                "encoder.quantizer.acoustic_residual_vector_quantizer.layers.{layer}.codebook.initialized"
            ),
            acoustic,
            f32_dtype,
            vec![1],
        ));
    }

    out.push(
        Expected::new(
            "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.cluster_usage",
            semantic,
            f32_dtype,
            vec![encoder.codebook_size],
        )
        .identity(),
    );
    out.push(Expected::new(
        "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.embed_sum",
        semantic,
        f32_dtype,
        vec![encoder.codebook_size, encoder.codebook_dim],
    ));
    out.push(Expected::new(
        "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.initialized",
        semantic,
        f32_dtype,
        vec![1],
    ));
}
