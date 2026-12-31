//! The checkpoint's byte-level text tokenizer.
//!
//! The text track's tokens are the checkpoint's own byte-level BPE. The
//! vocabulary and the merge order live in `vocab.json` and `merges.txt`, and
//! `tokenizer_config.json` carries the special tokens. The Qwen checkpoints ship
//! no `tokenizer.json`, so the tokenizer is built from those files directly,
//! with the pre-tokenization the Qwen2 tokenizer applies.
//!
//! A prompt is the assistant template: the assistant marker, the text, the end
//! marker and the trailing assistant marker, tokenized as one byte-level BPE
//! sequence. The speaker and the language are named, not tokenized: the record's
//! tables hold their ids.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

use crate::config::Qwen3TtsConfig;
use crate::error::{json_error, Qwen3TtsError};

/// The vocabulary the checkpoint ships.
pub const VOCAB_FILE: &str = "vocab.json";
/// The merge order the checkpoint ships.
pub const MERGES_FILE: &str = "merges.txt";
/// The special tokens the checkpoint ships.
pub const TOKENIZER_CONFIG_FILE: &str = "tokenizer_config.json";

/// The pre-tokenization the Qwen2 byte-level BPE applies: the Qwen2 split
/// followed by the byte-level alphabet, with no prefix space.
const PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The assistant marker that opens the prompt.
const ASSISTANT_START: &str = "<|im_start|>assistant\n";
/// The end marker and the trailing assistant marker that close the prompt.
const ASSISTANT_END: &str = "<|im_end|>\n<|im_start|>assistant\n";

/// A composed text prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tokens {
    /// The text track's ids: the assistant prefix, the text, the end marker and
    /// the trailing assistant prefix.
    pub text: Vec<u32>,
    /// The id the record's speaker table holds for the named preset.
    pub speaker_id: u32,
    /// The id the record's codec language table holds for the named language,
    /// or `None` for `auto`, where the language slot is left open.
    pub language_id: Option<u32>,
}

/// The checkpoint's byte-level text tokenizer and the record's id tables.
pub struct Qwen3TtsTextTokenizer {
    tokenizer: Tokenizer,
    position_limit: usize,
    /// The UTF-8 byte length of the longest token in the vocabulary, special
    /// tokens included: the most bytes one token can cover.
    longest_token_bytes: usize,
    speaker_ids: BTreeMap<String, usize>,
    language_ids: BTreeMap<String, usize>,
}

impl std::fmt::Debug for Qwen3TtsTextTokenizer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Qwen3TtsTextTokenizer")
            .field("vocabulary", &self.tokenizer.get_vocab_size(true))
            .field("position_limit", &self.position_limit)
            .field("longest_token_bytes", &self.longest_token_bytes)
            .field("speakers", &self.speaker_ids.len())
            .field("languages", &self.language_ids.len())
            .finish()
    }
}

/// The parts of `tokenizer_config.json` the tokenizer reads.
#[derive(Debug, Deserialize)]
struct TokenizerDocument {
    added_tokens_decoder: BTreeMap<String, AddedTokenDocument>,
}

/// One special token, keyed by its id in the configuration.
#[derive(Debug, Deserialize)]
struct AddedTokenDocument {
    content: String,
    #[serde(default)]
    special: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    single_word: bool,
}

impl Qwen3TtsTextTokenizer {
    /// Reads a checkpoint directory: the record's tables and position limit,
    /// then the vocabulary, the merge order and the special tokens.
    pub fn from_pretrained(directory: impl AsRef<Path>) -> Result<Self, Qwen3TtsError> {
        let directory = directory.as_ref();
        let record = Qwen3TtsConfig::from_checkpoint_dir(directory)?;

        let vocab = directory.join(VOCAB_FILE);
        let merges = directory.join(MERGES_FILE);
        present(&vocab, VOCAB_FILE)?;
        present(&merges, MERGES_FILE)?;
        let document: TokenizerDocument = serde_json::from_str(&read_file(
            directory.join(TOKENIZER_CONFIG_FILE),
            TOKENIZER_CONFIG_FILE,
        )?)
        .map_err(|error| json_error(TOKENIZER_CONFIG_FILE, error))?;

        let model = BPE::from_file(&vocab.to_string_lossy(), &merges.to_string_lossy())
            .build()
            .map_err(build_error)?;
        let mut tokenizer = Tokenizer::new(model);
        let split = Split::new(
            SplitPattern::Regex(PRETOKENIZE_REGEX.to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(build_error)?;
        tokenizer
            .with_normalizer(Some(NFC))
            .with_pre_tokenizer(Some(Sequence::new(vec![
                split.into(),
                ByteLevel::default()
                    .add_prefix_space(false)
                    .use_regex(false)
                    .into(),
            ])))
            .with_decoder(Some(ByteLevelDecoder::default()))
            .with_truncation(None)
            .map_err(build_error)?;

        let mut specials: Vec<(usize, AddedToken)> =
            Vec::with_capacity(document.added_tokens_decoder.len());
        for (key, token) in &document.added_tokens_decoder {
            let id = key
                .parse::<usize>()
                .map_err(|_| Qwen3TtsError::TokenizerBuild {
                    message: format!(
                        "{TOKENIZER_CONFIG_FILE} lists token id {key}, which is not a number"
                    ),
                })?;
            specials.push((
                id,
                AddedToken::from(token.content.clone(), token.special)
                    .lstrip(token.lstrip)
                    .rstrip(token.rstrip)
                    .normalized(token.normalized)
                    .single_word(token.single_word),
            ));
        }
        specials.sort_by_key(|(id, _)| *id);
        tokenizer.add_special_tokens(
            &specials
                .into_iter()
                .map(|(_, token)| token)
                .collect::<Vec<_>>(),
        );

        let talker = &record.checkpoint.talker;
        let vocabulary = tokenizer.get_vocab(true);
        let named = [
            ("assistant", talker.token_ids.assistant),
            ("<|im_start|>", talker.token_ids.im_start),
            ("<|im_end|>", talker.token_ids.im_end),
            ("<tts_pad>", talker.token_ids.tts_pad),
            ("<tts_text_bos>", talker.token_ids.tts_bos),
            ("<tts_text_eod>", talker.token_ids.tts_eos),
        ];
        for (token, id) in named {
            let known = vocabulary.get(token).copied();
            if known.map(|known| known as usize) != Some(id) {
                return Err(Qwen3TtsError::TokenizerVocabularyMismatch {
                    token: token.to_string(),
                    record: id,
                    tokenizer: known,
                });
            }
        }

        let longest_token_bytes = vocabulary
            .into_keys()
            .map(|token| token.len())
            .max()
            .unwrap_or(0);

        Ok(Self {
            tokenizer,
            position_limit: talker.max_position_embeddings,
            longest_token_bytes,
            speaker_ids: talker.speaker_ids.clone(),
            language_ids: talker.language_ids.clone(),
        })
    }

    /// Composes the assistant prompt around `text` and tokenizes it, resolving
    /// the named speaker and language through the record's tables.
    ///
    /// `language` may be `auto`, which resolves to no language id: the
    /// language slot is left open. Text with nothing but whitespace, and text
    /// whose composed prompt cannot tokenize within the position limit, is
    /// refused before the tokenizer runs.
    pub fn tokenize(
        &self,
        text: &str,
        speaker: &str,
        language: &str,
    ) -> Result<Tokens, Qwen3TtsError> {
        if text.trim().is_empty() {
            return Err(Qwen3TtsError::EmptyText);
        }
        let prompt_bytes = ASSISTANT_START.len() + text.len() + ASSISTANT_END.len();
        if prompt_bytes > self.position_limit.saturating_mul(self.longest_token_bytes) {
            return Err(Qwen3TtsError::TextTooLongBytes {
                limit: self.position_limit,
                bytes: prompt_bytes,
            });
        }
        let speaker_id =
            *self
                .speaker_ids
                .get(speaker)
                .ok_or_else(|| Qwen3TtsError::UnknownSpeaker {
                    speaker: speaker.to_string(),
                })?;
        let language_id = match language {
            "auto" => None,
            _ => Some(*self.language_ids.get(language).ok_or_else(|| {
                Qwen3TtsError::UnknownLanguage {
                    language: language.to_string(),
                }
            })? as u32),
        };

        let prompt = format!("{ASSISTANT_START}{text}{ASSISTANT_END}");
        let ids = self
            .tokenizer
            .encode(prompt, false)
            .map_err(build_error)?
            .get_ids()
            .to_vec();

        if ids.len() > self.position_limit {
            return Err(Qwen3TtsError::TextTooLong {
                limit: self.position_limit,
                tokens: ids.len(),
            });
        }

        Ok(Tokens {
            text: ids,
            speaker_id: speaker_id as u32,
            language_id,
        })
    }
}

/// Proves a file the tokenizer reads is there, without reading it.
fn present(path: &Path, file: &'static str) -> Result<(), Qwen3TtsError> {
    match std::fs::metadata(path) {
        Ok(metadata) if metadata.is_file() => Ok(()),
        Ok(_) => Err(Qwen3TtsError::MissingFile {
            file: path.to_path_buf(),
            message: format!("{file}: not a file"),
        }),
        Err(error) => Err(Qwen3TtsError::MissingFile {
            file: path.to_path_buf(),
            message: format!("{file}: {error}"),
        }),
    }
}

fn read_file(path: PathBuf, file: &'static str) -> Result<String, Qwen3TtsError> {
    std::fs::read_to_string(&path).map_err(|error| Qwen3TtsError::MissingFile {
        file: path.clone(),
        message: format!("{file}: {error}"),
    })
}

fn build_error(error: impl std::fmt::Display) -> Qwen3TtsError {
    Qwen3TtsError::TokenizerBuild {
        message: error.to_string(),
    }
}
