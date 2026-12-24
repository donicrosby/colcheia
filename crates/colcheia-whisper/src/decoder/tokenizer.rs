//! Token-ID to text decoding for the committed Whisper tokenizer.

use std::collections::HashSet;
use std::sync::OnceLock;

use crate::config::WhisperModelConfig;

const TOKENIZER_JSON: &str = include_str!("../../tokenizer/tokenizer.json");
/// Token-ID to text decoder for the checkpoint's byte-level BPE vocabulary.
#[derive(Debug)]
pub struct WhisperTokenizer {
    id_to_token: Vec<Option<String>>,
    special_ids: HashSet<u32>,
}

impl WhisperTokenizer {
    /// Parse the committed tokenizer description.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let tokenizer: serde_json::Value =
            serde_json::from_str(json).map_err(|error| format!("parse tokenizer: {error}"))?;
        if tokenizer
            .pointer("/decoder/type")
            .and_then(serde_json::Value::as_str)
            != Some("ByteLevel")
        {
            return Err("tokenizer decoder is not ByteLevel".to_owned());
        }

        let mut entries: Vec<(u32, String)> = Vec::new();
        let vocab = tokenizer
            .pointer("/model/vocab")
            .and_then(serde_json::Value::as_object)
            .ok_or("tokenizer model has no vocabulary")?;
        for (token, value) in vocab {
            let raw_id = value
                .as_u64()
                .ok_or_else(|| format!("token {token:?} has a non-integer id"))?;
            let id = u32::try_from(raw_id).map_err(|_| "token id is outside u32 range")?;
            entries.push((id, token.clone()));
        }

        let mut special_ids = HashSet::new();
        let added_tokens = tokenizer
            .get("added_tokens")
            .and_then(serde_json::Value::as_array)
            .ok_or("tokenizer has no added-token list")?;
        for token in added_tokens {
            let raw_id = token
                .get("id")
                .and_then(serde_json::Value::as_u64)
                .ok_or("added token has no integer id")?;
            let id = u32::try_from(raw_id).map_err(|_| "added token id is outside u32 range")?;
            let content = token
                .get("content")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| format!("added token {id} has no string content"))?;
            entries.push((id, content.to_owned()));
            if token
                .get("special")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                special_ids.insert(id);
            }
        }

        // The vocabulary size is the number of id slots the file defines; the
        // ids must be contiguous from zero, so a gap is a malformed vocabulary.
        let size = entries
            .iter()
            .map(|(id, _)| *id as usize + 1)
            .max()
            .unwrap_or(0);
        let mut id_to_token = vec![None; size];
        for (id, token) in entries {
            let slot = &mut id_to_token[id as usize];
            if slot.replace(token).is_some() {
                return Err(format!("duplicate token id {id}"));
            }
        }

        if id_to_token.iter().any(Option::is_none) {
            return Err("tokenizer vocabulary has missing token ids".to_owned());
        }

        // Whisper's tokenizer defines the timestamp-token range as user-added tokens.
        for (id, token) in id_to_token.iter().enumerate() {
            if token.as_deref().is_some_and(is_timestamp_token) {
                special_ids.insert(id as u32);
            }
        }

        Ok(Self {
            id_to_token,
            special_ids,
        })
    }

    /// Build the committed tokenizer and cross-check its vocabulary size against the record.
    ///
    /// The vocabulary size is the number of id slots the committed
    /// `tokenizer.json` defines; the embedding table's row count is
    /// `config.vocab_size`, so one comparison covers both.
    ///
    /// # Errors
    ///
    /// Returns an error naming both sizes when the tokenizer's vocabulary size
    /// differs from `config.vocab_size`.
    pub fn from_config(config: &WhisperModelConfig) -> Result<Self, String> {
        let tokenizer = Self::from_json(TOKENIZER_JSON)?;
        let vocab_size = tokenizer.vocab_size();
        if vocab_size != config.vocab_size as usize {
            return Err(format!(
                "tokenizer vocabulary size {vocab_size} does not match config.vocab_size {}",
                config.vocab_size
            ));
        }
        Ok(tokenizer)
    }

    /// Borrow the process-wide committed tokenizer after checking the record's vocabulary size.
    ///
    /// # Errors
    ///
    /// Returns a parse error or an error naming both sizes when the tokenizer's vocabulary size
    /// differs from `config.vocab_size`.
    pub fn from_config_shared(config: &WhisperModelConfig) -> Result<&'static Self, String> {
        static TOKENIZER: OnceLock<Result<WhisperTokenizer, String>> = OnceLock::new();

        let tokenizer = TOKENIZER
            .get_or_init(|| Self::from_json(TOKENIZER_JSON))
            .as_ref()
            .map_err(Clone::clone)?;
        let vocab_size = tokenizer.vocab_size();
        if vocab_size != config.vocab_size as usize {
            return Err(format!(
                "tokenizer vocabulary size {vocab_size} does not match config.vocab_size {}",
                config.vocab_size
            ));
        }
        Ok(tokenizer)
    }

    /// The number of token ids the vocabulary defines.
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Decode IDs using the tokenizer's byte-level decoder and omit special tokens.
    ///
    /// Matches `WhisperTokenizer.decode(..., skip_special_tokens=True)` at the pin: special tokens
    /// are dropped, the remaining byte-level tokens are concatenated and decoded as UTF-8, and any
    /// timestamp marker is filtered from the text (`_filter_timestamp_ids`). No tokenization-space
    /// cleanup is applied — the reference's decode does not apply it.
    pub fn decode(&self, token_ids: &[u32]) -> Result<String, String> {
        let mut bytes = Vec::new();
        for &id in token_ids {
            if self.special_ids.contains(&id) {
                continue;
            }
            let token = self
                .id_to_token
                .get(id as usize)
                .and_then(Option::as_deref)
                .ok_or_else(|| format!("token id {id} is outside vocabulary"))?;
            bytes.extend(token.chars().map(byte_level_byte));
        }

        let text = String::from_utf8_lossy(&bytes).into_owned();
        Ok(remove_timestamps(&text))
    }
}

impl colcheia_executor::decode::TranscriptText<String> for WhisperTokenizer {
    fn decode_transcript(&self, tokens: &[u32]) -> Result<String, String> {
        self.decode(tokens)
    }
}

fn byte_level_byte(character: char) -> u8 {
    let code = character as u32;
    if let Some(byte) = BYTE_LEVEL_UNICODE.iter().position(|&mapped| mapped == code) {
        return byte as u8;
    }
    unreachable!("tokenizer JSON contains a character outside the ByteLevel alphabet")
}

const fn byte_level_alphabet() -> [u32; 256] {
    let mut alphabet = [0; 256];
    let mut byte = 0_usize;
    let mut extra = 0_u32;
    while byte < alphabet.len() {
        let value = byte as u8;
        let visible = (value >= b'!' && value <= b'~')
            || (value >= b'\xA1' && value <= b'\xAC')
            || value >= b'\xAE';
        if visible {
            alphabet[byte] = value as u32;
        } else {
            alphabet[byte] = 256 + extra;
            extra += 1;
        }
        byte += 1;
    }
    alphabet
}

const BYTE_LEVEL_UNICODE: [u32; 256] = byte_level_alphabet();

fn is_timestamp_token(token: &str) -> bool {
    let Some(body) = token
        .strip_prefix("<|")
        .and_then(|text| text.strip_suffix("|>"))
    else {
        return false;
    };
    let Some((seconds, centiseconds)) = body.split_once('.') else {
        return false;
    };
    !seconds.is_empty()
        && !centiseconds.is_empty()
        && seconds.bytes().all(|byte| byte.is_ascii_digit())
        && centiseconds.bytes().all(|byte| byte.is_ascii_digit())
}

fn remove_timestamps(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut remaining = text;
    while let Some(start) = remaining.find("<|") {
        output.push_str(&remaining[..start]);
        let after_prefix = &remaining[start + 2..];
        if let Some(end) = after_prefix.find("|>") {
            let candidate = &remaining[start..start + 2 + end + 2];
            if is_timestamp_token(candidate) {
                remaining = &after_prefix[end + 2..];
            } else {
                output.push_str(&remaining[start..start + 2]);
                remaining = after_prefix;
            }
        } else {
            output.push_str(&remaining[start..]);
            return output;
        }
    }
    output.push_str(remaining);
    output
}

/// Load the embedded checkpoint tokenizer.
pub fn whisper_tokenizer() -> Result<WhisperTokenizer, String> {
    WhisperTokenizer::from_json(TOKENIZER_JSON)
}

/// Turn generated token ids into text through the checkpoint's tokenizer, checked
/// against the record.
///
/// The harnesses' decode paths call this rather than [`whisper_tokenizer`]: they
/// hold the checkpoint record, so the tokenizer's vocabulary size is cross-checked
/// against `config.vocab_size` before any id is turned into text. A checkpoint
/// whose configuration names a different vocabulary is refused rather than decoded
/// through the wrong table.
///
/// # Errors
///
/// Returns the tokenizer's parse error, the vocabulary-size mismatch error from
/// [`WhisperTokenizer::from_config`], or a decode error for an id outside the
/// vocabulary.
pub fn decode_transcript(config: &WhisperModelConfig, token_ids: &[u32]) -> Result<String, String> {
    WhisperTokenizer::from_config(config)?.decode(token_ids)
}

#[cfg(test)]
mod tests {
    use super::{decode_transcript, whisper_tokenizer, WhisperTokenizer, TOKENIZER_JSON};
    use crate::config::WhisperModelConfig;

    /// The committed checkpoint's `config.json`, verbatim.
    const COMMITTED_CONFIG_JSON: &str =
        include_str!("../../tests/fixtures/whisper-large-v3-turbo/config.json");

    fn decoder() -> WhisperTokenizer {
        whisper_tokenizer().expect("committed tokenizer should parse")
    }

    #[test]
    fn tokenizer_vocab_matches_config() {
        let config = WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses");
        let tokenizer = WhisperTokenizer::from_config(&config)
            .expect("the committed tokenizer matches the record");
        assert_eq!(tokenizer.vocab_size(), 51_866);
    }

    #[test]
    fn tokenizer_vocab_mismatch_is_refused() {
        let mut config = WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses");
        config.vocab_size = 100;
        let error = WhisperTokenizer::from_config(&config)
            .expect_err("a mismatching vocabulary is refused");
        assert!(error.contains("100"), "{error}");
        assert!(error.contains("51866"), "{error}");
    }

    #[test]
    fn the_committed_tokenizer_is_parsed_once() {
        let config = WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses");
        let first = WhisperTokenizer::from_config_shared(&config)
            .expect("the committed tokenizer matches the record");
        let second = WhisperTokenizer::from_config_shared(&config)
            .expect("the committed tokenizer matches the record");
        assert!(std::ptr::eq(first, second));

        let mut mismatched_config = config.clone();
        mismatched_config.vocab_size -= 1;
        let shared_error = WhisperTokenizer::from_config_shared(&mismatched_config)
            .expect_err("a mismatching vocabulary is refused after initialization");
        let owned_error = WhisperTokenizer::from_config(&mismatched_config)
            .expect_err("the owned constructor refuses the same mismatch");
        assert_eq!(shared_error, owned_error);

        let ids = [50_258, 50_259, 50_360, 50_364, 15_947, 1_002, 0];
        let shared_text = first.decode(&ids).expect("shared tokenizer decodes");
        let owned_text = WhisperTokenizer::from_config(&config)
            .expect("the committed tokenizer matches the record")
            .decode(&ids)
            .expect("owned tokenizer decodes");
        assert_eq!(shared_text, owned_text);
    }

    /// The refusal is reachable from the decode path: `decode_transcript` is the
    /// harnesses' transcript step, and a configuration whose `vocab_size` differs
    /// from the committed tokenizer's is refused naming both values before any id
    /// is turned into text.
    #[test]
    fn decode_transcript_refuses_a_mismatched_vocabulary_before_decoding() {
        let mut config = WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("the committed config parses");
        config.vocab_size = 51865;
        let error = decode_transcript(&config, &[50_258, 50_259, 50_360, 50_364])
            .expect_err("a config whose vocabulary differs is refused");
        assert!(
            error.contains("51865"),
            "the error names the record's size: {error}"
        );
        assert!(
            error.contains("51866"),
            "the error names the tokenizer's size: {error}"
        );
        assert!(
            error.contains("tokenizer vocabulary size"),
            "the error is the vocabulary cross-check: {error}"
        );
    }

    /// Expected strings VERIFIED against `WhisperTokenizer.decode(..., skip_special_tokens=True)`
    /// at transformers 4.57.3 in the pinned reference image
    /// (`sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`).
    #[test]
    fn tokenizer_skips_special_tokens_and_decodes_byte_level_text() {
        let tokenizer = decoder();
        let ids = [50_258, 50_259, 50_360, 50_364, 15_947, 1_002, 0];

        assert_eq!(tokenizer.decode(&ids).expect("decode text"), "Hello world!");
        assert_eq!(
            tokenizer
                .decode(&[50_258, 50_259, 50_360, 50_364])
                .expect("decode prefix"),
            ""
        );
        assert_eq!(
            tokenizer
                .decode(&[82, 50365, 1002])
                .expect("decode timestamp"),
            "s world"
        );
        assert_eq!(
            tokenizer.decode(&[220, 13]).expect("decode punctuation"),
            " ."
        );
        assert_eq!(
            tokenizer
                .decode(&[82, 220, 297, 380])
                .expect("decode double space"),
            "s  n't"
        );
    }

    #[test]
    fn tokenizer_reconstructs_multibyte_unicode_split_across_tokens() {
        let tokenizer = decoder();

        assert_eq!(
            tokenizer.decode(&[4_222, 247, 224]).expect("decode emoji"),
            "🙂"
        );
    }

    #[test]
    fn tokenizer_rejects_invalid_ids_and_malformed_vocabularies() {
        let tokenizer = decoder();
        assert!(tokenizer.decode(&[51_866]).is_err());
        assert!(WhisperTokenizer::from_json("{}").is_err());
        assert!(WhisperTokenizer::from_json(TOKENIZER_JSON.trim_start_matches('{')).is_err());
    }
}
