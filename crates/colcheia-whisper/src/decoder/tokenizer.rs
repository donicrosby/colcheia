//! Token-ID to text decoding for the committed Whisper tokenizer.

use std::collections::HashSet;

use super::VOCAB_SIZE;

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

        let mut id_to_token = vec![None; VOCAB_SIZE];
        let vocab = tokenizer
            .pointer("/model/vocab")
            .and_then(serde_json::Value::as_object)
            .ok_or("tokenizer model has no vocabulary")?;
        for (token, value) in vocab {
            let raw_id = value
                .as_u64()
                .ok_or_else(|| format!("token {token:?} has a non-integer id"))?;
            let id = u32::try_from(raw_id).map_err(|_| "token id is outside u32 range")?;
            let Some(slot) = id_to_token.get_mut(id as usize) else {
                return Err(format!("token id {id} is outside vocabulary"));
            };
            if slot.replace(token.clone()).is_some() {
                return Err(format!("duplicate token id {id}"));
            }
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
            let Some(slot) = id_to_token.get_mut(id as usize) else {
                return Err(format!("added token id {id} is outside vocabulary"));
            };
            if slot.replace(content.to_owned()).is_some() {
                return Err(format!("duplicate token id {id}"));
            }
            if token
                .get("special")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                special_ids.insert(id);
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

#[cfg(test)]
mod tests {
    use super::{whisper_tokenizer, WhisperTokenizer, TOKENIZER_JSON};

    fn decoder() -> WhisperTokenizer {
        whisper_tokenizer().expect("committed tokenizer should parse")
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
