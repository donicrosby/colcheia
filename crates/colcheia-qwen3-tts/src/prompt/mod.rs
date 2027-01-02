//! Prompt composition for the CustomVoice talker.
//!
//! A prompt is two tracks of token ids. The text track opens with the ChatML
//! assistant prefix — three ids: the start marker, the assistant role id and
//! the newline — carries the text tokens, and closes with the text special
//! ids. The codec track carries the codec prefill: the think id or the
//! nothink id, the think-bos id, an optional language id, the think-eos id,
//! the voice-conditioning slot and the codec pad; then the codec bos at the
//! body's end.
//!
//! The body is laid down two ways. Streaming aligns the two tracks position
//! by position: the codec prefill runs against the text pad id, the codec pad
//! against the text bos, and the codec bos against the text's first token;
//! the remaining text tokens and the text eos follow one per generated
//! frame. Non-streaming lays the whole text track down first against the
//! codec pad — the text tokens through the text eos, then the text pad
//! against the codec bos — and every generated frame sees the text pad.

use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::config::TokenIds;
use crate::error::Qwen3TtsError;
use crate::talker::{TalkerDecoder, Track};
use crate::text_tokenizer::Tokens;

/// The ids the tokenizer's assistant prefix opens the text track with: the
/// start marker, the assistant role id and the newline.
const ROLE_PREFIX: usize = 3;

/// The ids the tokenizer's closing suffix ends the text track with: the end
/// marker and the trailing assistant prefix.
const CLOSING_SUFFIX: usize = 5;

/// The shortest text track the composer slices: the assistant prefix, one
/// text token and the closing suffix.
const MINIMUM_TEXT_IDS: usize = ROLE_PREFIX + 1 + CLOSING_SUFFIX;

/// How the prompt's two tracks are laid down for generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptLayout {
    /// The tracks are aligned position by position: the codec prefill runs
    /// against the text pad id, the codec pad against the text bos and the
    /// codec bos against the text's first token; the remaining text tokens
    /// and the text eos follow one per generated frame.
    Streaming,
    /// The whole text track is laid down first: the text tokens and the text
    /// eos run against the codec pad, then the text pad against the codec
    /// bos, and every generated frame sees the text pad.
    NonStreaming,
}

/// A composed prompt: both tracks' token ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposedPrompt {
    /// The text track's ids for the prompt positions: the assistant prefix
    /// (three ids) followed by the aligned body.
    pub text_ids: Vec<u32>,
    /// The codec track's ids for the aligned body, one per body position.
    pub codec_ids: Vec<u32>,
    /// The text track's ids that follow the prompt: the remaining text tokens
    /// and the text eos in the streaming layout, the single text pad id in
    /// the non-streaming layout.
    pub trailing_ids: Vec<u32>,
}

impl ComposedPrompt {
    /// Embed the composed tracks through the decoder's embedding tables.
    ///
    /// Returns the talker's input, shaped `[1, prompt positions, hidden]`:
    /// the text-only assistant prefix followed by the two tracks added
    /// position by position. The second value is the trailing text track,
    /// shaped `[1, trailing positions, hidden]`, which the generation loop
    /// adds one row per generated frame.
    pub fn embed(&self, decoder: &TalkerDecoder, device: &Device) -> (Tensor<3>, Tensor<3>) {
        let prefix = decoder.track(
            Track::Text,
            id_tensor(&self.text_ids[..ROLE_PREFIX], device),
        );
        let text = decoder.track(
            Track::Text,
            id_tensor(&self.text_ids[ROLE_PREFIX..], device),
        );
        let codec = decoder.track(Track::Codec, id_tensor(&self.codec_ids, device));
        let prompt = Tensor::cat(vec![prefix, text + codec], 1);
        let trailing = decoder.track(Track::Text, id_tensor(&self.trailing_ids, device));
        (prompt, trailing)
    }
}

/// The prompt composer over a checkpoint's special token ids.
#[derive(Debug, Clone)]
pub struct PromptComposer {
    ids: TokenIds,
}

impl PromptComposer {
    /// A composer over the record's special token ids.
    pub fn new(ids: TokenIds) -> Self {
        Self { ids }
    }

    /// Compose the prompt for the tokenizer's tokens in the given layout.
    ///
    /// The tokenizer leaves `language_id` empty for `auto`: the codec prefill
    /// then carries the nothink id in place of a language id. The speaker id
    /// fills the voice-conditioning slot after the codec prefill.
    pub fn compose(
        &self,
        tokens: &Tokens,
        layout: PromptLayout,
    ) -> Result<ComposedPrompt, Qwen3TtsError> {
        let length = tokens.text.len();
        if length < MINIMUM_TEXT_IDS {
            return Err(Qwen3TtsError::PromptTooShort {
                tokens: length,
                minimum: MINIMUM_TEXT_IDS,
            });
        }
        let prefix = &tokens.text[..ROLE_PREFIX];
        let text = &tokens.text[ROLE_PREFIX..length - CLOSING_SUFFIX];

        let pad = self.ids.tts_pad as u32;
        let bos = self.ids.tts_bos as u32;
        let eos = self.ids.tts_eos as u32;
        let codec_pad = self.ids.codec_pad as u32;
        let codec_bos = self.ids.codec_bos as u32;

        let mut prefill = match tokens.language_id {
            Some(language) => vec![
                self.ids.codec_think as u32,
                self.ids.codec_think_bos as u32,
                language,
                self.ids.codec_think_eos as u32,
            ],
            None => vec![
                self.ids.codec_nothink as u32,
                self.ids.codec_think_bos as u32,
                self.ids.codec_think_eos as u32,
            ],
        };
        prefill.push(tokens.speaker_id);
        prefill.push(codec_pad);
        let prefill_len = prefill.len();

        let mut text_ids = Vec::with_capacity(length + prefill_len);
        text_ids.extend_from_slice(prefix);
        text_ids.resize(text_ids.len() + prefill_len - 1, pad);
        text_ids.push(bos);

        let (codec_ids, trailing_ids) = match layout {
            PromptLayout::Streaming => {
                text_ids.push(text[0]);
                let mut codec_ids = prefill;
                codec_ids.push(codec_bos);
                let mut trailing_ids = text[1..].to_vec();
                trailing_ids.push(eos);
                (codec_ids, trailing_ids)
            }
            PromptLayout::NonStreaming => {
                text_ids.extend_from_slice(text);
                text_ids.push(eos);
                text_ids.push(pad);
                let mut codec_ids = prefill;
                codec_ids.resize(codec_ids.len() + text.len() + 1, codec_pad);
                codec_ids.push(codec_bos);
                (codec_ids, vec![pad])
            }
        };

        Ok(ComposedPrompt {
            text_ids,
            codec_ids,
            trailing_ids,
        })
    }
}

/// A `[1, len]` int tensor of the token ids.
fn id_tensor(ids: &[u32], device: &Device) -> Tensor<2, Int> {
    let values: Vec<i64> = ids.iter().map(|id| i64::from(*id)).collect();
    Tensor::from_data(TensorData::new(values, [1, ids.len()]), device)
}
