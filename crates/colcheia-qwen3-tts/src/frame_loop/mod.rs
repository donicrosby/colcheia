//! The talker's frame loop: the decoder, the logits pipeline and the stop
//! rules.
//!
//! Each generated frame is one codebook-0 pick. The frame's logits come from
//! the talker at the previous frame's position: the prompt fills the cache
//! first, then every emitted frame feeds the next step its codec embedding
//! plus one row of the trailing text track (or the text pad row once that
//! track is spent).

use burn::tensor::{s, Device, Int, Tensor, TensorData};
use colcheia_layers::cache::KVCache;

use crate::config::Qwen3TtsConfig;
use crate::error::Qwen3TtsError;
use crate::prompt::ComposedPrompt;
use crate::sampling::{Sampler, SamplingSettings};
use crate::talker::{position_rows, TalkerDecoder, Track};

/// Why the frame loop stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The codec end-of-speech id was sampled; its frame is not emitted.
    EndOfSpeech,
    /// The frame cap was reached before the end-of-speech id was sampled.
    FrameCap,
}

/// The frames one generation produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedFrames {
    /// The emitted frames' codebook-0 ids, in order. A frame whose id is the
    /// codec end-of-speech id is not part of the sequence.
    pub codes: Vec<u32>,
    /// Why the loop stopped.
    pub stop_reason: StopReason,
}

/// The loop's controls: the talker's sampling settings, the frame cap and
/// the text pad id.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameLoopSettings {
    /// The logits pipeline's controls, the end-of-speech id and the
    /// suppression range.
    pub sampling: SamplingSettings,
    /// The most frames one generation may emit.
    pub max_frames: usize,
    /// The text id whose embedding pads the text track once the trailing
    /// text track is spent.
    pub text_pad_id: u32,
}

impl FrameLoopSettings {
    /// Read the loop's controls from the checkpoint's record: the talker's
    /// recorded sampling controls and frame cap, the architecture's minimum
    /// new frames and suppressed top range, and the record's codec
    /// end-of-speech and text pad ids.
    pub fn from_record(config: &Qwen3TtsConfig) -> Self {
        let sampling = &config.checkpoint.generation.talker;
        let architecture = &config.architecture.generation;
        let token_ids = &config.checkpoint.talker.token_ids;
        Self {
            sampling: SamplingSettings {
                do_sample: sampling.do_sample,
                temperature: sampling.temperature,
                top_k: sampling.top_k,
                top_p: sampling.top_p,
                repetition_penalty: sampling.repetition_penalty,
                codec_eos_id: token_ids.codec_eos as u32,
                min_new_tokens: architecture.min_new_tokens,
                suppress_last_tokens: architecture.suppress_last_tokens,
                allow_codec_eos: architecture.allow_codec_eos,
            },
            max_frames: sampling.max_new_tokens,
            text_pad_id: token_ids.tts_pad as u32,
        }
    }
}

/// Run the frame loop over the composed prompt.
///
/// The prompt fills a fresh cache one position at a time, then each sampled
/// frame feeds one cached step: its codec embedding plus the next trailing
/// text row (or the text pad row once the trailing track is spent). The loop
/// stops when the codec end-of-speech id is sampled — its frame is not
/// emitted — or when the frame cap is reached.
///
/// `seed` fixes the sampling draws: the same decoder, prompt, settings and
/// seed produce the same sequence.
///
/// # Errors
///
/// [`Qwen3TtsError::Cache`] when the decoder cache refuses a step,
/// [`Qwen3TtsError::LogitsReadback`] when a frame's logits cannot be read
/// back to the host, and [`Qwen3TtsError::NoSamplingCandidate`] when the
/// logits pipeline leaves no finite score.
pub fn generate(
    decoder: &TalkerDecoder,
    prompt: &ComposedPrompt,
    settings: &FrameLoopSettings,
    seed: u64,
    device: &Device,
) -> Result<GeneratedFrames, Qwen3TtsError> {
    if settings.max_frames == 0 {
        return Ok(GeneratedFrames {
            codes: Vec::new(),
            stop_reason: StopReason::FrameCap,
        });
    }

    let (prompt_embeds, trailing_embeds) = prompt.embed(decoder, device);
    let prompt_len = prompt_embeds.dims()[1];
    let trailing_len = trailing_embeds.dims()[1];
    let pad = decoder.track(Track::Text, id_tensor(&[settings.text_pad_id], device));

    let mut cache = KVCache::new(
        1,
        decoder.model.layers.len(),
        decoder.kv_heads,
        prompt_len + settings.max_frames,
        decoder.head_dim,
        device,
    );
    let mut sampler = Sampler::new(settings.sampling.clone(), seed);
    let mut codes = Vec::new();

    // The prompt fills the cache; the last prompt position yields the first
    // frame's logits.
    let mut logits = Vec::new();
    for position in 0..prompt_len {
        let input = prompt_embeds
            .clone()
            .slice(s![.., position..position + 1, ..]);
        let positions = position_rows(&[position], 1, device);
        let output = decoder.forward(input, &positions, Some(&mut cache))?;
        cache.advance()?;
        if position + 1 == prompt_len {
            logits = frame_logits(output)?;
        }
    }

    for frame in 0.. {
        let id = sampler.sample(&logits)?;
        if settings.sampling.allow_codec_eos && id == settings.sampling.codec_eos_id {
            return Ok(GeneratedFrames {
                codes,
                stop_reason: StopReason::EndOfSpeech,
            });
        }
        codes.push(id);
        if codes.len() == settings.max_frames {
            return Ok(GeneratedFrames {
                codes,
                stop_reason: StopReason::FrameCap,
            });
        }

        let text_row = if frame < trailing_len {
            trailing_embeds.clone().slice(s![.., frame..frame + 1, ..])
        } else {
            pad.clone()
        };
        let codec_track = decoder.track(Track::Codec, id_tensor(&[id], device));
        let input = text_row + codec_track;
        let positions = position_rows(&[prompt_len + frame], 1, device);
        let output = decoder.forward(input, &positions, Some(&mut cache))?;
        cache.advance()?;
        logits = frame_logits(output)?;
    }

    unreachable!("the frame loop returns at the frame cap")
}

/// One frame's codec logits, read back to the host.
fn frame_logits(output: Tensor<3>) -> Result<Vec<f32>, Qwen3TtsError> {
    output
        .try_to_vec_as::<f32>()
        .map_err(|error| Qwen3TtsError::LogitsReadback {
            message: error.to_string(),
        })
}

/// A `[1, len]` int tensor of the token ids.
fn id_tensor(ids: &[u32], device: &Device) -> Tensor<2, Int> {
    let values: Vec<i64> = ids.iter().map(|id| i64::from(*id)).collect();
    Tensor::from_data(TensorData::new(values, [1, ids.len()]), device)
}
