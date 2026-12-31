//! Greedy and beam token generation for Whisper decoder outputs.

use burn::tensor::Tensor;
use colcheia_beam_search::{BeamSearch, BeamSearchConfig};
use colcheia_executor::decode::{
    beam_candidates, beam_decode_with, greedy_decode_timestamped_captured_observed,
    greedy_decode_with, observe_timestamped_event, suppression_mask, token_batch_tensor,
    token_tensor, validate_request, BeamDecodeOutput, DecodeWithSlot, LogitMarginCapture,
    TimestampedDecodeConstants, TimestampedDecodeEvent,
};
use colcheia_layers::cache::KVCache;

use crate::config::WhisperCheckpointConfig;
use colcheia_executor::DecodeError;

use super::new_cache;
use super::WhisperDecoder;

/// Generate tokens from an encoder output using incremental self- and cross-attention caches.
///
/// The forced prefix, the end-of-sequence token, the suppression lists and the
/// length bound are read from the configuration record. The decoder consumes the
/// prefix and previously generated tokens one at a time. Each generation step
/// enqueues one incremental forward, projects its final hidden state, performs one
/// explicit device sync, and reads the logits for deterministic argmax selection.
///
/// # Errors
///
/// Returns an error if the prefix or length is invalid, a decoder forward/cache operation fails,
/// device synchronization fails, or no unsuppressed finite argmax candidate remains.
pub fn greedy_decode(
    decoder: &WhisperDecoder,
    encoder_hidden_states: Tensor<3>,
    config: &WhisperCheckpointConfig,
) -> Result<Vec<u32>, String> {
    let max_length = config.generation.max_length as usize;
    greedy_decode_with_length(decoder, encoder_hidden_states, config, max_length)
}

/// Generate tokens to an explicit total length, resolving the prefix and
/// suppression lists from the record.
///
/// Tooling that varies the number of generated steps uses this entry point; the
/// production loop uses [`greedy_decode`], whose length bound is the generation
/// config's `max_length`.
///
/// # Errors
///
/// As [`greedy_decode`].
pub fn greedy_decode_with_length(
    decoder: &WhisperDecoder,
    encoder_hidden_states: Tensor<3>,
    config: &WhisperCheckpointConfig,
    max_length: usize,
) -> Result<Vec<u32>, String> {
    let forced_prefix = config
        .generation
        .forced_prefix()
        .map_err(|error| error.to_string())?;
    validate_request(
        &forced_prefix,
        max_length,
        config.model.vocab_size,
        config.model.max_target_positions,
    )
    .map_err(|error| error.to_string())?;
    if max_length == forced_prefix.len() {
        return Ok(forced_prefix);
    }

    let device = encoder_hidden_states.device();
    let mut cache = new_cache(1, &device, &config.model);
    let mut prefix_prefilled = false;
    greedy_decode_with(
        &forced_prefix,
        max_length,
        config.generation.eos_token_id,
        &config.generation.suppress_tokens,
        &config.generation.begin_suppress_tokens,
        None,
        |input_token| {
            if !prefix_prefilled {
                for token in forced_prefix.iter().take(forced_prefix.len() - 1) {
                    decoder
                        .forward(
                            token_tensor(*token, &device),
                            encoder_hidden_states.clone(),
                            Some(&mut cache),
                        )
                        .map_err(|error| error.to_string())?;
                    cache.advance().map_err(|error| error.to_string())?;
                }
                prefix_prefilled = true;
            }
            let hidden = decoder
                .forward(
                    token_tensor(input_token, &device),
                    encoder_hidden_states.clone(),
                    Some(&mut cache),
                )
                .map_err(|error| error.to_string())?;
            cache.advance().map_err(|error| error.to_string())?;
            let logits = decoder.logits(hidden);
            // This blocking readback is the one device synchronization boundary for the step.
            logits
                .try_to_vec_as::<f32>()
                .map_err(|error| format!("logits readback: {error}"))
        },
    )
    .map_err(|error| error.to_string())
}

/// Generate tokens while observing each step's read-back logits.
///
/// The observer receives the number of generated tokens before the step and the
/// untransformed logits used by greedy selection. The production entry points
/// do not install an observer.
///
/// # Errors
///
/// Returns an error if the prefix or length is invalid, a decoder forward/cache
/// operation fails, device synchronization fails, or no unsuppressed finite
/// argmax candidate remains.
pub fn greedy_decode_observed<F>(
    decoder: &WhisperDecoder,
    encoder_hidden_states: Tensor<3>,
    config: &WhisperCheckpointConfig,
    max_length: usize,
    mut observe: F,
) -> Result<Vec<u32>, String>
where
    F: FnMut(usize, &[f32], &[(u32, f32)]),
{
    let forced_prefix = config
        .generation
        .forced_prefix()
        .map_err(|error| error.to_string())?;
    validate_request(
        &forced_prefix,
        max_length,
        config.model.vocab_size,
        config.model.max_target_positions,
    )
    .map_err(|error| error.to_string())?;
    if max_length == forced_prefix.len() {
        return Ok(forced_prefix);
    }

    let device = encoder_hidden_states.device();
    let mut cache = new_cache(1, &device, &config.model);
    let mut prefix_prefilled = false;
    greedy_decode_with(
        &forced_prefix,
        max_length,
        config.generation.eos_token_id,
        &config.generation.suppress_tokens,
        &config.generation.begin_suppress_tokens,
        Some(&mut observe),
        |input_token| {
            if !prefix_prefilled {
                for token in forced_prefix.iter().take(forced_prefix.len() - 1) {
                    decoder
                        .forward(
                            token_tensor(*token, &device),
                            encoder_hidden_states.clone(),
                            Some(&mut cache),
                        )
                        .map_err(|error| error.to_string())?;
                    cache.advance().map_err(|error| error.to_string())?;
                }
                prefix_prefilled = true;
            }
            let hidden = decoder
                .forward(
                    token_tensor(input_token, &device),
                    encoder_hidden_states.clone(),
                    Some(&mut cache),
                )
                .map_err(|error| error.to_string())?;
            cache.advance().map_err(|error| error.to_string())?;
            let logits = decoder.logits(hidden);
            logits
                .try_to_vec_as::<f32>()
                .map_err(|error| format!("logits readback: {error}"))
        },
    )
    .map_err(|error| error.to_string())
}

/// Generate tokens from an encoder output with the reference's timestamp
/// rules, at the generation record's total length bound.
///
/// This entry point is additive: [`greedy_decode`], [`greedy_decode_with_length`],
/// [`greedy_decode_observed`], [`decode_transcript`](crate::decode_transcript)
/// and [`beam_decode`] keep their signatures and their behaviour. The loop
/// keeps the production loop's shape — the three-token timestamped prefix
/// primes the cache once, then each step runs one incremental forward and one
/// readback of the step's logits to the host; the suppression lists apply to
/// that read-back tensor, then the reference's six timestamp rules
/// (`WhisperTimeStampLogitsProcessor`, `generation/logits_process.py:2013-2060`
/// at transformers 4.57.3 in the pinned reference image), then the argmax with
/// the lowest-id tie-break. It stops on the end token or at `max_length` total
/// positions, the prefix included, and returns the whole sequence, the prefix
/// included, as [`greedy_decode`] does.
///
/// That loop is the reference's timestamped greedy path. When the caller
/// passes a capture (a binary that owns configuration opens one from its
/// environment and hands it in), each step appends one JSON line of its logit
/// margins to it (the chosen id and the eight highest ids before and after
/// the suppression and timestamp rules); without one, nothing is written and
/// the ids are unchanged.
///
/// # Errors
///
/// As [`greedy_decode`], plus an error when the record carries no
/// `no_timestamps_token_id` (the timestamp range has no start), and the
/// capture's write failure when one is passed.
pub fn greedy_decode_timestamped(
    decoder: &WhisperDecoder,
    encoder_hidden_states: Tensor<3>,
    config: &WhisperCheckpointConfig,
    capture: Option<&mut LogitMarginCapture>,
) -> Result<Vec<u32>, String> {
    greedy_decode_timestamped_with_length(
        decoder,
        encoder_hidden_states,
        config,
        config.generation.max_length as usize,
        capture,
    )
}

/// Generate tokens with the reference's timestamp rules to an explicit total
/// length, as [`greedy_decode_with_length`] does for the production loop.
///
/// # Errors
///
/// As [`greedy_decode_timestamped`].
pub fn greedy_decode_timestamped_with_length(
    decoder: &WhisperDecoder,
    encoder_hidden_states: Tensor<3>,
    config: &WhisperCheckpointConfig,
    max_length: usize,
    capture: Option<&mut LogitMarginCapture>,
) -> Result<Vec<u32>, String> {
    greedy_decode_timestamped_with_timing_observer(
        decoder,
        encoder_hidden_states,
        config,
        max_length,
        capture,
        |_| {},
    )
}

/// Generate timestamped tokens and report cache, prefix, and per-step boundaries.
///
/// This is [`greedy_decode_timestamped_with_length`]'s one body with an
/// observer installed; the production entry point passes a no-op observer here,
/// so the instrumented and uninstrumented paths run the same loop.
///
/// The step device-work events bracket the decoder forward, logits projection,
/// and the blocking logits readback (`Tensor::try_to_vec_as`, VERIFIED —
/// `crates/burn-tensor/src/tensor/api/base.rs:2241` at burn
/// `b4c723732f2819c5952df1a54b9f587b6a3e477a`), which is the step's one
/// device synchronization boundary. Step host-work events bracket token
/// selection after the readback. The cache's construction and the prefix
/// prefill are their own spans before the first step.
///
/// # Errors
///
/// As [`greedy_decode_timestamped_with_length`].
pub fn greedy_decode_timestamped_with_timing_observer<F>(
    decoder: &WhisperDecoder,
    encoder_hidden_states: Tensor<3>,
    config: &WhisperCheckpointConfig,
    max_length: usize,
    capture: Option<&mut LogitMarginCapture>,
    observe: F,
) -> Result<Vec<u32>, String>
where
    F: FnMut(TimestampedDecodeEvent),
{
    use std::cell::RefCell;

    let prefix = config
        .generation
        .timestamped_prefix()
        .map_err(|error| error.to_string())?;
    let timestamp_begin = config
        .generation
        .timestamp_begin()
        .map_err(|error| error.to_string())?;
    validate_request(
        &prefix,
        max_length,
        config.model.vocab_size,
        config.model.max_target_positions,
    )
    .map_err(|error| error.to_string())?;
    if max_length == prefix.len() {
        return Ok(prefix);
    }

    let device = encoder_hidden_states.device();
    let observer = RefCell::new(observe);
    observe_timestamped_event(&observer, TimestampedDecodeEvent::CacheStart);
    let mut cache = new_cache(1, &device, &config.model);
    observe_timestamped_event(&observer, TimestampedDecodeEvent::CacheReady);
    let mut prefix_prefilled = false;
    observe_timestamped_event(&observer, TimestampedDecodeEvent::LoopStart);
    let result = greedy_decode_timestamped_captured_observed(
        &TimestampedDecodeConstants {
            forced_prefix: &prefix,
            max_length,
            eos_token: config.generation.eos_token_id,
            suppress_tokens: &config.generation.suppress_tokens,
            begin_suppress_tokens: &config.generation.begin_suppress_tokens,
            timestamp_begin,
            max_initial_timestamp_index: config.generation.max_initial_timestamp_index,
        },
        capture,
        &observer,
        |_step, input_token| {
            if !prefix_prefilled {
                observe_timestamped_event(&observer, TimestampedDecodeEvent::PrefixStart);
                for token in prefix.iter().take(prefix.len() - 1) {
                    decoder
                        .forward(
                            token_tensor(*token, &device),
                            encoder_hidden_states.clone(),
                            Some(&mut cache),
                        )
                        .map_err(|error| error.to_string())?;
                    cache.advance().map_err(|error| error.to_string())?;
                }
                prefix_prefilled = true;
                observe_timestamped_event(&observer, TimestampedDecodeEvent::PrefixComplete);
            }
            let hidden = decoder
                .forward(
                    token_tensor(input_token, &device),
                    encoder_hidden_states.clone(),
                    Some(&mut cache),
                )
                .map_err(|error| error.to_string())?;
            cache.advance().map_err(|error| error.to_string())?;
            let logits = decoder.logits(hidden);
            // This blocking readback is the one device synchronization boundary
            // for the step (`Tensor::try_to_vec_as`, VERIFIED — burn
            // `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
            // `crates/burn-tensor/src/tensor/api/base.rs:2241`).
            logits
                .try_to_vec_as::<f32>()
                .map_err(|error| format!("logits readback: {error}"))
        },
    );
    observe_timestamped_event(&observer, TimestampedDecodeEvent::LoopComplete);
    result.map_err(|error| error.to_string())
}

impl DecodeWithSlot<String> for WhisperDecoder {
    type Config = WhisperCheckpointConfig;

    fn decode_timestamped_with_slot<F>(
        &self,
        encoder_hidden_states: Tensor<3>,
        config: &Self::Config,
        max_length: usize,
        cache: &mut KVCache,
        capture: Option<&mut LogitMarginCapture>,
        mut observe: F,
    ) -> Result<Vec<u32>, DecodeError<String>>
    where
        F: FnMut(usize, &[f32]),
    {
        let prefix =
            config
                .generation
                .timestamped_prefix()
                .map_err(|source| DecodeError::Config {
                    source: source.into(),
                })?;
        let timestamp_begin =
            config
                .generation
                .timestamp_begin()
                .map_err(|source| DecodeError::Config {
                    source: source.into(),
                })?;
        validate_request(
            &prefix,
            max_length,
            config.model.vocab_size,
            config.model.max_target_positions,
        )?;
        if max_length == prefix.len() {
            return Ok(prefix);
        }

        let device = encoder_hidden_states.device();
        let observer = std::cell::RefCell::new(|_: TimestampedDecodeEvent| {});
        let mut prefix_prefilled = false;
        greedy_decode_timestamped_captured_observed(
            &TimestampedDecodeConstants {
                forced_prefix: &prefix,
                max_length,
                eos_token: config.generation.eos_token_id,
                suppress_tokens: &config.generation.suppress_tokens,
                begin_suppress_tokens: &config.generation.begin_suppress_tokens,
                timestamp_begin,
                max_initial_timestamp_index: config.generation.max_initial_timestamp_index,
            },
            capture,
            &observer,
            |step, input_token| {
                if !prefix_prefilled {
                    for token in prefix.iter().take(prefix.len() - 1) {
                        self.forward(
                            token_tensor(*token, &device),
                            encoder_hidden_states.clone(),
                            Some(cache),
                        )
                        .map_err(|error| error.to_string())?;
                        cache.advance().map_err(|error| error.to_string())?;
                    }
                    prefix_prefilled = true;
                }
                let hidden = self
                    .forward(
                        token_tensor(input_token, &device),
                        encoder_hidden_states.clone(),
                        Some(cache),
                    )
                    .map_err(|error| error.to_string())?;
                cache.advance().map_err(|error| error.to_string())?;
                let logits = self.logits(hidden);
                let values = logits
                    .try_to_vec_as::<f32>()
                    .map_err(|error| format!("logits readback: {error}"))?;
                observe(step, &values);
                Ok(values)
            },
        )
    }
}

/// Generate tokens with beam search over an encoder output, keeping `num_beams`
/// hypotheses alive in the decoder cache's batch dimension.
///
/// The end-of-sequence token and the suppression lists are read from the
/// configuration record, as in [`greedy_decode`]; the caller supplies the
/// forced prefix, the beam width, the total length bound (prefix included)
/// and the length penalty. The prefix forward runs once over
/// the whole beam batch, as the reference expands the prefix before its beam
/// loop (`generation/utils.py:2481-2487,925-957` at transformers 4.57.3).
///
/// Each step runs one batched forward over the beam slots, advances the cache
/// once, computes the log-softmax, the suppression mask and each beam's best
/// `2 * num_beams` candidates on the device, and performs one compact readback.
/// Candidate selection, cumulative scoring, finished-set bookkeeping, the stop
/// rule and the final ranking run in `colcheia-beam-search`; the cache is
/// reordered by the mapping it returns before the next forward.
///
/// # Errors
///
/// Returns an error if the prefix or length is invalid, `num_beams` is zero,
/// `length_penalty` is not finite and non-negative, or a decoder forward,
/// cache or readback operation fails.
pub fn beam_decode(
    decoder: &WhisperDecoder,
    encoder_hidden_states: Tensor<3>,
    config: &WhisperCheckpointConfig,
    forced_prefix: &[u32],
    num_beams: usize,
    max_length: usize,
    length_penalty: f32,
) -> Result<BeamDecodeOutput, String> {
    validate_request(
        forced_prefix,
        max_length,
        config.model.vocab_size,
        config.model.max_target_positions,
    )
    .map_err(|error| error.to_string())?;
    let mut search = BeamSearch::new(BeamSearchConfig {
        num_beams,
        length_penalty,
        max_length,
        end_token: config.generation.eos_token_id,
        // The checkpoint's `generation_config.json` sets `pad_token_id` equal to
        // `eos_token_id` (50257), and the reference's live beam path falls back
        // to the end token for padding (`generation/utils.py:3225` at 4.57.3).
        // Dead slots sit past `StepOutcome::active` and never join a live beam.
        pad_token: config.generation.eos_token_id,
        prefix: forced_prefix.to_vec(),
    })
    .map_err(|error| error.to_string())?;

    let device = encoder_hidden_states.device();
    let mut cache = new_cache(num_beams, &device, &config.model);
    let vocab_size = config.model.vocab_size as usize;
    let suppress_mask = suppression_mask(&config.generation.suppress_tokens, vocab_size, &device);
    let first_step_mask = suppression_mask(
        config
            .generation
            .suppress_tokens
            .iter()
            .chain(&config.generation.begin_suppress_tokens),
        vocab_size,
        &device,
    );
    let mut prefix_prefilled = false;
    let mut first_step = true;
    let keep = 2 * num_beams;
    let mut prefix_batch = vec![0; num_beams];
    let initial_token = *forced_prefix
        .last()
        .ok_or("forced decoder prefix must not be empty")?;

    beam_decode_with::<String, _>(
        &mut search,
        &mut cache,
        initial_token,
        |input_tokens, cache| {
            if !prefix_prefilled {
                for token in forced_prefix.iter().take(forced_prefix.len() - 1) {
                    prefix_batch.fill(*token);
                    decoder
                        .forward(
                            token_batch_tensor(&prefix_batch, &device),
                            encoder_hidden_states.clone(),
                            Some(cache),
                        )
                        .map_err(|error| error.to_string())?;
                    cache.advance().map_err(|error| error.to_string())?;
                }
                prefix_prefilled = true;
            }
            let hidden = decoder
                .forward(
                    token_batch_tensor(input_tokens, &device),
                    encoder_hidden_states.clone(),
                    Some(cache),
                )
                .map_err(|error| error.to_string())?;
            cache.advance().map_err(|error| error.to_string())?;
            let logits = decoder.logits(hidden);
            let mask = if first_step {
                first_step_mask.as_ref()
            } else {
                suppress_mask.as_ref()
            };
            first_step = false;
            beam_candidates::<String>(logits, num_beams, keep, mask)
                .map_err(|error| error.to_string())
        },
    )
    .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use burn::module::Param;
    use burn::nn::EmbeddingConfig;
    use burn::tensor::{DType, Device, Int, Tensor, TensorData};

    use colcheia_beam_search::{BeamSearch, BeamSearchConfig, Candidate};
    use colcheia_executor::decode::{
        beam_decode_with, build_timestamped_segments, LogitMarginCapture,
        TimestampedDecodeConstants, TimestampedDecodeEvent,
    };
    use colcheia_executor::DecodeError;
    use colcheia_layers::cache::KVCache;
    use colcheia_layers::layernorm_direct;

    use super::{beam_decode, greedy_decode_with_length};
    use crate::config::{WhisperCheckpointConfig, WhisperGenerationConfig};
    use crate::decoder::new_cache;
    use crate::decoder::whisper_tokenizer;
    use crate::decoder::{DecoderPositions, WhisperDecoder, WhisperDecoderBlock};

    /// The timestamped greedy loop's one body, over the unobserved step seam.
    ///
    /// [`greedy_decode_timestamped_with_timing_observer`] is this body with a
    /// step observer installed; the observed decode entry passes the real one.
    /// The loop brackets the scored closure with the step's device events: the
    /// closure is the step's device work (the incremental forward, the logits
    /// projection and the blocking readback that synchronizes the step), and the
    /// span the loop opens after it is the step's host work (the two top-logit
    /// lists the capture may take, the suppression lists, the timestamp rules and
    /// the argmax). Both spans close on the error path too, so a failed step
    /// leaves the observer with a balanced sequence.
    #[cfg(test)]
    fn greedy_decode_timestamped_with<F>(
        constants: &TimestampedDecodeConstants<'_>,
        score_next: F,
    ) -> Result<Vec<u32>, DecodeError<String>>
    where
        F: FnMut(u32) -> Result<Vec<f32>, String>,
    {
        greedy_decode_timestamped_captured(constants, None, score_next)
    }

    /// [`greedy_decode_timestamped_with`] with an optional step capture.
    ///
    /// With `capture` set, each step appends one line before the chosen id is
    /// pushed: the step index counted after the prefix, the chosen id and the two
    /// top-eight lists. With it unset, the loop copies nothing beyond what the
    /// step already reads back. This seam installs no observer: it is the
    /// uninstrumented loop body, and `greedy_decode_timestamped_captured_observed`
    /// is the same body with one.
    #[cfg(test)]
    fn greedy_decode_timestamped_captured<F>(
        constants: &TimestampedDecodeConstants<'_>,
        capture: Option<&mut LogitMarginCapture>,
        mut score_next: F,
    ) -> Result<Vec<u32>, DecodeError<String>>
    where
        F: FnMut(u32) -> Result<Vec<f32>, String>,
    {
        let observer = std::cell::RefCell::new(|_: TimestampedDecodeEvent| {});
        colcheia_executor::decode::greedy_decode_timestamped_captured_observed(
            constants,
            capture,
            &observer,
            |_step, input_token| score_next(input_token),
        )
    }

    const COMMITTED_CONFIG_JSON: &str =
        include_str!("../../tests/fixtures/whisper-large-v3-turbo/config.json");

    const COMMITTED_GENERATION_JSON: &str =
        include_str!("../../tests/fixtures/whisper-large-v3-turbo/generation_config.json");

    #[test]
    fn generation_config_lists_match_the_committed_checkpoint() {
        let generation = WhisperGenerationConfig::from_json_str(COMMITTED_GENERATION_JSON)
            .expect("the committed generation config parses");
        assert_eq!(
            generation.suppress_tokens,
            vec![
                1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92,
                93, 359, 503, 522, 542, 873, 893, 902, 918, 922, 931, 1350, 1853, 1982, 2460, 2627,
                3246, 3253, 3268, 3536, 3846, 3961, 4183, 4667, 6585, 6647, 7273, 9061, 9383,
                10428, 10929, 11938, 12033, 12331, 12562, 13793, 14157, 14635, 15265, 15618, 16553,
                16604, 18362, 18956, 20075, 21675, 22520, 26130, 26161, 26435, 28279, 29464, 31650,
                32302, 32470, 36865, 42863, 47425, 49870, 50254, 50258, 50359, 50360, 50361, 50362,
                50363,
            ]
        );
        assert_eq!(generation.begin_suppress_tokens, vec![220, 50257]);
        assert_eq!(generation.eos_token_id, 50257);
        assert_eq!(generation.max_length, 448);
    }

    /// The tiny one-block decoder on the host `flex` backend shared by the
    /// end-to-end beam tests: committed configuration tables, reduced model
    /// dimensions, an eight-token vocabulary and a six-position cap.
    fn tiny_flex_fixture() -> (WhisperDecoder, WhisperCheckpointConfig, Tensor<3>, Vec<u32>) {
        tiny_flex_fixture_with_capacity(16)
    }

    /// The tiny decoder with `max_target_positions` set to `capacity`.
    fn tiny_flex_fixture_with_capacity(
        capacity: u32,
    ) -> (WhisperDecoder, WhisperCheckpointConfig, Tensor<3>, Vec<u32>) {
        let device = Device::flex();
        let mut model = crate::config::WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("committed model config");
        model.d_model = 4;
        model.decoder_ffn_dim = 8;
        model.decoder_attention_heads = 2;
        model.decoder_layers = 1;
        model.vocab_size = 8;
        model.max_target_positions = capacity;
        let mut generation = WhisperGenerationConfig::from_json_str(COMMITTED_GENERATION_JSON)
            .expect("committed generation config");
        generation.lang_to_id.insert("<|en|>".to_owned(), 2);
        generation.task_to_id.insert("transcribe".to_owned(), 3);
        generation.no_timestamps_token_id = Some(4);
        generation.decoder_start_token_id = 1;
        generation.eos_token_id = 7;
        generation.max_length = 6;
        generation.suppress_tokens = vec![0, 6];
        generation.begin_suppress_tokens = vec![1];
        let config = WhisperCheckpointConfig { model, generation };

        let d_model = config.model.d_model as usize;
        let decoder = WhisperDecoder {
            embed_tokens: EmbeddingConfig::new(config.model.vocab_size as usize, d_model)
                .init(&device),
            embed_positions: DecoderPositions {
                weight: Param::from_tensor(Tensor::zeros(
                    [config.model.max_target_positions as usize, d_model],
                    (&device, DType::F32),
                )),
            },
            layers: vec![WhisperDecoderBlock::new(&device, &config.model)],
            layer_norm: layernorm_direct::layer_norm(d_model, &device),
        };
        let encoder_hidden = Tensor::<3>::ones([1, 5, d_model], (&device, DType::F32));
        let prefix = config.generation.forced_prefix().expect("prefix");
        (decoder, config, encoder_hidden, prefix)
    }

    /// The public entry point validates its configuration and runs the whole
    /// step (priming, batched forward, shared cross cache, reduction and
    /// reorder) on the host `flex` backend; width 1 matches greedy decoding,
    /// and width 2 primes and decodes over the beam batch.
    /// `beam_decode` reports the finished set's size at the end of the search:
    /// no larger than the beam width on the host backend, and equal to what
    /// the search itself holds in `finished()`.
    #[test]
    fn beam_decode_runs_end_to_end_on_the_host_backend() {
        let (decoder, config, encoder_hidden, prefix) = tiny_flex_fixture();

        assert!(beam_decode(
            &decoder,
            encoder_hidden.clone(),
            &config,
            &prefix,
            0,
            6,
            1.0
        )
        .is_err());
        assert!(beam_decode(
            &decoder,
            encoder_hidden.clone(),
            &config,
            &prefix,
            2,
            6,
            f32::NAN
        )
        .is_err());

        let greedy = greedy_decode_with_length(&decoder, encoder_hidden.clone(), &config, 6)
            .expect("greedy on flex");
        let beam = beam_decode(
            &decoder,
            encoder_hidden.clone(),
            &config,
            &prefix,
            1,
            6,
            1.0,
        )
        .expect("width-1 beam on flex");
        assert_eq!(beam.hypothesis.tokens, greedy[prefix.len()..]);
        assert!(beam.hypothesis.normalized_score.is_finite());
        assert_eq!(beam.finished_set_size, 1);

        let beam = beam_decode(&decoder, encoder_hidden, &config, &prefix, 2, 6, 1.0)
            .expect("width-2 beam on flex");
        assert!(beam.hypothesis.normalized_score.is_finite());
        assert!(beam.finished_set_size <= 2);
    }

    /// The cache controls at a two-row beam batch on the host `flex` backend:
    /// poisoned and clean incremental steps are bitwise equal at every step's
    /// final hidden state, the first step is bitwise equal to a `[2, 1]`
    /// teacher-forced forward, and the `[2, positions]` teacher-forced pass
    /// agrees with the incremental decode within 2^-8.
    #[test]
    fn beam_decode_reports_the_finished_set_size() {
        let (decoder, config, encoder_hidden, prefix) = tiny_flex_fixture();

        for num_beams in [1, 2] {
            let output = beam_decode(
                &decoder,
                encoder_hidden.clone(),
                &config,
                &prefix,
                num_beams,
                6,
                1.0,
            )
            .expect("beam decode on flex");
            assert!(output.finished_set_size >= 1);
            assert!(output.finished_set_size <= num_beams);
        }

        // Drive the loop over a caller-owned search whose finished set is read
        // directly after the loop, so the reported size is checked against the
        // search's own state rather than the loop's bookkeeping alone.
        let mut search = BeamSearch::new(BeamSearchConfig {
            num_beams: 2,
            length_penalty: 1.0,
            max_length: 6,
            end_token: 7,
            pad_token: 7,
            prefix: prefix.clone(),
        })
        .expect("valid search");
        let mut cache = KVCache::allocate(2, 1, 1, 8, 1, &Device::flex(), DType::F32);
        let crafted = [
            vec![
                vec![
                    Candidate {
                        token: 2,
                        log_prob: -0.1,
                    },
                    Candidate {
                        token: 3,
                        log_prob: -0.2,
                    },
                ],
                vec![
                    Candidate {
                        token: 2,
                        log_prob: -0.1,
                    },
                    Candidate {
                        token: 3,
                        log_prob: -0.2,
                    },
                ],
            ],
            vec![
                vec![
                    Candidate {
                        token: 7,
                        log_prob: -0.05,
                    },
                    Candidate {
                        token: 4,
                        log_prob: -0.30,
                    },
                ],
                vec![
                    Candidate {
                        token: 7,
                        log_prob: -0.10,
                    },
                    Candidate {
                        token: 5,
                        log_prob: -0.40,
                    },
                ],
            ],
        ];
        let mut step = 0;
        let output = beam_decode_with::<String, _>(&mut search, &mut cache, 4, |_input, _cache| {
            let lists = crafted[step].clone();
            step += 1;
            Ok(lists)
        })
        .expect("crafted beam decode");

        assert_eq!(step, 2);
        assert_eq!(search.finished().len(), 2);
        assert_eq!(output.finished_set_size, search.finished().len());
        assert!(output.finished_set_size <= 2);
    }

    /// A decode through the decode trait on a slot a previous decode used and
    /// reset reads back logits bitwise identical to the same decode on a
    /// freshly allocated cache.
    #[test]
    fn cache_controls_hold_at_a_beam_batch_on_the_host_backend() {
        let (decoder, config, encoder_hidden, _) = tiny_flex_fixture();
        let device = Device::flex();
        let batch = 2;
        let rows: [[i64; 4]; 2] = [[1, 2, 3, 4], [1, 5, 4, 2]];
        let positions = rows[0].len();
        let d_model = config.model.d_model as usize;
        let input_ids = Tensor::<2, Int>::from_data(
            TensorData::new(rows.concat(), [batch, positions]),
            &device,
        );
        let encoder_batch = Tensor::cat(
            vec![encoder_hidden.clone(), encoder_hidden.mul_scalar(2.0)],
            0,
        );

        let run_incremental = |poison: bool| {
            let mut cache = new_cache(batch, &device, &config.model);
            let mut steps = Vec::with_capacity(positions);
            for position in 0..positions {
                if poison {
                    cache
                        .fill_unfilled_self_slots(1.0)
                        .expect("poison unfilled self-attention slots");
                }
                let token_ids: Vec<i64> = rows.iter().map(|row| row[position]).collect();
                let step_ids =
                    Tensor::<2, Int>::from_data(TensorData::new(token_ids, [batch, 1]), &device);
                let hidden = decoder
                    .forward(step_ids, encoder_batch.clone(), Some(&mut cache))
                    .expect("incremental forward");
                cache.advance().expect("advance cache");
                steps.push(
                    hidden
                        .to_data()
                        .try_to_vec_as::<f32>()
                        .expect("read incremental hidden state"),
                );
            }
            steps
        };

        let clean_steps = run_incremental(false);
        let poisoned_steps = run_incremental(true);
        assert_eq!(clean_steps.len(), positions);
        for (position, (clean, poisoned)) in clean_steps.iter().zip(&poisoned_steps).enumerate() {
            assert_eq!(
                clean, poisoned,
                "step {position} poisoned vs clean final hidden state"
            );
        }

        let first_ids = Tensor::<2, Int>::from_data(
            TensorData::new(
                rows.iter().map(|row| row[0]).collect::<Vec<_>>(),
                [batch, 1],
            ),
            &device,
        );
        let first_control = decoder
            .forward(first_ids, encoder_batch.clone(), None)
            .expect("one-position teacher-forced forward")
            .to_data()
            .try_to_vec_as::<f32>()
            .expect("read one-position hidden state");
        assert_eq!(
            first_control, clean_steps[0],
            "first incremental step must match the [2, 1] forward bitwise"
        );

        let teacher_final = decoder
            .forward(input_ids, encoder_batch, None)
            .expect("teacher-forced forward")
            .to_data()
            .try_to_vec_as::<f32>()
            .expect("read teacher-forced hidden state");
        let mut max_difference = 0.0_f64;
        for row in 0..batch {
            for (position, step) in clean_steps.iter().enumerate() {
                let base = (row * positions + position) * d_model;
                for column in 0..d_model {
                    let teacher = teacher_final[base + column];
                    let incremental = step[row * d_model + column];
                    let difference = (f64::from(teacher) - f64::from(incremental)).abs();
                    assert!(
                        difference <= 1.0 / 256.0,
                        "row {row} position {position} column {column}: \
                         |{teacher} - {incremental}| = {difference} exceeds 2^-8"
                    );
                    max_difference = max_difference.max(difference);
                }
            }
        }
        eprintln!("host beam-batch teacher-vs-incremental max_abs_difference={max_difference:e}");
    }

    /// The committed record's timestamp range and the three-token prefix,
    /// resolved from the record the timestamped entry point reads.
    ///
    /// Arithmetic: the record carries `no_timestamps_token_id` 50364, so
    /// `timestamp_begin = 50364 + 1 = 50365` (`generation/logits_process.py:1988`
    /// at transformers 4.57.3 in the pinned reference image); the timestamped
    /// prefix is the production prefix without that token
    /// (`models/whisper/generation_whisper.py:1603-1608`).
    /// The total length bound counts the three-token prefix: with a scorer that
    /// never lets the end token win, the sequence stops at 448 positions, 445
    /// generated (`models/whisper/generation_whisper.py:1943-1968`).
    ///
    /// Arithmetic, step by step: the first position's rule 4 suppresses every
    /// id below 50365, so the 10.0 at 50365 wins; the second position's rule 2
    /// (last was a timestamp, fewer than two generated so the penultimate
    /// counts, `:2024`) suppresses every timestamp, so the 5.0 at text token
    /// 1000 wins; from then on rule 3 suppresses only 50365 (`timestamp_last =
    /// last + 1`, `:2040`) and the remaining timestamps' mass (1500 entries at
    /// -10: logsumexp ≈ -10 + ln(1500) = -2.69) stays below 1000's 5.0, so
    /// 1000 keeps winning.
    #[test]
    fn reset_slot_decodes_identically_to_a_fresh_cache() {
        use super::DecodeWithSlot;

        let (decoder, config, encoder_hidden, _) = tiny_flex_fixture();
        let device = encoder_hidden.device();
        let max_length = config.generation.max_length as usize;

        let decode_on = |cache: &mut KVCache| {
            let mut steps = Vec::new();
            let tokens = decoder
                .decode_timestamped_with_slot(
                    encoder_hidden.clone(),
                    &config,
                    max_length,
                    cache,
                    None,
                    |step, logits| steps.push((step, logits.to_vec())),
                )
                .expect("decode through the trait");
            (tokens, steps)
        };

        let mut slot = new_cache(1, &device, &config.model);
        let (first_tokens, _) = decode_on(&mut slot);
        slot.reset().expect("reset the slot");
        assert_eq!(slot.len(), 0, "reset returns the committed length to zero");
        let (reset_tokens, reset_steps) = decode_on(&mut slot);

        let mut fresh = new_cache(1, &device, &config.model);
        let (fresh_tokens, fresh_steps) = decode_on(&mut fresh);

        assert_eq!(reset_tokens, fresh_tokens);
        assert_eq!(reset_tokens, first_tokens);
        assert_eq!(reset_steps.len(), fresh_steps.len());
        for ((step_a, logits_a), (step_b, logits_b)) in reset_steps.iter().zip(&fresh_steps) {
            assert_eq!(step_a, step_b);
            assert_eq!(logits_a.len(), logits_b.len());
            for (value_a, value_b) in logits_a.iter().zip(logits_b) {
                assert_eq!(
                    value_a.to_bits(),
                    value_b.to_bits(),
                    "logits after a reset must be bitwise identical to a fresh cache"
                );
            }
        }
    }

    /// Run one decoder forward and read every observed layer and the final
    /// hidden state back to the host.
    fn observed_forward(
        decoder: &WhisperDecoder,
        input: Tensor<2, Int>,
        encoder_hidden: Tensor<3>,
        cache: Option<&mut KVCache>,
    ) -> (Vec<Vec<f32>>, Vec<f32>) {
        let mut layers: Vec<Vec<f32>> = Vec::new();
        let final_hidden = decoder
            .forward_with_layer_observer(input, encoder_hidden, cache, |index, hidden| {
                assert_eq!(index, layers.len(), "observers arrive in layer order");
                layers.push(
                    hidden
                        .clone()
                        .to_data()
                        .try_to_vec_as::<f32>()
                        .expect("read observed layer"),
                );
            })
            .expect("decoder forward");
        let final_hidden = final_hidden
            .to_data()
            .try_to_vec_as::<f32>()
            .expect("read final hidden state");
        (layers, final_hidden)
    }

    /// The batched-versus-incremental numeric rule: per-element absolute
    /// difference at most 2^-8 at every observed layer (four F16 ulps at
    /// magnitude 1; a max_ulp_ratio of at most 4 over 2^-10), no NaN and no
    /// Inf. Returns the largest absolute difference seen.
    fn worst_difference_within_the_numeric_rule(
        label: &str,
        reference: &[f32],
        candidate: &[f32],
    ) -> f64 {
        assert_eq!(reference.len(), candidate.len(), "{label}: element count");
        let mut worst = 0.0_f64;
        for (reference, candidate) in reference.iter().zip(candidate) {
            assert!(
                reference.is_finite() && candidate.is_finite(),
                "{label}: NaN or Inf in a compared tensor"
            );
            worst = worst.max((f64::from(*reference) - f64::from(*candidate)).abs());
        }
        let ulp_ratio = worst / 2.0_f64.powi(-10);
        assert!(
            worst <= 2.0_f64.powi(-8),
            "{label}: per-element difference {worst:e} exceeds 2^-8 (ulp ratio {ulp_ratio})"
        );
        worst
    }

    /// One step's input tensor for a single token id.
    fn one_token(device: &Device, token: u32) -> Tensor<2, Int> {
        Tensor::<2, Int>::from_data(TensorData::new(vec![i64::from(token)], [1, 1]), device)
    }

    /// The bucketed, masked incremental decoder matches the unbucketed
    /// teacher-forced decoder at every length of the checkpoint's 448-position
    /// geometry under the conformance harness's numeric rule: per-element
    /// absolute difference at most 2^-8 at every observed layer (four F16 ulps
    /// at magnitude 1; a max_ulp_ratio of at most 4 over 2^-10), no NaN or Inf.
    /// The final layer-norm difference is recorded and never gated. Every
    /// length 1..=448 runs, crossing the bucket ends 16, 32, 64, 128, 256 and
    /// 448 and ending at the final position.
    #[test]
    fn bucketed_incremental_decode_matches_the_unbucketed_decoder_within_the_numeric_rule() {
        let (decoder, config, encoder_hidden, _) = tiny_flex_fixture_with_capacity(448);
        let device = encoder_hidden.device();
        let d_model = config.model.d_model as usize;
        let capacity = config.model.max_target_positions as usize;
        let vocab_size = config.model.vocab_size as usize;
        let tokens: Vec<u32> = (0..capacity)
            .map(|position| ((position * 3 + 1) % vocab_size) as u32)
            .collect();
        assert_eq!(decoder.block_count() + 1, 2);

        let teacher_ids = Tensor::<2, Int>::from_data(
            TensorData::new(
                tokens
                    .iter()
                    .map(|&token| i64::from(token))
                    .collect::<Vec<_>>(),
                [1, capacity],
            ),
            &device,
        );
        let (teacher_layers, teacher_final) =
            observed_forward(&decoder, teacher_ids, encoder_hidden.clone(), None);

        let mut cache = new_cache(1, &device, &config.model);
        let mut incremental_layers: Vec<Vec<f32>> = vec![Vec::new(); teacher_layers.len()];
        let mut incremental_final = Vec::new();
        for &token in &tokens {
            let (layers, final_hidden) = observed_forward(
                &decoder,
                one_token(&device, token),
                encoder_hidden.clone(),
                Some(&mut cache),
            );
            for (store, layer) in incremental_layers.iter_mut().zip(&layers) {
                assert_eq!(layer.len(), d_model, "a step observes one position");
                store.extend_from_slice(layer);
            }
            incremental_final.extend_from_slice(&final_hidden);
            cache.advance().expect("advance the cache");
        }
        assert_eq!(cache.len(), capacity, "every position fits the capacity");

        for (index, (teacher, incremental)) in
            teacher_layers.iter().zip(&incremental_layers).enumerate()
        {
            let worst = worst_difference_within_the_numeric_rule(
                &format!("layer {index}"),
                teacher,
                incremental,
            );
            println!(
                "layer {index}: max abs diff {worst:e}, max_ulp_ratio {:.4}",
                worst / 2.0_f64.powi(-10)
            );
        }
        let mut final_worst = 0.0_f64;
        for (reference, candidate) in teacher_final.iter().zip(&incremental_final) {
            assert!(reference.is_finite() && candidate.is_finite());
            final_worst = final_worst.max((f64::from(*reference) - f64::from(*candidate)).abs());
        }
        println!("final layer norm (recorded, not gated): max abs diff {final_worst:e}");
    }

    /// Every unfilled bucket position is masked: finite adversarial values in
    /// the tail of the bucket — and past the bucket to the capacity — never
    /// change a step's observed layers or final hidden state. The poisoned
    /// cache stays bitwise identical to the clean one at every length of the
    /// 448-position geometry and across every bucket transition, through
    /// position 448.
    #[test]
    fn adversarial_unfilled_slot_values_never_change_the_decode() {
        let (decoder, config, encoder_hidden, _) = tiny_flex_fixture_with_capacity(448);
        let device = encoder_hidden.device();
        let capacity = config.model.max_target_positions as usize;
        let vocab_size = config.model.vocab_size as usize;
        let tokens: Vec<u32> = (0..capacity)
            .map(|position| ((position * 5 + 3) % vocab_size) as u32)
            .collect();
        let tails = [1.0_f32, -7.5, 64.0];
        let mut clean = new_cache(1, &device, &config.model);
        let mut poisoned = new_cache(1, &device, &config.model);

        for (position, &token) in tokens.iter().enumerate() {
            poisoned
                .fill_unfilled_self_slots(tails[position % tails.len()])
                .expect("poison the unfilled tail");
            let input = one_token(&device, token);
            let (clean_layers, clean_final) = observed_forward(
                &decoder,
                input.clone(),
                encoder_hidden.clone(),
                Some(&mut clean),
            );
            let (poisoned_layers, poisoned_final) =
                observed_forward(&decoder, input, encoder_hidden.clone(), Some(&mut poisoned));
            assert_eq!(clean_layers.len(), poisoned_layers.len());
            for (index, (clean, poisoned)) in clean_layers.iter().zip(&poisoned_layers).enumerate()
            {
                assert_eq!(clean.len(), poisoned.len());
                for (clean, poisoned) in clean.iter().zip(poisoned) {
                    assert_eq!(
                        clean.to_bits(),
                        poisoned.to_bits(),
                        "position {position}: layer {index} differs with a poisoned tail"
                    );
                }
            }
            for (clean, poisoned) in clean_final.iter().zip(&poisoned_final) {
                assert_eq!(
                    clean.to_bits(),
                    poisoned.to_bits(),
                    "position {position}: final hidden state differs with a poisoned tail"
                );
            }
            clean.advance().expect("advance the clean cache");
            poisoned.advance().expect("advance the poisoned cache");
        }
        assert_eq!(clean.len(), capacity);
        assert_eq!(poisoned.len(), capacity);
    }

    /// A reset slot drops every per-window state, including the cross-attention
    /// cache: decoding a second, different window on a reset slot matches a
    /// fresh cache bitwise, token for token and logit for logit. The two
    /// windows' first-step logits differ, so the comparison discriminates.
    #[test]
    fn a_reset_slot_decodes_a_second_window_identically_to_a_fresh_cache() {
        use super::DecodeWithSlot;

        let (decoder, config, encoder_hidden, _) = tiny_flex_fixture();
        let device = encoder_hidden.device();
        let max_length = config.generation.max_length as usize;
        let [batch, seq, d_model] = encoder_hidden.dims();
        let second_window = Tensor::<3>::from_data(
            TensorData::new(
                (0..batch * seq * d_model)
                    .map(|index| ((index % 7) as f32 - 3.0) * 0.25)
                    .collect::<Vec<_>>(),
                [batch, seq, d_model],
            ),
            &device,
        );

        let decode_on = |cache: &mut KVCache, encoder: Tensor<3>| {
            let mut steps = Vec::new();
            let tokens = decoder
                .decode_timestamped_with_slot(
                    encoder,
                    &config,
                    max_length,
                    cache,
                    None,
                    |step, logits| steps.push((step, logits.to_vec())),
                )
                .expect("decode through the trait");
            (tokens, steps)
        };

        let mut slot = new_cache(1, &device, &config.model);
        let (first_tokens, first_steps) = decode_on(&mut slot, encoder_hidden);
        slot.reset().expect("reset the slot");
        assert_eq!(slot.len(), 0, "reset returns the committed length to zero");
        let (second_tokens, second_steps) = decode_on(&mut slot, second_window.clone());

        let mut fresh = new_cache(1, &device, &config.model);
        let (fresh_tokens, fresh_steps) = decode_on(&mut fresh, second_window);

        assert!(!first_steps.is_empty() && !fresh_steps.is_empty());
        assert!(
            first_steps[0].1 != fresh_steps[0].1,
            "the two windows' logits differ, so the reset comparison discriminates"
        );
        assert_eq!(second_tokens, fresh_tokens);
        assert_eq!(second_steps.len(), fresh_steps.len());
        for ((step_a, logits_a), (step_b, logits_b)) in second_steps.iter().zip(&fresh_steps) {
            assert_eq!(step_a, step_b);
            assert_eq!(logits_a.len(), logits_b.len());
            for (value_a, value_b) in logits_a.iter().zip(logits_b) {
                assert_eq!(
                    value_a.to_bits(),
                    value_b.to_bits(),
                    "logits after a reset must be bitwise identical to a fresh cache"
                );
            }
        }
        let _ = first_tokens;
    }

    /// The generation cap counts the forced prompt and is not rounded up: a cap
    /// equal to the prompt returns the prompt without a forward, a cap of 20
    /// positions crosses the 16-position bucket end, a cap at the positional
    /// capacity crosses the 32-position bucket end too, and a cap beyond the
    /// capacity is refused. With the tied output table zeroed every logit is
    /// zero, so the plain greedy path picks the lowest unsuppressed id at each
    /// step: 2 at the first generated position, then 1.
    #[test]
    fn the_generation_cap_counts_the_prompt_and_is_not_rounded_up() {
        let (mut decoder, config, encoder_hidden, _) = tiny_flex_fixture_with_capacity(48);
        let device = encoder_hidden.device();
        let vocab_size = config.model.vocab_size as usize;
        let d_model = config.model.d_model as usize;
        decoder.embed_tokens.weight =
            Param::from_tensor(Tensor::zeros([vocab_size, d_model], (&device, DType::F32)));
        let prefix = config.generation.forced_prefix().expect("prefix");

        let prompt_only =
            greedy_decode_with_length(&decoder, encoder_hidden.clone(), &config, prefix.len())
                .expect("prompt-only decode");
        assert_eq!(
            prompt_only, prefix,
            "a cap equal to the prompt generates nothing"
        );

        let capped = greedy_decode_with_length(&decoder, encoder_hidden.clone(), &config, 20)
            .expect("capped decode");
        assert_eq!(
            capped.len(),
            20,
            "the cap counts the prompt and is not rounded up"
        );
        assert_eq!(&capped[..prefix.len()], prefix.as_slice());
        assert_eq!(capped[prefix.len()], 2);
        assert!(capped[prefix.len() + 1..].iter().all(|&token| token == 1));

        let full = greedy_decode_with_length(&decoder, encoder_hidden.clone(), &config, 48)
            .expect("full-capacity decode");
        assert_eq!(full.len(), 48);
        assert_eq!(full.last(), Some(&1));

        assert!(
            greedy_decode_with_length(&decoder, encoder_hidden, &config, 49).is_err(),
            "a cap beyond the positional capacity is refused"
        );
    }

    /// A decode stops at the end token and publishes no token after it: with
    /// the tied output table zeroed the logits are all zero, so making the
    /// token the path picks at its second generated position the end token
    /// stops the decode there although the cap allows many more positions.
    #[test]
    fn a_greedy_decode_stops_at_eos_and_publishes_no_later_token() {
        let (mut decoder, mut config, encoder_hidden, _) = tiny_flex_fixture_with_capacity(48);
        let device = encoder_hidden.device();
        let vocab_size = config.model.vocab_size as usize;
        let d_model = config.model.d_model as usize;
        decoder.embed_tokens.weight =
            Param::from_tensor(Tensor::zeros([vocab_size, d_model], (&device, DType::F32)));
        let prefix = config.generation.forced_prefix().expect("prefix");

        let running = greedy_decode_with_length(&decoder, encoder_hidden.clone(), &config, 20)
            .expect("decode without a stopping token");
        assert_eq!(&running[..prefix.len() + 2], &[1, 2, 3, 4, 2, 1]);

        config.generation.eos_token_id = 1;
        let stopped = greedy_decode_with_length(&decoder, encoder_hidden, &config, 20)
            .expect("decode that meets the end token");
        assert_eq!(
            stopped,
            vec![1, 2, 3, 4, 2, 1],
            "the decode stops at the end token and publishes no token after it"
        );
        assert!(stopped.len() < 20);
    }

    /// A timestamped slot decode runs to a prompt-inclusive cap that crosses
    /// the 16-position bucket end, and a reset slot decodes again exactly as a
    /// fresh cache. The end token is put on a suppressed id so the zero-logit
    /// decode reaches the cap instead of stopping early.
    #[test]
    fn a_timestamped_slot_decode_crosses_bucket_ends_within_the_prompt_inclusive_cap() {
        use super::DecodeWithSlot;

        let (mut decoder, mut config, encoder_hidden, _) = tiny_flex_fixture_with_capacity(48);
        let device = encoder_hidden.device();
        let vocab_size = config.model.vocab_size as usize;
        let d_model = config.model.d_model as usize;
        decoder.embed_tokens.weight =
            Param::from_tensor(Tensor::zeros([vocab_size, d_model], (&device, DType::F32)));
        config.generation.eos_token_id = 0;
        let prefix = config.generation.timestamped_prefix().expect("prefix");
        let max_length = 20;

        let decode_on = |cache: &mut KVCache| {
            let mut steps = 0usize;
            let tokens = decoder
                .decode_timestamped_with_slot(
                    encoder_hidden.clone(),
                    &config,
                    max_length,
                    cache,
                    None,
                    |_, _| steps += 1,
                )
                .expect("timestamped slot decode");
            (tokens, steps)
        };

        let mut slot = new_cache(1, &device, &config.model);
        let (tokens, steps) = decode_on(&mut slot);
        assert_eq!(tokens.len(), max_length, "the cap counts the prompt");
        assert_eq!(
            steps,
            max_length - prefix.len(),
            "one step per generated token"
        );
        assert_eq!(
            slot.len(),
            max_length - 1,
            "the slot holds every scored position"
        );
        assert_eq!(
            slot.bucket_end(slot.len()).expect("bucket end"),
            32,
            "the decode crossed the 16-position bucket end"
        );

        slot.reset().expect("reset the slot");
        let (reset_tokens, reset_steps) = decode_on(&mut slot);
        let mut fresh = new_cache(1, &device, &config.model);
        let (fresh_tokens, fresh_steps) = decode_on(&mut fresh);
        assert_eq!(reset_tokens, tokens);
        assert_eq!(reset_tokens, fresh_tokens);
        assert_eq!(reset_steps, fresh_steps);
    }

    /// The first generated position is a timestamp at most
    /// `timestamp_begin + max_initial_timestamp_index` = 50365 + 50 = 50415
    /// (`generation/logits_process.py:2044-2050`), and with the field absent
    /// the position carries no upper bound (`:2048`).
    ///
    /// Arithmetic: a text token (100) at 100.0 and a timestamp above the bound
    /// (50416) at 90.0 are both excluded, so the pick is the lowest allowed
    /// timestamp (50365, all remaining at -100.0). Without the field, 50416's
    /// 90.0 wins.
    #[test]
    fn resolved_timestamped_prefix_reads_from_the_committed_record() {
        let generation = WhisperGenerationConfig::from_json_str(COMMITTED_GENERATION_JSON)
            .expect("the committed generation config parses");
        // The timestamped entry point resolves its prefix through this helper.
        let prefix = generation
            .timestamped_prefix()
            .expect("the committed record resolves the timestamped prefix");
        assert_eq!(prefix, vec![50_258, 50_259, 50_360]);
        assert_eq!(
            generation.timestamp_begin().expect("timestamp range"),
            50_365
        );
        // The production prefix still carries the no-timestamps token.
        assert_eq!(
            generation.forced_prefix().expect("the production prefix"),
            vec![50_258, 50_259, 50_360, 50_364]
        );
    }

    #[test]
    fn the_length_cap_counts_the_three_token_prompt() {
        let generation = WhisperGenerationConfig::from_json_str(COMMITTED_GENERATION_JSON)
            .expect("the committed generation config parses");
        let prefix = generation.timestamped_prefix().expect("timestamped prefix");
        let mut calls = 0usize;
        let tokens = greedy_decode_timestamped_with(
            &TimestampedDecodeConstants {
                forced_prefix: &prefix,
                max_length: 448,
                eos_token: generation.eos_token_id,
                suppress_tokens: &[],
                begin_suppress_tokens: &[],
                timestamp_begin: 50_365,
                max_initial_timestamp_index: Some(50),
            },
            |_| {
                calls += 1;
                let mut scores = vec![-10.0_f32; 51_866];
                scores[50_365] = 10.0;
                scores[1_000] = 5.0;
                Ok(scores)
            },
        )
        .expect("the timestamped loop runs");

        assert_eq!(tokens.len(), 448, "the cap counts the prefix");
        assert_eq!(tokens.len() - prefix.len(), 445, "445 generated tokens");
        assert_eq!(calls, 445, "one readback per generated position");
        assert_eq!(
            &tokens[prefix.len()..prefix.len() + 2],
            &[50_365, 1_000],
            "the first timestamp, then text enforced by the pair rule"
        );
    }

    /// Two consecutive timestamp pairs around text: each slice's start and end
    /// are its first and last timestamp's `(token − 50365) × 0.02`, its tokens
    /// include its timestamps and its text excludes them
    /// (`_retrieve_segment`, `models/whisper/generation_whisper.py:1999-2096`).
    ///
    /// Arithmetic: the sequence is [50365, "Hello", " world", 50465, 50465,
    /// " ", "'t", 50565, 50565]. The consecutive pairs at indices (3,4) and
    /// (7,8) give boundaries 4 and 8; the ending is not single (its last two
    /// tokens are timestamps), so the last boundary moves to 9. The slices are
    /// [0..4] → start (50365−50365)×0.02 = 0.0, end (50465−50365)×0.02 = 2.0;
    /// and [4..9] → start 2.0, end (second-to-last 50565−50365)×0.02 = 4.0.
    /// A single trailing timestamp after text closes the last slice at the
    /// decode's end (`:2016`, `:2029-2030`).
    ///
    /// Arithmetic: [50365, 50365, "Hello", " world", 50465] opens with a
    /// consecutive pair (boundary 1) and ends [text, timestamp] (single), so
    /// the last boundary is the sequence's length 5. Slice [0..1] is a
    /// zero-length segment at 0.0; slice [1..5] runs 0.0 → (50465−50365)×0.02
    /// = 2.0 with its closing timestamp.
    /// A lone opening timestamp (no consecutive pair) is one segment from zero
    /// to the last timestamp's position (`_retrieve_segment`'s else branch,
    /// `:2071-2084`).
    ///
    /// Arithmetic: [50365, "Hello", " world", 50465] has no consecutive pair;
    /// the end is (50465−50365)×0.02 = 2.0 and the whole sequence is the
    /// segment.
    /// No timestamp at all: one segment over the whole decode, ending at the
    /// window's length in timestamp units (`:2075`). Arithmetic: 1500 × 0.02 =
    /// 30.0 s for the whole three-thousand-frame window.
    /// A lone `timestamp_begin` also takes the window's length: the reference
    /// keeps the default end when the last timestamp is `timestamp_begin`
    /// itself (`:2076-2077`).
    /// A sequence whose first slice opens with a text token has no time for
    /// that position: `(token − timestamp_begin)` would wrap below zero, so the
    /// builder refuses it by name instead. The sequence [text, 50365, 50365,
    /// text] holds one consecutive pair at index 2, so the first slice
    /// [0..3] starts at the text token 100.
    #[test]
    fn the_first_generated_token_is_a_bounded_timestamp() {
        let generation = WhisperGenerationConfig::from_json_str(COMMITTED_GENERATION_JSON)
            .expect("the committed generation config parses");
        let prefix = generation.timestamped_prefix().expect("timestamped prefix");
        assert_eq!(generation.max_initial_timestamp_index, Some(50));

        let bounded = greedy_decode_timestamped_with(
            &TimestampedDecodeConstants {
                forced_prefix: &prefix,
                max_length: prefix.len() + 1,
                eos_token: generation.eos_token_id,
                suppress_tokens: &[],
                begin_suppress_tokens: &[],
                timestamp_begin: 50_365,
                max_initial_timestamp_index: generation.max_initial_timestamp_index,
            },
            |_| {
                let mut scores = vec![-100.0_f32; 51_866];
                scores[100] = 100.0;
                scores[50_416] = 90.0;
                Ok(scores)
            },
        )
        .expect("the timestamped loop runs");
        assert_eq!(bounded.len(), prefix.len() + 1);
        assert!(
            (50_365..=50_415).contains(&bounded[prefix.len()]),
            "the pick is a timestamp at most 50415, got {}",
            bounded[prefix.len()]
        );

        let unbounded = greedy_decode_timestamped_with(
            &TimestampedDecodeConstants {
                forced_prefix: &prefix,
                max_length: prefix.len() + 1,
                eos_token: generation.eos_token_id,
                suppress_tokens: &[],
                begin_suppress_tokens: &[],
                timestamp_begin: 50_365,
                max_initial_timestamp_index: None,
            },
            |_| {
                let mut scores = vec![-100.0_f32; 51_866];
                scores[100] = 100.0;
                scores[50_416] = 90.0;
                Ok(scores)
            },
        )
        .expect("the timestamped loop runs");
        assert_eq!(
            unbounded[prefix.len()],
            50_416,
            "with the field absent the high timestamp wins"
        );
    }

    #[test]
    fn consecutive_pairs_bound_the_segments() {
        let tokenizer = whisper_tokenizer().expect("the committed tokenizer parses");
        let generated = vec![
            50_365, 15_947, 1_002, 50_465, 50_465, 220, 380, 50_565, 50_585,
        ];
        let segments = build_timestamped_segments(&generated, 50_365, 0.02, 1500.0, &tokenizer)
            .expect("the segments build");

        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].start, 0.0);
        assert_eq!(segments[0].end, 2.0);
        assert_eq!(segments[0].tokens, vec![50_365, 15_947, 1_002, 50_465]);
        assert_eq!(segments[0].text, "Hello world");
        assert_eq!(segments[1].start, 2.0);
        assert_eq!(segments[1].end, 4.0);
        assert_eq!(segments[1].tokens, vec![50_465, 220, 380, 50_565, 50_585]);
        assert_eq!(segments[1].text, " 't");
    }

    #[test]
    fn a_single_trailing_timestamp_closes_the_last_segment() {
        let tokenizer = whisper_tokenizer().expect("the committed tokenizer parses");
        let generated = vec![50_365, 50_365, 15_947, 1_002, 50_465];
        let segments = build_timestamped_segments(&generated, 50_365, 0.02, 1500.0, &tokenizer)
            .expect("the segments build");

        assert_eq!(segments.len(), 2);
        assert_eq!((segments[0].start, segments[0].end), (0.0, 0.0));
        assert_eq!(segments[0].tokens, vec![50_365]);
        assert_eq!((segments[1].start, segments[1].end), (0.0, 2.0));
        assert_eq!(segments[1].tokens, vec![50_365, 15_947, 1_002, 50_465]);
        assert_eq!(segments[1].text, "Hello world");
    }

    #[test]
    fn a_lone_opening_timestamp_spans_from_zero_to_its_position() {
        let tokenizer = whisper_tokenizer().expect("the committed tokenizer parses");
        let generated = vec![50_365, 15_947, 1_002, 50_465];
        let segments = build_timestamped_segments(&generated, 50_365, 0.02, 1500.0, &tokenizer)
            .expect("the segments build");

        assert_eq!(segments.len(), 1);
        assert_eq!((segments[0].start, segments[0].end), (0.0, 2.0));
        assert_eq!(segments[0].tokens, generated);
        assert_eq!(segments[0].text, "Hello world");
    }

    #[test]
    fn no_timestamp_yields_the_window_length() {
        let tokenizer = whisper_tokenizer().expect("the committed tokenizer parses");
        let generated = vec![15_947, 1_002];
        let segments = build_timestamped_segments(&generated, 50_365, 0.02, 1500.0, &tokenizer)
            .expect("the segments build");

        assert_eq!(segments.len(), 1);
        assert_eq!((segments[0].start, segments[0].end), (0.0, 30.0));
        assert_eq!(segments[0].tokens, generated);
        assert_eq!(segments[0].text, "Hello world");
    }

    #[test]
    fn a_lone_timestamp_begin_yields_the_window_length() {
        let tokenizer = whisper_tokenizer().expect("the committed tokenizer parses");
        let generated = vec![50_365];
        let segments = build_timestamped_segments(&generated, 50_365, 0.02, 1500.0, &tokenizer)
            .expect("the segments build");

        assert_eq!(segments.len(), 1);
        assert_eq!((segments[0].start, segments[0].end), (0.0, 30.0));
        assert_eq!(segments[0].tokens, vec![50_365]);
        assert_eq!(segments[0].text, "");
    }

    #[test]
    fn a_text_first_sequence_is_refused_by_name() {
        let tokenizer = whisper_tokenizer().expect("the committed tokenizer parses");
        let generated = vec![100, 50_365, 50_365, 220];
        let error = build_timestamped_segments(&generated, 50_365, 0.02, 1500.0, &tokenizer)
            .expect_err("a text-first slice is refused");

        assert!(
            matches!(
                error,
                DecodeError::TimestampTokenBelowRange {
                    position: 0,
                    token: 100,
                    timestamp_begin: 50_365
                }
            ),
            "the refusal names the id and the range's start: {error:?}"
        );
    }
}
