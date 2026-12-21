//! Greedy and beam token generation for Whisper decoder outputs.

use burn::tensor::Tensor;
use colcheia_beam_search::{BeamSearch, BeamSearchConfig};
use colcheia_executor::decode::{
    beam_candidates, beam_decode_with, greedy_decode_timestamped_captured_observed,
    greedy_decode_with, observe_timestamped_event, suppression_mask, token_batch_tensor,
    token_tensor, validate_request, BeamDecodeOutput, DecodeWithSlot, LogitMarginCapture,
    TimestampedDecodeEvent,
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
    )?;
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
    )?;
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
/// That loop is the reference's timestamped greedy path. When the environment
/// variable `CONFORM_LOGIT_MARGINS` names a file, each step appends one JSON
/// line of its logit margins to it (the chosen id and the eight highest ids
/// before and after the suppression and timestamp rules); unset, nothing is
/// written and the ids are unchanged.
///
/// # Errors
///
/// As [`greedy_decode`], plus an error when the record carries no
/// `no_timestamps_token_id` (the timestamp range has no start), and the
/// capture's open or write failure when the diagnostic variable is set.
pub fn greedy_decode_timestamped(
    decoder: &WhisperDecoder,
    encoder_hidden_states: Tensor<3>,
    config: &WhisperCheckpointConfig,
) -> Result<Vec<u32>, String> {
    greedy_decode_timestamped_with_length(
        decoder,
        encoder_hidden_states,
        config,
        config.generation.max_length as usize,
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
) -> Result<Vec<u32>, String> {
    greedy_decode_timestamped_with_timing_observer(
        decoder,
        encoder_hidden_states,
        config,
        max_length,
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
    )?;
    if max_length == prefix.len() {
        return Ok(prefix);
    }

    let device = encoder_hidden_states.device();
    let observer = RefCell::new(observe);
    observe_timestamped_event(&observer, TimestampedDecodeEvent::CacheStart);
    let mut cache = new_cache(1, &device, &config.model);
    observe_timestamped_event(&observer, TimestampedDecodeEvent::CacheReady);
    let mut prefix_prefilled = false;
    let mut capture = LogitMarginCapture::from_env()?;
    observe_timestamped_event(&observer, TimestampedDecodeEvent::LoopStart);
    let result = greedy_decode_timestamped_captured_observed(
        &prefix,
        max_length,
        config.generation.eos_token_id,
        &config.generation.suppress_tokens,
        &config.generation.begin_suppress_tokens,
        timestamp_begin,
        config.generation.max_initial_timestamp_index,
        capture.as_mut(),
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
    result
}

impl DecodeWithSlot for WhisperDecoder {
    type Config = WhisperCheckpointConfig;

    fn decode_timestamped_with_slot<F>(
        &self,
        encoder_hidden_states: Tensor<3>,
        config: &WhisperCheckpointConfig,
        max_length: usize,
        cache: &mut KVCache,
        mut observe: F,
    ) -> Result<Vec<u32>, DecodeError>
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
        )
        .map_err(DecodeError::Request)?;
        if max_length == prefix.len() {
            return Ok(prefix);
        }

        let device = encoder_hidden_states.device();
        let observer = std::cell::RefCell::new(|_: TimestampedDecodeEvent| {});
        let mut prefix_prefilled = false;
        let mut capture = LogitMarginCapture::from_env().map_err(DecodeError::Capture)?;
        greedy_decode_timestamped_captured_observed(
            &prefix,
            max_length,
            config.generation.eos_token_id,
            &config.generation.suppress_tokens,
            &config.generation.begin_suppress_tokens,
            timestamp_begin,
            config.generation.max_initial_timestamp_index,
            capture.as_mut(),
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
        .map_err(DecodeError::Decode)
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
    )?;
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

    beam_decode_with(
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
            beam_candidates(logits, num_beams, keep, mask)
        },
    )
}
