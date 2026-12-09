//! Greedy token generation for Whisper decoder outputs.

use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::config::{WhisperCheckpointConfig, WhisperModelConfig};

use super::cache::KVCache;
use super::WhisperDecoder;

type StepObserver<'a> = dyn FnMut(usize, &[f32], &[(u32, f32)]) + 'a;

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
    validate_request(&forced_prefix, max_length, &config.model)?;
    if max_length == forced_prefix.len() {
        return Ok(forced_prefix);
    }

    let device = encoder_hidden_states.device();
    let mut cache = KVCache::new(1, &device, &config.model);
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
    validate_request(&forced_prefix, max_length, &config.model)?;
    if max_length == forced_prefix.len() {
        return Ok(forced_prefix);
    }

    let device = encoder_hidden_states.device();
    let mut cache = KVCache::new(1, &device, &config.model);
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

/// Return the two highest finite, unsuppressed logits for one generation step.
///
/// The first-step suppression list is applied only when `first_step` is true;
/// ties select lower token ids, matching [`argmax_suppressed`].
fn leading_candidates(
    logits: &[f32],
    suppress_tokens: &[u32],
    begin_suppress_tokens: &[u32],
    first_step: bool,
) -> Vec<(u32, f32)> {
    let mut leading = Vec::with_capacity(2);
    for (index, &value) in logits.iter().enumerate() {
        let Ok(token) = u32::try_from(index) else {
            break;
        };
        if suppress_tokens.contains(&token)
            || (first_step && begin_suppress_tokens.contains(&token))
            || !value.is_finite()
        {
            continue;
        }

        let position = leading
            .iter()
            .position(|(best_token, best_value): &(u32, f32)| {
                value > *best_value || (value == *best_value && token < *best_token)
            })
            .unwrap_or(leading.len());
        if position < 2 {
            leading.insert(position, (token, value));
            leading.truncate(2);
        }
    }
    leading
}

fn validate_request(
    forced_prefix: &[u32],
    max_length: usize,
    model: &WhisperModelConfig,
) -> Result<(), String> {
    if forced_prefix.is_empty() {
        return Err("forced decoder prefix must not be empty".to_owned());
    }
    if forced_prefix
        .iter()
        .any(|token| *token as usize >= model.vocab_size as usize)
    {
        return Err("forced decoder prefix contains an out-of-vocabulary token".to_owned());
    }
    if max_length < forced_prefix.len() || max_length > model.max_target_positions as usize {
        return Err(format!(
            "maximum decoder length must be between prefix length {} and {}",
            forced_prefix.len(),
            model.max_target_positions
        ));
    }
    Ok(())
}

fn token_tensor(token: u32, device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(vec![i64::from(token)], [1, 1]), device)
}

fn greedy_decode_with<F>(
    forced_prefix: &[u32],
    max_length: usize,
    eos_token: u32,
    suppress_tokens: &[u32],
    begin_suppress_tokens: &[u32],
    mut observe: Option<&mut StepObserver<'_>>,
    mut score_next: F,
) -> Result<Vec<u32>, String>
where
    F: FnMut(u32) -> Result<Vec<f32>, String>,
{
    if forced_prefix.is_empty() {
        return Err("forced decoder prefix must not be empty".to_owned());
    }
    let mut tokens = forced_prefix.to_vec();

    while tokens.len() < max_length {
        let input_token = *tokens
            .last()
            .ok_or("forced decoder prefix must not be empty")?;
        let logits = score_next(input_token)?;
        if let Some(observer) = observe.as_deref_mut() {
            let step = tokens.len() - forced_prefix.len();
            let leading =
                leading_candidates(&logits, suppress_tokens, begin_suppress_tokens, step == 0);
            observer(step, &logits, &leading);
        }
        let suppress_begin = tokens.len() == forced_prefix.len();
        let next_token = argmax_suppressed(
            &logits,
            suppress_tokens,
            if suppress_begin {
                begin_suppress_tokens
            } else {
                &[]
            },
        )?;
        tokens.push(next_token);
        if next_token == eos_token {
            break;
        }
    }

    Ok(tokens)
}

fn argmax_suppressed(
    logits: &[f32],
    suppress_tokens: &[u32],
    begin_suppress_tokens: &[u32],
) -> Result<u32, String> {
    let mut best = None;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in logits.iter().enumerate() {
        let token = u32::try_from(index).map_err(|_| "logit index is outside u32 range")?;
        if suppress_tokens.contains(&token) || begin_suppress_tokens.contains(&token) {
            continue;
        }
        if !value.is_finite() {
            continue;
        }
        if value > best_value {
            best = Some(token);
            best_value = value;
        }
    }
    best.ok_or_else(|| "all decoder tokens are suppressed or have invalid logits".to_owned())
}

#[cfg(test)]
mod tests {
    use super::{greedy_decode_with, leading_candidates};
    use crate::config::WhisperGenerationConfig;

    /// The committed checkpoint's `generation_config.json`, verbatim.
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

    #[test]
    fn greedy_generation_breaks_ties_by_lowest_token_id_and_stops_on_eos() {
        let prefix = [100, 101];
        let mut scored = Vec::new();
        let tokens = greedy_decode_with(&prefix, 8, 3, &[0], &[2], None, |input| {
            scored.push(input);
            match scored.len() {
                1 => Ok(vec![10.0, 9.0, 9.0, 9.0]),
                _ => Ok(vec![0.0, 0.0, 0.0, 5.0]),
            }
        })
        .expect("greedy generation");

        assert_eq!(tokens, vec![100, 101, 1, 3]);
        assert_eq!(scored, vec![101, 1]);
    }

    #[test]
    fn greedy_generation_stops_at_total_sequence_length() {
        let tokens = greedy_decode_with(&[5, 6], 4, 99, &[], &[], None, |_| {
            Ok(vec![0.0, 0.0, 0.0, 1.0])
        })
        .expect("greedy generation");

        assert_eq!(tokens, vec![5, 6, 3, 3]);
    }

    #[test]
    fn greedy_generation_rejects_empty_prefix_and_unusable_logits() {
        assert!(greedy_decode_with(&[], 4, 3, &[], &[], None, |_| Ok(vec![0.0])).is_err());
        assert!(
            greedy_decode_with(&[0], 2, 3, &[0, 1], &[], None, |_| Ok(vec![0.0, 1.0])).is_err()
        );
    }

    #[test]
    fn observer_receives_the_logits_used_for_each_argmax_without_changing_tokens() {
        let prefix = [10, 11];
        let mut observed = Vec::new();
        let make_scores = || {
            let mut step = 0;
            move |_| {
                step += 1;
                Ok(if step == 1 {
                    vec![0.0, 3.0, 2.0]
                } else {
                    vec![0.0, 1.0, 4.0]
                })
            }
        };
        let tokens = greedy_decode_with(&prefix, 4, 99, &[], &[], None, make_scores())
            .expect("unobserved generation");
        let observed_tokens = greedy_decode_with(
            &prefix,
            4,
            99,
            &[],
            &[],
            Some(&mut |step, logits, _leading| observed.push((step, logits.to_vec()))),
            make_scores(),
        )
        .expect("observed generation");

        assert_eq!(observed_tokens, tokens);
        assert_eq!(
            observed,
            vec![(0, vec![0.0, 3.0, 2.0]), (1, vec![0.0, 1.0, 4.0])]
        );
    }

    #[test]
    fn leading_candidates_apply_step_suppression_and_lowest_id_ties() {
        let logits = [9.0, 5.0, 5.0, f32::NAN, 7.0];
        let candidates = leading_candidates(&logits, &[0, 4], &[1], true);
        assert_eq!(candidates, vec![(2, 5.0)]);
        let later = leading_candidates(&logits, &[0, 4], &[1], false);
        assert_eq!(later, vec![(1, 5.0), (2, 5.0)]);
    }
}
