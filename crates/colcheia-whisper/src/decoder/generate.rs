//! Greedy and beam token generation for Whisper decoder outputs.

use burn::tensor::activation::log_softmax;
use burn::tensor::{Bool, DType, Device, Int, Tensor, TensorData, Transaction};
use colcheia_beam_search::{BeamSearch, BeamSearchConfig, Candidate, Hypothesis};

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

/// The outcome of a [`beam_decode`] run: the selected hypothesis beside the
/// finished set's size when the search ended.
#[derive(Debug, Clone, PartialEq)]
pub struct BeamDecodeOutput {
    /// The best finished hypothesis, or the best active beam when none finished.
    pub hypothesis: Hypothesis,
    /// How many hypotheses the search's finished set held at the end, at most
    /// `num_beams`.
    pub finished_set_size: usize,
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
    validate_request(forced_prefix, max_length, &config.model)?;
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
    let mut cache = KVCache::new(num_beams, &device, &config.model);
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

/// Drive the beam search loop over a step-scoring seam.
///
/// The loop owns the continuation mapping, the cache reorder and the next
/// step's input tokens; `score_step` owns the forward, the cache advance, the
/// device-side reduction and its single readback.
fn beam_decode_with<F>(
    search: &mut BeamSearch,
    cache: &mut KVCache,
    initial_token: u32,
    mut score_step: F,
) -> Result<BeamDecodeOutput, String>
where
    F: FnMut(&[u32], &mut KVCache) -> Result<Vec<Vec<Candidate>>, String>,
{
    let mut input_tokens = vec![initial_token; cache.batch()];
    loop {
        let candidates = score_step(&input_tokens, cache)?;
        let outcome = search.step(&candidates);
        let parents: Vec<usize> = outcome.mapping.iter().map(|m| m.parent).collect();
        cache
            .reorder_beams(&parents)
            .map_err(|error| error.to_string())?;
        if outcome.stopped || outcome.active == 0 {
            break;
        }
        input_tokens = outcome.mapping.into_iter().map(|m| m.token).collect();
    }
    let finished_set_size = search.finished().len();
    Ok(BeamDecodeOutput {
        hypothesis: search.result(),
        finished_set_size,
    })
}

/// Build the `[1, vocabulary]` device mask for a suppression list, or `None`
/// when the list suppresses nothing in the vocabulary.
fn suppression_mask<'a>(
    tokens: impl IntoIterator<Item = &'a u32>,
    vocab_size: usize,
    device: &Device,
) -> Option<Tensor<2, Bool>> {
    let mut mask = vec![false; vocab_size];
    let mut any = false;
    for &token in tokens {
        if let Some(slot) = mask.get_mut(token as usize) {
            *slot = true;
            any = true;
        }
    }
    any.then(|| Tensor::<2, Bool>::from_data(TensorData::new(mask, [1, vocab_size]), device))
}

/// Reduce `(num_beams, 1, vocabulary)` logits to each beam's best `keep`
/// already-suppressed log-softmax candidates, reading scores and indices back
/// in one transaction.
fn beam_candidates(
    logits: Tensor<3>,
    num_beams: usize,
    keep: usize,
    mask: Option<&Tensor<2, Bool>>,
) -> Result<Vec<Vec<Candidate>>, String> {
    let vocab_size = logits.dims()[2];
    if keep > vocab_size {
        return Err(format!(
            "beam candidate count {keep} exceeds vocabulary size {vocab_size}"
        ));
    }
    let logits: Tensor<2> = logits.reshape([num_beams, vocab_size]).cast(DType::F32);
    let mut log_probs = log_softmax(logits, 1);
    if let Some(mask) = mask {
        log_probs = log_probs.mask_fill(mask.clone(), f32::NEG_INFINITY);
    }
    let (values, indices) = log_probs.topk_with_indices(keep, 1);
    // This transaction is the beam step's single device synchronization boundary.
    let mut read = Transaction::default()
        .register(values)
        .register(indices)
        .try_execute()
        .map_err(|error| format!("beam candidates readback: {error}"))?;
    let tokens_data = read.pop().ok_or("missing beam candidate indices")?;
    let scores_data = read.pop().ok_or("missing beam candidate scores")?;
    let scores = scores_data
        .try_into_vec_as::<f32>()
        .map_err(|error| format!("beam candidate scores: {error}"))?;
    let tokens = tokens_data
        .try_into_vec_as::<i64>()
        .map_err(|error| format!("beam candidate indices: {error}"))?;
    if scores.len() != num_beams * keep || tokens.len() != num_beams * keep {
        return Err("beam candidate readback has an unexpected shape".to_owned());
    }
    let mut lists = Vec::with_capacity(num_beams);
    for (row_scores, row_tokens) in scores.chunks_exact(keep).zip(tokens.chunks_exact(keep)) {
        let mut list = Vec::with_capacity(keep);
        for (&token, &log_prob) in row_tokens.iter().zip(row_scores.iter()) {
            let token = u32::try_from(token).map_err(|_| "beam candidate token is negative")?;
            list.push(Candidate { token, log_prob });
        }
        lists.push(list);
    }
    Ok(lists)
}

fn token_batch_tensor(tokens: &[u32], device: &Device) -> Tensor<2, Int> {
    let ids: Vec<i64> = tokens.iter().map(|&token| i64::from(token)).collect();
    let len = ids.len();
    Tensor::<2, Int>::from_data(TensorData::new(ids, [len, 1]), device)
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
    use burn::module::Param;
    use burn::nn::EmbeddingConfig;
    use burn::tensor::{DType, Device, Int, Tensor, TensorData};

    use colcheia_beam_search::{BeamSearch, BeamSearchConfig, Candidate};

    use super::{
        beam_candidates, beam_decode, beam_decode_with, greedy_decode_with,
        greedy_decode_with_length, leading_candidates, suppression_mask,
    };
    use crate::config::{WhisperCheckpointConfig, WhisperGenerationConfig};
    use crate::decoder::{DecoderPositions, KVCache, WhisperDecoder, WhisperDecoderBlock};
    use crate::layernorm_direct;

    /// The committed checkpoint's `config.json`, verbatim.
    const COMMITTED_CONFIG_JSON: &str =
        include_str!("../../tests/fixtures/whisper-large-v3-turbo/config.json");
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

    #[test]
    fn beam_step_excludes_suppressed_tokens() {
        let device = Device::flex();
        // Two beam rows over an 8-token vocabulary; tokens 1 and 3 carry the
        // highest scores in beam 0 and token 1 in beam 1.
        let logits = Tensor::<3>::from_data(
            TensorData::new(
                vec![
                    0.0_f32, 8.0, 6.0, 9.0, 7.0, 5.0, 4.0, 3.0, // beam 0
                    0.0, 10.0, 5.5, 6.5, 4.0, 3.0, 2.0, 1.0, // beam 1
                ],
                [2, 1, 8],
            ),
            &device,
        );
        let mask = suppression_mask(&[1_u32, 3], 8, &device).expect("non-empty mask");

        let lists = beam_candidates(logits, 2, 4, Some(&mask)).expect("beam candidates");

        assert_eq!(lists.len(), 2);
        let beam0_tokens: Vec<u32> = lists[0].iter().map(|c| c.token).collect();
        let beam1_tokens: Vec<u32> = lists[1].iter().map(|c| c.token).collect();
        assert_eq!(beam0_tokens, vec![4, 2, 5, 6]);
        assert_eq!(beam1_tokens, vec![2, 4, 5, 6]);
        for list in &lists {
            assert!(list.iter().all(|c| c.log_prob.is_finite()));
            assert!(list
                .windows(2)
                .all(|pair| pair[0].log_prob >= pair[1].log_prob));
        }
    }

    #[test]
    fn beam_first_step_suppression_reaches_every_beam() {
        let device = Device::flex();
        let suppress = [0_u32];
        let begin_suppress = [1_u32, 2];
        let suppress_mask = suppression_mask(&suppress, 8, &device).expect("suppress mask");
        let first_step_mask =
            suppression_mask(suppress.iter().chain(begin_suppress.iter()), 8, &device)
                .expect("first-step mask");

        // Token 1 is the highest logit in every beam row, token 0 in row 1 and
        // token 2 in row 2; all three are excluded at the first generated step.
        let first_logits = Tensor::<3>::from_data(
            TensorData::new(
                vec![
                    1.0_f32, 9.0, 8.0, 5.0, 4.0, 3.0, 2.0, 0.5, // beam 0
                    8.5, 10.0, 4.0, 6.0, 3.0, 2.0, 1.0, 0.5, // beam 1
                    7.0, 11.0, 8.5, 5.0, 6.5, 3.0, 2.0, 0.5, // beam 2
                ],
                [3, 1, 8],
            ),
            &device,
        );
        let first_lists =
            beam_candidates(first_logits, 3, 2, Some(&first_step_mask)).expect("first step");
        let first_tokens: Vec<Vec<u32>> = first_lists
            .iter()
            .map(|list| list.iter().map(|c| c.token).collect())
            .collect();
        assert_eq!(first_tokens, vec![vec![3, 4], vec![3, 4], vec![4, 3]]);

        // At a later step only `suppress_tokens` applies: tokens 1 and 2 are
        // eligible again in every beam row while token 0 stays excluded.
        let later_logits = Tensor::<3>::from_data(
            TensorData::new(
                vec![
                    9.0_f32, 8.0, 7.0, 5.0, 4.0, 3.0, 2.0, 0.5, // beam 0
                    9.5, 10.0, 4.0, 6.0, 3.0, 2.0, 1.0, 0.5, // beam 1
                    8.5, 11.0, 7.5, 5.0, 4.0, 3.0, 2.0, 0.5, // beam 2
                ],
                [3, 1, 8],
            ),
            &device,
        );
        let later_lists =
            beam_candidates(later_logits, 3, 2, Some(&suppress_mask)).expect("later step");
        let later_tokens: Vec<Vec<u32>> = later_lists
            .iter()
            .map(|list| list.iter().map(|c| c.token).collect())
            .collect();
        assert_eq!(later_tokens, vec![vec![1, 2], vec![1, 3], vec![1, 2]]);
    }

    /// Drive the loop for four steps at width 2 with crafted candidate lists so
    /// the winning hypothesis descends from beam 1 rather than beam 0, and
    /// check every slot's committed cache rows after each step's reorder.
    #[test]
    fn beam_decode_follows_a_beam_other_than_the_first() {
        let device = Device::flex();
        let mut search = BeamSearch::new(BeamSearchConfig {
            num_beams: 2,
            length_penalty: 1.0,
            max_length: 6,
            end_token: 99,
            pad_token: 0,
            prefix: vec![10, 11],
        })
        .expect("valid search");
        let mut cache = KVCache::allocate(2, 1, 1, 8, 1, &device, DType::F32);

        // Prime the prefix's first token, as the production entry point does.
        let prefix_key =
            Tensor::from_data(TensorData::new(vec![10.0_f32, 10.0], [2, 1, 1, 1]), &device);
        let prefix_value =
            Tensor::from_data(TensorData::new(vec![10.0_f32, 10.0], [2, 1, 1, 1]), &device);
        cache
            .write_self(0, prefix_key, prefix_value)
            .expect("prime prefix");
        cache.advance().expect("advance prefix");

        let expected_inputs = [[11_u32, 11], [21, 20], [32, 33], [42, 40]];
        let expected_histories: [&[f32]; 4] = [
            &[10.0, 11.0, 10.0, 11.0],
            // Step 0 expanded both slots from parent 0, then fed [21, 20].
            &[10.0, 11.0, 21.0, 10.0, 11.0, 20.0],
            // Step 1 promoted slot 1 ([10, 11, 20]) into both slots.
            &[10.0, 11.0, 20.0, 32.0, 10.0, 11.0, 20.0, 33.0],
            // Step 2 rotated parent 1 into slot 0 and parent 0 into slot 1.
            &[10.0, 11.0, 20.0, 33.0, 42.0, 10.0, 11.0, 20.0, 32.0, 40.0],
        ];
        let crafted: [Vec<Vec<Candidate>>; 4] = [
            vec![
                vec![
                    Candidate {
                        token: 20,
                        log_prob: -0.5,
                    },
                    Candidate {
                        token: 21,
                        log_prob: -0.1,
                    },
                    Candidate {
                        token: 22,
                        log_prob: -0.9,
                    },
                    Candidate {
                        token: 23,
                        log_prob: -1.0,
                    },
                ],
                vec![
                    Candidate {
                        token: 20,
                        log_prob: -0.5,
                    },
                    Candidate {
                        token: 21,
                        log_prob: -0.1,
                    },
                    Candidate {
                        token: 22,
                        log_prob: -0.9,
                    },
                    Candidate {
                        token: 23,
                        log_prob: -1.0,
                    },
                ],
            ],
            vec![
                vec![
                    Candidate {
                        token: 30,
                        log_prob: -0.50,
                    },
                    Candidate {
                        token: 31,
                        log_prob: -0.60,
                    },
                ],
                vec![
                    Candidate {
                        token: 32,
                        log_prob: -0.01,
                    },
                    Candidate {
                        token: 33,
                        log_prob: -0.08,
                    },
                ],
            ],
            vec![
                vec![
                    Candidate {
                        token: 40,
                        log_prob: -0.10,
                    },
                    Candidate {
                        token: 41,
                        log_prob: -0.50,
                    },
                ],
                vec![
                    Candidate {
                        token: 42,
                        log_prob: -0.02,
                    },
                    Candidate {
                        token: 43,
                        log_prob: -0.50,
                    },
                ],
            ],
            vec![
                vec![
                    Candidate {
                        token: 99,
                        log_prob: -0.05,
                    },
                    Candidate {
                        token: 44,
                        log_prob: -0.50,
                    },
                ],
                vec![
                    Candidate {
                        token: 46,
                        log_prob: -0.20,
                    },
                    Candidate {
                        token: 47,
                        log_prob: -0.30,
                    },
                ],
            ],
        ];

        let mut step = 0;
        let result = beam_decode_with(&mut search, &mut cache, 11, |input_tokens, cache| {
            assert_eq!(input_tokens, expected_inputs[step], "step {step} inputs");
            assert_eq!(cache.len(), step + 1, "step {step} cache length");
            let row: Vec<f32> = input_tokens.iter().map(|&t| t as f32).collect();
            let key = Tensor::from_data(TensorData::new(row.clone(), [2, 1, 1, 1]), &device);
            let value = Tensor::from_data(TensorData::new(row, [2, 1, 1, 1]), &device);
            let (keys, _) = cache.write_self(0, key, value).expect("step cache write");
            cache.advance().expect("step cache advance");
            let committed = keys
                .narrow(2, 0, cache.len())
                .to_data()
                .try_to_vec::<f32>()
                .expect("committed rows");
            assert_eq!(
                committed, expected_histories[step],
                "step {step} slots must hold their parent's rows after reorder"
            );
            let lists = crafted[step].clone();
            step += 1;
            Ok(lists)
        })
        .expect("beam decode");

        assert_eq!(step, 4);
        assert_eq!(result.hypothesis.tokens, vec![20, 33, 42, 99]);
        assert!((result.hypothesis.normalized_score - -0.1625).abs() < 1e-6);
        // The fourth step reaches the length cap, so both top-ranked
        // candidates join the finished set.
        assert_eq!(result.finished_set_size, search.finished().len());
        assert_eq!(result.finished_set_size, 2);
    }

    /// The tiny one-block decoder on the host `flex` backend shared by the
    /// end-to-end beam tests: committed configuration tables, reduced model
    /// dimensions, an eight-token vocabulary and a six-position cap.
    fn tiny_flex_fixture() -> (WhisperDecoder, WhisperCheckpointConfig, Tensor<3>, Vec<u32>) {
        let device = Device::flex();
        let mut model = crate::config::WhisperModelConfig::from_json_str(COMMITTED_CONFIG_JSON)
            .expect("committed model config");
        model.d_model = 4;
        model.decoder_ffn_dim = 8;
        model.decoder_attention_heads = 2;
        model.decoder_layers = 1;
        model.vocab_size = 8;
        model.max_target_positions = 16;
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

    /// `beam_decode` reports the finished set's size at the end of the search:
    /// no larger than the beam width on the host backend, and equal to what
    /// the search itself holds in `finished()`.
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
        let output = beam_decode_with(&mut search, &mut cache, 4, |_input, _cache| {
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

    /// The cache controls at a two-row beam batch on the host `flex` backend:
    /// poisoned and clean incremental steps are bitwise equal at every step's
    /// final hidden state, the first step is bitwise equal to a `[2, 1]`
    /// teacher-forced forward, and the `[2, positions]` teacher-forced pass
    /// agrees with the incremental decode within 2^-8.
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
            let mut cache = KVCache::new(batch, &device, &config.model);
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
}
