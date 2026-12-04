//! Greedy token generation for Whisper decoder outputs.

use burn::tensor::{Device, Int, Tensor, TensorData};

use super::cache::KVCache;
use super::{WhisperDecoder, EOS_TOKEN, MAX_TARGET_POSITIONS};

const SUPPRESS_TOKENS: &[u32] = &[
    1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92, 93, 359,
    503, 522, 542, 873, 893, 902, 918, 922, 931, 1350, 1853, 1982, 2460, 2627, 3246, 3253, 3268,
    3536, 3846, 3961, 4183, 4667, 6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938, 12033, 12331,
    12562, 13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075, 21675, 22520,
    26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470, 36865, 42863, 47425, 49870, 50254,
    50258, 50359, 50360, 50361, 50362, 50363,
];
const BEGIN_SUPPRESS_TOKENS: &[u32] = &[220, 50257];

/// Generate tokens from an encoder output using incremental self- and cross-attention caches.
///
/// The decoder consumes the prefix and previously generated tokens one at a time. Each
/// generation step enqueues one incremental forward, projects its final hidden state, performs
/// one explicit device sync, and reads the logits for deterministic argmax selection.
///
/// # Errors
///
/// Returns an error if the prefix or length is invalid, a decoder forward/cache operation fails,
/// device synchronization fails, or no unsuppressed finite argmax candidate remains.
pub fn greedy_decode(
    decoder: &WhisperDecoder,
    encoder_hidden_states: Tensor<3>,
    forced_prefix: &[u32],
    max_length: usize,
) -> Result<Vec<u32>, String> {
    validate_request(forced_prefix, max_length)?;
    if max_length == forced_prefix.len() {
        return Ok(forced_prefix.to_vec());
    }

    let device = encoder_hidden_states.device();
    let mut cache = KVCache::new(1, &device);
    let mut prefix_prefilled = false;
    greedy_decode_with(
        forced_prefix,
        max_length,
        EOS_TOKEN,
        SUPPRESS_TOKENS,
        BEGIN_SUPPRESS_TOKENS,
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

fn validate_request(forced_prefix: &[u32], max_length: usize) -> Result<(), String> {
    if forced_prefix.is_empty() {
        return Err("forced decoder prefix must not be empty".to_owned());
    }
    if forced_prefix
        .iter()
        .any(|token| *token as usize >= super::VOCAB_SIZE)
    {
        return Err("forced decoder prefix contains an out-of-vocabulary token".to_owned());
    }
    if max_length < forced_prefix.len() || max_length > MAX_TARGET_POSITIONS {
        return Err(format!(
            "maximum decoder length must be between prefix length {} and {MAX_TARGET_POSITIONS}",
            forced_prefix.len()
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
    mut score_next: F,
) -> Result<Vec<u32>, String>
where
    F: FnMut(u32) -> Result<Vec<f32>, String>,
{
    validate_request(forced_prefix, max_length)?;
    let mut tokens = forced_prefix.to_vec();

    while tokens.len() < max_length {
        let input_token = *tokens
            .last()
            .ok_or("forced decoder prefix must not be empty")?;
        let logits = score_next(input_token)?;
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
    use super::greedy_decode_with;

    #[test]
    fn greedy_generation_breaks_ties_by_lowest_token_id_and_stops_on_eos() {
        let prefix = [100, 101];
        let mut scored = Vec::new();
        let tokens = greedy_decode_with(&prefix, 8, 3, &[0], &[2], |input| {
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
        let tokens = greedy_decode_with(&[5, 6], 4, 99, &[], &[], |_| Ok(vec![0.0, 0.0, 0.0, 1.0]))
            .expect("greedy generation");

        assert_eq!(tokens, vec![5, 6, 3, 3]);
    }

    #[test]
    fn greedy_generation_rejects_empty_prefix_and_unusable_logits() {
        assert!(greedy_decode_with(&[], 4, 3, &[], &[], |_| Ok(vec![0.0])).is_err());
        assert!(greedy_decode_with(&[0], 2, 3, &[0, 1], &[], |_| Ok(vec![0.0, 1.0])).is_err());
    }
}
