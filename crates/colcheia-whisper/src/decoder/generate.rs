//! Greedy and beam token generation for Whisper decoder outputs.

use burn::tensor::activation::log_softmax;
use burn::tensor::{Bool, DType, Device, Int, Tensor, TensorData, Transaction};
use colcheia_beam_search::{BeamSearch, BeamSearchConfig, Candidate, Hypothesis};

use crate::config::{WhisperCheckpointConfig, WhisperModelConfig};
use crate::error::DecodeError;

use super::cache::KVCache;
use super::tokenizer::WhisperTokenizer;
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
    validate_request(&prefix, max_length, &config.model)?;
    if max_length == prefix.len() {
        return Ok(prefix);
    }

    let device = encoder_hidden_states.device();
    let observer = RefCell::new(observe);
    observe_timestamped_event(&observer, TimestampedDecodeEvent::CacheStart);
    let mut cache = KVCache::new(1, &device, &config.model);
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

/// One timing boundary in the timestamped greedy decode loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimestampedDecodeEvent {
    /// KV-cache allocation begins.
    CacheStart,
    /// KV-cache allocation is complete.
    CacheReady,
    /// The timestamped prefix begins filling the cache.
    PrefixStart,
    /// The timestamped prefix has filled the cache.
    PrefixComplete,
    /// The generated-token loop begins after cache setup.
    LoopStart,
    /// The generated-token loop has ended.
    LoopComplete,
    /// One generated step's decoder work and logits readback begin.
    StepDeviceStart { step: usize },
    /// One generated step's decoder work and logits readback are complete.
    StepDeviceComplete { step: usize },
    /// One generated step's host-side selection begins after readback.
    StepHostStart { step: usize },
    /// One generated step's host-side selection is complete.
    StepHostComplete { step: usize },
}

fn observe_timestamped_event<F>(observer: &std::cell::RefCell<F>, event: TimestampedDecodeEvent)
where
    F: FnMut(TimestampedDecodeEvent),
{
    (observer.borrow_mut())(event);
}

/// A decoder that runs the served timestamped greedy decode on an
/// externally allocated cache slot.
///
/// The one decode entry this trait's method adds beside the free functions
/// binds a slot the caller owns instead of allocating a cache inside the
/// call, so a second call reuses the executor-allocated slot. The decode
/// setup — the timestamped prefix, the timestamp range, the request
/// validation and the cache binding — is written once in the
/// implementation.
pub trait DecodeWithSlot {
    /// Generate tokens from an encoder output on `cache` with the reference's
    /// timestamp rules.
    ///
    /// The prefix and the timestamp range resolve from `config` once, the
    /// request is validated once, and `cache` is bound as the decode's
    /// incremental state instead of a cache being allocated inside the call.
    /// `observe` receives each generated step's index and read-back logits,
    /// before the suppression lists and the timestamp rules; the suppression
    /// lists, the timestamp rules and the end token come from `config`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] when the record cannot resolve the prefix or
    /// the timestamp range, the request is refused, a decoder forward, cache
    /// or read-back operation fails, no unsuppressed finite candidate
    /// remains, or the optional margin capture cannot be opened or written.
    fn decode_timestamped_with_slot<F>(
        &self,
        encoder_hidden_states: Tensor<3>,
        config: &WhisperCheckpointConfig,
        max_length: usize,
        cache: &mut KVCache,
        observe: F,
    ) -> Result<Vec<u32>, DecodeError>
    where
        F: FnMut(usize, &[f32]);
}

impl DecodeWithSlot for WhisperDecoder {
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
        let prefix = config
            .generation
            .timestamped_prefix()
            .map_err(|source| DecodeError::Config { source })?;
        let timestamp_begin = config
            .generation
            .timestamp_begin()
            .map_err(|source| DecodeError::Config { source })?;
        validate_request(&prefix, max_length, &config.model).map_err(DecodeError::Request)?;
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

/// How many leading logits the margin capture keeps per step.
const LOGIT_MARGIN_DEPTH: usize = 8;

/// An inert, opt-in capture of one step's logits for boundary diagnostics.
///
/// When the environment variable `CONFORM_LOGIT_MARGINS` names a file, each
/// timestamped decode appends one JSON line per generated step: the step index
/// counted after the prefix, the chosen id, and the eight highest ids with
/// their logits, both as argmax sees them (after the suppression lists and the
/// timestamp rules) and as they were read back. Unset, no line is written and
/// the loop's ids and allocations are unchanged.
struct LogitMarginCapture {
    file: std::fs::File,
}

impl LogitMarginCapture {
    /// Open the capture at `path`, appending to whatever the file holds.
    fn open(path: &std::path::Path) -> Result<Self, String> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|error| {
                format!("open the logit-margin capture {}: {error}", path.display())
            })?;
        Ok(Self { file })
    }

    /// Open the capture when `CONFORM_LOGIT_MARGINS` names a file.
    fn from_env() -> Result<Option<Self>, String> {
        let Some(path) = std::env::var_os("CONFORM_LOGIT_MARGINS") else {
            return Ok(None);
        };
        Self::open(std::path::Path::new(&path)).map(Some)
    }

    /// Append one step's line. Nothing is buffered: the line reaches the file
    /// before the next step runs, so a stopped decode leaves its lines behind.
    fn append(
        &mut self,
        step: usize,
        chosen: u32,
        processed: &[(u32, f32)],
        raw: &[(u32, f32)],
    ) -> Result<(), String> {
        use std::fmt::Write as _;
        use std::io::Write as _;

        let mut line = String::with_capacity(48 + 24 * (processed.len() + raw.len()));
        write!(
            line,
            "{{\"step\":{step},\"chosen\":{chosen},\"processed\":["
        )
        .map_err(|error| error.to_string())?;
        append_entries(&mut line, processed)?;
        line.push_str("],\"raw\":[");
        append_entries(&mut line, raw)?;
        line.push_str("]}");
        writeln!(self.file, "{line}")
            .map_err(|error| format!("write the logit-margin capture: {error}"))
    }
}

/// Append `{"id":…,"logit":…}` entries, comma separated.
fn append_entries(line: &mut String, entries: &[(u32, f32)]) -> Result<(), String> {
    use std::fmt::Write as _;

    for (position, (id, logit)) in entries.iter().enumerate() {
        if position > 0 {
            line.push(',');
        }
        write!(line, "{{\"id\":{id},\"logit\":{logit}}}").map_err(|error| error.to_string())?;
    }
    Ok(())
}

/// The `count` highest finite logits with their token ids, ties to the lower
/// id, in the order [`leading_candidates`] uses.
fn top_logits(logits: &[f32], count: usize) -> Vec<(u32, f32)> {
    let mut leading: Vec<(u32, f32)> = Vec::with_capacity(count);
    for (index, &value) in logits.iter().enumerate() {
        let Ok(token) = u32::try_from(index) else {
            break;
        };
        if !value.is_finite() {
            continue;
        }
        let position = leading
            .iter()
            .position(|&(best_token, best_value)| {
                value > best_value || (value == best_value && token < best_token)
            })
            .unwrap_or(leading.len());
        if position < count {
            leading.insert(position, (token, value));
            leading.truncate(count);
        }
    }
    leading
}

/// Drive the timestamped loop over a step-scoring seam.
///
/// `score_next` returns the step's read-back logits — exactly one call per
/// generated position — and the suppression lists and the six rules run on
/// that same tensor. Ties select the lower token id, as [`argmax_suppressed`]
/// does for the production loop. This seam installs no capture: the
/// diagnostic is the environment-driven entry points' alone, and the seam
/// itself exists for this module's tests.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn greedy_decode_timestamped_with<F>(
    forced_prefix: &[u32],
    max_length: usize,
    eos_token: u32,
    suppress_tokens: &[u32],
    begin_suppress_tokens: &[u32],
    timestamp_begin: u32,
    max_initial_timestamp_index: Option<u32>,
    score_next: F,
) -> Result<Vec<u32>, String>
where
    F: FnMut(u32) -> Result<Vec<f32>, String>,
{
    greedy_decode_timestamped_captured(
        forced_prefix,
        max_length,
        eos_token,
        suppress_tokens,
        begin_suppress_tokens,
        timestamp_begin,
        max_initial_timestamp_index,
        None,
        score_next,
    )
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
#[allow(clippy::too_many_arguments)]
fn greedy_decode_timestamped_captured<F>(
    forced_prefix: &[u32],
    max_length: usize,
    eos_token: u32,
    suppress_tokens: &[u32],
    begin_suppress_tokens: &[u32],
    timestamp_begin: u32,
    max_initial_timestamp_index: Option<u32>,
    capture: Option<&mut LogitMarginCapture>,
    mut score_next: F,
) -> Result<Vec<u32>, String>
where
    F: FnMut(u32) -> Result<Vec<f32>, String>,
{
    let observer = std::cell::RefCell::new(|_: TimestampedDecodeEvent| {});
    greedy_decode_timestamped_captured_observed(
        forced_prefix,
        max_length,
        eos_token,
        suppress_tokens,
        begin_suppress_tokens,
        timestamp_begin,
        max_initial_timestamp_index,
        capture,
        &observer,
        |_step, input_token| score_next(input_token),
    )
}

/// The timestamped greedy loop's one body, with a boundary observer installed.
///
/// `greedy_decode_timestamped_captured` is this body with a no-op observer;
/// the observed decode entry passes the real one. The loop brackets the scored
/// closure with the step's device events: the closure is the step's device
/// work (the incremental forward, the logits projection and the blocking
/// readback that synchronizes the step), and the span the loop opens after it
/// is the step's host work (the two top-logit lists the capture may take, the
/// suppression lists, the timestamp rules and the argmax). Both spans close on
/// the error path too, so a failed step leaves the observer with a balanced
/// sequence.
#[allow(clippy::too_many_arguments)]
fn greedy_decode_timestamped_captured_observed<F, O>(
    forced_prefix: &[u32],
    max_length: usize,
    eos_token: u32,
    suppress_tokens: &[u32],
    begin_suppress_tokens: &[u32],
    timestamp_begin: u32,
    max_initial_timestamp_index: Option<u32>,
    mut capture: Option<&mut LogitMarginCapture>,
    observer: &std::cell::RefCell<O>,
    mut score_next: F,
) -> Result<Vec<u32>, String>
where
    F: FnMut(usize, u32) -> Result<Vec<f32>, String>,
    O: FnMut(TimestampedDecodeEvent),
{
    if forced_prefix.is_empty() {
        return Err("forced decoder prefix must not be empty".to_owned());
    }
    let mut tokens = forced_prefix.to_vec();

    while tokens.len() < max_length {
        let input_token = *tokens
            .last()
            .ok_or("forced decoder prefix must not be empty")?;
        let step = tokens.len() - forced_prefix.len();
        observe_timestamped_event(observer, TimestampedDecodeEvent::StepDeviceStart { step });
        let scores = score_next(step, input_token);
        observe_timestamped_event(
            observer,
            TimestampedDecodeEvent::StepDeviceComplete { step },
        );
        let mut logits = scores?;
        if logits.len() <= timestamp_begin as usize {
            return Err(format!(
                "the read-back logits hold {} entries, but the timestamp range starts at {timestamp_begin}",
                logits.len()
            ));
        }
        observe_timestamped_event(observer, TimestampedDecodeEvent::StepHostStart { step });
        let raw_top = capture
            .as_ref()
            .map(|_| top_logits(&logits, LOGIT_MARGIN_DEPTH));
        let first_position = tokens.len() == forced_prefix.len();
        apply_suppression_lists(
            &mut logits,
            suppress_tokens,
            begin_suppress_tokens,
            first_position,
        );
        apply_timestamp_rules(
            &mut logits,
            &tokens[forced_prefix.len()..],
            timestamp_begin,
            eos_token,
            max_initial_timestamp_index,
        );
        let selected: Result<u32, String> = (|| {
            let next_token = argmax_suppressed(&logits, &[], &[])?;
            if let Some(capture) = capture.as_deref_mut() {
                let processed = top_logits(&logits, LOGIT_MARGIN_DEPTH);
                capture.append(
                    step,
                    next_token,
                    &processed,
                    raw_top.as_deref().unwrap_or(&[]),
                )?;
            }
            Ok(next_token)
        })();
        observe_timestamped_event(observer, TimestampedDecodeEvent::StepHostComplete { step });
        let next_token = selected?;
        tokens.push(next_token);
        if next_token == eos_token {
            break;
        }
    }

    Ok(tokens)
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

/// Drives the beam search loop over the score-step seam.
///
/// The loop owns continuation mapping, cache reorder and the next step's
/// input tokens; `score_step` owns forward evaluation, cache advance,
/// device-side reduction and the single readback.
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
        let outcome = search
            .step(&candidates)
            .map_err(|error| error.to_string())?;
        let parents: Vec<usize> = outcome
            .mapping
            .iter()
            .map(|mapping| mapping.parent)
            .collect();
        cache
            .reorder_beams(&parents)
            .map_err(|error| error.to_string())?;
        if outcome.stopped || outcome.active == 0 {
            break;
        }
        input_tokens = outcome
            .mapping
            .into_iter()
            .map(|mapping| mapping.token)
            .collect();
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

/// Apply the checkpoint's suppression lists to one step's logits, as the
/// reference's `SuppressTokensLogitsProcessor` (every step) and
/// `SuppressTokensAtBeginLogitsProcessor` (the first generated position) do:
/// the listed ids are set to negative infinity before any timestamp rule reads
/// the scores (`models/whisper/generation_whisper.py:1804-1822` at
/// transformers 4.57.3 in the pinned reference image).
fn apply_suppression_lists(
    logits: &mut [f32],
    suppress_tokens: &[u32],
    begin_suppress_tokens: &[u32],
    first_position: bool,
) {
    for &token in suppress_tokens {
        if let Some(value) = logits.get_mut(token as usize) {
            *value = f32::NEG_INFINITY;
        }
    }
    if first_position {
        for &token in begin_suppress_tokens {
            if let Some(value) = logits.get_mut(token as usize) {
                *value = f32::NEG_INFINITY;
            }
        }
    }
}

/// Apply the reference's timestamp rules to one step's logits, in the source's
/// order (`WhisperTimeStampLogitsProcessor.__call__`,
/// `generation/logits_process.py:2013-2060` at transformers 4.57.3 in the
/// pinned reference image).
///
/// `generated` holds the ids generated so far, the forced prefix excluded —
/// the reference's `seq` (`:2020-2021`) — and `timestamp_begin` is
/// `no_timestamps_token_id + 1` (`:1988`). The rules suppress with negative
/// infinity; the caller's argmax then picks the lowest-id greatest finite
/// entry. There is no seventh rule: the processor's `__call__` keys nothing on
/// the last position, the length bound or the end token's proximity.
fn apply_timestamp_rules(
    logits: &mut [f32],
    generated: &[u32],
    timestamp_begin: u32,
    eos_token: u32,
    max_initial_timestamp_index: Option<u32>,
) {
    fn suppress_range(logits: &mut [f32], start: u32, end: u32) {
        let len = logits.len();
        let start = (start as usize).min(len);
        let end = (end as usize).min(len);
        if start < end {
            logits[start..end].fill(f32::NEG_INFINITY);
        }
    }

    // Rule 1 (`:2015-2016`): the no-timestamps token is suppressed at every
    // step; it sits just below the timestamp range.
    if let Some(value) = logits.get_mut((timestamp_begin - 1) as usize) {
        *value = f32::NEG_INFINITY;
    }

    // Rule 2 (`:2023-2030`): timestamps appear in pairs. With fewer than two
    // generated ids the penultimate counts as a timestamp (`:2024`).
    let last_was_timestamp = generated.last().is_some_and(|&id| id >= timestamp_begin);
    let penultimate_was_timestamp =
        generated.len() < 2 || generated[generated.len() - 2] >= timestamp_begin;
    if last_was_timestamp {
        if penultimate_was_timestamp {
            // A pair is already open: the next id must not be a timestamp.
            suppress_range(logits, timestamp_begin, u32::MAX);
        } else {
            // A pair just closed: ordinary text ids cannot follow.
            suppress_range(logits, 0, eos_token);
        }
    }

    // Rule 3 (`:2032-2042`): timestamps do not decrease; after a pair's
    // closing timestamp the next timestamp may equal it.
    if let Some(&last_timestamp) = generated.iter().rev().find(|&&id| id >= timestamp_begin) {
        let timestamp_last = if last_was_timestamp && !penultimate_was_timestamp {
            last_timestamp
        } else {
            // Avoid emitting the opening timestamp again (`:2039-2040`).
            last_timestamp + 1
        };
        suppress_range(logits, timestamp_begin, timestamp_last);
    }

    // Rule 4 (`:2044-2050`): at the first generated position every id below
    // the timestamp range is suppressed, and with a maximum initial index the
    // ids above `timestamp_begin + max_initial_timestamp_index` are too.
    if generated.is_empty() {
        suppress_range(logits, 0, timestamp_begin);
        if let Some(maximum) = max_initial_timestamp_index {
            suppress_range(
                logits,
                timestamp_begin.saturating_add(maximum) + 1,
                u32::MAX,
            );
        }
    }

    // Rule 5 (`:2052-2058`): when the log-sum-exp of the timestamp
    // log-probabilities exceeds every individual non-timestamp token's
    // log-probability, all non-timestamps are suppressed. The log-softmax is
    // taken in f32 as the reference casts the processed scores (`:2053`).
    let logprobs = log_softmax_f32(logits);
    let timestamp_logprob = logsumexp_f32(&logprobs[timestamp_begin as usize..]);
    let max_text_logprob = logprobs[..timestamp_begin as usize]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    if timestamp_logprob > max_text_logprob {
        suppress_range(logits, 0, timestamp_begin);
    }
}

/// The log-softmax the timestamp-mass rule reads, in f32.
fn log_softmax_f32(logits: &[f32]) -> Vec<f32> {
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !maximum.is_finite() {
        return vec![f32::NEG_INFINITY; logits.len()];
    }
    let sum: f32 = logits.iter().map(|&value| (value - maximum).exp()).sum();
    let normalizer = maximum + sum.ln();
    logits.iter().map(|&value| value - normalizer).collect()
}

/// `ln(Σ exp(value))`, negative infinity when every value is.
fn logsumexp_f32(values: &[f32]) -> f32 {
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !maximum.is_finite() {
        return f32::NEG_INFINITY;
    }
    let sum: f32 = values.iter().map(|&value| (value - maximum).exp()).sum();
    maximum + sum.ln()
}

/// One timed segment of a timestamped decode, in window-relative seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct TimestampedSegment {
    /// Segment start in seconds from the window's start, float64, no rounding.
    pub start: f64,
    /// Segment end in seconds from the window's start, float64, no rounding.
    pub end: f64,
    /// The segment's tokens, its timestamp tokens included.
    pub tokens: Vec<u32>,
    /// The segment's text through the committed tokenizer; the timestamp
    /// tokens are special and stay out of the text.
    pub text: String,
}

/// Pair a timestamped decode's generated ids into timed segments.
///
/// `generated` is the ids generated after the forced prefix with a trailing
/// end token dropped — the reference strips it before pairing
/// (`models/whisper/generation_whisper.py:1095-1097` at transformers 4.57.3 in
/// the pinned reference image) — and the rules are `_retrieve_segment`
/// (`:1999-2096`) with a zero `time_offset`: a token is a timestamp when it is
/// at least `timestamp_begin`; boundaries are the second indices of
/// consecutive timestamp pairs; a single-timestamp ending (last two tokens
/// `[text, timestamp]`, `:2016`) appends the sequence's length as the last
/// boundary (`:2029-2030`), otherwise the last boundary moves one further so
/// the last slice includes its closing timestamp (`:2033`). Each slice starts
/// at its first token's time and ends at its last token's — at its
/// second-to-last when it is the last slice of an ending that is not single
/// (`:2039-2042`). With no boundary, one segment spans the whole sequence,
/// ending at the last timestamp's position when a timestamp exists and is not
/// `timestamp_begin`, else at `window_length_timestamp_units` (`:2074-2084`).
/// The times are `(token − timestamp_begin) × time_precision` in float64 with
/// no rounding; the reference rounds only at its tokenizer's timestamp format.
///
/// The sequence's first slice must open with a timestamp token: the time of a
/// position is its distance from `timestamp_begin`, so a first slice token
/// below `timestamp_begin` has no time and is refused rather than wrapping.
/// This is unreachable through the decode this crate produces (the reference's
/// first generated token is always a timestamp) but the function is public.
///
/// # Errors
///
/// Returns the tokenizer's error when a segment's text cannot be decoded, and
/// an error naming the id and `timestamp_begin` when a slice position lies
/// below `timestamp_begin`.
pub fn build_timestamped_segments(
    generated: &[u32],
    timestamp_begin: u32,
    time_precision: f64,
    window_length_timestamp_units: f64,
    tokenizer: &WhisperTokenizer,
) -> Result<Vec<TimestampedSegment>, String> {
    let position = |id: u32| -> Result<f64, String> {
        id.checked_sub(timestamp_begin)
            .map(f64::from)
            .ok_or_else(|| format!("timestamp id {id} is below timestamp_begin {timestamp_begin}"))
    };
    let is_timestamp = |id: u32| id >= timestamp_begin;
    let single_timestamp_ending = generated.len() >= 2
        && !is_timestamp(generated[generated.len() - 2])
        && is_timestamp(generated[generated.len() - 1]);
    let mut boundaries: Vec<usize> = (1..generated.len())
        .filter(|&index| is_timestamp(generated[index]) && is_timestamp(generated[index - 1]))
        .collect();

    if boundaries.is_empty() {
        let last_timestamp_position = match generated.iter().rev().find(|&&id| is_timestamp(id)) {
            Some(&id) if id != timestamp_begin => position(id)?,
            _ => window_length_timestamp_units,
        };
        let tokens = generated.to_vec();
        let text = tokenizer.decode(&tokens)?;
        return Ok(vec![TimestampedSegment {
            start: 0.0,
            end: last_timestamp_position * time_precision,
            tokens,
            text,
        }]);
    }

    if single_timestamp_ending {
        boundaries.push(generated.len());
    } else {
        let last = boundaries
            .last_mut()
            .expect("a boundary list that is not empty has a last element");
        *last += 1;
    }

    let mut segments = Vec::with_capacity(boundaries.len());
    let mut slice_start = 0usize;
    for (index, &slice_end) in boundaries.iter().enumerate() {
        let is_last_slice = index == boundaries.len() - 1;
        // The boundaries are strictly increasing and the last one was moved
        // past the final timestamp token, so every slice is non-empty; the
        // last slice of a non-single ending holds at least the closing pair.
        let slice = &generated[slice_start..slice_end];
        let start_position = position(slice[0])?;
        let end_index = if is_last_slice && !single_timestamp_ending {
            slice.len() - 2
        } else {
            slice.len() - 1
        };
        let end_position = position(slice[end_index])?;
        let tokens = slice.to_vec();
        let text = tokenizer.decode(&tokens)?;
        segments.push(TimestampedSegment {
            start: start_position * time_precision,
            end: end_position * time_precision,
            tokens,
            text,
        });
        slice_start = slice_end;
    }
    Ok(segments)
}

#[cfg(test)]
mod tests {
    use burn::module::Param;
    use burn::nn::EmbeddingConfig;
    use burn::tensor::{DType, Device, Int, Tensor, TensorData};

    use colcheia_beam_search::{BeamSearch, BeamSearchConfig, Candidate};

    use super::{
        beam_candidates, beam_decode, beam_decode_with, build_timestamped_segments,
        greedy_decode_timestamped_captured, greedy_decode_timestamped_captured_observed,
        greedy_decode_timestamped_with, greedy_decode_with, greedy_decode_with_length,
        leading_candidates, suppression_mask, LogitMarginCapture, TimestampedDecodeEvent,
    };
    use crate::config::{WhisperCheckpointConfig, WhisperGenerationConfig};
    use crate::decoder::whisper_tokenizer;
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

    /// A decode through the decode trait on a slot a previous decode used and
    /// reset reads back logits bitwise identical to the same decode on a
    /// freshly allocated cache.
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
                    |step, logits| steps.push((step, logits.to_vec())),
                )
                .expect("decode through the trait");
            (tokens, steps)
        };

        let mut slot = KVCache::new(1, &device, &config.model);
        let (first_tokens, _) = decode_on(&mut slot);
        slot.reset().expect("reset the slot");
        assert_eq!(slot.len(), 0, "reset returns the committed length to zero");
        let (reset_tokens, reset_steps) = decode_on(&mut slot);

        let mut fresh = KVCache::new(1, &device, &config.model);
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

    /// The committed record's timestamp range and the three-token prefix,
    /// resolved from the record the timestamped entry point reads.
    ///
    /// Arithmetic: the record carries `no_timestamps_token_id` 50364, so
    /// `timestamp_begin = 50364 + 1 = 50365` (`generation/logits_process.py:1988`
    /// at transformers 4.57.3 in the pinned reference image); the timestamped
    /// prefix is the production prefix without that token
    /// (`models/whisper/generation_whisper.py:1603-1608`).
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
    fn the_length_cap_counts_the_three_token_prompt() {
        let generation = WhisperGenerationConfig::from_json_str(COMMITTED_GENERATION_JSON)
            .expect("the committed generation config parses");
        let prefix = generation.timestamped_prefix().expect("timestamped prefix");
        let mut calls = 0usize;
        let tokens = greedy_decode_timestamped_with(
            &prefix,
            448,
            generation.eos_token_id,
            &[],
            &[],
            50_365,
            Some(50),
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

    /// The logit-margin capture is inert unless it is installed: an unset
    /// variable opens no file, the loop with no capture returns the ids it
    /// always returns and writes nothing, and an installed capture appends one
    /// JSON line per step with the chosen id and both top-eight lists without
    /// moving a single id.
    #[test]
    fn the_logit_margin_capture_is_inert_unless_set() {
        std::env::remove_var("CONFORM_LOGIT_MARGINS");
        assert!(
            LogitMarginCapture::from_env()
                .expect("an unset capture reads no file")
                .is_none(),
            "no capture is opened while the variable is unset"
        );

        // Three post-prefix steps on a twenty-token vocabulary whose timestamp
        // range starts at ten: 15 first; then the text id 4, enforced by the
        // pair rule; then 17, because rule 3 suppresses 10..=15 and 17 is the
        // nearest finite timestamp above them.
        let prefix = [1_u32, 2, 3];
        let step_logits = |call: usize| -> Vec<f32> {
            let mut scores = vec![-5.0_f32; 20];
            match call {
                0 => {
                    scores[15] = 5.0;
                    scores[14] = 4.6;
                }
                1 => {
                    scores[4] = 6.0;
                    scores[5] = 5.99;
                }
                _ => {
                    scores[17] = 7.0;
                    scores[18] = 0.5;
                }
            }
            scores
        };
        let run = |capture: Option<&mut LogitMarginCapture>| {
            let mut call = 0usize;
            greedy_decode_timestamped_captured(&prefix, 6, 2, &[], &[], 10, None, capture, |_| {
                let scores = step_logits(call);
                call += 1;
                Ok(scores)
            })
            .expect("the timestamped loop runs")
        };

        let uncaptured = run(None);
        assert_eq!(uncaptured, vec![1, 2, 3, 15, 4, 17]);

        let path = std::env::temp_dir().join(format!(
            "colcheia-logit-margins-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("the clock reads")
                .as_nanos()
        ));
        let _ = std::fs::remove_file(&path);
        let mut capture = Some(LogitMarginCapture::open(&path).expect("the capture opens"));
        let captured = run(capture.as_mut());
        assert_eq!(captured, uncaptured, "the capture does not move ids");

        let text = std::fs::read_to_string(&path).expect("the capture file exists");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3, "one line per generated step");
        let first: serde_json::Value = serde_json::from_str(lines[0]).expect("a JSON line");
        assert_eq!(first["step"], 0);
        assert_eq!(first["chosen"], 15);
        assert_eq!(first["processed"][0]["id"], 15);
        assert_eq!(first["processed"][0]["logit"], 5.0);
        assert_eq!(first["raw"][0]["id"], 15);
        assert_eq!(
            first["processed"].as_array().expect("an array").len(),
            super::LOGIT_MARGIN_DEPTH
        );
        assert_eq!(
            first["raw"].as_array().expect("an array").len(),
            super::LOGIT_MARGIN_DEPTH
        );
        let third: serde_json::Value = serde_json::from_str(lines[2]).expect("a JSON line");
        assert_eq!(third["step"], 2);
        assert_eq!(third["chosen"], 17);
        let _ = std::fs::remove_file(&path);

        // The variable path opens the file it names.
        std::env::set_var("CONFORM_LOGIT_MARGINS", &path);
        let from_env = LogitMarginCapture::from_env()
            .expect("the named capture opens")
            .expect("the variable installs a capture");
        drop(from_env);
        std::env::remove_var("CONFORM_LOGIT_MARGINS");
        assert!(path.exists(), "the named file is created");
        let _ = std::fs::remove_file(&path);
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
    fn the_first_generated_token_is_a_bounded_timestamp() {
        let generation = WhisperGenerationConfig::from_json_str(COMMITTED_GENERATION_JSON)
            .expect("the committed generation config parses");
        let prefix = generation.timestamped_prefix().expect("timestamped prefix");
        assert_eq!(generation.max_initial_timestamp_index, Some(50));

        let bounded = greedy_decode_timestamped_with(
            &prefix,
            prefix.len() + 1,
            generation.eos_token_id,
            &[],
            &[],
            50_365,
            generation.max_initial_timestamp_index,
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
            &prefix,
            prefix.len() + 1,
            generation.eos_token_id,
            &[],
            &[],
            50_365,
            None,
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

    /// Rule 2's pair rule: after an opening timestamp the next pick is not a
    /// timestamp (`generation/logits_process.py:2026-2028`).
    ///
    /// Arithmetic, per step: step 1 gives the opening timestamp 50365 the
    /// greatest raw value (50.0) and picks it; step 2 gives a timestamp that
    /// only rule 2 can stop — 50366 at 60.0, above 50365's 50.0, while text
    /// token 1000 sits at -1.0. Rule 3 alone would suppress only the equal
    /// opening timestamp (50365), so the 60.0 would win; rule 2 suppresses the
    /// whole timestamp range and 1000 (-1.0) wins.
    #[test]
    fn a_timestamp_after_an_open_pair_is_suppressed() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let mut calls = 0usize;
        let tokens = greedy_decode_timestamped_with(
            &prefix,
            prefix.len() + 2,
            50_257,
            &[],
            &[],
            50_365,
            None,
            |_| {
                calls += 1;
                let mut scores = vec![-100.0_f32; 51_866];
                scores[50_365] = 50.0;
                scores[1_000] = -1.0;
                if calls >= 2 {
                    scores[50_366] = 60.0;
                }
                Ok(scores)
            },
        )
        .expect("the timestamped loop runs");
        assert_eq!(&tokens[prefix.len()..], &[50_365, 1_000]);
    }

    /// Rule 1: the no-timestamps token is suppressed at every step
    /// (`generation/logits_process.py:2015-2016`).
    ///
    /// Arithmetic, per step: step 1 picks 50365 (50.0); step 2 gives the
    /// no-timestamps token 50364 the greatest raw value (60.0) while text
    /// token 1000 sits at -1.0 and the timestamp range is suppressed by rule
    /// 2, so only rule 1 stops 50364 — it is below `timestamp_begin` and no
    /// other rule touches it.
    #[test]
    fn the_no_timestamps_token_is_suppressed_at_every_step() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let mut calls = 0usize;
        let tokens = greedy_decode_timestamped_with(
            &prefix,
            prefix.len() + 2,
            50_257,
            &[],
            &[],
            50_365,
            None,
            |_| {
                calls += 1;
                let mut scores = vec![-100.0_f32; 51_866];
                if calls == 1 {
                    scores[50_365] = 50.0;
                } else {
                    scores[50_364] = 60.0;
                    scores[1_000] = -1.0;
                }
                Ok(scores)
            },
        )
        .expect("the timestamped loop runs");
        assert_eq!(&tokens[prefix.len()..], &[50_365, 1_000]);
    }

    /// Rule 2's closing rule: after a closing timestamp ordinary text ids are
    /// suppressed and the end token survives (`generation/logits_process.py:2029-2030`).
    ///
    /// Arithmetic, per step: step 1 picks 50365 (30.0); step 2's pair rule
    /// suppresses the timestamp range and picks text 1000 (20.0); step 3
    /// returns the closing timestamp 50366 (30.0, rule 3 suppresses only
    /// 50365); step 4 gives text 1000 the greatest raw value (50.0) while the
    /// end token sits at 10.0 and every timestamp at -100.0 — rule 2 excludes
    /// every id below 50257, the timestamp mass (logsumexp ≈ -100 + ln(1500) =
    /// -92.7) stays below 10.0, so the end token wins.
    #[test]
    fn text_below_the_end_token_is_suppressed_after_a_closing_timestamp() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let mut calls = 0usize;
        let tokens = greedy_decode_timestamped_with(
            &prefix,
            prefix.len() + 4,
            50_257,
            &[],
            &[],
            50_365,
            None,
            |_| {
                calls += 1;
                let mut scores = vec![-100.0_f32; 51_866];
                match calls {
                    1 => scores[50_365] = 30.0,
                    2 => scores[1_000] = 20.0,
                    3 => scores[50_366] = 30.0,
                    _ => {
                        scores[1_000] = 50.0;
                        scores[50_257] = 10.0;
                    }
                }
                Ok(scores)
            },
        )
        .expect("the timestamped loop runs");
        assert_eq!(
            &tokens[prefix.len()..],
            &[50_365, 1_000, 50_366, 50_257],
            "the text token's 50.0 loses to the pair rule and the end token wins"
        );
    }

    /// Rule 3's strict case: before a pair closes, a timestamp must be strictly
    /// greater than the last one (`generation/logits_process.py:2036-2042`).
    ///
    /// Arithmetic, per step: step 1 picks 50365; step 2 picks text 1000; step 3
    /// gives 50365 the greatest raw value (50.0) — rule 3 suppresses
    /// `[50365, 50366)` because the last token is text, so 1000 (-50.0) wins
    /// over every remaining timestamp (-100.0, mass ≈ -92.7 is below -50.0).
    #[test]
    fn a_timestamp_must_be_strictly_greater_before_a_pair_closes() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let mut calls = 0usize;
        let tokens = greedy_decode_timestamped_with(
            &prefix,
            prefix.len() + 3,
            50_257,
            &[],
            &[],
            50_365,
            None,
            |_| {
                calls += 1;
                let mut scores = vec![-100.0_f32; 51_866];
                match calls {
                    1 => scores[50_365] = 30.0,
                    2 => scores[1_000] = 20.0,
                    _ => {
                        scores[50_365] = 50.0;
                        scores[1_000] = -50.0;
                    }
                }
                Ok(scores)
            },
        )
        .expect("the timestamped loop runs");
        assert_eq!(
            &tokens[prefix.len()..],
            &[50_365, 1_000, 1_000],
            "the equal opening timestamp 50365 is suppressed before the pair closes"
        );
    }

    /// Rule 3's equal-after-a-closing case: after a pair's closing timestamp
    /// the next timestamp may equal it (`generation/logits_process.py:2036-2040`).
    ///
    /// Arithmetic, per step: step 1 picks 50365; step 2 picks text 1000; step 3
    /// returns the closing timestamp 50366 (30.0; only 50365 is suppressed);
    /// step 4 gives 50366 the greatest raw value (40.0) with every text id at
    /// -100.0, and rule 3 suppresses `[50365, 50366)` only, so 50366 is picked
    /// again — a timestamp equal to its closing neighbour.
    #[test]
    fn a_timestamp_may_equal_the_closing_timestamp() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let mut calls = 0usize;
        let tokens = greedy_decode_timestamped_with(
            &prefix,
            prefix.len() + 4,
            50_257,
            &[],
            &[],
            50_365,
            None,
            |_| {
                calls += 1;
                let mut scores = vec![-100.0_f32; 51_866];
                match calls {
                    1 => scores[50_365] = 30.0,
                    2 => scores[1_000] = 20.0,
                    3 => scores[50_366] = 30.0,
                    _ => scores[50_366] = 40.0,
                }
                Ok(scores)
            },
        )
        .expect("the timestamped loop runs");
        assert_eq!(
            &tokens[prefix.len()..],
            &[50_365, 1_000, 50_366, 50_366],
            "the closing timestamp may be picked again"
        );
    }

    /// Rule 5: the timestamp mass beats every text token when the timestamp
    /// range's log-sum-exp exceeds the greatest text log-probability
    /// (`generation/logits_process.py:2052-2058`).
    ///
    /// Arithmetic: at step 3 (seq = [50365, 1000]) the 1500 timestamps sit at
    /// -100.0, so their logsumexp is -100 + ln(1500) ≈ -92.7. With text 1000
    /// at -95.0 the mass is greater and the text id is suppressed; with 1000 at
    /// -50.0 it is not. A language token (50259) at -50.0 carries the text
    /// maximum of the reference's rule, which reads every id below 50365, not
    /// only the ids below the end token.
    #[test]
    fn the_timestamp_mass_beats_every_text_token() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let run = |text_logit: f32, language_logit: f32| {
            let mut calls = 0usize;
            greedy_decode_timestamped_with(
                &prefix,
                prefix.len() + 3,
                50_257,
                &[],
                &[],
                50_365,
                None,
                |_| {
                    calls += 1;
                    let mut scores = vec![-100.0_f32; 51_866];
                    match calls {
                        1 => scores[50_365] = 30.0,
                        2 => scores[1_000] = 20.0,
                        _ => {
                            scores[1_000] = text_logit;
                            scores[50_259] = language_logit;
                        }
                    }
                    Ok(scores)
                },
            )
            .expect("the timestamped loop runs")
        };

        let above = run(-95.0, -100.0);
        assert_eq!(
            above[prefix.len() + 2],
            50_366,
            "the timestamp mass (-92.7) beats the text maximum (-95.0)"
        );
        let below = run(-50.0, -100.0);
        assert_eq!(
            below[prefix.len() + 2],
            1_000,
            "a text maximum of -50.0 beats the timestamp mass"
        );
        let language = run(-100.0, -50.0);
        assert_eq!(
            language[prefix.len() + 2],
            50_259,
            "the language token carries the text maximum the mass is compared against"
        );
    }

    /// One readback per generated step, and the pick follows the logits that
    /// step read back — not a neighbour's.
    ///
    /// Arithmetic, per step: four calls return a 10.0 at 50365, 1000, 2000 and
    /// the end token in turn; each step's rules leave that entry finite and
    /// greatest (rule 4 at the first position, the pair rule at the second,
    /// rule 3's `[50365, 50366)` suppression at the third), so the generated
    /// sequence follows the four read-backs in order and the loop's last-token
    /// input follows the previous pick.
    #[test]
    fn one_readback_per_step_is_kept() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let mut calls = 0usize;
        let mut inputs = Vec::new();
        let tokens = greedy_decode_timestamped_with(
            &prefix,
            prefix.len() + 4,
            50_257,
            &[],
            &[],
            50_365,
            None,
            |input| {
                inputs.push(input);
                calls += 1;
                let mut scores = vec![-100.0_f32; 51_866];
                match calls {
                    1 => scores[50_365] = 10.0,
                    2 => scores[1_000] = 10.0,
                    3 => scores[2_000] = 10.0,
                    _ => scores[50_257] = 10.0,
                }
                Ok(scores)
            },
        )
        .expect("the timestamped loop runs");

        assert_eq!(calls, 4, "one scorer call per generated position");
        assert_eq!(
            &tokens[prefix.len()..],
            &[50_365, 1_000, 2_000, 50_257],
            "each pick follows its own step's read-back logits"
        );
        assert_eq!(inputs, vec![50_360, 50_365, 1_000, 2_000]);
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

    /// A single trailing timestamp after text closes the last slice at the
    /// decode's end (`:2016`, `:2029-2030`).
    ///
    /// Arithmetic: [50365, 50365, "Hello", " world", 50465] opens with a
    /// consecutive pair (boundary 1) and ends [text, timestamp] (single), so
    /// the last boundary is the sequence's length 5. Slice [0..1] is a
    /// zero-length segment at 0.0; slice [1..5] runs 0.0 → (50465−50365)×0.02
    /// = 2.0 with its closing timestamp.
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

    /// A lone opening timestamp (no consecutive pair) is one segment from zero
    /// to the last timestamp's position (`_retrieve_segment`'s else branch,
    /// `:2071-2084`).
    ///
    /// Arithmetic: [50365, "Hello", " world", 50465] has no consecutive pair;
    /// the end is (50465−50365)×0.02 = 2.0 and the whole sequence is the
    /// segment.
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

    /// No timestamp at all: one segment over the whole decode, ending at the
    /// window's length in timestamp units (`:2075`). Arithmetic: 1500 × 0.02 =
    /// 30.0 s for the whole three-thousand-frame window.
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

    /// A lone `timestamp_begin` also takes the window's length: the reference
    /// keeps the default end when the last timestamp is `timestamp_begin`
    /// itself (`:2076-2077`).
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

    /// A sequence whose first slice opens with a text token has no time for
    /// that position: `(token − timestamp_begin)` would wrap below zero, so the
    /// builder refuses it by name instead. The sequence [text, 50365, 50365,
    /// text] holds one consecutive pair at index 2, so the first slice
    /// [0..3] starts at the text token 100.
    #[test]
    fn a_text_first_sequence_is_refused_by_name() {
        let tokenizer = whisper_tokenizer().expect("the committed tokenizer parses");
        let generated = vec![100, 50_365, 50_365, 220];
        let error = build_timestamped_segments(&generated, 50_365, 0.02, 1500.0, &tokenizer)
            .expect_err("a text-first slice is refused");

        assert!(
            error.contains("100") && error.contains("50365"),
            "the error names the id and timestamp_begin: {error}"
        );
    }

    /// The loop's observer reports each step's device work and then its host
    /// work, once per generated step and in the loop's own step index.
    ///
    /// This drives the pure loop body with a stub score: no tensor and no
    /// device, so the assertion is the sequence alone. The device span brackets
    /// the scored closure — the incremental forward, the logits projection and
    /// the blocking readback that is production's only per-step device
    /// synchronization; the host span brackets the selection after it. A
    /// dropped or reordered emission changes the vector this compares whole.
    #[test]
    fn timestamped_loop_reports_each_steps_device_and_host_boundaries_in_order() {
        use std::cell::RefCell;

        // A stub readback over an eight-entry vocabulary whose timestamp range
        // starts at 4: token 4 carries the mass, so the loop selects one id a
        // step and stops at the length bound rather than the end token.
        let mut logits = vec![0.0_f32; 8];
        logits[4] = 9.0;
        let events = RefCell::new(Vec::new());
        let observer = |event| events.borrow_mut().push(event);

        let tokens = greedy_decode_timestamped_captured_observed(
            &[1, 2, 3],
            6,
            7,
            &[],
            &[],
            4,
            None,
            None,
            &RefCell::new(observer),
            |_step, _token| Ok(logits.clone()),
        )
        .expect("the stub loop decodes");

        assert_eq!(tokens.len(), 6, "three steps past the three-token prefix");
        let mut expected = Vec::new();
        for step in 0..3 {
            expected.push(TimestampedDecodeEvent::StepDeviceStart { step });
            expected.push(TimestampedDecodeEvent::StepDeviceComplete { step });
            expected.push(TimestampedDecodeEvent::StepHostStart { step });
            expected.push(TimestampedDecodeEvent::StepHostComplete { step });
        }
        assert_eq!(*events.borrow(), expected);
    }
}
