//! The decode loop machinery: the timestamped greedy loop over a step-scoring
//! seam, the beam search loop over the same seam shape, the suppression lists
//! and timestamp rules, the opt-in logit-margin capture, and the
//! timestamp-token segment builder.
//!
//! Every piece here is model-independent: the loops run over closures a
//! model's crate supplies (the step scorer runs the model's decoder forward),
//! the cache is the shared [`KVCache`], and the segment builder runs over the
//! [`TranscriptText`] seam a model's tokenizer implements. A model crate owns
//! the policy that turns its configuration record into the loops' plain
//! parameters, and the cache-taking decode entry it implements through
//! [`DecodeWithSlot`].

use burn::tensor::activation::log_softmax;
use burn::tensor::{Bool, DType, Device, Int, Tensor, TensorData, Transaction};
use colcheia_beam_search::{BeamSearch, Candidate, Hypothesis};
use colcheia_layers::cache::KVCache;

use crate::error::DecodeError;

/// One step's observer: the step index, the read-back logits and the two
/// top-logit lists the capture takes.
type StepObserver<'a> = dyn FnMut(usize, &[f32], &[(u32, f32)]) + 'a;

/// One boundary of the timestamped greedy loop's generated-token phase, as
/// the loop reports it to an observer.
///
/// The loop's device work is the step's incremental decoder forward, its
/// logits projection and its blocking readback; the host work that follows is
/// the two top-logit lists the capture may take, the suppression lists, the
/// timestamp rules and the argmax. An observer that wants wall times for both
/// brackets the first with `StepDeviceStart`/`StepDeviceComplete` and the
/// second with `StepHostStart`/`StepHostComplete`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

pub fn observe_timestamped_event<F>(observer: &std::cell::RefCell<F>, event: TimestampedDecodeEvent)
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
///
/// The trait names no model: the model's configuration record enters through
/// the [`Config`](DecodeWithSlot::Config) associated type, so a model crate
/// implements this trait for its decoder with its own record type and the
/// call sites carry no model vocabulary.
pub trait DecodeWithSlot {
    /// The model's configuration record type; the implementation resolves
    /// the prefix, the timestamp range, the suppression lists and the end
    /// token from it.
    type Config;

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
        config: &Self::Config,
        max_length: usize,
        cache: &mut KVCache,
        observe: F,
    ) -> Result<Vec<u32>, DecodeError>
    where
        F: FnMut(usize, &[f32]);
}

/// How many leading logits the margin capture keeps per step.
const LOGIT_MARGIN_DEPTH: usize = 8;

/// An inert, opt-in capture of one step's logits for boundary diagnostics.
///
/// When the environment variable `CONFORM_LOGIT_MARGINS` names a file, each
/// timestamped decode appends one JSON line per generated step: the step index
/// counted after the prefix, the chosen id, and the eight highest ids with
/// their logits, both as argmax sees them (after the suppression lists and the

pub struct LogitMarginCapture {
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
    pub fn from_env() -> Result<Option<Self>, String> {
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

pub fn greedy_decode_timestamped_captured_observed<F, O>(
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

pub fn validate_request(
    forced_prefix: &[u32],
    max_length: usize,
    vocab_size: u32,
    max_target_positions: u32,
) -> Result<(), String> {
    if forced_prefix.is_empty() {
        return Err("forced decoder prefix must not be empty".to_owned());
    }
    if forced_prefix
        .iter()
        .any(|token| *token as usize >= vocab_size as usize)
    {
        return Err("forced decoder prefix contains an out-of-vocabulary token".to_owned());
    }
    if max_length < forced_prefix.len() || max_length > max_target_positions as usize {
        return Err(format!(
            "maximum decoder length must be between prefix length {} and {}",
            forced_prefix.len(),
            max_target_positions
        ));
    }
    Ok(())
}

pub fn token_tensor(token: u32, device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(vec![i64::from(token)], [1, 1]), device)
}

/// The outcome of a [`beam_decode_with`] run: the selected hypothesis beside
/// the finished set's size when the search ended.
#[derive(Debug, Clone, PartialEq)]
pub struct BeamDecodeOutput {
    /// The best finished hypothesis, or the best active beam when none finished.
    pub hypothesis: Hypothesis,
    /// How many hypotheses the search's finished set held at the end, at most
    /// `num_beams`.
    pub finished_set_size: usize,
}

pub fn beam_decode_with<F>(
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
pub fn suppression_mask<'a>(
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
pub fn beam_candidates(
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

pub fn token_batch_tensor(tokens: &[u32], device: &Device) -> Tensor<2, Int> {
    let ids: Vec<i64> = tokens.iter().map(|&token| i64::from(token)).collect();
    let len = ids.len();
    Tensor::<2, Int>::from_data(TensorData::new(ids, [len, 1]), device)
}

pub fn greedy_decode_with<F>(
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

/// The transcript-text seam the timestamped segment builder runs over.
///
/// The builder pairs a decode's timestamp tokens into timed segments and
/// needs each slice's text; a model's tokenizer implements this trait with
/// its own decode, so the engine's segment machinery names no model. The
/// error is the tokenizer's own message, surfaced verbatim by the builder's
/// callers.
pub trait TranscriptText {
    /// Decode one segment's tokens — timestamp tokens included, as the
    /// builder passes the slice whole — to their text.
    ///
    /// # Errors
    ///
    /// Returns the tokenizer's error when the text cannot be decoded.
    fn decode_transcript(&self, tokens: &[u32]) -> Result<String, String>;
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
pub fn build_timestamped_segments<T: TranscriptText + ?Sized>(
    generated: &[u32],
    timestamp_begin: u32,
    time_precision: f64,
    window_length_timestamp_units: f64,
    tokenizer: &T,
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
        let text = tokenizer.decode_transcript(&tokens)?;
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
        let text = tokenizer.decode_transcript(&tokens)?;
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
