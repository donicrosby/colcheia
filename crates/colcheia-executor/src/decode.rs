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

use crate::error::{CaptureError, DecodeError, RequestError};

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
pub trait DecodeWithSlot<E> {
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
    /// `capture` receives one line per generated step when the caller passes
    /// it; `observe` receives each generated step's index and read-back
    /// logits, before the suppression lists and the timestamp rules; the
    /// suppression lists, the timestamp rules and the end token come from
    /// `config`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] when the record cannot resolve the prefix or
    /// the timestamp range, the request is refused, a decoder forward, cache
    /// or read-back operation fails, no unsuppressed finite candidate
    /// remains, or the optional margin capture cannot be written.
    fn decode_timestamped_with_slot<F>(
        &self,
        encoder_hidden_states: Tensor<3>,
        config: &Self::Config,
        max_length: usize,
        cache: &mut KVCache,
        capture: Option<&mut LogitMarginCapture>,
        observe: F,
    ) -> Result<Vec<u32>, DecodeError<E>>
    where
        F: FnMut(usize, &[f32]);
}

/// How many leading logits the margin capture keeps per step.
const LOGIT_MARGIN_DEPTH: usize = 8;

/// An inert, opt-in capture of one step's logits for boundary diagnostics.
///
/// The caller opens the capture — a binary that owns configuration reads its
/// environment and calls [`LogitMarginCapture::from_flag`], or opens a file
/// directly with [`LogitMarginCapture::open`] — and passes it to the decode
/// that writes it. While one is set, each timestamped decode appends one JSON
/// line per generated step: the step index counted after the prefix, the
/// chosen id, and the eight highest ids with their logits, both as argmax
/// sees them (after the suppression lists and the timestamp rules) and as
/// they were read back. Without a capture, no line is written and the loop's
/// ids and allocations are unchanged.
#[derive(Debug)]
pub struct LogitMarginCapture {
    file: std::fs::File,
}

impl LogitMarginCapture {
    /// Open the capture at `path`, appending to whatever the file holds.
    pub fn open(path: &std::path::Path) -> Result<Self, CaptureError> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|source| CaptureError::Unreadable {
                path: path.to_path_buf(),
                source,
            })?;
        Ok(Self { file })
    }

    /// Open the capture when `enabled` and a path are settled together: the
    /// disabled flag yields no capture, the flag without a path (or with an
    /// empty one) is refused as a malformed record before any decode.
    pub fn from_flag(
        enabled: bool,
        path: Option<std::path::PathBuf>,
    ) -> Result<Option<Self>, CaptureError> {
        if !enabled {
            return Ok(None);
        }
        let path = match path {
            Some(path) if !path.as_os_str().is_empty() => path,
            _ => return Err(CaptureError::MissingPath),
        };
        Self::open(&path).map(Some)
    }

    /// Append one step's line. Nothing is buffered: the line reaches the file
    /// before the next step runs, so a stopped decode leaves its lines behind.
    fn append(
        &mut self,
        step: usize,
        chosen: u32,
        processed: &[(u32, f32)],
        raw: &[(u32, f32)],
    ) -> Result<(), CaptureError> {
        use std::fmt::Write as _;
        use std::io::Write as _;

        let mut line = String::with_capacity(48 + 24 * (processed.len() + raw.len()));
        write!(
            line,
            "{{\"step\":{step},\"chosen\":{chosen},\"processed\":["
        )
        .map_err(|error| CaptureError::Write {
            source: std::io::Error::other(error),
        })?;
        append_entries(&mut line, processed)?;
        line.push_str("],\"raw\":[");
        append_entries(&mut line, raw)?;
        line.push_str("]}");
        writeln!(self.file, "{line}").map_err(|source| CaptureError::Write { source })
    }
}

/// Append `{"id":…,"logit":…}` entries, comma separated.
fn append_entries(line: &mut String, entries: &[(u32, f32)]) -> Result<(), CaptureError> {
    use std::fmt::Write as _;

    for (position, (id, logit)) in entries.iter().enumerate() {
        if position > 0 {
            line.push(',');
        }
        write!(line, "{{\"id\":{id},\"logit\":{logit}}}").map_err(|error| CaptureError::Write {
            source: std::io::Error::other(error),
        })?;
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

/// The timestamped greedy decode's constants: the generation configuration's
/// seven decode-time values, carried as one family.
///
/// An architecture fills this struct from its generation configuration (the
/// whisper generation config's suppression lists, end-of-sequence and
/// timestamp range, for example) and passes it by reference to the timestamped
/// greedy entry points.
pub struct TimestampedDecodeConstants<'a> {
    /// The tokens the decode must begin with; never empty.
    pub forced_prefix: &'a [u32],
    /// The total sequence length the loop stops at, prefix included.
    pub max_length: usize,
    /// The end-of-sequence token; the loop stops after pushing it.
    pub eos_token: u32,
    /// Tokens suppressed at every position.
    pub suppress_tokens: &'a [u32],
    /// Tokens suppressed only at the first generated position.
    pub begin_suppress_tokens: &'a [u32],
    /// The first timestamp token; logits at and past it are the timestamp range.
    pub timestamp_begin: u32,
    /// The highest timestamp index the first generated position may take.
    pub max_initial_timestamp_index: Option<u32>,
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
pub fn greedy_decode_timestamped_captured_observed<E, F, O>(
    constants: &TimestampedDecodeConstants<'_>,
    mut capture: Option<&mut LogitMarginCapture>,
    observer: &std::cell::RefCell<O>,
    mut score_next: F,
) -> Result<Vec<u32>, DecodeError<E>>
where
    F: FnMut(usize, u32) -> Result<Vec<f32>, E>,
    O: FnMut(TimestampedDecodeEvent),
{
    if constants.forced_prefix.is_empty() {
        return Err(RequestError::EmptyPrefix.into());
    }
    let mut tokens = constants.forced_prefix.to_vec();

    while tokens.len() < constants.max_length {
        let input_token = *tokens.last().ok_or(RequestError::EmptyPrefix)?;
        let step = tokens.len() - constants.forced_prefix.len();
        observe_timestamped_event(observer, TimestampedDecodeEvent::StepDeviceStart { step });
        let scores = score_next(step, input_token);
        observe_timestamped_event(
            observer,
            TimestampedDecodeEvent::StepDeviceComplete { step },
        );
        let mut logits = scores.map_err(|source| DecodeError::Scorer {
            position: step,
            token: input_token,
            source,
        })?;
        if logits.len() <= constants.timestamp_begin as usize {
            return Err(DecodeError::LogitsBelowTimestampBegin {
                len: logits.len(),
                timestamp_begin: constants.timestamp_begin,
            });
        }
        observe_timestamped_event(observer, TimestampedDecodeEvent::StepHostStart { step });
        let raw_top = capture
            .as_ref()
            .map(|_| top_logits(&logits, LOGIT_MARGIN_DEPTH));
        let first_position = tokens.len() == constants.forced_prefix.len();
        apply_suppression_lists(
            &mut logits,
            constants.suppress_tokens,
            constants.begin_suppress_tokens,
            first_position,
        );
        apply_timestamp_rules(
            &mut logits,
            &tokens[constants.forced_prefix.len()..],
            constants.timestamp_begin,
            constants.eos_token,
            constants.max_initial_timestamp_index,
        );
        let selected: Result<u32, DecodeError<E>> = (|| {
            let next_token = argmax_suppressed(&logits, step, &[], &[])?;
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
        if next_token == constants.eos_token {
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
) -> Result<(), RequestError> {
    if forced_prefix.is_empty() {
        return Err(RequestError::EmptyPrefix);
    }
    if let Some((position, token)) = forced_prefix
        .iter()
        .enumerate()
        .find(|(_, token)| **token as usize >= vocab_size as usize)
    {
        return Err(RequestError::PrefixTokenOutOfVocabulary {
            position,
            token: *token,
            vocab_size: vocab_size as usize,
        });
    }
    if max_length < forced_prefix.len() || max_length > max_target_positions as usize {
        return Err(RequestError::LengthOutOfTable {
            max_length,
            prefix_length: forced_prefix.len(),
            max_target_positions,
        });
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

/// Drives the beam search loop over the score-step seam.
///
/// The loop owns continuation mapping, cache reorder and the next step's
/// input tokens; `score_step` owns forward evaluation, cache advance,
/// device-side reduction and the single readback.
pub fn beam_decode_with<E, F>(
    search: &mut BeamSearch,
    cache: &mut KVCache,
    initial_token: u32,
    mut score_step: F,
) -> Result<BeamDecodeOutput, DecodeError<E>>
where
    F: FnMut(&[u32], &mut KVCache) -> Result<Vec<Vec<Candidate>>, E>,
{
    let mut input_tokens = vec![initial_token; cache.batch()];
    let mut step = 0usize;
    loop {
        let candidates =
            score_step(&input_tokens, cache).map_err(|source| DecodeError::Scorer {
                position: step,
                token: input_tokens[0],
                source,
            })?;
        let outcome = search
            .step(&candidates)
            .map_err(|source| DecodeError::BeamSearchStep { source })?;
        let parents: Vec<usize> = outcome
            .mapping
            .iter()
            .map(|mapping| mapping.parent)
            .collect();
        cache
            .reorder_beams(&parents)
            .map_err(|source| DecodeError::BeamCacheReorder { source })?;
        if outcome.stopped || outcome.active == 0 {
            break;
        }
        input_tokens = outcome
            .mapping
            .into_iter()
            .map(|mapping| mapping.token)
            .collect();

        step += 1;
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
pub fn beam_candidates<E>(
    logits: Tensor<3>,
    num_beams: usize,
    keep: usize,
    mask: Option<&Tensor<2, Bool>>,
) -> Result<Vec<Vec<Candidate>>, DecodeError<E>> {
    let vocab_size = logits.dims()[2];
    if keep > vocab_size {
        return Err(DecodeError::BeamCandidateCountOutOfVocabulary { keep, vocab_size });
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
        .map_err(|source| DecodeError::BeamReadbackTransaction {
            source: source.into(),
        })?;
    let tokens_data = read.pop().ok_or(DecodeError::BeamReadbackMissing)?;
    let scores_data = read.pop().ok_or(DecodeError::BeamReadbackMissing)?;
    let scores = scores_data.try_into_vec_as::<f32>().map_err(|source| {
        DecodeError::BeamScoresUnreadable {
            source: source.into(),
        }
    })?;
    let tokens = tokens_data.try_into_vec_as::<i64>().map_err(|source| {
        DecodeError::BeamIndicesUnreadable {
            source: source.into(),
        }
    })?;
    if scores.len() != num_beams * keep || tokens.len() != num_beams * keep {
        return Err(DecodeError::BeamReadbackShape {
            entries: scores.len(),
            expected: num_beams * keep,
        });
    }
    let mut lists = Vec::with_capacity(num_beams);
    for (row_scores, row_tokens) in scores.chunks_exact(keep).zip(tokens.chunks_exact(keep)) {
        let mut list = Vec::with_capacity(keep);
        for (&token, &log_prob) in row_tokens.iter().zip(row_scores.iter()) {
            let token =
                u32::try_from(token).map_err(|_| DecodeError::BeamTokenIdOutOfRange { token })?;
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
pub fn greedy_decode_with<E, F>(
    forced_prefix: &[u32],
    max_length: usize,
    eos_token: u32,
    suppress_tokens: &[u32],
    begin_suppress_tokens: &[u32],
    mut observe: Option<&mut StepObserver<'_>>,
    mut score_next: F,
) -> Result<Vec<u32>, DecodeError<E>>
where
    F: FnMut(u32) -> Result<Vec<f32>, E>,
{
    if forced_prefix.is_empty() {
        return Err(RequestError::EmptyPrefix.into());
    }
    let mut tokens = forced_prefix.to_vec();

    while tokens.len() < max_length {
        let input_token = *tokens.last().ok_or(RequestError::EmptyPrefix)?;
        let step = tokens.len() - forced_prefix.len();
        let logits = score_next(input_token).map_err(|source| DecodeError::Scorer {
            position: step,
            token: input_token,
            source,
        })?;
        if let Some(observer) = observe.as_deref_mut() {
            let leading =
                leading_candidates(&logits, suppress_tokens, begin_suppress_tokens, step == 0);
            observer(step, &logits, &leading);
        }
        let suppress_begin = tokens.len() == forced_prefix.len();
        let next_token = argmax_suppressed(
            &logits,
            step,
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

fn argmax_suppressed<E>(
    logits: &[f32],
    position: usize,
    suppress_tokens: &[u32],
    begin_suppress_tokens: &[u32],
) -> Result<u32, DecodeError<E>> {
    let mut best = None;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in logits.iter().enumerate() {
        let token = u32::try_from(index)
            .map_err(|_| DecodeError::LogitsExceedTokenId { len: logits.len() })?;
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
    best.ok_or(DecodeError::NoUnsuppressedCandidate { position })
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
/// its own decode, so the engine's segment machinery names no model. `E` is
/// the tokenizer's own error type; it rides whole as the transcript
/// failure's source.
pub trait TranscriptText<E> {
    /// Decode one segment's tokens — timestamp tokens included, as the
    /// builder passes the slice whole — to their text.
    ///
    /// # Errors
    ///
    /// Returns the tokenizer's error when the text cannot be decoded.
    fn decode_transcript(&self, tokens: &[u32]) -> Result<String, E>;
}

impl<T: TranscriptText<E> + ?Sized, E> TranscriptText<E> for &T {
    fn decode_transcript(&self, tokens: &[u32]) -> Result<String, E> {
        (**self).decode_transcript(tokens)
    }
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
pub fn build_timestamped_segments<E, T: TranscriptText<E> + ?Sized>(
    generated: &[u32],
    timestamp_begin: u32,
    time_precision: f64,
    window_length_timestamp_units: f64,
    tokenizer: &T,
) -> Result<Vec<TimestampedSegment>, DecodeError<E>> {
    let position = |id: u32, at: usize| -> Result<f64, DecodeError<E>> {
        id.checked_sub(timestamp_begin).map(f64::from).ok_or(
            DecodeError::TimestampTokenBelowRange {
                position: at,
                token: id,
                timestamp_begin,
            },
        )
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
            Some(&id) if id != timestamp_begin => position(id, generated.len() - 1)?,
            _ => window_length_timestamp_units,
        };
        let tokens = generated.to_vec();
        let text =
            tokenizer
                .decode_transcript(&tokens)
                .map_err(|source| DecodeError::Transcript {
                    position: 0,
                    source,
                })?;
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
        // `boundaries` is non-empty: the empty case returned above.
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
        let start_position = position(slice[0], slice_start)?;
        let end_index = if is_last_slice && !single_timestamp_ending {
            slice.len() - 2
        } else {
            slice.len() - 1
        };
        let end_position = position(slice[end_index], slice_start + end_index)?;
        let tokens = slice.to_vec();
        let text =
            tokenizer
                .decode_transcript(&tokens)
                .map_err(|source| DecodeError::Transcript {
                    position: index,
                    source,
                })?;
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
    use super::*;
    use burn::tensor::{DType, Device, Tensor, TensorData};
    use colcheia_beam_search::{BeamSearch, BeamSearchConfig, Candidate};
    use colcheia_layers::cache::KVCache;

    /// The scorer and tokenizer closures' error type in these tests: a named
    /// stand-in proving the decode's error type parameter carries the caller's
    /// own error whole, named for the failure it carries.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum StubError {
        /// The scorer refused the step.
        ScorerClosed,
        /// The tokenizer refused the segment's tokens.
        TranscriptFailed,
    }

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
    ) -> Result<Vec<u32>, DecodeError<StubError>>
    where
        F: FnMut(u32) -> Result<Vec<f32>, StubError>,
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
    ) -> Result<Vec<u32>, DecodeError<StubError>>
    where
        F: FnMut(u32) -> Result<Vec<f32>, StubError>,
    {
        let observer = std::cell::RefCell::new(|_: TimestampedDecodeEvent| {});
        greedy_decode_timestamped_captured_observed(
            constants,
            capture,
            &observer,
            |_step, input_token| score_next(input_token),
        )
    }

    #[test]
    fn greedy_generation_breaks_ties_by_lowest_token_id_and_stops_on_eos() {
        let prefix = [100, 101];
        let mut scored = Vec::new();
        let tokens = greedy_decode_with::<String, _>(&prefix, 8, 3, &[0], &[2], None, |input| {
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
        let tokens = greedy_decode_with::<String, _>(&[5, 6], 4, 99, &[], &[], None, |_| {
            Ok(vec![0.0, 0.0, 0.0, 1.0])
        })
        .expect("greedy generation");

        assert_eq!(tokens, vec![5, 6, 3, 3]);
    }

    #[test]
    fn greedy_generation_rejects_empty_prefix_and_unusable_logits() {
        let empty = greedy_decode_with::<String, _>(&[], 4, 3, &[], &[], None, |_| Ok(vec![0.0]))
            .expect_err("an empty prefix is refused");
        assert!(
            matches!(empty, DecodeError::Request(RequestError::EmptyPrefix)),
            "the empty prefix is refused as a request error: {empty:?}"
        );

        let unusable =
            greedy_decode_with::<String, _>(&[0], 2, 3, &[0, 1], &[], None, |_| Ok(vec![0.0, 1.0]))
                .expect_err("fully suppressed logits are refused");
        assert!(
            matches!(
                unusable,
                DecodeError::NoUnsuppressedCandidate { position: 0 }
            ),
            "no unsuppressed candidate is its own failure: {unusable:?}"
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
        let tokens = greedy_decode_with::<String, _>(&prefix, 4, 99, &[], &[], None, make_scores())
            .expect("unobserved generation");
        let observed_tokens = greedy_decode_with::<String, _>(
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

        let lists = beam_candidates::<String>(logits, 2, 4, Some(&mask)).expect("beam candidates");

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
        let first_lists = beam_candidates::<String>(first_logits, 3, 2, Some(&first_step_mask))
            .expect("first step");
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
        let later_lists = beam_candidates::<String>(later_logits, 3, 2, Some(&suppress_mask))
            .expect("later step");
        let later_tokens: Vec<Vec<u32>> = later_lists
            .iter()
            .map(|list| list.iter().map(|c| c.token).collect())
            .collect();
        assert_eq!(later_tokens, vec![vec![1, 2], vec![1, 3], vec![1, 2]]);
    }

    /// Drive the loop for four steps at width 2 with crafted candidate lists so
    /// the winning hypothesis descends from beam 1 rather than beam 0, and
    /// check every slot's committed cache rows after each step's reorder.
    /// The logit-margin capture is inert unless it is installed: an unset
    /// variable opens no file, the loop with no capture returns the ids it
    /// always returns and writes nothing, and an installed capture appends one
    /// JSON line per step with the chosen id and both top-eight lists without
    /// moving a single id.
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
        let result =
            beam_decode_with::<String, _>(&mut search, &mut cache, 11, |input_tokens, cache| {
                assert_eq!(input_tokens, expected_inputs[step], "step {step} inputs");
                assert_eq!(cache.len(), step + 1, "step {step} cache length");
                let row: Vec<f32> = input_tokens.iter().map(|&t| t as f32).collect();
                let key = Tensor::from_data(TensorData::new(row.clone(), [2, 1, 1, 1]), &device);
                let value = Tensor::from_data(TensorData::new(row, [2, 1, 1, 1]), &device);
                let step_view = cache.write_self(0, key, value).expect("step cache write");
                cache.advance().expect("step cache advance");
                let committed = step_view
                    .key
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
    fn the_logit_margin_capture_is_inert_unless_set() {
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
            greedy_decode_timestamped_captured(
                &TimestampedDecodeConstants {
                    forced_prefix: &prefix,
                    max_length: 6,
                    eos_token: 2,
                    suppress_tokens: &[],
                    begin_suppress_tokens: &[],
                    timestamp_begin: 10,
                    max_initial_timestamp_index: None,
                },
                capture,
                |_| {
                    let scores = step_logits(call);
                    call += 1;
                    Ok(scores)
                },
            )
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
    }

    #[test]
    fn the_capture_record_resolves_from_the_values_the_caller_owns() {
        assert!(
            LogitMarginCapture::from_flag(false, None)
                .expect("a disabled capture opens no file")
                .is_none(),
            "no capture is opened while the flag is unset"
        );

        let missing = LogitMarginCapture::from_flag(true, None).expect_err("no path is malformed");
        assert!(
            matches!(missing, CaptureError::MissingPath),
            "the flag without a path is a malformed record: {missing:?}"
        );

        let empty_path = std::path::PathBuf::new();
        let empty = LogitMarginCapture::from_flag(true, Some(empty_path.clone()))
            .expect_err("an empty path is malformed");
        assert!(
            matches!(empty, CaptureError::MissingPath),
            "the flag with an empty path is a malformed record: {empty:?}"
        );

        let temp_dir = std::env::temp_dir();
        let unreadable = LogitMarginCapture::open(&temp_dir).expect_err("a directory is no file");
        match unreadable {
            CaptureError::Unreadable { path, .. } => assert_eq!(path, temp_dir),
            other => panic!("the unreadable path is carried: {other:?}"),
        }

        // The named path opens the file it names, before any decode runs.
        let path = temp_dir.join(format!(
            "colcheia-logit-margins-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("the clock reads")
                .as_nanos()
        ));
        let _ = std::fs::remove_file(&path);
        let named = LogitMarginCapture::from_flag(true, Some(path.clone()))
            .expect("the named capture opens")
            .expect("the flag with a path installs a capture");
        drop(named);
        assert!(path.exists(), "the named file is created");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_failed_capture_write_is_reported_as_the_capture_failure() {
        let full = std::path::Path::new("/dev/full");
        let mut capture = LogitMarginCapture::open(full).expect("the capture opens");

        let error = greedy_decode_timestamped_captured(
            &TimestampedDecodeConstants {
                forced_prefix: &[5, 6],
                max_length: 4,
                eos_token: 99,
                suppress_tokens: &[],
                begin_suppress_tokens: &[2],
                timestamp_begin: 10,
                max_initial_timestamp_index: None,
            },
            Some(&mut capture),
            |_| Ok(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        )
        .expect_err("the failed write is refused");

        assert!(
            matches!(error, DecodeError::Capture(CaptureError::Write { .. })),
            "the failed write rides whole as the capture failure: {error:?}"
        );
    }

    #[test]
    fn a_failing_scorer_is_reported_as_the_scorer_failure() {
        // Rule 4 sends the first generated id into the timestamp range: the
        // step's best timestamp id is 10, and the scorer refuses the step
        // continuing from it.
        let mut calls = 0;
        let error = greedy_decode_timestamped_with(
            &TimestampedDecodeConstants {
                forced_prefix: &[5, 6],
                max_length: 6,
                eos_token: 99,
                suppress_tokens: &[],
                begin_suppress_tokens: &[],
                timestamp_begin: 10,
                max_initial_timestamp_index: None,
            },
            move |_input| -> Result<Vec<f32>, StubError> {
                calls += 1;
                match calls {
                    1 => {
                        let mut logits = vec![0.0; 11];
                        logits[10] = 1.0;
                        Ok(logits)
                    }
                    _ => Err(StubError::ScorerClosed),
                }
            },
        )
        .expect_err("the failing scorer is refused");

        match error {
            DecodeError::Scorer {
                position,
                token,
                source,
            } => {
                assert_eq!(position, 1);
                assert_eq!(token, 10);
                assert_eq!(source, StubError::ScorerClosed);
            }
            other => panic!("the scorer failure carries its error as source: {other:?}"),
        }
    }

    #[test]
    fn the_timestamped_segments_carry_the_transcript_failure() {
        struct FailingTokenizer;
        impl TranscriptText<StubError> for FailingTokenizer {
            fn decode_transcript(&self, _tokens: &[u32]) -> Result<String, StubError> {
                Err(StubError::TranscriptFailed)
            }
        }

        let error = build_timestamped_segments::<StubError, _>(
            &[10, 11],
            10,
            0.02,
            1500.0,
            &FailingTokenizer,
        )
        .expect_err("the failing transcript decoder is refused");
        match error {
            DecodeError::Transcript { position, source } => {
                assert_eq!(position, 0);
                assert_eq!(source, StubError::TranscriptFailed);
            }
            other => panic!("the transcript failure carries its error as source: {other:?}"),
        }
    }

    #[test]
    fn a_timestamp_below_the_range_is_refused_while_building_segments() {
        struct EchoTokenizer;
        impl TranscriptText<StubError> for EchoTokenizer {
            fn decode_transcript(&self, tokens: &[u32]) -> Result<String, StubError> {
                Ok(format!("{tokens:?}"))
            }
        }

        let error = build_timestamped_segments::<StubError, _>(
            &[5, 6, 9, 10, 11],
            10,
            0.02,
            1500.0,
            &EchoTokenizer,
        )
        .expect_err("a below-range timestamp is refused");
        assert!(
            matches!(
                error,
                DecodeError::TimestampTokenBelowRange {
                    position: 0,
                    token: 5,
                    timestamp_begin: 10
                }
            ),
            "the below-range timestamp is named with its position: {error:?}"
        );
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
    fn a_timestamp_after_an_open_pair_is_suppressed() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let mut calls = 0usize;
        let tokens = greedy_decode_timestamped_with(
            &TimestampedDecodeConstants {
                forced_prefix: &prefix,
                max_length: prefix.len() + 2,
                eos_token: 50_257,
                suppress_tokens: &[],
                begin_suppress_tokens: &[],
                timestamp_begin: 50_365,
                max_initial_timestamp_index: None,
            },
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
    fn the_no_timestamps_token_is_suppressed_at_every_step() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let mut calls = 0usize;
        let tokens = greedy_decode_timestamped_with(
            &TimestampedDecodeConstants {
                forced_prefix: &prefix,
                max_length: prefix.len() + 2,
                eos_token: 50_257,
                suppress_tokens: &[],
                begin_suppress_tokens: &[],
                timestamp_begin: 50_365,
                max_initial_timestamp_index: None,
            },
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

    /// Rule 3's strict case: before a pair closes, a timestamp must be strictly
    /// greater than the last one (`generation/logits_process.py:2036-2042`).
    ///
    /// Arithmetic, per step: step 1 picks 50365; step 2 picks text 1000; step 3
    /// gives 50365 the greatest raw value (50.0) — rule 3 suppresses
    /// `[50365, 50366)` because the last token is text, so 1000 (-50.0) wins
    /// over every remaining timestamp (-100.0, mass ≈ -92.7 is below -50.0).
    /// Rule 3's equal-after-a-closing case: after a pair's closing timestamp
    /// the next timestamp may equal it (`generation/logits_process.py:2036-2040`).
    ///
    /// Arithmetic, per step: step 1 picks 50365; step 2 picks text 1000; step 3
    /// returns the closing timestamp 50366 (30.0; only 50365 is suppressed);
    /// step 4 gives 50366 the greatest raw value (40.0) with every text id at
    /// -100.0, and rule 3 suppresses `[50365, 50366)` only, so 50366 is picked
    /// again — a timestamp equal to its closing neighbour.
    #[test]
    fn text_below_the_end_token_is_suppressed_after_a_closing_timestamp() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let mut calls = 0usize;
        let tokens = greedy_decode_timestamped_with(
            &TimestampedDecodeConstants {
                forced_prefix: &prefix,
                max_length: prefix.len() + 4,
                eos_token: 50_257,
                suppress_tokens: &[],
                begin_suppress_tokens: &[],
                timestamp_begin: 50_365,
                max_initial_timestamp_index: None,
            },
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
    fn a_timestamp_must_be_strictly_greater_before_a_pair_closes() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let mut calls = 0usize;
        let tokens = greedy_decode_timestamped_with(
            &TimestampedDecodeConstants {
                forced_prefix: &prefix,
                max_length: prefix.len() + 3,
                eos_token: 50_257,
                suppress_tokens: &[],
                begin_suppress_tokens: &[],
                timestamp_begin: 50_365,
                max_initial_timestamp_index: None,
            },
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
    fn a_timestamp_may_equal_the_closing_timestamp() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let mut calls = 0usize;
        let tokens = greedy_decode_timestamped_with(
            &TimestampedDecodeConstants {
                forced_prefix: &prefix,
                max_length: prefix.len() + 4,
                eos_token: 50_257,
                suppress_tokens: &[],
                begin_suppress_tokens: &[],
                timestamp_begin: 50_365,
                max_initial_timestamp_index: None,
            },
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
    fn the_timestamp_mass_beats_every_text_token() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let run = |text_logit: f32, language_logit: f32| {
            let mut calls = 0usize;
            greedy_decode_timestamped_with(
                &TimestampedDecodeConstants {
                    forced_prefix: &prefix,
                    max_length: prefix.len() + 3,
                    eos_token: 50_257,
                    suppress_tokens: &[],
                    begin_suppress_tokens: &[],
                    timestamp_begin: 50_365,
                    max_initial_timestamp_index: None,
                },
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

    #[test]
    fn one_readback_per_step_is_kept() {
        let prefix = [50_258_u32, 50_259, 50_360];
        let mut calls = 0usize;
        let mut inputs = Vec::new();
        let tokens = greedy_decode_timestamped_with(
            &TimestampedDecodeConstants {
                forced_prefix: &prefix,
                max_length: prefix.len() + 4,
                eos_token: 50_257,
                suppress_tokens: &[],
                begin_suppress_tokens: &[],
                timestamp_begin: 50_365,
                max_initial_timestamp_index: None,
            },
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

        let tokens = greedy_decode_timestamped_captured_observed::<String, _, _>(
            &TimestampedDecodeConstants {
                forced_prefix: &[1, 2, 3],
                max_length: 6,
                eos_token: 7,
                suppress_tokens: &[],
                begin_suppress_tokens: &[],
                timestamp_begin: 4,
                max_initial_timestamp_index: None,
            },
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
