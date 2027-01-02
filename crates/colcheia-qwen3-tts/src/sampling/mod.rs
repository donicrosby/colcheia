//! The talker's logits pipeline and seeded sampling.
//!
//! The pipeline follows the reference implementation's logits processors in
//! the order `transformers` 4.57.3 applies them: repetition penalty, minimum
//! new tokens, suppressed ids, then — when sampling — temperature, top-k and
//! top-p.

use rand::distr::weighted::WeightedIndex;
use rand::distr::Distribution;
use rand::rngs::ChaCha12Rng;
use rand::SeedableRng;

use crate::error::Qwen3TtsError;

/// The controls one frame's logits pass through before its id is chosen.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingSettings {
    /// Whether a draw chooses the id; otherwise the highest score wins.
    pub do_sample: bool,
    /// The logit scale; 1.0 leaves the scores as they are.
    pub temperature: f64,
    /// The number of highest scores kept; 0 keeps every id.
    pub top_k: usize,
    /// The cumulative probability kept; 1.0 keeps every id.
    pub top_p: f64,
    /// The divisor for a generated id's positive score or multiplier for its
    /// negative score; 1.0 leaves the scores as they are.
    pub repetition_penalty: f64,
    /// The codec end-of-speech id.
    pub codec_eos_id: u32,
    /// The frames generated before the end-of-speech id may be drawn.
    pub min_new_tokens: usize,
    /// The number of ids at the vocabulary's top whose scores are suppressed.
    pub suppress_last_tokens: usize,
    /// Whether the end-of-speech id is exempt from the suppressed top range
    /// and ends the sequence when drawn.
    pub allow_codec_eos: bool,
}

/// A seeded sampler over the logits pipeline.
///
/// The sampler keeps the ids it has sampled so far: the reference launches
/// generation from input embeddings with no prompt ids, so the repetition
/// penalty and the minimum new-frame count see only generated ids.
pub struct Sampler {
    settings: SamplingSettings,
    rng: ChaCha12Rng,
    generated: Vec<u32>,
}

impl Sampler {
    /// A sampler over the settings; `seed` fixes the draw sequence.
    pub fn new(settings: SamplingSettings, seed: u64) -> Self {
        Self {
            settings,
            rng: ChaCha12Rng::seed_from_u64(seed),
            generated: Vec::new(),
        }
    }

    /// The ids sampled so far, in order.
    pub fn generated(&self) -> &[u32] {
        &self.generated
    }

    /// Process one frame's logits and return the chosen id.
    ///
    /// `logits` holds one score per codec vocabulary id.
    ///
    /// # Errors
    ///
    /// [`Qwen3TtsError::NoSamplingCandidate`] when the pipeline leaves no
    /// finite score to draw from.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, Qwen3TtsError> {
        let scores = process_logits(logits, &self.settings, &self.generated);
        let chosen = if self.settings.do_sample {
            self.draw(&scores)?
        } else {
            argmax(&scores).ok_or(Qwen3TtsError::NoSamplingCandidate)?
        };
        self.generated.push(chosen);
        Ok(chosen)
    }

    /// Draw an id from the processed scores' softmax distribution.
    fn draw(&mut self, scores: &[f64]) -> Result<u32, Qwen3TtsError> {
        let probabilities = softmax(scores);
        let weights =
            WeightedIndex::new(probabilities).map_err(|_| Qwen3TtsError::NoSamplingCandidate)?;
        Ok(weights.sample(&mut self.rng) as u32)
    }
}

/// Apply the reference's logits pipeline, in the order the reference applies
/// its processors:
///
/// 1. repetition penalty over the generated ids (`RepetitionPenaltyLogitsProcessor`):
///    a generated id's positive score divides by the penalty, its negative
///    score multiplies by it;
/// 2. minimum new tokens (`MinNewTokensLengthLogitsProcessor`): while fewer
///    than `min_new_tokens` frames exist, the end-of-speech id scores `-inf`;
/// 3. suppressed ids (`SuppressTokensLogitsProcessor`): the vocabulary's top
///    `suppress_last_tokens` ids score `-inf`, except the end-of-speech id
///    when `allow_codec_eos` is set;
/// 4. only when `do_sample`: temperature (divide every score), top-k (keep the
///    `top_k` highest scores and suppress the rest), top-p (keep the
///    smallest set of highest scores whose cumulative probability reaches
///    `top_p`, never suppressing every id).
///
/// `generated` holds the ids already sampled for the sequence.
pub fn process_logits(logits: &[f32], settings: &SamplingSettings, generated: &[u32]) -> Vec<f64> {
    let mut scores: Vec<f64> = logits.iter().map(|&score| f64::from(score)).collect();
    let vocab_size = scores.len();

    if settings.repetition_penalty != 1.0 {
        let mut penalized = vec![false; vocab_size];
        for &id in generated {
            let index = id as usize;
            if index < vocab_size && !penalized[index] {
                penalized[index] = true;
                let score = scores[index];
                scores[index] = if score < 0.0 {
                    score * settings.repetition_penalty
                } else {
                    score / settings.repetition_penalty
                };
            }
        }
    }

    let eos = settings.codec_eos_id as usize;
    if generated.len() < settings.min_new_tokens && eos < vocab_size {
        scores[eos] = f64::NEG_INFINITY;
    }

    let suppressed_start = vocab_size.saturating_sub(settings.suppress_last_tokens);
    for (id, score) in scores.iter_mut().enumerate().skip(suppressed_start) {
        if !(settings.allow_codec_eos && id == eos) {
            *score = f64::NEG_INFINITY;
        }
    }

    if settings.do_sample {
        if settings.temperature != 1.0 {
            for score in &mut scores {
                *score /= settings.temperature;
            }
        }
        if settings.top_k > 0 {
            suppress_below_top_k(&mut scores, settings.top_k);
        }
        if settings.top_p < 1.0 {
            suppress_below_top_p(&mut scores, settings.top_p);
        }
    }

    scores
}

/// Suppress every score strictly below the `top_k`-th highest. Ties at the
/// threshold stay, as they do under the reference's threshold mask.
fn suppress_below_top_k(scores: &mut [f64], top_k: usize) {
    let top_k = top_k.max(1);
    if scores.len() <= top_k {
        return;
    }
    let mut descending = scores.to_vec();
    descending.sort_by(|a, b| b.total_cmp(a));
    let threshold = descending[top_k - 1];
    for score in scores.iter_mut() {
        if *score < threshold {
            *score = f64::NEG_INFINITY;
        }
    }
}

/// Keep the smallest set of highest scores whose cumulative probability
/// reaches `top_p`, always keeping at least one id: the highest score.
fn suppress_below_top_p(scores: &mut [f64], top_p: f64) {
    if scores.is_empty() {
        return;
    }
    // Ascending by score, ties by id, as the reference sorts the distribution
    // before taking its cumulative sum.
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b)));

    let mut max = f64::NEG_INFINITY;
    for &index in &order {
        if scores[index].is_finite() && scores[index] > max {
            max = scores[index];
        }
    }
    if !max.is_finite() {
        return;
    }

    let weights: Vec<f64> = order
        .iter()
        .map(|&index| {
            let score = scores[index];
            if score.is_finite() {
                (score - max).exp()
            } else {
                0.0
            }
        })
        .collect();
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return;
    }

    let threshold = 1.0 - top_p;
    let mut cumulative = 0.0;
    let last = order.len() - 1;
    for (position, &index) in order.iter().enumerate() {
        cumulative += weights[position] / total;
        if position < last && cumulative <= threshold {
            scores[index] = f64::NEG_INFINITY;
        }
    }
}

/// The softmax over the scores; non-finite scores weigh nothing.
fn softmax(scores: &[f64]) -> Vec<f64> {
    let mut max = f64::NEG_INFINITY;
    for &score in scores {
        if score.is_finite() && score > max {
            max = score;
        }
    }
    if !max.is_finite() {
        return vec![0.0; scores.len()];
    }
    let mut weights: Vec<f64> = scores
        .iter()
        .map(|&score| {
            if score.is_finite() {
                (score - max).exp()
            } else {
                0.0
            }
        })
        .collect();
    let total: f64 = weights.iter().sum();
    if total > 0.0 {
        for weight in &mut weights {
            *weight /= total;
        }
    }
    weights
}

/// The index of the largest finite score; the first index wins a tie.
fn argmax(scores: &[f64]) -> Option<u32> {
    let mut best: Option<(usize, f64)> = None;
    for (index, &score) in scores.iter().enumerate() {
        if score.is_finite() && best.is_none_or(|(_, value)| score > value) {
            best = Some((index, score));
        }
    }
    best.map(|(index, _)| index as u32)
}
