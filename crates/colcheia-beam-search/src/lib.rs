//! Model-independent beam search over a caller's per-step candidate scores.
//!
//! This crate implements the search algorithm — candidate expansion, cumulative
//! scoring, finished-hypothesis bookkeeping, the stop heuristic and the final
//! ranking — over the per-beam candidate lists its caller hands it each step.
//! It depends on no tensor library and names no model: the caller runs its own
//! decoding step, reduces each active beam's vocabulary to its best
//! `2 * num_beams` candidates, applies its own token suppressions, and hands
//! the compact lists here.
//!
//! The search keeps the top `2 * num_beams` candidates across all beams
//! together (one global selection, not a per-beam quota), scores them by the
//! parent's cumulative raw log-softmax sum plus the candidate's log-softmax,
//! and refills the active set with the best `num_beams` candidates that have
//! not finished. A candidate emitting the end token or reaching the length
//! bound leaves the active set and, when it ranks in the step's top
//! `num_beams`, joins the finished set at its length-normalized score; the
//! finished set keeps the best `num_beams` by normalized score, duplicate
//! token sequences included. With nothing finished the search continues; it
//! stops when no alive beam's normalized bound can beat the worst finished
//! score or when every candidate has reached the length bound. Score ties are
//! broken by the lower token id, then the lower parent beam.
//!
//! # Example
//!
//! ```
//! use colcheia_beam_search::{BeamSearch, BeamSearchConfig, Candidate};
//!
//! let mut search = BeamSearch::new(BeamSearchConfig {
//!     num_beams: 2,
//!     length_penalty: 1.0,
//!     max_length: 8,
//!     end_token: 99,
//!     pad_token: 0,
//!     prefix: vec![1, 2, 3, 4],
//! })
//! .unwrap();
//!
//! // First step: only the prefix beam competes, so one candidate list is
//! // handed in — the prefix beam's best `2 * num_beams` candidates.
//! let first = search.step(&[vec![
//!     Candidate { token: 10, log_prob: -0.1 },
//!     Candidate { token: 11, log_prob: -0.2 },
//!     Candidate { token: 12, log_prob: -0.3 },
//!     Candidate { token: 13, log_prob: -0.4 },
//!     Candidate { token: 14, log_prob: -0.5 },
//! ]]);
//! assert_eq!(first.active, 2);
//! assert!(first.mapping.iter().all(|m| m.parent == 0));
//! assert!(!first.stopped);
//!
//! // Later steps: one already-reduced candidate list per active beam, in
//! // slot order. The mapping names each slot's parent beam (the cache-reorder
//! // mapping) and the token it continues with.
//! let second = search.step(&[
//!     vec![
//!         Candidate { token: 20, log_prob: -0.1 },
//!         Candidate { token: 21, log_prob: -0.2 },
//!     ],
//!     vec![
//!         Candidate { token: 22, log_prob: -0.1 },
//!         Candidate { token: 23, log_prob: -0.2 },
//!     ],
//! ]);
//! assert_eq!(second.mapping.len(), 2);
//!
//! let best = search.result();
//! assert_eq!(best.tokens.len(), 2);
//! ```

use std::error::Error;
use std::fmt;

/// One candidate continuation of one beam: a token and its log-softmax.
///
/// Candidates handed to [`BeamSearch::step`] must already be suppressed by
/// the caller and reduced to the beam's best `2 * num_beams` entries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// The token this candidate appends to its parent's sequence.
    pub token: u32,
    /// The candidate's log-softmax score.
    pub log_prob: f32,
}

/// How one beam slot continues: the parent beam it descends from and the
/// token it emits this step.
///
/// The parent index addresses the beam batch as it was ordered at the
/// previous step, so the sequence of `BeamMapping`s per step is the
/// cache-reorder mapping the caller applies before the next forward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BeamMapping {
    /// The previous slot this slot's history descends from.
    pub parent: usize,
    /// The token this slot emits; the pad token for a dead slot.
    pub token: u32,
}

/// The search's answer to one [`BeamSearch::step`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepOutcome {
    /// One continuation mapping per beam slot, in slot order.
    ///
    /// Live slots come first; trailing dead slots map to themselves with the
    /// pad token, so applying the mapping to a fixed-width batch is always
    /// valid.
    pub mapping: Vec<BeamMapping>,
    /// How many leading slots of `mapping` carry a live beam.
    pub active: usize,
    /// Whether the search has stopped. Once set, no further [`BeamSearch::step`]
    /// calls are allowed.
    pub stopped: bool,
}

/// A hypothesis: a generated token sequence and its normalized score.
///
/// `tokens` holds the generated tokens after the forced prefix, including a
/// terminating end token when the hypothesis finished by one.
#[derive(Debug, Clone, PartialEq)]
pub struct Hypothesis {
    /// Generated tokens after the forced prefix.
    pub tokens: Vec<u32>,
    /// The raw cumulative sum divided by `generated_len ** length_penalty`.
    pub normalized_score: f32,
}

/// Configuration for a [`BeamSearch`]: everything the search needs that is
/// the caller's to decide.
#[derive(Debug, Clone, PartialEq)]
pub struct BeamSearchConfig {
    /// The beam width: active beams carried per step and the finished set's
    /// capacity. Must be at least 1.
    pub num_beams: usize,
    /// The length penalty of the normalized score. Must be finite and
    /// non-negative.
    pub length_penalty: f32,
    /// The total sequence length bound, forced prefix included.
    pub max_length: usize,
    /// The end token: a candidate emitting it is finished.
    pub end_token: u32,
    /// The pad token: emitted by dead slots of a partially refilled batch.
    pub pad_token: u32,
    /// The forced prefix every hypothesis starts from.
    pub prefix: Vec<u32>,
}

/// Why a [`BeamSearchConfig`] was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// `num_beams` was zero.
    ZeroWidth,
    /// `length_penalty` was not finite, or was negative.
    InvalidLengthPenalty,
    /// `max_length` did not leave room for at least one generated token
    /// beyond the prefix.
    LengthBoundNotBeyondPrefix {
        /// The configured total length bound.
        max_length: usize,
        /// The forced prefix's length.
        prefix_len: usize,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroWidth => write!(f, "num_beams must be at least 1"),
            Self::InvalidLengthPenalty => {
                write!(f, "length_penalty must be finite and non-negative")
            }
            Self::LengthBoundNotBeyondPrefix {
                max_length,
                prefix_len,
            } => write!(
                f,
                "max_length {max_length} leaves no generated token beyond the prefix of {prefix_len}"
            ),
        }
    }
}

impl Error for ConfigError {}

/// One live beam's tracked state.
#[derive(Debug, Clone)]
struct ActiveBeam {
    /// Generated tokens after the prefix.
    tokens: Vec<u32>,
    /// The cumulative raw log-softmax sum.
    sum: f32,
}

/// Beam search over the caller's per-step candidate lists.
///
/// See the crate-level documentation for the algorithm and an example.
#[derive(Debug, Clone)]
pub struct BeamSearch {
    num_beams: usize,
    length_penalty: f32,
    max_length: usize,
    end_token: u32,
    pad_token: u32,
    prefix_len: usize,
    /// Live beams, in slot order; the first `StepOutcome::active` slots.
    active: Vec<ActiveBeam>,
    /// Finished hypotheses, best normalized score first after each step.
    finished: Vec<Hypothesis>,
    /// Generated steps completed.
    steps: usize,
    stopped: bool,
}

impl BeamSearch {
    /// Builds a search from the caller's configuration.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::ZeroWidth`] when `num_beams` is zero,
    /// [`ConfigError::InvalidLengthPenalty`] when `length_penalty` is not
    /// finite or is negative, and [`ConfigError::LengthBoundNotBeyondPrefix`]
    /// when `max_length` leaves no room for a generated token beyond the
    /// prefix.
    pub fn new(config: BeamSearchConfig) -> Result<Self, ConfigError> {
        if config.num_beams == 0 {
            return Err(ConfigError::ZeroWidth);
        }
        if !config.length_penalty.is_finite() || config.length_penalty < 0.0 {
            return Err(ConfigError::InvalidLengthPenalty);
        }
        if config.max_length <= config.prefix.len() {
            return Err(ConfigError::LengthBoundNotBeyondPrefix {
                max_length: config.max_length,
                prefix_len: config.prefix.len(),
            });
        }
        Ok(Self {
            num_beams: config.num_beams,
            length_penalty: config.length_penalty,
            max_length: config.max_length,
            end_token: config.end_token,
            pad_token: config.pad_token,
            prefix_len: config.prefix.len(),
            active: vec![ActiveBeam {
                tokens: Vec::new(),
                sum: 0.0,
            }],
            finished: Vec::new(),
            steps: 0,
            stopped: false,
        })
    }

    /// Advances the search one step over the caller's candidate lists.
    ///
    /// At the first generated step exactly one list is expected — the prefix
    /// beam's candidates, since no other beam can compete. Later steps expect
    /// one list per currently active beam, in slot order; extra lists are
    /// ignored. Each consulted list is that beam's best `2 * num_beams`
    /// `(token, log-probability)` pairs, already suppressed.
    ///
    /// # Panics
    ///
    /// Panics when called after the search has stopped, when fewer candidate
    /// lists than active beams are handed in, or when a consulted candidate's
    /// log-probability is NaN. All three are caller bugs: the search hands
    /// back `StepOutcome::stopped` and the expected list count is the
    /// previous outcome's `active`.
    pub fn step(&mut self, candidates: &[Vec<Candidate>]) -> StepOutcome {
        assert!(!self.stopped, "step called after the search stopped");
        let lists_needed = self.active.len();
        assert!(
            candidates.len() >= lists_needed,
            "step {} expects at least {lists_needed} candidate lists, got {}",
            self.steps,
            candidates.len()
        );
        for candidate in candidates.iter().take(lists_needed).flatten() {
            assert!(
                !candidate.log_prob.is_nan(),
                "candidate log-probabilities must not be NaN"
            );
        }

        // One global pool over all beams: the caller's per-beam lists carry
        // everything the global top `2 * num_beams` can need, since a
        // candidate outside its own beam's best `2 * num_beams` is outranked
        // by that many candidates of its own beam alone.
        let mut pool: Vec<(f32, u32, usize)> = Vec::new();
        for (slot, list) in candidates.iter().take(lists_needed).enumerate() {
            let parent_sum = self.active[slot].sum;
            for candidate in list {
                pool.push((parent_sum + candidate.log_prob, candidate.token, slot));
            }
        }
        // Score descending; ties by lower token id, then lower parent beam.
        pool.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .expect("candidate scores are NaN-checked at entry")
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        pool.truncate(2 * self.num_beams);

        self.steps += 1;
        let generated_len = self.steps as f32;
        let total_after = self.prefix_len + self.steps;
        assert!(
            total_after <= self.max_length,
            "the search overran max_length: the stop flag was ignored"
        );

        let mut mapping = Vec::with_capacity(self.num_beams);
        let mut new_active: Vec<ActiveBeam> = Vec::with_capacity(self.num_beams);
        for (rank, &(sum, token, parent)) in pool.iter().enumerate() {
            let finished = token == self.end_token || total_after >= self.max_length;
            if finished {
                // Only candidates in the step's top `num_beams` join the
                // finished set, at their normalized score.
                if rank < self.num_beams {
                    let mut tokens = self.active[parent].tokens.clone();
                    tokens.push(token);
                    self.finished.push(Hypothesis {
                        tokens,
                        normalized_score: sum / generated_len.powf(self.length_penalty),
                    });
                }
            } else if new_active.len() < self.num_beams {
                let mut tokens = self.active[parent].tokens.clone();
                tokens.push(token);
                new_active.push(ActiveBeam { tokens, sum });
                mapping.push(BeamMapping { parent, token });
            }
        }
        // The finished set keeps the best `num_beams` by normalized score,
        // duplicate token sequences included. It stays sorted best-first, so
        // `result` and the stop rule read its head and tail directly.
        self.finished.sort_by(|a, b| {
            b.normalized_score
                .partial_cmp(&a.normalized_score)
                .expect("finished scores are computed from NaN-checked input")
        });
        self.finished.truncate(self.num_beams);
        for slot in new_active.len()..self.num_beams {
            mapping.push(BeamMapping {
                parent: slot,
                token: self.pad_token,
            });
        }
        self.active = new_active;

        // Stop when no alive beam can improve the finished set, or when no
        // valid continuation remains; while nothing has finished the search
        // always continues.
        let valid_continuation = !self.active.is_empty();
        let improvement_possible = if self.finished.is_empty() {
            true
        } else if self.active.is_empty() {
            false
        } else {
            let best_alive = self
                .active
                .iter()
                .map(|beam| beam.sum)
                .fold(f32::NEG_INFINITY, f32::max);
            let worst_finished = self
                .finished
                .iter()
                .map(|hypothesis| hypothesis.normalized_score)
                .fold(f32::INFINITY, f32::min);
            best_alive / generated_len.powf(self.length_penalty) > worst_finished
        };
        self.stopped = !(improvement_possible && valid_continuation);

        StepOutcome {
            mapping,
            active: self.active.len(),
            stopped: self.stopped,
        }
    }

    /// The finished hypotheses held at the moment, best normalized score
    /// first, at most `num_beams` entries.
    #[must_use]
    pub fn finished(&self) -> &[Hypothesis] {
        &self.finished
    }

    /// The search's answer: the best finished hypothesis, or the best active
    /// beam when none has finished.
    ///
    /// Before any step, or when neither finished nor active hypotheses exist,
    /// this is the empty hypothesis with score 0.0.
    #[must_use]
    pub fn result(&self) -> Hypothesis {
        if let Some(best) = self.finished.first() {
            return best.clone();
        }
        if self.steps == 0 {
            return Hypothesis {
                tokens: Vec::new(),
                normalized_score: 0.0,
            };
        }
        let generated_len = self.steps as f32;
        let mut best: Option<(&ActiveBeam, f32)> = None;
        for beam in &self.active {
            let normalized = beam.sum / generated_len.powf(self.length_penalty);
            let better = match best {
                Some((_, best_score)) => normalized > best_score,
                None => true,
            };
            if better {
                best = Some((beam, normalized));
            }
        }
        match best {
            Some((beam, normalized)) => Hypothesis {
                tokens: beam.tokens.clone(),
                normalized_score: normalized,
            },
            None => Hypothesis {
                tokens: Vec::new(),
                normalized_score: 0.0,
            },
        }
    }
}

