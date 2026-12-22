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
//! broken by the lower token id; candidates with equal scores and equal token
//! ids keep their pool fill order (slot order, then list position) under the
//! stable sort.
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
//! ]]).unwrap();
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
//! ]).unwrap();
//! assert_eq!(second.mapping.len(), 2);
//!
//! let best = search.result();
//! assert_eq!(best.tokens.len(), 2);
//! ```

pub mod error;
pub use crate::error::{ConfigError, StepError};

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
    /// # Errors
    ///
    /// Returns [`StepError::SearchStopped`] when called after the search has
    /// stopped, [`StepError::TooFewCandidateLists`] when fewer candidate
    /// lists than active beams are handed in, or
    /// [`StepError::NonFiniteLogProbability`] when a consulted candidate's
    /// log-probability is not finite. A rejected step leaves the search
    /// unchanged.
    pub fn step(&mut self, candidates: &[Vec<Candidate>]) -> Result<StepOutcome, StepError> {
        if self.stopped {
            return Err(StepError::SearchStopped);
        }
        let lists_needed = self.active.len();
        if candidates.len() < lists_needed {
            return Err(StepError::TooFewCandidateLists {
                step: self.steps,
                needed: lists_needed,
                actual: candidates.len(),
            });
        }
        for candidate in candidates.iter().take(lists_needed).flatten() {
            if !candidate.log_prob.is_finite() {
                return Err(StepError::NonFiniteLogProbability);
            }
        }

        let mut pool: Vec<(f32, u32, usize)> = Vec::new();
        for (slot, list) in candidates.iter().take(lists_needed).enumerate() {
            let parent_sum = self.active[slot].sum;
            for candidate in list {
                pool.push((parent_sum + candidate.log_prob, candidate.token, slot));
            }
        }
        // Score descending; ties by lower token id. The pool is filled in slot
        // order, so equal-score, equal-token candidates already stand in pool
        // fill order and the stable sort preserves it.
        pool.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        pool.truncate(2 * self.num_beams);

        self.steps += 1;
        let generated_len = self.steps as f32;
        let total_after = self.prefix_len + self.steps;
        // Honoring each stopped outcome keeps legal calls below max_length.
        debug_assert!(
            total_after <= self.max_length,
            "the search overran max_length: the stop flag was ignored"
        );

        let mut mapping = Vec::with_capacity(self.num_beams);
        let mut new_active: Vec<ActiveBeam> = Vec::with_capacity(self.num_beams);
        for (rank, &(sum, token, parent)) in pool.iter().enumerate() {
            let finished = token == self.end_token || total_after >= self.max_length;
            if finished {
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
        self.finished
            .sort_by(|a, b| b.normalized_score.total_cmp(&a.normalized_score));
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

        Ok(StepOutcome {
            mapping,
            active: self.active.len(),
            stopped: self.stopped,
        })
    }

    /// The finished hypotheses held at the moment, best normalized score
    /// first, at most `num_beams` entries.
    pub fn finished(&self) -> &[Hypothesis] {
        &self.finished
    }

    /// The search's answer: the best finished hypothesis, or the best active
    /// beam when none has finished.
    ///
    /// Before any step, or when neither finished nor active hypotheses exist,
    /// this is the empty hypothesis with score 0.0.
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

#[cfg(test)]
mod tests {
    use super::*;

    const END: u32 = 99;
    const PAD: u32 = 0;

    fn config(num_beams: usize) -> BeamSearchConfig {
        BeamSearchConfig {
            num_beams,
            length_penalty: 1.0,
            max_length: 64,
            end_token: END,
            pad_token: PAD,
            prefix: vec![1, 2, 3, 4],
        }
    }

    fn candidate(token: u32, log_prob: f32) -> Candidate {
        Candidate { token, log_prob }
    }

    fn assert_approx_eq(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-6,
            "expected {expected}, got {actual}"
        );
    }

    /// Rejects NaN and both infinities before mutating search state.
    #[test]
    fn nonfinite_candidate_is_a_typed_error() {
        for score in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut search = BeamSearch::new(config(1)).unwrap();
            assert_eq!(
                search.step(&[vec![candidate(5, score)]]),
                Err(StepError::NonFiniteLogProbability)
            );
            assert_eq!(search.steps, 0);
        }
    }

    /// Fewer candidate lists than active beams are rejected without mutation.
    #[test]
    fn step_contract_violations_are_typed_errors() {
        let mut search = BeamSearch::new(config(2)).unwrap();
        search
            .step(&[vec![candidate(5, -0.1), candidate(6, -0.2)]])
            .unwrap();
        let steps = search.steps;
        assert_eq!(
            search.step(&[vec![candidate(7, -0.1)]]),
            Err(StepError::TooFewCandidateLists {
                step: 1,
                needed: 2,
                actual: 1,
            })
        );
        assert_eq!(search.steps, steps);
    }

    /// Extreme finite values keep candidate and completed-score sorting total.
    #[test]
    fn extreme_scores_order_without_panicking() {
        let mut beam_config = config(3);
        beam_config.length_penalty = 200.0;
        beam_config.max_length = 7;
        let mut search = BeamSearch::new(beam_config).unwrap();

        let first = search
            .step(&[vec![
                candidate(7, f32::MAX),
                candidate(8, f32::MAX),
                candidate(9, 0.0),
            ]])
            .unwrap();
        assert_eq!(
            first.mapping.iter().map(|m| m.token).collect::<Vec<_>>(),
            vec![7, 8, 9]
        );
        assert!(search.active.iter().all(|beam| beam.sum.is_finite()));

        // Two steps of +f32::MAX candidates overflow accumulated sums to +inf.
        let second = search
            .step(&[
                vec![candidate(10, f32::MAX)],
                vec![candidate(11, f32::MAX)],
                vec![candidate(12, f32::MAX)],
            ])
            .unwrap();
        let sums: Vec<f32> = search.active.iter().map(|beam| beam.sum).collect();
        assert_eq!(sums, vec![f32::INFINITY, f32::INFINITY, f32::MAX]);
        assert_eq!(
            second.mapping.iter().map(|m| m.token).collect::<Vec<_>>(),
            vec![10, 11, 12]
        );

        // At the length bound every candidate finishes, and 3^200 overflows to
        // +inf so the infinite sums normalize to NaN while the finite sum
        // normalizes to 0.0; the finished ordering stays total.
        let third = search
            .step(&[
                vec![candidate(20, 0.0)],
                vec![candidate(21, 0.0)],
                vec![candidate(22, 0.0)],
            ])
            .unwrap();
        assert!(third.stopped);
        let finished = search.finished();
        assert_eq!(finished.len(), 3);
        assert!(finished.windows(2).all(|pair| pair[0]
            .normalized_score
            .total_cmp(&pair[1].normalized_score)
            != std::cmp::Ordering::Less));
        let finite: Vec<_> = finished
            .iter()
            .filter(|hypothesis| !hypothesis.normalized_score.is_nan())
            .collect();
        assert_eq!(finite.len(), 1);
        assert_eq!(finite[0].tokens, vec![9, 12, 22]);
        assert_eq!(finite[0].normalized_score, 0.0);
        let nan_tokens: Vec<Vec<u32>> = finished
            .iter()
            .filter(|hypothesis| hypothesis.normalized_score.is_nan())
            .map(|hypothesis| hypothesis.tokens.clone())
            .collect();
        assert_eq!(nan_tokens, vec![vec![7, 10, 20], vec![8, 11, 21]]);
    }

    /// A stopped search refuses another step and preserves its result.
    #[test]
    fn stepping_after_stop_is_refused() {
        let mut search = BeamSearch::new(config(1)).unwrap();
        assert!(search.step(&[vec![candidate(END, -0.1)]]).unwrap().stopped);
        let result = search.result();
        assert_eq!(
            search.step(&[vec![candidate(5, -0.1)]]),
            Err(StepError::SearchStopped)
        );
        assert_eq!(search.result(), result);
    }

    /// A width-1 search completes end to end: it keeps the best candidate
    /// each step, moves an end-token candidate to the finished set, and
    /// returns it — the degenerate case that must coincide with greedy
    /// decoding.
    #[test]
    fn width_1_follows_the_best_candidate_to_completion() {
        let mut search = BeamSearch::new(config(1)).unwrap();

        let first = search
            .step(&[vec![candidate(5, -0.1), candidate(6, -0.2)]])
            .unwrap();
        assert_eq!(first.active, 1);
        assert_eq!(
            first.mapping[0],
            BeamMapping {
                parent: 0,
                token: 5
            }
        );
        assert!(!first.stopped);

        let second = search
            .step(&[vec![candidate(7, -0.2), candidate(END, -0.05)]])
            .unwrap();
        assert!(second.stopped);
        assert_eq!(
            second.active, 1,
            "the unfinished candidate still refills the slot"
        );
        assert_eq!(search.result().tokens, vec![5, END]);
        assert_approx_eq(search.result().normalized_score, -0.075);
    }

    /// At width 2 the kept candidates compete globally across both beams,
    /// ranked by cumulative score: beam 1's locally better step score loses
    /// to beam 0's better cumulative sum, and the mapping names the winning
    /// parents.
    #[test]
    fn width_2_selects_across_beams_by_cumulative_score() {
        let mut search = BeamSearch::new(config(2)).unwrap();
        search
            .step(&[vec![candidate(10, -0.1), candidate(11, -0.2)]])
            .unwrap();

        let outcome = search
            .step(&[vec![candidate(12, -0.05)], vec![candidate(13, -0.01)]])
            .unwrap();
        // Cumulative: 12 at -0.15, 13 at -0.21 — beam 0 takes the top slot even
        // though 13's step-local score (-0.01) beats 12's (-0.05), and beam 1's
        // 13 fills the second slot.
        assert_eq!(outcome.active, 2);
        assert_eq!(
            outcome.mapping[0],
            BeamMapping {
                parent: 0,
                token: 12
            }
        );
        assert_eq!(
            outcome.mapping[1],
            BeamMapping {
                parent: 1,
                token: 13
            }
        );
        assert_eq!(search.result().tokens, vec![10, 12]);
    }

    /// At width 5 the first step fills five beams from the prefix beam's
    /// list, and the second step keeps five of the fifty handed candidates.
    #[test]
    fn width_5_expands_and_prunes() {
        let mut search = BeamSearch::new(config(5)).unwrap();
        let first_list: Vec<Candidate> = (0..10)
            .map(|i| candidate(20 + i, -0.1 * (i as f32 + 1.0)))
            .collect();
        let first = search.step(&[first_list]).unwrap();
        assert_eq!(first.active, 5);
        assert!(first.mapping.iter().all(|m| m.parent == 0));
        assert_eq!(first.mapping[0].token, 20);
        assert_eq!(first.mapping[4].token, 24);

        let lists: Vec<Vec<Candidate>> = (0..5)
            .map(|beam| {
                (0..10)
                    .map(|i| candidate(100 + beam * 10 + i, -0.01 * (i as f32 + 1.0)))
                    .collect()
            })
            .collect();
        let second = search.step(&lists).unwrap();
        assert_eq!(second.active, 5);
        // The global pool takes the five best continuations wherever they
        // come from: beam 0's row holds all five, its cumulative lead being
        // large enough that no other beam's candidates survive.
        assert_eq!(
            second.mapping,
            (0..5)
                .map(|i| BeamMapping {
                    parent: 0,
                    token: 100 + i,
                })
                .collect::<Vec<_>>()
        );
    }

    /// At width 8 a full sixteen-candidate first list fills eight beams.
    #[test]
    fn width_8_expands_to_eight_beams() {
        let mut search = BeamSearch::new(config(8)).unwrap();
        let first_list: Vec<Candidate> = (0..16)
            .map(|i| candidate(50 + i, -0.1 * (i as f32 + 1.0)))
            .collect();
        let first = search.step(&[first_list]).unwrap();
        assert_eq!(first.active, 8);
        assert_eq!(first.mapping.len(), 8);
        assert!(first.mapping.iter().all(|m| m.parent == 0));
    }

    /// The pool is one global top `2 * num_beams` across all beams: three of
    /// the four pool slots can come from a single beam, which a per-beam
    /// quota would not allow.
    #[test]
    fn global_pool_beats_per_beam_quota() {
        let mut search = BeamSearch::new(config(2)).unwrap();
        search
            .step(&[vec![candidate(5, -0.1), candidate(6, -0.2)]])
            .unwrap();

        // Beam 0 holds the three best continuations; beam 1 the fourth.
        let outcome = search
            .step(&[
                vec![
                    candidate(20, -0.01),
                    candidate(21, -0.02),
                    candidate(22, -0.03),
                ],
                vec![candidate(23, -0.015)],
            ])
            .unwrap();
        assert_eq!(outcome.active, 2);
        assert_eq!(
            outcome.mapping[0],
            BeamMapping {
                parent: 0,
                token: 20
            }
        );
        assert_eq!(
            outcome.mapping[1],
            BeamMapping {
                parent: 0,
                token: 21
            }
        );
    }

    /// Reducing each beam's row to its best `2 * num_beams` before the
    /// global selection keeps exactly the global top `2 * num_beams` over the
    /// unreduced rows: no candidate outside its own beam's best `2 *
    /// num_beams` can rank among the best `2 * num_beams` over all beams.
    #[test]
    fn per_beam_reduction_keeps_the_global_pool() {
        let mut search = BeamSearch::new(config(2)).unwrap();
        search
            .step(&[vec![candidate(5, -0.1), candidate(6, -0.2)]])
            .unwrap();

        // Unreduced rows for the two active beams (stand-in vocabulary
        // scores, worst-first tails omitted as irrelevant). Beam 0's two
        // best candidates outrank everything in beam 1's row.
        let row0 = [
            (20, -0.01),
            (21, -0.02),
            (22, -0.03),
            (23, -0.04),
            (24, -5.0),
        ];
        let row1 = [(30, -0.05), (31, -0.06), (32, -7.0)];
        // The caller-side reduction: each beam's best `2 * num_beams`.
        let reduce = |row: &[(u32, f32)]| {
            let mut best: Vec<(u32, f32)> = row.to_vec();
            best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
            best.truncate(4);
            best.iter()
                .map(|&(t, s)| candidate(t, s))
                .collect::<Vec<_>>()
        };
        let outcome = search.step(&[reduce(&row0), reduce(&row1)]).unwrap();

        // The global top `2 * num_beams` over the unreduced rows, computed
        // independently: cumulative sums are -0.1 and -0.2 respectively.
        let mut global: Vec<(f32, u32, usize)> = row0
            .iter()
            .map(|&(t, s)| (s - 0.1, t, 0))
            .chain(row1.iter().map(|&(t, s)| (s - 0.2, t, 1)))
            .collect();
        global.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then_with(|| a.1.cmp(&b.1)));
        global.truncate(4);
        let expected: Vec<BeamMapping> = global
            .iter()
            .take(2)
            .map(|&(_, t, p)| BeamMapping {
                parent: p,
                token: t,
            })
            .collect();
        let actual: Vec<BeamMapping> = outcome.mapping.clone();
        assert_eq!(actual, expected);
    }

    /// At the first generated step only the prefix beam's candidates are
    /// eligible: the crate takes a single list and every new beam descends
    /// from parent 0.
    #[test]
    fn first_step_only_prefix_beam_competes() {
        let mut search = BeamSearch::new(config(3)).unwrap();
        let outcome = search
            .step(&[vec![
                candidate(7, -0.5),
                candidate(8, -0.6),
                candidate(9, -0.7),
                candidate(10, -0.8),
            ]])
            .unwrap();
        assert_eq!(outcome.active, 3);
        assert_eq!(outcome.mapping.len(), 3);
        assert!(outcome.mapping.iter().all(|m| m.parent == 0));
        assert_eq!(
            outcome.mapping,
            vec![
                BeamMapping {
                    parent: 0,
                    token: 7
                },
                BeamMapping {
                    parent: 0,
                    token: 8
                },
                BeamMapping {
                    parent: 0,
                    token: 9
                },
            ]
        );
        assert_eq!(search.result().tokens, vec![7]);
    }

    /// A candidate emitting the end token leaves the active set, joins the
    /// finished set at its normalized score, and the remaining candidates
    /// refill it.
    #[test]
    fn candidate_ending_early_leaves_the_active_set() {
        let mut search = BeamSearch::new(config(2)).unwrap();
        search
            .step(&[vec![candidate(5, -0.1), candidate(6, -0.2)]])
            .unwrap();

        let outcome = search
            .step(&[
                vec![candidate(END, -0.05), candidate(7, -0.5)],
                vec![candidate(8, -0.1), candidate(9, -0.6)],
            ])
            .unwrap();
        assert_eq!(outcome.active, 2);
        assert!(!outcome.mapping.iter().any(|m| m.token == END));
        assert_eq!(
            outcome.mapping[0],
            BeamMapping {
                parent: 1,
                token: 8
            }
        );
        assert_eq!(
            outcome.mapping[1],
            BeamMapping {
                parent: 0,
                token: 7
            }
        );

        let finished = search.finished();
        assert_eq!(finished.len(), 1);
        assert_eq!(finished[0].tokens, vec![5, END]);
        assert_approx_eq(finished[0].normalized_score, -0.075);
        assert_eq!(search.result().tokens, vec![5, END]);
    }

    /// Two beams that converge to the same token sequence and both finish
    /// are kept as two finished entries: the finished set never
    /// deduplicates equal sequences.
    #[test]
    fn finished_set_keeps_duplicates() {
        let mut search = BeamSearch::new(config(2)).unwrap();
        // The prefix list names token 7 twice: both list positions are
        // honoured, so two active beams carry the identical sequence [7].
        search
            .step(&[vec![
                candidate(7, -0.1),
                candidate(7, -0.15),
                candidate(8, -0.2),
                candidate(9, -0.3),
            ]])
            .unwrap();
        assert_eq!(search.result().tokens, vec![7]);

        let outcome = search
            .step(&[vec![candidate(END, -0.1)], vec![candidate(END, -0.05)]])
            .unwrap();
        assert!(outcome.stopped);
        let finished = search.finished();
        assert_eq!(finished.len(), 2);
        assert!(finished.iter().all(|h| h.tokens == vec![7, END]));
    }

    /// The stop heuristic fires while beams are still alive: once the best
    /// alive beam's normalized bound no longer beats the worst finished
    /// score, the loop stops even though the active set is full.
    #[test]
    fn stop_heuristic_fires_with_beams_alive() {
        let mut search = BeamSearch::new(config(2)).unwrap();
        search
            .step(&[vec![candidate(5, -0.1), candidate(6, -0.2)]])
            .unwrap();

        // Beam 0 ends with normalized score -0.1; the best alive beam's
        // bound is -0.3 / 2 = -0.15, below the finished -0.1.
        let outcome = search
            .step(&[
                vec![candidate(END, -0.1), candidate(7, -0.9)],
                vec![candidate(8, -0.1), candidate(9, -0.5)],
            ])
            .unwrap();
        assert!(outcome.stopped);
        assert_eq!(outcome.active, 2, "both beams are still alive");
        assert_eq!(search.result().tokens, vec![5, END]);
        assert_approx_eq(search.result().normalized_score, -0.1);
    }

    /// Without a completion the length bound ends the search: every
    /// candidate reaching the cap is finished, the active set empties, and
    /// the top beam is chosen among the capped hypotheses.
    #[test]
    fn length_cap_without_completion_stops_at_the_cap() {
        let mut config = config(2);
        config.max_length = 6; // prefix 4 + 2 generated tokens
        let mut search = BeamSearch::new(config).unwrap();

        let first = search
            .step(&[vec![candidate(5, -0.1), candidate(6, -0.2)]])
            .unwrap();
        assert!(!first.stopped);

        let second = search
            .step(&[
                vec![candidate(7, -0.1), candidate(8, -0.4)],
                vec![candidate(9, -0.1), candidate(10, -0.4)],
            ])
            .unwrap();
        assert!(second.stopped);
        assert_eq!(second.active, 0);
        assert_eq!(search.finished().len(), 2);
        assert_eq!(search.result().tokens, vec![5, 7]);
        assert_approx_eq(search.result().normalized_score, -0.1);
    }

    /// While no hypothesis has finished the search continues, whatever the
    /// scores: an empty finished set can never satisfy the stop heuristic.
    #[test]
    fn continues_while_none_finished() {
        let mut search = BeamSearch::new(config(2)).unwrap();
        search
            .step(&[vec![candidate(5, -0.1), candidate(6, -0.2)]])
            .unwrap();
        for step in 0..3 {
            let outcome = search
                .step(&[
                    vec![candidate(20 + step, -0.1)],
                    vec![candidate(30 + step, -0.4)],
                ])
                .unwrap();
            assert!(!outcome.stopped, "step {step} stopped with none finished");
            assert!(search.finished().is_empty());
        }
    }

    /// When nothing has finished, the result is the best active beam by its
    /// normalized score.
    #[test]
    fn best_active_beam_returned_when_none_finished() {
        let mut search = BeamSearch::new(config(2)).unwrap();
        search
            .step(&[vec![candidate(5, -0.1), candidate(6, -0.2)]])
            .unwrap();
        let hypothesis = search.result();
        assert_eq!(hypothesis.tokens, vec![5]);
        assert_approx_eq(hypothesis.normalized_score, -0.1);
    }

    /// Finished scores are normalized by the generated length to the length
    /// penalty: raw sums of -10 over 4 generated tokens and -9 over 6 give
    /// -2.5 and -1.5, and the second — the higher normalized score — is the
    /// top beam.
    #[test]
    fn length_normalization_divides_by_generated_length() {
        let mut search = BeamSearch::new(config(2)).unwrap();
        // Beam A: three tokens of -2.5 each, then the end token at -2.5:
        // raw sum -10 over 4 generated tokens (end token included).
        // Beam B: five tokens of -1.5 each, then the end token at -1.5:
        // raw sum -9 over 6 generated tokens.
        search
            .step(&[vec![candidate(5, -2.5), candidate(6, -1.5)]])
            .unwrap();
        // Beam B (-1.5 a token) outranks beam A (-2.5 a token) from the
        // second step on, so B holds slot 0 and A slot 1; the lists below
        // follow the slots the search returns.
        search
            .step(&[vec![candidate(8, -1.5)], vec![candidate(7, -2.5)]])
            .unwrap();
        search
            .step(&[vec![candidate(10, -1.5)], vec![candidate(9, -2.5)]])
            .unwrap();
        search
            .step(&[vec![candidate(11, -1.5)], vec![candidate(END, -2.5)]])
            .unwrap();

        // Beam A is finished at normalized -2.5; beam B's bound is its raw
        // sum -6.0 over 4 tokens, -1.5, which beats -2.5, so the search goes on.
        search.step(&[vec![candidate(12, -1.5)]]).unwrap();
        let outcome = search.step(&[vec![candidate(END, -1.5)]]).unwrap();
        assert!(outcome.stopped);

        let finished = search.finished();
        assert_eq!(finished.len(), 2);
        assert_approx_eq(finished[0].normalized_score, -1.5);
        assert_approx_eq(finished[1].normalized_score, -2.5);
        assert_eq!(finished[0].tokens.len(), 6);
        assert_eq!(finished[1].tokens.len(), 4);
        assert_eq!(finished[0].tokens, vec![6, 8, 10, 11, 12, END]);
        assert_eq!(finished[1].tokens, vec![5, 7, 9, END]);
        assert_eq!(search.result().tokens.len(), 6);
    }

    /// Score ties are broken by the lower token id; candidates with equal
    /// scores and equal token ids keep their pool fill order (slot order, then
    /// list position) under the stable sort.
    #[test]
    fn tie_breaks_by_token_then_pool_fill_order() {
        let mut search = BeamSearch::new(config(2)).unwrap();
        // Equal scores: the lower token id wins the better slot.
        let first = search
            .step(&[vec![candidate(9, -0.1), candidate(3, -0.1)]])
            .unwrap();
        assert_eq!(first.mapping[0].token, 3);
        assert_eq!(first.mapping[1].token, 9);

        // Equal scores and equal tokens from both parents: both enter the pool
        // in slot order (slot 0 first) and the stable sort keeps that order.
        let second = search
            .step(&[vec![candidate(20, -0.4)], vec![candidate(20, -0.4)]])
            .unwrap();
        assert_eq!(
            second.mapping[0],
            BeamMapping {
                parent: 0,
                token: 20
            }
        );
        assert_eq!(
            second.mapping[1],
            BeamMapping {
                parent: 1,
                token: 20
            }
        );
    }

    /// When fewer unfinished candidates than the width remain, the active
    /// set is short and the dead slots map to themselves with the pad token.
    #[test]
    fn refill_short_of_width_pads_dead_slots() {
        let mut search = BeamSearch::new(config(3)).unwrap();
        search
            .step(&[vec![
                candidate(5, -0.1),
                candidate(6, -0.2),
                candidate(7, -0.3),
            ]])
            .unwrap();

        // All three beams emit the end token; only one unfinished candidate
        // remains in the pool, so one slot stays live and two go dead.
        let outcome = search
            .step(&[
                vec![candidate(END, -0.1), candidate(8, -0.5)],
                vec![candidate(END, -0.15)],
                vec![candidate(END, -0.2)],
            ])
            .unwrap();
        assert_eq!(outcome.active, 1);
        assert_eq!(
            outcome.mapping,
            vec![
                BeamMapping {
                    parent: 0,
                    token: 8
                },
                BeamMapping {
                    parent: 1,
                    token: PAD
                },
                BeamMapping {
                    parent: 2,
                    token: PAD
                },
            ]
        );
        assert_eq!(search.finished().len(), 3);
    }

    /// A configuration with no room beyond the prefix, a zero width, or a
    /// non-finite or negative length penalty is rejected.
    #[test]
    fn invalid_configurations_are_rejected() {
        let mut bad = config(1);
        bad.max_length = 4;
        assert!(matches!(
            BeamSearch::new(bad),
            Err(ConfigError::LengthBoundNotBeyondPrefix {
                max_length: 4,
                prefix_len: 4,
            })
        ));

        let mut bad = config(0);
        bad.max_length = 64;
        assert!(matches!(BeamSearch::new(bad), Err(ConfigError::ZeroWidth)));

        let mut bad = config(1);
        bad.length_penalty = f32::NAN;
        assert!(matches!(
            BeamSearch::new(bad),
            Err(ConfigError::InvalidLengthPenalty)
        ));

        let mut bad = config(1);
        bad.length_penalty = -1.0;
        assert!(matches!(
            BeamSearch::new(bad),
            Err(ConfigError::InvalidLengthPenalty)
        ));
    }

    /// The pool keeps the top `2 * num_beams` candidates across all beams:
    /// when the five best candidates of a step all complete, the active set
    /// refills from the unfinished candidates ranked sixth to tenth, so a
    /// pool cut at or below the width would leave the refill short.
    #[test]
    fn completions_refill_from_ranks_up_to_twice_the_width() {
        let mut search = BeamSearch::new(config(5)).unwrap();
        let first = search
            .step(&[vec![
                candidate(5, -0.1),
                candidate(6, -0.2),
                candidate(7, -0.3),
                candidate(8, -0.4),
                candidate(9, -0.5),
            ]])
            .unwrap();
        assert_eq!(first.active, 5);

        // Every beam offers its end token ahead of one unfinished candidate.
        // Cumulatively the five end tokens fill ranks one to five and join
        // the finished set; the unfinished candidates sit at ranks six to
        // ten, inside the pool the search keeps, and refill it to the width.
        let outcome = search
            .step(&[
                vec![candidate(END, -0.05), candidate(20, -0.46)],
                vec![candidate(END, -0.05), candidate(21, -0.37)],
                vec![candidate(END, -0.05), candidate(22, -0.28)],
                vec![candidate(END, -0.05), candidate(23, -0.19)],
                vec![candidate(END, -0.05), candidate(24, -0.10)],
            ])
            .unwrap();
        assert_eq!(
            outcome.active, 5,
            "the unfinished candidates at ranks six to ten refill the active set"
        );
        assert_eq!(
            outcome.mapping,
            (0..5)
                .map(|parent| BeamMapping {
                    parent,
                    token: 20 + parent as u32,
                })
                .collect::<Vec<_>>()
        );
    }

    /// The pool cut sits exactly at `2 * num_beams`: an unfinished candidate
    /// at rank eleven falls outside the kept pool while the refill stays
    /// short of the width, so a wider or absent cut would raise `active` and
    /// a narrower one would drop the candidates ranked sixth to ten.
    #[test]
    fn unfinished_rank_past_twice_the_width_is_cut() {
        let mut search = BeamSearch::new(config(5)).unwrap();
        let first = search
            .step(&[vec![
                candidate(5, -0.1),
                candidate(6, -0.2),
                candidate(7, -0.3),
                candidate(8, -0.4),
                candidate(9, -0.5),
            ]])
            .unwrap();
        assert_eq!(first.active, 5);

        // Ranks one to two complete (both join the finished set), ranks
        // three to six stay unfinished and refill four slots, ranks seven to
        // ten complete too late to join the finished set, and the
        // unfinished candidates at ranks eleven and twelve sit past the cut.
        let outcome = search
            .step(&[
                vec![
                    candidate(END, -0.05),
                    candidate(20, -0.20),
                    candidate(END, -0.46),
                    candidate(25, -0.65),
                ],
                vec![candidate(END, -0.05), candidate(END, -0.37)],
                vec![candidate(21, -0.05), candidate(END, -0.28)],
                vec![candidate(22, -0.05), candidate(END, -0.19)],
                vec![candidate(23, -0.05), candidate(24, -0.15)],
            ])
            .unwrap();
        assert_eq!(
            outcome.active, 4,
            "the kept pool ends at rank ten: the candidates past it never refill"
        );
        assert_eq!(
            outcome.mapping,
            vec![
                BeamMapping {
                    parent: 0,
                    token: 20
                },
                BeamMapping {
                    parent: 2,
                    token: 21
                },
                BeamMapping {
                    parent: 3,
                    token: 22
                },
                BeamMapping {
                    parent: 4,
                    token: 23
                },
                BeamMapping {
                    parent: 4,
                    token: PAD
                },
            ]
        );
    }
}
