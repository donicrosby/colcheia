# Design: `beam-search`

Beam search was designed with the decoder and never built. This file carries
that design, re-grounded on 2026-12-09 against the engine at commit
`d61128bc4d69a7b62eeb0f4ede638bdaf6a75feb` and against the reference library
read at the pinned image: the facts with their sources, the decisions with
their reasons, the alternatives discarded, the risks, and the open questions
the reference read has now resolved. The search algorithm is model-independent
and lives in its own workspace crate, `colcheia-beam-search`;
`colcheia-whisper` is its first consumer. Requirements and scenarios live in
the delta under `specs/` in this change; none are restated here. Nothing in
this file describes landed beam code.

Pins at design time: burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`, cubek
`736edc96064e5a5e8ac3cd19d47dd41dfef842dd`, as recorded in `AGENTS.md`. The
reference is `transformers.generation` and
`transformers.models.whisper.generation_whisper` at transformers 4.57.3
(python 3.10.20, torch 2.10.0+rocm7.13.0a20260513 — printed by the read runs),
read in throwaway containers from the pinned image
`sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`
(the digest `golden/PROVENANCE.json` records as `image_digest`; the invocation
is in `crates/colcheia-whisper/README.md`). Engine line numbers below are at
the base commit named above.

## Context

The landed decoder, cache and greedy loop are recorded by the main specs
`openspec/specs/whisper-decoder/spec.md` and
`openspec/specs/greedy-decoding/spec.md`; their design record is the archived
change `openspec/changes/archive/2026-12-05-whisper-decoder/`. The greedy loop
(`crates/colcheia-whisper/src/decoder/generate.rs`) has three entry points over
one shared loop: `greedy_decode` (:24), the production loop whose length bound
is the generation record's `max_length`; `greedy_decode_with_length` (:43),
the tooling entry point with an explicit bound; and `greedy_decode_observed`
(:110), an additive observer that receives each step's index, its untransformed
read-back logits and the suppression-aware leading two candidates
(`leading_candidates`, :173). The production entry points pass no observer
(:67); the shared loop `greedy_decode_with` (:233) installs it only when
present (:255-260) and its tokens are unchanged by it (the host test at :369).
Each step prefills the prefix one token at a time (:69-81), then runs one
incremental forward of the last token, one `cache.advance()`, the logits
projection and one blocking readback — the step's single device synchronization
(:82-95). `suppress_tokens` applies at every step and `begin_suppress_tokens`
only when the total length equals the prefix length (:261-270); argmax breaks
ties by the lowest token id (:280-301); the loop stops on the end token
(:272-274) or at `max_length` (:250).

The greedy loop's tokens are proven identical to CTranslate2's on both voice
fixtures: `crates/colcheia-whisper/results/rtf.md`, "Decoder line on the voice
fixtures (2026-12-09)", the two "Token identity" paragraphs (:1219 and :1276) —
every timed repetition identical between the arms, identical leading counts 82
and 77, the engine's ids carrying the trailing end token the baseline's returned
sequence excludes. The conformance record is
`crates/colcheia-whisper/results/conformance.md`, "Voice fixtures: decoder-greedy
conformance (2026-12-09)" (:773): 83/83 and 78/78 generated ids equal to the
committed fp32 references, stop `eos`; the golden mel's 444/444 identity at the
cap stands in the same record's fused-LayerNorm oracle table (:671).

Attention is launched through the selected library's attention with a counted
decline path: `crate::attention_direct::attention`
(`crates/colcheia-whisper/src/decoder/attention.rs:99`), the process-wide
decline count at `crates/colcheia-whisper/src/attention_direct.rs:72`. Each
decoder LayerNorm is one launch of the engine's fused kernel, with a counted
decline, at thirteen call sites: three per block
(`crates/colcheia-whisper/src/decoder/block.rs:57,64,74`) across the four
blocks, plus the final normalization
(`crates/colcheia-whisper/src/decoder.rs:144`). Beam search keeps
`num_beams` hypotheses in the batch dimension of the same cache, scores them
by cumulative log-softmax, and returns the best finished hypothesis.
Everything it reuses — the module tree, the F16 policy, the cache
write-and-advance discipline, the prefix and suppression rules, the conformance
fixtures — stays as the main specs record it.

## Facts with sources

- `Tensor::gather` reorders a tensor along a dimension from an index tensor —
  VERIFIED, `crates/burn-tensor/src/tensor/api/base.rs:1931` at `b4c723732`
  (re-read in the pinned burn clone on 2026-12-09).
- `Tensor::topk_with_indices(k, dim)` returns the k largest values and their
  indices along a dimension — VERIFIED,
  `crates/burn-tensor/src/tensor/api/orderable.rs:261` at `b4c723732` (read in
  the pinned burn clone on 2026-12-09); the CubeCL backend implements it
  (`crates/burn-cubecl/src/ops/tensor.rs:709`, `float_topk_with_indices`, at the
  same commit). On HIP (`gfx1151`, autotune off, measured 2026-12-10 in
  `crates/colcheia-whisper/results/conformance.md`, "Beam conformance
  (2026-12-10)"), `topk_with_indices(2 * num_beams, 1)` on the decoder's score
  rows issues one `TopKReduceCarrierFamily` reduction and two
  `ValuesReduceCarrierFamily` reductions per generated step.
- The workspace holds one member, `crates/colcheia-whisper` (the root
  `Cargo.toml` at the base commit); the beam-search crate joins it as a second
  member.
- The batched (multi-row) and one-position incremental F16 forwards are held to
  the standing requirement "Batched and incremental forwards agree within four
  F16 ulps at magnitude 1 at every observed layer"
  (`openspec/specs/conformance-harness/spec.md:345`): a per-element absolute
  bound of 2^-8 at every observed layer, `max_ulp_ratio` — the largest
  per-element difference over 2^-10, one F16 ulp at magnitude 1 — at most 4,
  no NaN and no Inf; the final-LayerNorm difference is recorded and never
  gated. Its dated record is `crates/colcheia-whisper/results/conformance.md`,
  "Fused LayerNorm numerics (2026-12-08)", "Cache identity, first run and
  restatement" (:650): the first fused run failed the former one-ulp bound at
  block 3 (ratio 2), the passing final-build run `run-1796691699-9` reports
  per-layer ratios to 2^-10 `[0,1,1,1,2]`, maximum layer difference 0.001953125
  and final-output difference 0.0625, with the poison and first-step controls
  bitwise; the wrong-cache mutation's signature sits at ratios
  `[0,261,562,570,428.25]` to the 2^-8 bound (:660). A beam batch of five is a
  multi-row forward, so its logits sit within that bound of a one-beam forward
  of the same hypothesis.
- The landed cache oracle's assertions, counted in
  `crates/colcheia-whisper/src/bin/conform.rs`: the `decoder-cache-identity`
  pass is the conjunction of poison invariance (every observed layer bitwise
  equal to the clean incremental decode, :949-956), the bitwise one-position
  first step (:874-875), the per-layer 2^-8 bound at every observed layer
  (:930-931, the bound function :1093-1110), and zero NaN and Inf (:971-976).
  The conformance-harness spec's four cache assertions that gate any decoder
  timing number (`openspec/specs/conformance-harness/spec.md:310`) are
  cache-length invariance, the bitwise first step, the batched-against-
  incremental regression bound — those three from `decoder-cache-identity` —
  and the incremental logits against the reference within twice the F16
  baseline's error at every percentile (`decoder-golden-incremental`,
  `conform.rs:1066`).
- The greedy loop's standing launch accounting is 132.2 kernel launches per
  forward, and its decoder median 2.9333 ms a token on the human clip and
  2.9589 ms on the synthesized passage — VERIFIED,
  `crates/colcheia-whisper/results/rtf.md`, "Decoder line on the voice fixtures
  (2026-12-09)": 11 369 launches over 86 forwards on the human clip
  (:1248-1252) and 10 709 over 81 on the synthesized passage (:1305-1309), the
  per-token medians at :1208 and :1267, the engine at commit
  `1493af744776e4e5a9128d3e5d83a889dac82dcf`, release build, autotune off. The
  step is launch-bound, not arithmetic-bound.
- The vocabulary is 51 866 tokens — VERIFIED, the configuration record's
  `vocab_size` (`crates/colcheia-whisper/src/config.rs:832`) and the golden
  generator's `DECODER_VOCAB` (`crates/colcheia-whisper/scripts/make_golden.py:88`)
  at the base commit. One full vocabulary row read back per step is therefore
  51 866 f32 values, 207 464 bytes; a width-5 score matrix is 1 037 320 bytes.
- The reference's mechanics below are VERIFIED at transformers 4.57.3 in the
  pinned image, each citation naming the installed file and line under
  `/usr/local/lib/python3.10/site-packages/transformers/`.

## Reference read at the pin (2026-12-09)

Three container runs, central processing only — no device, no network, no
generation, no forward pass. The model for the parameter exercise was built
without weights. The merge path and the initial tokens were exercised; the
exercise halted at the processor-retrieval step (the script omitted one setter
the real `generate` runs first, `_set_thresholds_and_condition`, which sets
`no_speech_threshold` unconditionally — `generation_whisper.py:1743-1747`; the
resulting `AttributeError` at `generation_whisper.py:1824` is recorded in the
run output). The remaining files were read from the same image's installed
package, copied out without starting a container (a build-stage file copy from
the image digest into an empty result, exported to disk); nothing of the
library was executed beyond the three runs. Every citation below was read at
that digest.

### The live beam path

At this pin `generate(num_beams=5)` dispatches to `GenerationMixin._beam_search`
(`generation/utils.py:3111-3443`), the refactored implementation.
`BeamSearchScorer` and `BeamHypotheses` are deprecated
(`generation/beam_search.py:174-176,921-923`: removal announced for v4.62.0,
constrained beam search moved to the Hub) and are not called by this path. The
design's original open questions named those classes; the live mechanics answer
them.

- **Candidate pool.** Each beam expands over the full vocabulary: the step's
  logits are cast to fp32 (`utils.py:3277`), log-softmaxed (:3281), processed
  (:3282), added to the running beam scores and flattened to
  `(batch, num_beams * vocab_size)` (:3311-3313). The pool kept is
  `beams_to_keep = max(2, 1 + n_eos_tokens) * num_beams` (:3189-3190) — twice
  the beam count for this checkpoint's single end token — taken as one
  `torch.topk` over the whole flattened matrix
  (`_get_top_k_continuations`, `utils.py:3016`), the parent beam recovered by
  floor division and the token by modulo (:3019-3022). The pool is global
  across beams, not `2 * num_beams` per beam.
- **First step.** The running scores start at zero for beam 0 and -1e9 for
  every other beam (`utils.py:3236-3240`), so only the prefix beam's candidates
  compete at the first generated step; the prompt itself is replicated across
  the beam rows (:3232).
- **Score accumulation.** Raw cumulative log-softmax sums while alive
  (:3312); no length penalty enters the search.
- **Completion.** The stopping criteria are `MaxLengthCriteria(max_length)`
  and `EosTokenCriteria(eos_token_id)` (`_get_stopping_criteria`,
  `utils.py:1318-1325,1336-1337`; built in `generate` at :2554-2558). They are
  evaluated on the extended top-k candidates (`utils.py:3331-3337`):
  `EosTokenCriteria` fires when the last token is an end token
  (`generation/stopping_criteria.py:470-473`), `MaxLengthCriteria` when the
  total length reaches `max_length` (:77-78). A candidate that hits a criterion
  is pushed out of the active set by a -1e9 score penalty, and the best
  `num_beams` of the remaining candidates refill it
  (`_get_running_beams_for_next_iteration`, `utils.py:3048-3050`).
- **The finished set.** Only candidates ranked in the top `num_beams` of the
  step may enter it (`top_num_beam_mask`, `utils.py:3081,3191-3194`). A
  candidate's score is normalized on entry —
  `sum_logprobs / (cur_len + 1 - decoder_prompt_len) ** length_penalty`
  (`_update_finished_beams`, `utils.py:3085`), the generated length counting
  the end token just emitted — then merged with the previous finished set and
  the best `num_beams` by normalized score kept (:3098-3102). There is no
  sequence-equality deduplication anywhere on this path; two beams that
  converge to the same token sequence are kept as two entries.
- **Stop rule under `early_stopping=False`.** After each step
  `_check_early_stop_heuristic` (`utils.py:2910-2955`, called at :3380-3390
  with the incremented length) compares the best alive beam's best possible
  normalized score — `running_beam_scores[:, :1] / (cur_len -
  decoder_prompt_len) ** length_penalty` (:2950-2951) — against the worst
  finished normalized score, or -1e9 while none finished (:2952); search
  continues only while the alive bound beats it (:2953-2955). The loop runs
  while improvement is possible AND an open beam exists AND some candidate
  avoids the stopping criteria (`_beam_search_has_unfinished_sequences`,
  `utils.py:2957-2978`); with `early_stopping=False` the open-beam clause is
  always true (:2972), so the loop stops when no alive beam can beat the worst
  finished score, or when every running candidate hits the length cap. At
  `length_penalty` 1.0 the bound is exact: log-probabilities are non-positive,
  so extending a beam only lowers its normalized score.
- **Cache reorder.** The next step's beam mapping reorders the cache
  (`utils.py:3370-3377`, `reorder_cache(beam_idx)`).
- **Output.** The best `num_return_sequences` finished beams are returned with
  their normalized scores as `sequences_scores` (`utils.py:3399-3401,3420`),
  cropped to the generated length the beam indices record (:3404-3411).

### The deprecated scorer classes (read as asked; not on the live path)

- `BeamSearchScorer.process` (`beam_search.py:219-322`) consumes candidates the
  caller already top-k'd; an end-token candidate ranked at or beyond
  `num_beams` is skipped (:278-281); a finished hypothesis is stored without
  its end token (:288-293, the end token appended at finalize :403-412), its
  generated length `cur_len - decoder_prompt_len` with `cur_len` the length
  including the end token (:232, :292); the active set refills from the
  remaining candidates (:294-303). No deduplication.
- `BeamSearchScorer.is_done` is a property, `self._done.all()`
  (`beam_search.py:215-217`). The stop rule itself is
  `BeamHypotheses.is_done` (:968-1002): fewer than `num_beams` finished → not
  done (:974-975); `early_stopping=True` → done as soon as `num_beams` are
  finished (:978-979); `early_stopping=False` → done when
  `worst_score >= best_sum_logprobs / (cur_len - decoder_prompt_len) **
  length_penalty` (:983-986) — the same heuristic the live path runs, with the
  best alive candidate score passed in at :311-314.
- `BeamHypotheses.add` (`beam_search.py:943-966`) normalizes
  `sum_logprobs / generated_len ** length_penalty` (:953-954), keeps the
  hypothesis while the set is short of `num_beams` or the score beats the
  worst kept (:959), trims the worst on overflow (:961-964); `worst_score`
  starts at 1e9 (:929). It does not ignore duplicate sequences — the design's
  earlier claim was wrong at this pin. Deduplication exists only in
  `ConstrainedBeamSearchScorer` (`beam_search.py:423`, the duplicate checks at
  :719 and :753-754).
- `BeamSearchScorer` rejects `num_beams <= 1` (:203-207): the reference routes
  width 1 to greedy search. The engine's `beam_decode(1)` equal to greedy is a
  project rule, not a reference path.

### Suppression under beams

- `SuppressTokensLogitsProcessor` (`generation/logits_process.py:1883-1920`)
  sets the listed tokens to -inf at every call (:1916-1920); applied to the
  `(batch * num_beams, vocabulary)` score matrix it suppresses identically in
  every beam row.
- `SuppressTokensAtBeginLogitsProcessor` (:1830-1880) fires only when
  `input_ids.shape[-1] == begin_index` (:1877-1878) — the first generated step.
  Under beams every row shares the same sequence length, so it applies to all
  beams at that one step and never after.
- Whisper installs both itself (`_retrieve_logit_processors`,
  `generation_whisper.py:1804-1822`), with `begin_index` the initial-token
  count (`generate` :722, reset to the decoder prompt length at :853-857) — 4
  for this checkpoint. The config's suppression fields are nulled after
  installation (:1811, :1822), so `_get_logits_processor`
  (`utils.py:1225-1245`) does not add them twice. With `do_sample=False` no
  sampling warpers are installed (`utils.py:1251`); with
  `return_timestamps=False` no timestamp processor
  (`generation_whisper.py:1798`); with `no_speech_threshold` unset no no-speech
  detector (:1824).
- In the beam loop the processors run on the log-softmax scores
  (`utils.py:3281-3282`); -inf masking there is equivalent to masking the
  logits before the log-softmax, which is where the engine applies it.

### Effective generate parameters

The merge path was exercised on a model built without weights, with the
checkpoint's own `generation_config.json`: `_prepare_generation_config`
(`utils.py:1704-1809`) deep-copies the model's generation config (:1742,
:1754) and applies the call's kwargs over it (:1802; priority kwargs > config
file > class defaults, :1714-1715). The runs printed `num_beams = 1` after the
merge, the initial tokens `[[50258, 50259, 50360, 50364]]` (the engine's forced
prefix), and the checkpoint file's `max_length` 448, `begin_suppress_tokens`
`[220, 50257]` and 88-entry `suppress_tokens`.

For `generate(task="transcribe", language="en", return_timestamps=False)` on
this checkpoint at this pin the effective parameters are:

| parameter | value | source |
|---|---|---|
| `num_beams` | 1 | class default `configuration_utils.py:345`; absent from the checkpoint file; merge exercised |
| `length_penalty` | 1.0 | class default `configuration_utils.py:365`; absent from the file; no setter on the path touches it |
| `early_stopping` | False | class default `configuration_utils.py:339`; same |
| `do_sample` | False | class default `configuration_utils.py:344`; same |
| `max_length` | 448 | the checkpoint file; `_set_max_new_tokens_and_length` (`generation_whisper.py:1955-1959`) computes `min(448 + min(223, 3), 448) = 448` |
| `max_new_tokens` | None | class default `configuration_utils.py:336` |

The setters `generate` runs before the search — `_set_return_timestamps`
(`generation_whisper.py:1396-1429`), `_set_language_and_task` (:1431-1465),
`_set_num_frames` (:1697-1724), `_set_thresholds_and_condition` (:1726-1753),
`_set_prompt_condition_type` (:1755-1773), `_set_max_new_tokens_and_length`
(:1943-1968) — were each read at the pin; none modifies `num_beams`,
`length_penalty`, `early_stopping` or `do_sample`. `temperature` defaults to
1.0 (`configuration_utils.py:356`) and `num_beam_groups` to 1 (:425); with
`do_sample=False` neither is applied. A beam call overrides `num_beams`
through the exercised kwargs merge; every other value stands as above. The
reference default is therefore greedy, and the width stays the caller's
argument.

## Reference re-verification (2026-12-10)

One container run in the pinned reference image (the digest
`golden/PROVENANCE.json` records as `image_digest`), central processing only:
`--network none`, no device flag, no GPU group, no generation, no forward
pass — the run read the installed package's files and printed their lines,
executing nothing of the library. It printed python 3.10.20, transformers
4.57.3 and torch 2.10.0+rocm7.13.0a20260513 — the same versions the
2026-12-09 read recorded. Its output is byte-identical to an earlier run of
the same read script on 2026-12-10, except for the elapsed-seconds line. The
script prints the lines the four findings below cite, from five files of
the installed package; it prints nothing of `configuration_utils.py`,
which the 2026-12-09 section also cites. Finding by finding, at
transformers 4.57.3:

- **The live beam path — unchanged.** `generate(num_beams=5)` still
  dispatches to `GenerationMixin._beam_search`
  (`generation/utils.py:3111`, `def _beam_search(`); `BeamSearchScorer` and
  `BeamHypotheses` still carry the removal warning for v4.62.0
  (`generation/beam_search.py:174-176,921-923`) and stay off the live path.
- **The stop heuristic — unchanged.** `_check_early_stop_heuristic` still
  computes the alive bound as
  `best_possible_running_score = running_beam_scores[:, :1] / (best_hypothetical_length**length_penalty)`
  (`generation/utils.py:2950-2951`), compares it against
  `worst_finished_score` — `torch.where(is_sent_finished, …, -1.0e9)` at
  :2952 — and continues only while the bound beats it (:2953-2955);
  `_beam_search_has_unfinished_sequences` still gates on improvement
  possible AND an open beam AND a valid continuation (:2957-2978), the
  open-beam clause active only when `early_stopping is True` (:2972). The
  deprecated `BeamHypotheses.is_done` states the same rule
  (`generation/beam_search.py:983-986`).
- **The pool width — unchanged.** The kept pool is still
  `beams_to_keep = max(2, 1 + n_eos_tokens) * num_beams`
  (`generation/utils.py:3189-3190`) — twice the beam count for this
  checkpoint's single end token — taken as one `torch.topk` over the whole
  flattened matrix (:3016), the parent beam recovered by floor division and
  the token by modulo (:3019-3022). Global across beams, not a per-beam
  quota.
- **The first-step suppression — unchanged.** `SuppressTokensLogitsProcessor`
  still masks its list at every call
  (`generation/logits_process.py:1916-1920`), and
  `SuppressTokensAtBeginLogitsProcessor` still fires only when
  `input_ids.shape[-1] == self.begin_index` (:1877-1878) — the first
  generated step, identically in every beam row. Whisper still installs both
  with `begin_index` the initial-token count
  (`generation_whisper.py:1804-1822,722,853-857`) — 4 for this checkpoint —
  and the running scores still start at 0 for beam 0 and -1e9 for the rest
  (`generation/utils.py:3236-3240`), so only the prefix beam competes at the
  first generated step.

No finding differs from the 2026-12-09 record; the delta is not amended.

### The committed beam reference beside the greedy reference (2026-12-10)

The committed beam reference equals the greedy reference:
`decoder_beam_w5_fp32.npy`, `decoder_beam_w2_fp32.npy` and
`decoder_greedy_fp32.npy` are element for element identical on the three
inputs committed then (the golden mel, 444 ids, one token repeated; the human
voice fixture, 83 ids; the synthesized voice fixture, 78 ids) at both widths
— zero differing positions on all six comparisons, by direct
element-for-element comparison of the committed arrays on 2026-12-10 in the
pinned reference image (VERIFIED, numpy `array_equal` over the committed
`.npy` files) and by the hash equality recorded in `golden/PROVENANCE.json`.

The consequence: the conformance's exact token-identity rule passes for a
search that only ever continues the first beam, so on these inputs it is not
the gate for beam bookkeeping; the score rule discriminates scoring errors
along the path, not a collapse to the first beam. The search crate's logic is
proven by its mutation-tested host tests; what is not yet proven anywhere is
the consumer's plumbing — the candidate submission and the cache reorder —
and that is what the integration stage proves on the host
(`reorder_beams_follows_the_mapping` and
`beam_decode_follows_a_beam_other_than_the_first`).

A fourth voice fixture set, `golden/voice/librispeech-scarlet-letter-window/`
— seconds 6 to 12 of the human clip, committed on 2026-12-10 — separates the
reference's beam decode from its greedy decode. On this input the reference's
beam decode gives 23 ids at width 5 and at width 2, the two byte-identical,
at normalized score -0.090550996363163, where its greedy decode gives 20 ids
ending at the end token; the first differing position is 6 and 17 positions
differ (VERIFIED, direct element-for-element comparison of the committed
`.npy` arrays on 2026-12-10). Of the five final hypotheses the best scores
-0.090550996363163 and the second-best -0.09396365284919739, which is the
greedy sequence finished at the end token (VERIFIED on the processor in the
pinned reference image by the fixture's generation and its review's
re-derivation, both of 2026-12-10; the second-best score is carried from that
record). The consequence: on this input the identity rule does tell a search
that only ever continues the first beam from a beam search, and the engine's
own run against it belongs to the device record.

## The crate split

The project's rule for code layout: an algorithm that is not specific to one
model lives in its own crate or in a shared utility, never inside a model's
crate, so every model can reuse it. The search algorithm is not specific to
Whisper: candidate expansion, cumulative scoring, the length penalty,
finished-hypothesis bookkeeping, the stop rule and the final ranking work on
any model's per-step scores. They live in a new workspace crate,
`crates/colcheia-beam-search`, named for what it does as `colcheia-whisper` is
named for its model. The crate depends on no tensor library and names no model;
it is std-only Rust, unit-tested on the host with synthetic scores.

What stays in `colcheia-whisper`, the crate's first consumer:

- running one decoder step for the batch of beams (the forward, the logits
  projection, the log-softmax, the suppression, the per-beam top-k) and owning
  the read-back;
- reordering the incremental cache when beams are pruned (`reorder_beams` on
  `KVCache`, an index select along dim 0);
- which tokens are suppressed when (the greedy loop's lists and step rule);
- the end token, the padding token and the length bound, handed to the crate
  as configuration values.

The interface, in outline: the caller constructs the search with the width,
the length penalty, the length bound, the end and padding tokens and the
forced prefix; each step it hands the crate one candidate list per beam —
`(token, log-probability)` pairs, already suppressed, the beam's best
`2 * num_beams` — and the crate returns which beams continue, each one's next
token and the parent beam it continues (the cache-reorder mapping), plus
whether the search has stopped; at the end it returns the top finished
hypothesis and its normalized score. The crate tracks the beams' token
sequences and cumulative sums host-side; the width is a caller argument at
every layer — the crate, `beam_decode`, the conformance sub-test and the
golden generator.

The interface is shaped this way because the search's whole decision each step
is a selection over scored continuations: it needs no tensor, only the
candidates' scores and identities, and it produces only a continuation mapping
and a stop flag. Keeping the vocabulary-wide reduction (the per-beam top-k) on
the consumer side is what lets the crate stay tensor-free without reading whole
score rows across the device boundary; the subset argument below shows the
reduction loses nothing the global choice needs. Suppression stays with the
model because the lists and the step rule are the greedy loop's, already in
`generate.rs`; a per-beam filter the caller supplies is one way to hand the
crate suppressed scores, not the only one — the consumer may instead mask the
score rows before its top-k, which is the form chosen here.

## Where the step's work runs

The vocabulary-wide work runs on the device each step: the log-softmax over
the `(num_beams, vocabulary)` logits, the suppression mask (the model's lists,
applied before the top-k so a suppressed token can never enter a candidate
list), and the per-beam top-`2 * num_beams` via `topk_with_indices`. The host
receives only the compact candidate lists — `num_beams × 2 * num_beams`
`(score, token)` pairs, 50 pairs (400 bytes at f32 score + u32 token) at width
5 — and the crate's selection, cumulative scoring, finished-set bookkeeping,
length normalization and stop rule run on that list, O(num_beams²) work. The
length normalization is per finished hypothesis, not per vocabulary entry, so
it runs in the crate on the host; the log-softmax normalization over the
vocabulary is the device-side step above.

The per-beam list carries everything the global choice needs. This is the
design's own reasoning, resting on the reference's pool rule (one global top-k
of `2 * num_beams` over the flattened cumulative-score matrix,
`utils.py:3016,3189-3190`, read at the pin): a candidate outside its own beam's
best `2 * num_beams` cannot rank among the best `2 * num_beams` over all beams,
since its own beam alone would hold `2 * num_beams` candidates above it. Adding
the parent's cumulative sum to every entry of a beam's row preserves the row's
order, so the device top-k on the step's log-probabilities selects exactly the
candidates the reference's global top-k over cumulative scores would keep. The
crate then takes the global top-`2 * num_beams` over the per-beam lists it is
handed — the same set the reference keeps.

The reasoning is the record's: the decode step is launch-bound — 132.2 kernel
launches per forward at a decoder median of 2.9333 ms a token (the human clip,
`results/rtf.md:1208`, launches :1248-1252) and 2.9589 ms (the synthesized
passage, :1267, launches :1305-1309), "Decoder line on the voice fixtures
(2026-12-09)", engine commit `1493af744776e4e5a9128d3e5d83a889dac82dcf`. The
greedy loop reads back one full vocabulary row per step (51 866 f32 values,
207 464 bytes) and selects on the host; at width 5 the full score matrix would
be 1 037 320 bytes a step, five times that transfer plus O(num_beams ×
vocabulary) host suppression and selection work on a line whose cost is already
dispatch. The compact list bounds the read-back at 400 bytes and the host work
at the candidate count. Measured on HIP (`gfx1151`, autotune off, 2026-12-10,
`crates/colcheia-whisper/results/conformance.md`, "Beam conformance
(2026-12-10)"): the device-side log-softmax, suppression, cast, contiguous copy
and top-k add ten kernels per generated step, and with the cache reorder the
step totals 142.8 launches per beam forward at width 5 and 142.3 at width 2
against 132.2 for greedy on `librispeech-scarlet-letter` (86 forwards each).
What beam decoding costs per step in time is not measured (no timing series
was taken).

## Decisions with reasons

**The width is a caller argument at every layer, and conformance runs at two
widths.** The reference default is greedy (the exercised merge above), so the
width is a project choice, not a checkpoint fact. The crate accepts any width
≥ 1; `beam_decode`, the conformance sub-test and the golden generator each
take it as an argument. Conformance runs at width 5 (the project's chosen
production width) and width 2 on each committed input. Width 2 is the
smallest non-degenerate width: it exercises cross-beam competition, pruning,
completion, duplicate retention and the stop heuristic with the fewest beam
rows per step (the reference generation's cost is not measured). Widths above 5
are exercised in the crate's host tests (width 8 among them), where they are
free; the degenerate width 1 must equal greedy, which the conformance requires.

**The algorithm lives in `colcheia-beam-search`; the model owns the step.**
The split above: the crate is reusable by any model that can hand it per-beam
candidate scores, and its logic is testable on the host without a model or a
device. `colcheia-whisper` keeps `beam_decode` as the consumer that runs the
step, reorders the cache and owns the read-back.

**Cumulative raw log-softmax sums during search; normalization when a beam
finishes.** The reference tracks raw cumulative sums while alive
(`utils.py:3312`) and normalizes on entry to the finished set (:3085). Pruning
on normalized scores would favour short hypotheses early and diverge from the
reference's beam ordering; the landed greedy loop's argmax is the `num_beams=1`
limit of the same scores.

**Expansion to the top `2 * num_beams` candidates across all beams.** The
reference takes one global top-k over the flattened
`(num_beams, vocabulary)` cumulative-score matrix (`utils.py:3016,3189-3190`),
not a per-beam quota. The crate takes the global top-k over the per-beam
candidate lists the consumer hands it — the same set, by the subset argument
above. At the first generated step only the prefix beam competes (the other
beams' scores start at -1e9, `utils.py:3238-3239`); the crate initializes them
so, and the consumer's first step reads back one beam's list.

**Completed beams leave the active set; the finished set keeps duplicates.**
A candidate that emits the end token or reaches the length cap is finished:
it leaves the active set (the -1e9 penalty, `utils.py:3048`), the active set
refills from the remaining candidates (:3050), and a finished candidate ranked
in the step's top `num_beams` joins the finished set at its normalized score
(:3081-3102). The crate's bookkeeping follows the reference's behaviour: the
live path does not deduplicate equal token sequences (no sequence-equality
check anywhere in `_update_finished_beams`, `utils.py:3081-3102`; the deprecated
`BeamHypotheses.add` likewise keeps every entry that beats the worst,
`beam_search.py:959-964`), so the crate keeps duplicates too. Deduplication
would change the finished set's worst score and therefore the stop time, for no
conformance benefit; it is discarded below.

**Stop when no alive beam can beat the finished set, or every candidate hits
the cap.** The crate implements the reference's `early_stopping=False`
heuristic (`utils.py:2910-2978`): continue only while the best alive beam's
normalized bound beats the worst finished normalized score and some candidate
avoids the length cap. At `length_penalty` 1.0 the bound is exact, so the top
beam is settled when the loop stops. The length cap is the greedy loop's: the
total sequence, prefix included, reaches 448.

**The batch dimension carries the beams, and the prefix forward runs once
over the whole beam batch.** Each beam owns its own self-attention cache
rows; a forward with `num_beams=5` passes `(5, heads, seq, head_dim)`
tensors whose rows are independent. Priming runs the prefix's `len - 1`
positions once over `[num_beams, 1]` inputs (each slot holding the same
prefix token) and the first generated step feeds the last prefix token to
every slot. The reference expands the decoder input ids and the encoder
outputs to the beam count with `repeat_interleave(expand_size, dim=0)`
before any decoding strategy runs (`generation/utils.py:2481-2487` and
`:925-957` at transformers 4.57.3, VERIFIED in the pinned image on
2026-12-10; the expansion is skipped only when `expand_size == 1`), so its
prefix forward runs for the expanded beam batch. Matching that keeps the
forward batch shape uniform from the first prefix token to the last
generated step and lets the first pruning replicate slot 0's prefix rows
through the same `reorder_beams` call as every later step. Priming once at
batch 1 and copying the rows out was discarded: it adds a second prefix-copy
path and changes the prefill batch shape relative to the decode steps.

**The cross-attention keys and values are stored once and broadcast with
`Tensor::expand`.** Every beam attends over the same encoder output, so
`KVCache::store_cross` keeps one batch-1 pair per layer (30 720 000 bytes
across four layers, against 153 600 000 bytes at width 5) and `KVCache::cross`
returns a stride-0 view of shape `(num_beams, heads, seq_k, head_dim)`.
`Tensor::expand` (`crates/burn-tensor/src/tensor/api/base.rs:3180` at burn
`b4c72373`) rewrites dim 0's stride to 0 in the metadata
(`crates/burn-cubecl/src/ops/base.rs:279-308`;
`crates/burn-flex/src/ops/expand.rs:77-110`), costing zero launches and zero
copied bytes at the broadcast (VERIFIED). Neither cubek's attention
(`KvSource::admit_sequences`,
`crates/cubek-attention/src/kernels/kv_source/base.rs:335-340` at cubek
`736edc96`, returning `CACHE_SEQUENCES_DISAGREE` when the key batch differs
from the query batch) nor burn's attention fallback (`AttentionShapes::new`,
`crates/burn-backend/src/backend/ops/modules/attention.rs:66-70` at burn
`b4c72373`, asserting `k_batch == batch`) accepts a batch-1 cross pair
against a batch-`num_beams` query directly, so the broadcast must precede the
attention call. Downstream, cubek-matmul's dense matmul path copies an
overlapping (stride-0) operand into contiguous rows
(`PlainTensor::addressable`,
`crates/cubek-matmul/src/kernels/tensor/plain.rs:418-434` at cubek
`736edc96`); the whole-run peak at width 5 is measured (2026-12-10,
`crates/colcheia-whisper/results/conformance.md`, "Beam conformance
(2026-12-10)"): 1 635 430 400 bytes process-tree RSS and 2 161 856 512 bytes
GTT delta under a 6 GiB cgroup, inside the 3 GiB RSS and 6 GiB GTT-delta
budgets. Whether the direct attention launch reads the stride-0 batch in place
or materializes it is not measured (not isolated by that run).

**Re-ranking permutes the cache with `Tensor::select` on dim 0.** After each
pruning, the crate's returned mapping names the parent of each surviving slot;
`select(0, indices)` permutes the `(num_beams, heads, capacity, head_dim)`
self-attention buffers to the new ordering, as the reference reorders its
cache by the same mapping (`utils.py:3370-3377`). The committed length is the
same for every beam at a step, so one `len` still serves the batch. Read at
burn `b4c72373` (VERIFIED): `Tensor::gather`
(`crates/burn-tensor/src/tensor/api/base.rs:1931`, checked by
`TensorCheck::gather` at `crates/burn-tensor/src/tensor/api/check.rs:973-975`
and `check_gather_scatter_indices` at `:1179-1209`) takes a same-rank index
tensor, bounds its non-indexed extents by the input's, and returns the index
tensor's shape (`crates/burn-cubecl/src/kernel/index/gather.rs:42-45`),
reading one index per output element (`gather.rs:34`). Producing
`(num_beams, heads, capacity, head_dim)` from `gather` therefore requires a
`(num_beams, heads, capacity, head_dim)` index tensor: at width 5, 20 heads,
448 positions and head dim 64 that is 2 867 200 i64 indices — 22 937 600
bytes per buffer and 183 500 800 bytes across eight buffers uploaded and read
per step (or a narrowed window plus a write back into the capacity buffer).
`Tensor::select` (`crates/burn-tensor/src/tensor/api/base.rs:1715`,
`crates/burn-cubecl/src/kernel/index/select.rs:45-53`;
`crates/burn-flex/src/ops/gather_scatter.rs:655,1383`) takes a one-dimensional
`Tensor<1, Int>` of `num_beams` indices (40 bytes at width 5), replaces dim 0
with the indices' length and keeps every other extent, at the same single
elemwise launch per buffer — eight launches per non-identity reorder at four
layers, and zero for an identity mapping, which is returned unchanged. The
delta's mechanism wording is amended to `Tensor::select` in the same commit;
the behaviour (rows follow the mapping, length unchanged, cross shared) is
unchanged.

**The consumer's signature reads the token lists from the configuration
record.** `beam_decode(decoder: &WhisperDecoder, encoder_hidden_states:
Tensor<3>, config: &WhisperCheckpointConfig, forced_prefix: &[u32],
num_beams: usize, max_length: usize, length_penalty: f32) ->
Result<BeamDecodeOutput, String>` sits in `src/decoder/generate.rs` and is
re-exported at the crate root.
`WhisperGenerationConfig` models `eos_token_id`, `suppress_tokens` and
`begin_suppress_tokens`, but not `pad_token_id`. The checkpoint's
`generation_config.json` and `config.json` both set `pad_token_id` to 50257,
equal to `eos_token_id`, and the reference's live beam path falls back to the
end token for padding (`generation/utils.py:3225` at 4.57.3, VERIFIED:
`output_fill_value = pad_token_id or eos_token_id[0] if eos_token_id is not
None else -1`). `beam_decode` therefore reads the end token, the two
suppression lists and the pad token (`eos_token_id`) from `config.generation`
— dead slots sit past `StepOutcome::active` and never join a live beam —
validates the caller's prefix with the greedy loop's `validate_request`,
rejects `num_beams == 0`, a non-finite or negative `length_penalty`, and a
`max_length` not beyond the prefix through `BeamSearch::new`. Width 1 runs
through the same crate loop with no greedy shortcut.

**`beam_decode` returns a consumer-side `BeamDecodeOutput` beside the
hypothesis.** `BeamDecodeOutput` carries `hypothesis:
colcheia_beam_search::Hypothesis` (the post-prefix tokens and normalized
score) and `finished_set_size: usize`, read from `search.finished().len()`
after the loop ends. A struct beside the hypothesis keeps the search crate's
own `Hypothesis` unchanged: a finished-set count is a property of one search
run, not of a token sequence, and adding it to `Hypothesis` would change
that struct's equality and every constructor in `colcheia-beam-search`.
Keeping the struct in `generate.rs` leaves the search crate's API untouched;
the consumer's existing tests read `output.hypothesis` and assert the same
behaviour as before.

**The reference's length penalty lives as a named constant at each harness
call site.** `WhisperGenerationConfig` does not carry `length_penalty` (the
checkpoint's `generation_config.json` omits it), and `beam_decode` takes the
penalty as its caller's argument. Both harnesses therefore pass
`REFERENCE_LENGTH_PENALTY: f32 = 1.0`, a documented constant in `conform.rs`
and in `rtf.rs` citing transformers 4.57.3's `GenerationConfig` class default
(`configuration_utils.py:365`, absent from the file) and every beam entry's
`length_penalty` in `golden/PROVENANCE.json`, rather than an unnamed `1.0`
literal: the two harnesses are separate binary crates, and
`WhisperGenerationConfig` models only the fields the checkpoint files carry.
Width 1 has no committed beam score array, so `decoder-beam 1` serializes
`reference_normalized_score` and `beam_score_difference` as `null` and gates
on token identity with the greedy reference and on `matches_greedy` instead
of inventing a reference score; at widths 2 and 5 the verdict requires token
identity first, then `beam_score_difference <= 1e-3`. The one-shot
`whisper-rtf decode --beams <width>` wraps `beam_decode` at that width in the
same execution observation as the greedy count and adds `num_beams` to its
launch-count and decode-sample lines only when the flag is present, so the
greedy lines stay byte-identical; `decode-serve` refuses `--beams`.

**One compact readback per beam step.** Each step runs one batched forward
over `[num_beams, 1]`, one cache advance, an F32 cast and `log_softmax` over
`(num_beams, vocabulary)`, one broadcast `[1, vocabulary]` `mask_fill` of
`-inf` before the top-k (`suppress_tokens` at every step; `suppress_tokens`
union `begin_suppress_tokens` at the first generated step, matching the
greedy loop's rule), `topk_with_indices(2 * num_beams, 1)` on the device,
and one `Transaction::default().register(values).register(indices)
.try_execute()` readback (`crates/burn-tensor/src/tensor/api/transaction.rs:
62-95` at burn `b4c72373`; `CubeBackend::tr_execute` issues one
`client.read_tensor_async(bindings)` for all registered tensors,
`crates/burn-cubecl/src/ops/transaction.rs:11-113`, single read at `:93-99`,
VERIFIED). The crate's selection, scoring, bookkeeping and stop rule run on
the host, followed by `cache.reorder_beams` before the next forward; no
device operation runs per beam. Every device-side operation is implemented by
the host `flex` backend under `--no-default-features` at burn `b4c72373`
(VERIFIED): `float_cast` (`crates/burn-flex/src/ops/float.rs:935`), the
composed `log_softmax` (`crates/burn-backend/src/backend/ops/activation.rs:
256-262`), broadcasting `mask_fill` (`crates/burn-flex/src/ops/float.rs:569`,
`crates/burn-flex/src/ops/mask.rs:31`), `topk_with_indices` through the
default `float_topk_with_indices` (`crates/burn-backend/src/backend/ops/
tensor.rs:1556-1574`) over `float_sort_with_indices`
(`crates/burn-flex/src/ops/float.rs:1241`), `select`
(`crates/burn-flex/src/ops/gather_scatter.rs:655,1383`), `expand`
(`crates/burn-flex/src/ops/expand.rs:77`) and `Transaction`
(`crates/burn-flex/src/ops/transaction.rs:8`), so none of the beam host tests
is ignored. What the device-side top-k adds in launches on HIP is measured
(2026-12-10, `gfx1151`, autotune off; `crates/colcheia-whisper/results/conformance.md`,
"Beam conformance (2026-12-10)"): ten kernels per generated step for the
log-softmax, suppression, cast, contiguous copy and top-k, plus the reorder's
`SelectKernel` launches (80 at width 5, 40 at width 2 over 83 generated steps),
bringing the per-forward count from 132.2 (greedy) to 142.8 at width 5 and
142.3 at width 2.

**Beam conformance runs on the golden mel and each voice fixture set, at
widths 5 and 2.** The golden mel is synthetic
(`crates/colcheia-whisper/scripts/make_golden.py`, its docstring): its greedy
decode runs to the 448-position cap (444 generated tokens, stop `max_length`),
so it exercises the cap-stop path and long-horizon scoring, and the width-1
degenerate case against the recorded 444-token identity. It cannot exercise
completion: no beam finishes before the cap on noise. The three voice fixture
sets (`crates/colcheia-whisper/golden/voice/librispeech-scarlet-letter/`,
`crates/colcheia-whisper/golden/voice/kokoro-pride-and-prejudice/` and
`crates/colcheia-whisper/golden/voice/librispeech-scarlet-letter-window/`)
carry real speech whose greedy decodes end at the end token (83, 78 and 20
ids; the first two in the conformance record named in Context, the third in
the window paragraph above), and the first two's greedy token identity with
CTranslate2 is recorded. They exercise the paths the golden mel
cannot: end-token completion, the finished set, duplicate retention, the stop
heuristic and length normalization on speech — and the window cut's reference
beam differs from its greedy decode. Beam conformance therefore runs on each
committed input at widths 5 and 2; neither input alone proves the loop, and
a second width proves the width is genuinely a parameter.

**The batched cache-identity run puts every arm at the width and leaves the
shared cross pair to the beam decode's identity run.** With `--beams <width>`,
`whisper-conform decoder-cache-identity` runs the teacher-forced pass, the
clean and poisoned incremental decodes and the one-position control at
`width` rows — each row carrying the committed input sequence and its own
rows' encoder output — over a cache allocated at `width`. Every comparison is
between arms at that same width, because no array at the width is compared
with an array at one row: the conformance-harness spec requires no bitwise
identity across batch shapes. Handing every arm its own rows' cross-attention
pair means the beam decode's shared pair, stored at one row and read back
expanded (`KVCache::cross`), is not what this sub-test measures; the beam
decode's own identity run (`decoder-beam`) measures that read.

## Alternatives discarded

- The algorithm inside `colcheia-whisper`: rejected — the code-layout rule puts
  a model-independent algorithm in its own crate; expansion, scoring,
  bookkeeping, the stop rule and ranking name no model and need no tensor
  library, so a separate crate makes them reusable and host-testable.
- A per-beam quota of `2 * num_beams` candidates kept as the step's survivors
  (the design's original expansion): rejected — the reference keeps the best
  `2 * num_beams` across all beams together (`utils.py:3016`); a per-beam quota
  keeps a different candidate set and can change the top beam. The per-beam
  top-k survives only as the read-back reduction, which loses nothing by the
  subset argument.
- Reading the full score matrix back and selecting on the host (the greedy
  loop's pattern at width 5): rejected for beam — 1 037 320 bytes a step
  against 400, and O(num_beams × vocabulary) host work on a launch-bound line;
  the compact list carries everything the choice needs. The transfer sizes are
  arithmetic from the shapes; the host-work time difference is not measured
  (no beam timing series was taken).
- Deduplicating finished sequences (the design's original rule, premised on
  `BeamHypotheses.add` ignoring duplicates): rejected — the claim is false at
  this pin (the add keeps every entry that beats the worst,
  `beam_search.py:959-964`; deduplication lives only in the constrained
  scorer), and the live path keeps duplicates. Deduplication would raise the
  finished set's worst score and move the stop time.
- The simple stop rule (all beams completed, or the cap): rejected — the
  reference's `early_stopping=False` heuristic can stop earlier
  (`utils.py:2953-2955`); searching longer changes the finished set, and the
  change's gate is exact identity with the reference's top beam.
- Pruning on normalized scores: rejected because the reference prunes on raw
  cumulative sums and the beam ordering would differ.
- A separate beam cache type: rejected because the self-attention buffers, the
  write-and-advance discipline and the poison oracle are the landed cache's; a
  beam batch is that cache allocated at batch `num_beams`.
- Reading `num_beams` and `length_penalty` from the checkpoint: the
  checkpoint's generation config defaults to greedy; the width is the
  project's choice. `length_penalty` is read from the config and asserted to
  be 1.0 before the loop is implemented, so a differing default surfaces as an
  amendment.
- The golden mel as the only beam input: rejected — it never exercises
  completion. The voice fixtures as the only inputs: rejected — they never
  exercise the cap-stop path at length, and the harness's default fixture and
  its provenance guard are the golden mel's.
- Conformance at width 5 only: rejected — a second width proves the width is
  genuinely a parameter, not a constant wired to the fixture; width 2 is the
  cheapest such proof.

## Cache layout and memory

All claims at the base commit. `KVCache`
(`crates/colcheia-whisper/src/decoder/cache.rs:17-24`) holds per-layer
self-attention keys and values (`Vec<Tensor<4>>`), per-layer optional
cross-attention keys and values (`Vec<Option<Tensor<4>>>`), one committed
`len` and one `capacity`. `KVCache::new(batch, device, config)` (:29-39)
allocates through `allocate` (:41-64): per layer, zero-filled
`[batch, heads, capacity, head_dim]` F16 buffers for keys and values (:50-55),
cross slots `None` (:59-60), `len` 0 (:61); the capacity is the record's
`max_target_positions` (448) and the batch is the caller's. `KVCache::new`
takes the buffer dtype from the device's configured float dtype
(`device.settings().float_dtype`, `DType::from` at
`crates/burn-std/src/tensor/dtype.rs:229-239` at burn `b4c72373`), which is
F16 on every production path because `WhisperDecoder::new`
(`crates/colcheia-whisper/src/decoder.rs:55-57`) and `load_decoder`
(`crates/colcheia-whisper/src/loader/decoder.rs:40-42`) configure F16 before
any cache is allocated, and lets the host `flex` decoder and its cache share
F32 in the host tests. `write_self`
(:113-154) accepts exactly one position (:126), requires the input's batch,
heads and head dim to match the buffers (:127-129), writes at `[len, len + 1)`
(:143-149) and returns the filled window `narrow(2, 0, len + 1)` (:150-153);
`advance` (:82-90) commits the position after the forward. `store_cross`
(:166-184) stores the projected tensors with the batch dimension of the
context it was handed — it checks only that key and value shapes agree (:178)
— and `cross` (:156-164) returns them. The caller projects and stores once per
layer (`crates/colcheia-whisper/src/decoder/attention.rs:74-80`, the store at
:78) and reuses thereafter; the self-attention write is at :87. The block
applies the pre-LN residual branches around them
(`crates/colcheia-whisper/src/decoder/block.rs:49-78`). There is no beam batch
and no reorder in the landed cache: a beam batch is `KVCache::new(num_beams,
…)`, and the reorder is a new method gathering the self-attention buffers
along dim 0 — the cross slots are untouched by it.

Budget, derived from the checkpoint record's dimensions (20 heads, head dim
64, 4 decoder layers, 448 target positions, 1500 source positions; F16, two
bytes per element), counting keys and values:

- Self-attention, one tensor per layer: 20 × 448 × 64 × 2 = 1 146 880 bytes.
  Keys and values across four layers: 9 175 040 bytes ≈ 9.18 MB at batch 1;
  at batch 5, 45 875 200 bytes ≈ 45.9 MB.
- Cross-attention, one tensor per layer: 20 × 1500 × 64 × 2 = 3 840 000 bytes.
  Keys and values across four layers: 30 720 000 bytes ≈ 30.7 MB at batch 1;
  five copies, 153 600 000 bytes ≈ 153.6 MB.

The archived decoder design's memory table
(`openspec/changes/archive/2026-12-05-whisper-decoder/design.md:452-453`)
counts one tensor per layer (~4.6 MB self, ~15.4 MB cross at batch 1); keys
and values together are twice those rows, as derived above. With a beam batch
of five, handing the expanded encoder output to `store_cross` would store five
copies (≈ 153.6 MB against ≈ 30.7 MB shared). The cache stores one batch-1
cross pair per layer and broadcasts it across the beam batch at the attention
call with a stride-0 `Tensor::expand` (zero launches and zero copied bytes at
the broadcast, `crates/burn-cubecl/src/ops/base.rs:279-308` at burn
`b4c72373`); whether a downstream consumer materializes the broadcast and
what the whole-run peak is are recorded by the conformance run, not assumed.

## Conformance design

The reference beam output is produced by the golden generator at fp32 on the
processor in the pinned image, with the width as an argument,
`language="en"`, `task="transcribe"`, `return_timestamps=False`,
`output_scores=True`, `return_dict_in_generate=True`, and the effective
parameters above (`length_penalty` 1.0, `early_stopping` False, `do_sample`
False, `max_length` 448). For each committed input — the golden mel and each
of the three voice fixture sets — at each committed width (5 and 2), the
reference's top beam's post-prefix token ids and its normalized sequence score
(`sequences_scores`) are committed: `golden/decoder_beam_w5_fp32.npy`,
`golden/decoder_beam_w5_score_fp32.npy`, `golden/decoder_beam_w2_fp32.npy`,
`golden/decoder_beam_w2_score_fp32.npy`, and the same four names under each
`golden/voice/<fixture>/` directory. Every array is hashed in
`golden/PROVENANCE.json` beside a beam section recording, per width and input,
`num_beams`, `length_penalty`, `early_stopping`, `do_sample`, `max_length`,
the top beam's generated length and its stop reason. The voice entries follow
the voice fixture discipline the conformance-harness spec records
(`openspec/specs/conformance-harness/spec.md`, the voice-fixture requirements);
the regeneration asserts every hash and stops on drift. The reference
generation's cost is not measured — no generation runs in this change's
authoring; the encoder output is computed once per fixture and handed to every
decode at every width, as the fixture generator's voice path does.

The conformance sub-test takes the width as an argument
(`whisper-conform decoder-beam <width>`) and reads that width's committed
reference. The conformance rule: exact token identity of the top beam on each
input at each width (compared position by position after the prefix, the first
differing position reported, as the greedy identity test does), and the final
normalized score within 1e-3 per token of the reference's. The width-1 run
must equal `greedy_decode` on the same encoder output — on the golden mel that
is the recorded 444-token cap run; on the voice fixtures the recorded
end-token runs. The four cache assertions the conformance-harness spec names
(`openspec/specs/conformance-harness/spec.md:310`) must still pass in the same
session, the batched-against-incremental bound at its restated 2^-8; the
`decoder-cache-identity` controls extended to the beam batch stay bitwise
where they are bitwise today. The record carries, per input and width, the
co-tenant snapshot, the top beam's length and stop reason, the finished set's
size beside the reference's stop reason, the transcript hash beside the
reference's decode, the whole-run memory peak, and the beam step's launch
accounting beside the greedy figure.

## Risks

- F16 batch-width arithmetic: a beam batch of five differs from a one-beam
  forward by up to four F16 ulps at magnitude 1 per observed element (the
  restated bound), so near-tied beams may reorder against the fp32 reference.
  The exact top-beam identity test is the gate; a failure would need a
  scoring-precision decision (F32 log-softmax over the read-back scores is the
  first candidate) recorded as an amendment.
- Tie order: the crate breaks score ties by the lower token id; candidates
  with equal scores and equal token ids keep their pool fill order (slot
  order, then list position) under Rust's stable sort
  (`tie_breaks_by_token_then_pool_fill_order`), and `torch.topk`'s order among
  exact ties is not specified at the pin. Near-tied F16 scores are the
  identity test's exposure; a divergence localizes to the tie rule first.
- The device-side top-k's launch count is measured (2026-12-10, `gfx1151`,
  autotune off; `crates/colcheia-whisper/results/conformance.md`, "Beam
  conformance (2026-12-10)"): 142.8 launches per beam forward at width 5 and
  142.3 at width 2 against 132.2 greedy (+10.6 and +10.1 per forward). The
  beam step's cost in time is not measured; the step is launch-bound (the
  record's figures above), so added kernels are priced, not waved through.
- The stop heuristic's bound is exact at `length_penalty` 1.0 but not at other
  penalties; the loop asserts the penalty it reads before implementing.
- Cross-cache materialization: the cross keys and values are stored once at
  batch 1 and broadcast by stride-0 `expand`; if a consumer copies the
  broadcast into contiguous rows, the whole-run peak record exposes it.
- Cache reorder correctness: a wrong mapping silently mixes beams' histories.
  The host-side cache test (identity, rotation, length unchanged, cross
  untouched) and the four-step loop test
  (`beam_decode_follows_a_beam_other_than_the_first`, which fails when the
  reorder is dropped or replaced by slot index) are the gate before any
  device run.
- The committed beam reference equals the greedy reference on the three
  inputs committed before the window cut at both widths (above), so exact
  token identity against those arrays cannot catch a consumer that only ever
  continues the first beam; the window fixture's reference beam does differ
  from its greedy decode. The device run must therefore carry the host
  plumbing proof (`beam_decode_follows_a_beam_other_than_the_first`, driven by
  crafted candidate lists whose winner descends from beam 1) alongside the
  conformance's token-identity and score checks on each committed input,
  including the window fixture, and the width-1 equality check.
- The reference's first-step initialization (-1e9 for beams other than the
  prefix beam) must be matched, or the first expansion admits duplicate
  candidates the reference never considers.

## Open questions — resolved

- **The stop rule against `early_stopping=False`** — RESOLVED (2026-12-09,
  read at transformers 4.57.3 in the pinned image). The live path's rule is
  `_check_early_stop_heuristic` plus `_beam_search_has_unfinished_sequences`
  (`utils.py:2910-2978`): stop when the best alive beam's normalized bound no
  longer beats the worst finished normalized score, or every running candidate
  hits the length cap. The deprecated `BeamHypotheses.is_done`
  (`beam_search.py:983-986`) states the same heuristic. The delta's stop
  requirement is restated to this rule; the simple rule is discarded above.
- **The candidate pool width** — RESOLVED (same read). The pool is the top
  `max(2, 1 + n_eos_tokens) * num_beams` over the flattened
  `(num_beams, vocabulary)` cumulative-score matrix (`utils.py:3016,3189-3190`)
  — twice the beam count globally, not per beam. The delta's expansion
  requirement is restated to the reference's behaviour, and the per-beam
  top-k read-back reduction is proven lossless by the subset argument.
- **First-step suppression under beams** — RESOLVED (same read).
  `SuppressTokensAtBeginLogitsProcessor` fires when the shared sequence length
  equals `begin_index` (`logits_process.py:1877-1878`), the first generated
  step, identically in every beam row; `SuppressTokensLogitsProcessor` fires at
  every step (:1916-1920). Whisper installs both with `begin_index` 4 for this
  checkpoint (`generation_whisper.py:1804-1822,722,853-857`). The delta's
  suppression requirement stands, its scenario now citing the read.

## What is not built

Re-verified by grep at the base commit: no beam search code exists in the
crate — `generate.rs` holds the greedy loop only, `cache.rs` has no beam batch
or reorder, `make_golden.py` produces no beam reference, and `conform.rs` has
no `decoder-beam` sub-test (zero hits for `beam_decode`, `num_beams` and
`decoder-beam` in all four). The workspace holds no `colcheia-beam-search`
crate (the root `Cargo.toml`'s single member is `crates/colcheia-whisper`). No
beam timing number exists and none is to be taken before the conformance
passes.
