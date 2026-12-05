# Design: `whisper-decoder`

Backfill of the decoder that landed. This file carries the narrative moved from
`spec/m2.1-whisper-decoder.md`: the facts with their sources, the decisions with
their reasons, the tables, the measured records with their conditions, the
history, the risks and what was not built. Requirements and scenarios live in
the deltas under `specs/` in this change; none are restated here.

Pins at design time: burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`
(0.23.0-pre.3), cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`
(0.12.0-pre.2), cubek `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`
(0.4.0-pre.2), as recorded in `AGENTS.md`. The reference is
`transformers.models.whisper.modeling_whisper` at transformers 4.57.3 (torch
2.10.0+rocm7.13), read with `inspect.getsource` in a throwaway container from
the pinned image `sha256:f1c387503d65dd3974494a14d0705965eae9ea6823e376e0e414894523b3f697`
(the invocation is in `crates/colcheia-whisper/README.md`).

## Context

The decoder reuses every Burn dependency the encoder already declares
(`burn` with rocm, signal, std, persistence and cubecl; `burn-cubecl` with hip,
fft, std and persistence; `burn-signal`; `burn-store`) and the `serde_json` the
encoder's timing harness already declared, which the committed tokenizer is
parsed with. The decoder added no crate, dependency or feature, and no kernel.
The decoder lives in `crates/colcheia-whisper/src/decoder.rs` with
the sub-modules `block.rs`, `attention.rs`, `cache.rs`, `generate.rs` and
`tokenizer.rs`; the loader extension is `src/loader/decoder.rs`; the `conform`
binary gained five decoder sub-tests and the `rtf` binary a `decode` line.

## Non-Goals

- Long-form VAD-chunked streaming, the audio API server and INT8 quantization:
  each is a later row of the roadmap, not part of this change.
- Any hand-written kernel: the decoder is launch-bound, not FLOP-bound, and
  stays on stock Burn ops.
- Real-time streaming decode: the first end-to-end line measures latency, not
  the streaming experience.

## Facts with sources

Every claim below is marked VERIFIED (source named, read at the pin) or ASSUMED
(needs a run to confirm).

- The 100 decoder checkpoint tensors are all F16 — VERIFIED, safetensors
  header read on disk; same checkpoint as the encoder, `model.safetensors` at
  sha256 `542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1`.
  The header holds 587 keys in total, all `model.encoder.*` (487) or
  `model.decoder.*` (100).
- `embed_tokens` is a `nn.Embedding(51866, 1280)` lookup table;
  `embed_positions` is a learned `(448, 1280)` table indexed by position id,
  not sinusoidal; `scale_embedding` is `False`, so no square-root-of-width
  multiplication — VERIFIED at the pinned image.
- `proj_out` is `embed_tokens` — `model.proj_out.weight is
  model.model.decoder.embed_tokens.weight` returns `True` and
  `model.proj_out.bias` is `None` — VERIFIED at the pinned image.
- `k_proj` has no bias in all eight attention instances: the header has no
  `k_proj.bias` and `WhisperAttention.__init__` sets `bias=False` for it —
  VERIFIED.
- `dropout = 0.0` in the Whisper-large-v3-turbo config — VERIFIED.
- Config: `decoder_layers=4`, `vocab_size=51866`, `max_target_positions=448`,
  `decoder_start_token_id=50258`, `eos_token_id=50257` — VERIFIED, config
  loaded at the pinned image.
- LayerNorm widens to F32 — VERIFIED, `crates/burn-nn/src/modules/norm/layer.rs`
  (`forward`) at `b4c723732`.
- GELU runs through burn-cubecl's elementwise unary path at the tensor dtype
  — VERIFIED, `crates/burn-cubecl/src/ops/activation.rs:11-13` at
  `b4c723732`. An F32 A/B of the encoder GELUs moved the encoder golden only
  from 2.4232× to 2.4117×, so the F16 elementwise path is adequate.
- Cubek matmul F16 accumulates in F32 and rounds once on write — VERIFIED,
  `crates/cubek-matmul/src/definition/elems.rs:29-48` at `736edc96`.
- Softmax decomposes into reduce and elementwise primitives; at F16 the scores
  stay F16 through max, subtract, exp, sum and divide — VERIFIED,
  `crates/burn-backend/src/backend/ops/activation.rs:235-241` at `b4c723732`.
- `AttentionModuleOptions.scale` is a custom QK^T multiplier and `Some(scale)`
  becomes `ScoreScale::Custom` on the tile path — VERIFIED,
  `crates/burn-std/src/ops.rs:626-651` and
  `crates/burn-cubecl/src/kernel/attention/tile.rs:43-50` at `b4c723732`; the
  fallback applies it in
  `crates/burn-backend/src/backend/ops/modules/attention.rs:38-43`.
- `BottomRight` is the offset `seq_k - seq_q`, applied to the causal mask by
  the fallback — VERIFIED, `crates/burn-std/src/ops.rs:668-693` and
  `crates/burn-backend/src/backend/ops/modules/attention.rs:452-458` at
  `b4c723732`. Correct logits for a one-position HIP query were ASSUMED until
  the cache-identity sub-test ran; they are now VERIFIED at runtime by the
  poison control and the one-position query control (below).
- The autotune-off build's default attention strategy is the composed fallback
  (separate score and value matmuls, scalar scaling, decomposed softmax), not
  the fused tile-DSL kernel — VERIFIED,
  `crates/burn-cubecl/src/kernel/attention/base.rs:22-30`,
  `crates/burn-cubecl/src/ops/module.rs:491-510` and
  `crates/burn-backend/src/backend/ops/modules/attention.rs:394-560` at
  `b4c723732`. Every decoder conformance and timing number is that path's.
- On the HIP backend `slice_assign` writes into and returns the destination
  tensor — VERIFIED, `crates/burn-cubecl/src/ops/tensor.rs:269-275` and
  `crates/burn-cubecl/src/kernel/index/slice_assign.rs:111-115,166-181` at
  `b4c723732`. Whether that destination can be mutated in place depends on
  CubeTensor ownership — ASSUMED; Burn's `repeated_consuming_updates` test
  (`crates/burn-backend-tests/tests/fusion/inplace.rs:257`) proves in-place
  aliasing only for the elementwise add pattern. If `slice_assign` allocates a
  new tensor each step the per-step cost rises; the measured step time
  (12.737 ms) includes whatever it costs.
- Cross-attention K/V are computed once: the reference flips
  `past_key_values.is_updated[layer_idx]` after the first decode step and every
  later step reuses the cached tensors — VERIFIED, `WhisperAttention.forward`.
- The reference's forced prefix for `generate(task="transcribe",
  language="en", return_timestamps=False)` is `[50258, 50259, 50360, 50364]`
  (start of transcript, English, transcribe, no timestamps) — VERIFIED,
  tokenizer lookup at the pinned image; `forced_decoder_ids: [[1, None], [2,
  50360]]` in the generation config, and `_retrieve_init_tokens` appends the
  no-timestamps token when `return_timestamps` is falsy
  (`generation_whisper`, 4.57.3).
- The `suppress_tokens` and `begin_suppress_tokens` lists are the pinned
  generation config's — VERIFIED, `generation_config.json` and
  `WhisperGenerationMixin._retrieve_logit_processors` at 4.57.3. The manual
  prefix-and-suppression path matches the reference's `generate` for the first
  28 generated tokens on the committed fixture — VERIFIED,
  `golden/PROVENANCE.json` (`generate_matches_manual_prefix: true`). Whether
  the lists are the effective ones beyond those 28 tokens is covered by the
  444-token identity test, which passes.

## Decisions with reasons

**No new crate.** The decoder sits in the existing whisper crate as
`src/decoder.rs` and sub-modules because it reuses every dependency the
encoder declares; a crate boundary would buy nothing and cost a workspace
member.

**F16 throughout, LayerNorm widened to F32.** The decoder runs the encoder's
dtype policy: F16 parameters and activations, no conversion at load (the
safetensors bytes are F16 and the device is configured to F16 before module
initialization), LayerNorm widening to F32 inside Burn, GELU and the softmax at
the tensor dtype, and the cubek F32 accumulation for every matmul. The prose's
decision sentence named GELU and softmax as F32-widened; its own evidence
bullets and the landed code have both at F16 (see Disagreements).

**A cache the decoder owns, not Burn's `AttentionCache`.** `KVCache` stores one
key and one value tensor per layer for self-attention, zero-filled at
`(batch, heads, 448, head_dim)`, plus one stored pair per layer for
cross-attention, a `len` and a `capacity`. `forward` writes the new position at
index `len` through `slice_assign` and never mutates `len`; `advance()` is the
sole mutator of `len` and the greedy loop calls it once after each forward
succeeds. The attention call reads `k.narrow(2, 0, len + 1)` and the matching
value slice, so the window `[0, len + 1)` covers every filled slot including the
one just written. Burn's own cache type was not used because the decoder needs
the poison-and-compare oracle and an explicit length the loop controls.

**Cross-attention K/V computed once and stored.** The first cross-attention
forward with a cache projects the encoder output and stores the pair; later
steps read it. Without a cache (the teacher-forced golden) the pair is
projected on every forward, as the reference does with `use_cache=False`.

**Query scaled before the head split; the routine's scale set to one.** The
reference multiplies the projected query by `head_dim ** -0.5` (0.125 for
head_dim 64) before the reshape and transpose; Burn's routine scales inside
attention by default. The decoder multiplies the query by that factor and
passes `scale: Some(1.0)`, so the arithmetic is the reference's, not Burn's
default.

**Causal alignment bottom-right.** `is_causal: true` with
`CausalAlignment::BottomRight` places the causal diagonal where the KV-cache
convention needs it for a one-position query over `len + 1` keys. Two runtime
measurements pin it: poisoning every unfilled slot leaves every observed layer
bitwise unchanged, and a one-position teacher-forced query is bitwise identical
to the cache's first step.

**The output projection is code, not a parameter.** The loader creates no
`proj_out` field; the logits are `hidden @ embed_tokens.weightᵀ`, and the
bidirectional key proof asserts `embed_tokens.weight` maps to exactly one
module path.

**The tokenizer is a committed JSON file parsed in-crate.** `tokenizer.json`
from the checkpoint is embedded with `include_str!` and parsed with
`serde_json`; the crate adds no tokenizer library. Decoding requires a
ByteLevel decoder, maps byte-level characters back to bytes, decodes UTF-8
lossily, drops special tokens (including the timestamp range) and removes
timestamp markers from the text, which is what
`WhisperTokenizer.decode(..., skip_special_tokens=True)` does at the pin — no
cleanup of tokenization spaces is applied because the reference applies none.

**One readback per step.** Each generation step enqueues one incremental
forward, advances the cache once, projects the logits and performs one blocking
device-to-host readback of the full vocabulary row; the readback is the single
synchronization boundary and nothing syncs per layer or per operation.

**Retiring the bitwise batched-versus-incremental oracle.** The original
oracle — bitwise equality between the 14-row teacher-forced forward and the
one-position incremental decode after the final LayerNorm — does not hold at
F16. Two controls exonerated the cache (poison invariance and the bitwise
first step) and localized the first divergence to block 0, position 0, so the
divergence is a function of the query row count: the two forwards select
different GEMM configurations on this backend and their F16 accumulation
orders differ. The kernel dump written with the run (`CUBECL_DEBUG_LOG`, 116,500
lines, 123 kernel compilations) shows both staged and fallback matmul families
in the pass but records compile-time configurations only, so the attribution
stays a hypothesis. The replacement oracle is the four assertions in the
conformance delta; bitwise equality between the two forwards is not a
requirement and never was gated again.

**Launch count from the runtime's execution observer.** The design estimated
about 20 launches per step per layer. The measured count comes from
`burn::cubecl::logging` (`ExecutionKind::Kernel`) installed around one
production decode outside the timed reps: `CUBECL_DEBUG_LOG` sets the
compilation and autotune levels only and neither runs in an autotune-off
build, so it records no per-launch dispatch.

**The baseline call carries the candidate's prefix.** The CTranslate2
`Whisper.generate` at the pin requires `prompts`; it is filled with the
tokenizer's `sot_sequence` plus `no_timestamps`, the same forced prefix the
candidate decodes from, with `beam_size=1`, `max_length=448` and
`return_scores=False`.

## Weight shapes

The loader strips `model.decoder.` and maps the names to module fields one to
one modulo the LayerNorm rename (`weight`/`bias` to `gamma`/`beta`) and the
`proj_out` tie. Every field name and layer index is preserved — VERIFIED from
the safetensors header.

| Source key (stripped `model.decoder.`) | Shape | Maps to |
|---|---|---|
| `embed_tokens.weight` | `[51866, 1280]` | `decoder.embed_tokens.weight`, also the output projection (tied) |
| `embed_positions.weight` | `[448, 1280]` | `decoder.embed_positions.weight` |
| `layer_norm.weight` | `[1280]` | `decoder.layer_norm.gamma` |
| `layer_norm.bias` | `[1280]` | `decoder.layer_norm.beta` |

Per layer (`layers.{0,1,2,3}`, 24 keys each):

| Sub-key | Shape | Maps to | Notes |
|---|---|---|---|
| `self_attn.q_proj.weight` | `[1280, 1280]` | `block.self_attn.q_proj.weight` | |
| `self_attn.q_proj.bias` | `[1280]` | `block.self_attn.q_proj.bias` | |
| `self_attn.k_proj.weight` | `[1280, 1280]` | `block.self_attn.k_proj.weight` | no bias |
| `self_attn.v_proj.weight` | `[1280, 1280]` | `block.self_attn.v_proj.weight` | |
| `self_attn.v_proj.bias` | `[1280]` | `block.self_attn.v_proj.bias` | |
| `self_attn.out_proj.weight` | `[1280, 1280]` | `block.self_attn.out_proj.weight` | |
| `self_attn.out_proj.bias` | `[1280]` | `block.self_attn.out_proj.bias` | |
| `self_attn_layer_norm.weight` | `[1280]` | `block.self_attn_layer_norm.gamma` | |
| `self_attn_layer_norm.bias` | `[1280]` | `block.self_attn_layer_norm.beta` | |
| `encoder_attn.k_proj.weight` | `[1280, 1280]` | `block.encoder_attn.k_proj.weight` | no bias |
| `encoder_attn.q_proj.weight` | `[1280, 1280]` | `block.encoder_attn.q_proj.weight` | |
| `encoder_attn.q_proj.bias` | `[1280]` | `block.encoder_attn.q_proj.bias` | |
| `encoder_attn.v_proj.weight` | `[1280, 1280]` | `block.encoder_attn.v_proj.weight` | |
| `encoder_attn.v_proj.bias` | `[1280]` | `block.encoder_attn.v_proj.bias` | |
| `encoder_attn.out_proj.weight` | `[1280, 1280]` | `block.encoder_attn.out_proj.weight` | |
| `encoder_attn.out_proj.bias` | `[1280]` | `block.encoder_attn.out_proj.bias` | |
| `encoder_attn_layer_norm.weight` | `[1280]` | `block.encoder_attn_layer_norm.gamma` | |
| `encoder_attn_layer_norm.bias` | `[1280]` | `block.encoder_attn_layer_norm.beta` | |
| `fc1.weight` | `[5120, 1280]` | `block.fc1.weight` | |
| `fc1.bias` | `[5120]` | `block.fc1.bias` | |
| `fc2.weight` | `[1280, 5120]` | `block.fc2.weight` | |
| `fc2.bias` | `[1280]` | `block.fc2.bias` | |
| `final_layer_norm.weight` | `[1280]` | `block.final_layer_norm.gamma` | |
| `final_layer_norm.bias` | `[1280]` | `block.final_layer_norm.beta` | |

Total: 2 (top-level embeddings) + 2 (top-level LayerNorm) + 4 × 24 = 100.

The decoder constants are `N_DECODER_LAYERS = 4`, `VOCAB_SIZE = 51866`,
`MAX_TARGET_POSITIONS = 448`, `SOT_TOKEN = 50258`, `EOS_TOKEN = 50257`; the
model width, head count, head dimension and feed-forward width are the
encoder's `D_MODEL = 1280`, `N_HEADS = 20`, `HEAD_DIM = 64`, `FFN_DIM = 5120`.

## Measured records with their conditions

Every figure below is from `crates/colcheia-whisper/results/conformance.md` or
`results/rtf.md`, produced on the `--no-default-features` (autotune off) build
of the pinned image, each device run alone on the GPU. The wall times in the
conformance record record how long the evidence took; they are not benchmarks.

**Fixture.** `decoder_input_ids.npy` is the forced prefix followed by the first
ten reference-generated tokens, `(1, 14)` int64; `decoder_logits_fp32.npy` is
`proj_out(decoder.last_hidden_state)` at fp32 on the golden mel, `(1, 14,
51866)`, the reference; `decoder_logits_f16.npy` is the same at F16, the
baseline; `decoder_greedy_fp32.npy` and `decoder_greedy_f16.npy` hold the 444
post-prefix tokens. The reference ran on CPU in a throwaway container from the
pinned image with `torch.use_deterministic_algorithms(True)`. Regenerated in a
CPU-only container, all eleven committed arrays reproduced byte-identically in
799 s under a 3600 s timeout; one fp32 encoder forward alone measured 164.3 s
on the box.

**Teacher-forced logits golden** (`decoder-golden`, PASS; 23.6 s on the
device): per-row relative Frobenius error `||c - r|| / (||r|| + 1e-8)` per
position, P50, P95, P99, P100.

| | P50 | P95 | P99 | P100 |
|---|---:|---:|---:|---:|
| candidate (Burn F16) | 6.2103e-4 | 1.4026e-3 | 1.8356e-3 | 1.9438e-3 |
| torch F16 baseline | 4.7131e-4 | 1.2598e-3 | 1.8827e-3 | 2.0384e-3 |
| ratio | 1.3177 | 1.1133 | 0.9750 | 0.9536 |

Rule `RFE_candidate ≤ 2 × RFE_baseline`; NaN 0, Inf 0 over 14 × 51866
positions. The encoder's golden measured 1.05× (1.0492 with the stem as an F32
unfold + GEMM). Per-layer capture (`--layers`, 18.8 s): observer 0 the
embedding at ratio 1.0000; blocks 0 to 3 at 1.1094, 1.1066, 1.1129, 1.0761
(candidate 1.1551e-3, 1.7897e-3, 2.0292e-3, 2.3342e-3 against the F16
baseline's 1.0412e-3, 1.6173e-3, 1.8233e-3, 2.1692e-3). The final LayerNorm
and the logits projection come after the last observation.

**Greedy token identity** (`decoder-greedy` through the production loop, PASS):
444 of 444 generated tokens identical to the reference (`generated_len` 444,
`reference_len` 444, `first_difference` 444), `stop: "max_length"`, no
`<|endoftext|>`; decode wall time 52.285 s, per-step mean 117.8 ms (0.11776 s)
on the debug-profile conform binary — a record of the run, not a benchmark.
The transcript is 1776 chars, sha256
`4b669c25e6122bc7c3f2d03937a6a35f295999f7d49e4af8761ccbe19811b377`,
byte-identical to the reference's `WhisperTokenizer.decode(ids,
skip_special_tokens=True)` on the same ids (VERIFIED, transformers 4.57.3 in
the pinned image). The design-phase estimate of 100–250 tokens was wrong for
this input: the reference reaches the 448-position cap after 444 generated
tokens and does not emit EOS; the fp32 and F16 references agree token for
token (identical sha256).

**The original cache oracle** (`decoder-cache-identity`, before the
restatement): embedding output bitwise equal; first diverging layer / position
block 0 / position 0; largest difference over the observed layers
0.0009765625 (2⁻¹⁰, one F16 ulp at magnitude 1); largest difference after the
final LayerNorm 0.0625 (2⁻⁴); NaN 0, Inf 0; 72.8 s.

**The restated cache oracle** (`decoder-cache-identity`, PASS, 72.5 s; raw
arrays `teacher_layer_NN.npy` against `incremental_layer_NN.npy`, observer 0
the embedding and 1–4 blocks 0–3):

| assertion | result |
|---|---|
| cache-length invariance, bitwise (poison protocol, fill 1.0) | `cache_length_invariant_bitwise: true` |
| first step vs one-position teacher-forced query, bitwise | `one_position_query_bitwise_equal: true`, difference 0 |
| batched-vs-incremental regression bound | `layer_within_one_ulp: [true, true, true, true, true]`, `max_ulp_ratio: 1` |

Per-observer largest absolute difference: 0, 0.000244140625 (2⁻¹²),
0.0009765625 (2⁻¹⁰), 0.0009765625 (2⁻¹⁰), 0.000732421875 (3·2⁻¹²); ratio to
the bound 0, 0.25, 1, 1, 0.75. The maximum over the observed layers is 2⁻¹⁰
= 0.0009765625, exactly one F16 ulp at magnitude 1 (F16 carries a 10-bit
mantissa, so its spacing at 2⁰ is 2⁻¹⁰). The final-LayerNorm maximum absolute
difference is 0.0625 (2⁻⁴); no NaN, no Inf over 14 positions × 1280 columns per
layer. The per-element form keyed to each element's own magnitude,
`|a − b| ≤ ulp(max(|a|, |b|))`, does not hold on this data: on the block-1
output (observer index 2) the median element differs by about 2 local ulps and
the near-zero elements by up to 1024 local ulps, because an F16 value near zero
has a very small local ulp while the absolute difference is set by the
accumulation-order change at the layer's scale.

**Incremental logits against the reference** (`decoder-golden-incremental`,
PASS, 20.2 s), per-row RFE per position under teacher forcing over the 14
input IDs, rule `≤ 2 ×` at every percentile:

| | P50 | P95 | P99 | P100 |
|---|---:|---:|---:|---:|
| incremental candidate | 5.9700e-4 | 1.0240e-3 | 1.0569e-3 | 1.0651e-3 |
| torch F16 baseline | 4.7131e-4 | 1.2598e-3 | 1.8827e-3 | 2.0384e-3 |
| ratio | 1.2666 | 0.8128 | 0.5614 | 0.5225 |

**Batch invariance** (`decoder-batch-invariance`, PASS, 45.3 s): one sequence
at batch 1 against the same sequence duplicated to batch 2 — per-sequence
per-row RFE exactly 0 for both (`per_sequence_rfe` [0, 0]), no NaN/Inf; bitwise
on this input, stronger than the quantization bound the rule allows.

**Decoder-line RTF** (`whisper-rtf decode-serve` driven by
`scripts/run_rtf_measurement.py --line decode`; release build, HIP 7.13.26183;
one interleaved session; ten-call warm-up per arm; five timed repetitions; sync
before and after the encoder forward and around the decode loop; the fixture's
444 generated tokens, the worst case for a 30-second window):

| Arm | Min (s) | Median (s) | RTF (median) = median / 30 | Repetitions (s) |
|---|---:|---:|---:|---|
| Burn encoder + greedy decoder, autotune off, F16 | 5.822075 | 5.993635 | 0.199788 | 6.726099, 6.430426, 5.993635, 5.822075, 5.827483 |
| CTranslate2 4.8.2, greedy (`beam_size=1`), float16 | 1.101261 | 1.136068 | 0.037869 | 1.146911, 1.102800, 1.210176, 1.136068, 1.101261 |

Ratio candidate / baseline, medians 5.276×, by minima 5.287×; decision rule:
below 2× is "worth building", at or above is ASSESS → ASSESS. The baseline ran
in the speakeasy image (CTranslate2 4.8.2, faster-whisper 1.2.1, torch
2.14.0+rocm10.1.0, HIP 7.16.26385); the two userspace stacks are comparable
only because they share one kernel driver and one GPU.

Breakdown, encoder and decoder timed apart in the same rep: encoder median
0.342473 s (min 0.336733); decoder median 5.655289 s (min 5.455924) over 444
generated tokens; per-step mean 12.737 ms; 78.51 tokens per second; the decoder
is 94.4 % and the encoder 5.7 % of the end-to-end median. The encoder
re-measure is 1.048× the encoder line's recorded 0.326819 s (same build and
binary, same session). The design estimate was about 10 ms per step over about
200 tokens (~2 s added to a ~320 ms encoder, RTF ~0.077 against the
encoder-only 0.011); the per-step time was close and the token count was the
error.

Launch accounting, measured through the execution observer outside the timed
reps after the warm-up: 447 forwards (3 prefix-prefill plus 444 generated)
issued 169 877 kernel dispatches → 380.0 per forward, i.e. per step; the
12.737 ms step is 33.5 µs per launch, arithmetic over the un-timed logging
run. By op family over the run: elemwise binary 54 538; cast 23 244; matmul
21 908 (`CubeStagedMatmulKernel` 7 160 + `PlaneShuffleMatmulKernel` 14 748);
reduce 18 774; elemwise-scalar 14 751; unary-float 11 175; comparison 8 940;
mask-fill 8 940; slice-assign 3 576; copy 3 576; select 447; fill 8. The design
estimate of ~20 launches per step per layer (4 layers → ~80 per step) is 4.75×
below the measurement: the attention op is the composed fallback (a matmul, a
scalar multiply, the seven-kernel softmax, a matmul over two attention calls
per layer) and each LayerNorm is nine composed kernels, so the per-step launch
count is what the composed graph issues, not the op count. The step is
launch-bound.

**The warm step-time conditions.** The same production loop measured 117.8 ms
per step in the conformance record and 12.737 ms in the RTF harness — the same
quantity, 9.2× apart. The named, measured conditions: the conformance
sub-tests run the `whisper-conform` binary built without `--release` and mounted
from `target/debug`, while the RTF harness is built and mounted `--release`
(neither the workspace nor the crate declares a `[profile]` override), so
117.8 ms is an unoptimized-binary figure and 12.737 ms an optimized one. First
contact with a compilation cache is a large, measured term: a release
`whisper-conform decoder-greedy` first run against a fresh cache measured
11.226 s of decode wall (25.284 ms/step, 444/444 pass); the same binary and
invocation against the cache it had just written measured 3.318 s (7.472
ms/step, 444/444 pass); the cold run grew the cache from 0 bytes / 0 files to
2 092 904 bytes / 3 files and the warm run left it byte-identical. The 52.285 s
run saw a partially populated cache (123 kernel compilations across the decoder
runs, the sub-tests minutes apart); its cache state is not stated. The two warm
figures come from different conditions: the 12.737 ms step is the RTF
harness's decode arm — five timed reps whose integrated runner polls the
candidate's cgroup memory with `docker stats` inside every timed rep — while
the 7.472 ms step is the standalone release binary under the external
`/proc`-and-sysfs probe, a single run. Why the same warmed loop yields the two
figures is not measured; the in-window `docker stats` polling is the candidate
explanation, not an established cause. The reps ran at 2866–2900 MHz; the
conformance record does not carry its run's device clock.

**Co-tenant record (decoder line).** Quiet-window gate: no GPU-device-holding
container other than the arm's own above 10 % CPU and no other bench or build;
every rep passed (`co_tenant_cpu_violations` empty). `docker stats --no-stream`
GPU holders: comfyui 0.45–0.67 %, insanely-fast-whisper-rocm 0.08–0.18 %,
lemonade 0.01–5.69 %, lemonade-server 0.17–1.89 %, speakeasy 0.06–0.18 %;
`gpu_busy_percent` 99–100 (recorded, not gated: the counter reads 100 for any
resident HIP context while the clock idles and drops to 0 only when the process
exits); `pp_dpm_sclk` 2866–2900 MHz; `mem_info_gtt_used` 82 726 907 904 bytes
(constant); `mem_info_vram_used` 533 168 128–533 172 224 bytes; host
`MemAvailable` 16.2–17.2 GB; host load average (1 min) 6.38–7.79.

**Peaks (decoder line).** Process-tree RSS peak 1.084 GiB (1.164 GB), GTT-delta
peak 1.930 GiB (2.072 GB), under the documented 12 GiB cgroup with the probe's
default 3 GiB RSS / 6 GiB GTT-delta budgets (the probe's host-availability
floor was set to 12 GiB because the resident model server holds tens of GiB of
GTT). The runner's per-rep watchdog read the candidate's cgroup memory at a
0.47 GiB (0.51 GB) peak and a GTT delta of 0 against its per-call baseline:
the model loads at service start, before the timed calls. The decoder
sub-tests peak at 1.7 GB process-tree RSS and 2.06 GiB (2.21 GB) GTT delta
under the 6 GiB cgroup with the same watchdogs.

## Memory budget

Estimated from the shapes (F16, batch 1), not measured per object; the whole-run
peaks above are the measurements.

| Object | Shape | Bytes |
|---|---|---|
| `embed_tokens.weight` | (51866, 1280) | ~132.8 MB |
| `embed_positions.weight` | (448, 1280) | ~1.1 MB |
| Self-attention cache (4 layers) | 4 × (B, 20, 448, 64) | ~4.6 MB (B=1) |
| Cross-attention cache (4 layers) | 4 × (B, 20, 1500, 64) | ~15.4 MB (B=1) |
| Layer params (total of 100) | various | ~209.9 MB |
| Encoder hidden state | (B, 1500, 1280) | ~3.8 MB (B=1) |
| Activations (per step) | (B, 1, 1280) intermediates | <1 MB |
| Total (batch 1) | | ~369 MB |

The decoder adds ~343.8 MB of parameters plus ~20 MB of cache; the encoder
parameters are ~1273.9 MB; the full model loads ~1617.8 MB of weights. At
batch 16 the self-attention cache grows to 4 × 16 × (20, 448, 64) in F16 ≈
73.4 MB and the encoder hidden state to 16 × 3.8 ≈ 61 MB, well within the
12 GiB cgroup (the encoder alone fits in 1.70–1.79 GB RSS / 1.56–1.80 GB GTT
delta under it — `results/conformance.md`, watchdog table). Autotune stays off
for every timed rep: the autotune-on candidate was never produced because the
pre-tune does not complete (`results/rtf.md`, "Pre-tune (autotune on)").

## History

The work landed in this order, each step gated on the one before.

1. The decoder module and the loader extension. `WhisperDecoder`,
   `WhisperDecoderBlock`, `MultiHeadAttention` and `KVCache` as specified; the
   constants beside the encoder's; the loader's decoder pass with the prefix
   strip, the LayerNorm rename, the bias-free key projections and the tied
   output projection; the bidirectional key proof with its three mutations.
   Gate: 100 source keys ↔ 100 module paths, and `cargo check --package
   colcheia-whisper` on the HIP backend (no GPU needed).
2. The conformance extension. The golden generator gained the decoder arrays
   and the reference greedy output; the harness gained `decoder-golden`, the
   cache controls and the batch-invariance sub-test. Gate: the logits golden
   and the token-identity test pass. The literal bitwise cache oracle failed
   on its first run; the two controls exonerated the cache and the oracle was
   restated as the four assertions above before any timing was taken.
3. The greedy loop. `greedy_decode` with the prefix, the argmax loop, the
   cache management and the suppression; the end-to-end flow frontend →
   encoder → decode → tokens; the committed tokenizer. Gate: 444 of 444 tokens
   through the production loop, the `decoder-golden-incremental` sub-test for
   the incremental logits and the restated `decoder-cache-identity` for the
   three cache controls, with the transcript, the decode wall time and the
   per-step mean recorded.
4. The decoder-line RTF. The `decode` sub-command on `whisper-rtf`, the greedy
   arm on the baseline service, the interleaved measurement with co-tenant
   snapshots, the launch count through the execution observer, the warm
   step-time pair and the peaks. Gate: the "Decoder line" section of
   `results/rtf.md` with the breakdown and the ratio.
5. Beam search was designed in the same prose and not built; it is the active
   change `beam-search`.

## Risks

- `slice_assign` in-place aliasing on the HIP backend is ASSUMED; a per-step
  allocation would raise the step cost, already inside the measured 12.737 ms.
- The query-row-count explanation of the batched-versus-incremental
  difference remains a hypothesis: the kernel dump records compile-time
  configurations, not runtime query shapes, and no same-backend per-op
  comparison was built. The one-ulp bound guards it.
- The harness-versus-conform warm gap (12.737 against 7.472 ms per step) has no
  established cause; a step time quoted without its warm condition can be
  wrong by that factor.
- The constants, the prefix and the suppression lists are compile-time values
  of one checkpoint and one generation config (see Known gaps): another
  checkpoint would need a source change, not a configuration change.
- The GTT watchdog measures the whole box, so a co-tenant's GTT swing can
  abort a run nowhere near its budget; one `decoder-batch-invariance` attempt
  was aborted that way (delta 8.29 GiB against a 0.65 GiB process peak) and
  re-run in a quiet window.

## Known gaps

Not built, stated as gaps rather than requirements:

- The decoder constants (`N_DECODER_LAYERS`, `VOCAB_SIZE`,
  `MAX_TARGET_POSITIONS`, the two token IDs, the encoder's width constants) are
  hard-coded for one checkpoint. The prose wanted them from configuration; no
  configuration path exists.
- `KVCache::new(batch, device)` always allocates to `MAX_TARGET_POSITIONS`;
  the prose's `KVCache::new(batch, max_length)` capacity argument was not
  built. `greedy_decode`'s `max_length` bounds the loop only.
- The `suppress_tokens` and `begin_suppress_tokens` lists are constants copied
  from the pinned generation config into `generate.rs`, and the forced prefix
  `[50258, 50259, 50360, 50364]` is a constant of the `conform` and `rtf`
  binaries; neither is read from the checkpoint's generation config or the
  tokenizer at run time.
- The tokenizer is one checkpoint's `tokenizer.json`, embedded at compile time.
- The beam layout of the cache (per-beam self-attention buffers, shared
  cross-attention, `Tensor::gather` reorder on dim 0) is unbuilt; see the
  `beam-search` change.
- The optional `attentions` output is not implemented (the encoder returns
  `last_hidden_state` only); inference does not need attention weights.
- The full-checkpoint check is two passes over the same file (encoder, then
  decoder), each applying its half and leaving the other unused; a single
  combined model load was not built.

## Disagreements between the prose and the code

Each item names what the code does; the requirement follows the code.

- Dtype: the prose's decision sentence widens GELU and softmax to F32; the
  code runs both at F16 (`block.rs` `gelu` on the F16 tensor; the softmax
  decomposition at the tensor dtype), as the prose's own evidence bullets state.
- Loader remap: the prose reuses the encoder's LayerNorm rename "not
  duplicated"; the decoder loader declares its own remapper whose LayerNorm
  pattern covers four names (`encoder_attn_layer_norm` added) because the
  encoder's three-name pattern would miss it (`src/loader/decoder.rs`).
- Key-proof mutations: the prose flips `bias: false` on one `k_proj` to make
  the proof fail; the test renames a collected `k_proj.weight` path to
  `k_proj.bias` in the name list, which is the same extra-path condition
  without rebuilding the module (`tests/checkpoint.rs`).
- Full load: the prose has the loader apply 587 tensors in one load and the
  `--check-all-keys` flag assert it; the code runs two passes with
  `allow_partial`, each asserting its own applied/unused counts, and derives
  unused across the two by subtraction (`conform.rs` `loader_check`).
- Golden gate: the prose states the `≤ 2 ×` rule and asks for P50, P95, P99,
  P100; `decoder-golden` gates on the P50 ratio and reports the other
  percentiles (the record's ratios met the rule at every percentile anyway);
  `decoder-golden-incremental` gates at every percentile, as the prose says.
- Batch invariance: the prose asks for agreement within quantization error
  with the RFE reported; the harness passes on finiteness and reports the RFE
  without a numeric threshold (measured exactly 0).
- The baseline call: the prose's `model.generate(features, max_length=448,
  beam_size=1, return_scores=False)` lacks `prompts`, a required argument at
  the pin; the baseline fills it with the candidate's prefix.
- Launch estimate: the prose's ~20 launches per layer per step is an estimate
  the measurement retired (380 per step); the per-dispatch 33.5 µs is
  arithmetic.
- Token estimate: the prose's 100–250 tokens and its 200-token RTF arithmetic
  are retired by the measured 444.

## What was not measured

- The frontend (audio → mel): the decoder-line window starts at the committed
  mel, as the encoder line's does.
- The autotune-on decoder line and autotune-on decoder numerics: the pre-tune
  does not complete.
- An isolated per-launch floor: 33.5 µs per launch is step time over launch
  count, not an isolated launch measurement.
- The decoder's own isolated footprint: the probe is whole-process.
- The dev-profile binary's warm figure for the greedy sub-test, the device
  clock of the 52.285 s run, and the cause of the harness-versus-conform warm
  gap.
- The decode line at batch greater than 1.
- A same-backend per-operation comparison for the query-row-count hypothesis.
