//! The attention call launched directly through cubek's selection, without the
//! tuner, and the decline path that runs burn's attention for a call the
//! routines do not take.
//!
//! Both of the engine's attention call sites dispatch here with burn's public
//! attention signature (VERIFIED — `crates/burn-tensor/src/tensor/module.rs:1269-1317`
//! at burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`). The launch is cubek's
//! rule plan: `select` with `AttentionOpStrategy::Heuristic(AttentionKernelHeuristic::Tile)`,
//! which measures nothing (VERIFIED —
//! `crates/cubek-attention/src/kernels/select/selector.rs:47-70` and
//! `select/strategy.rs:128-133` at cubek `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`),
//! then `Plan::launch` (VERIFIED — `crates/cubek-std/src/plan/base.rs:8-21` at
//! the cubek pin). The bridge mirrors burn's tile path: the public inputs
//! constructor with a `u32` counts tensor of the key tensor's own sequence
//! extent (VERIFIED — `crates/burn-cubecl/src/kernel/attention/tile.rs:161-184`
//! at the burn pin; `AttentionTuneInputs::new`,
//! `crates/cubek-attention/src/kernels/tune_inputs.rs:42-75` at the cubek pin),
//! the scale and the visibility mirrored from the same path
//! (`tile.rs:43-72`), and the output the routines write as `[b, q, h, dv]`
//! viewed as burn's `[b, h, q, dv]` by a metadata swap, without a copy
//! (VERIFIED — `tile.rs:198-202`; `Metadata::swap`,
//! `crates/cubecl-zspace/src/metadata.rs:177` at cubecl
//! `1f933c32852973c052e2eac3ae08eb62235aa725`).
//!
//! A decline is data, never a panic: a call carrying a mask, an attention
//! bias, a cache or a softcap, or a visibility burn's tile path cannot state
//! as one placement, is declined before the attempt (mirrored from
//! `forward_serves` and `visibility_serves`, `tile.rs:77-106`); a backend
//! mismatch, an inputs refusal or a launch decline is an `Err` from the
//! attempt. Every decline increments a process-wide count the harness
//! summaries read and runs burn's attention for that call with every argument
//! unchanged — on the measured build (autotune off) the composed fallback
//! (VERIFIED — `crates/burn-cubecl/src/kernel/attention/base.rs:22-32, 60-65`
//! and `crates/burn-backend/src/backend/ops/modules/attention.rs:99-112` at
//! the burn pin).

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use burn::cubecl::client::Client;
use burn::tensor::module::AttentionCache;
use burn::tensor::ops::{AttentionModuleOptions, CausalAlignment};
use burn::tensor::{Bool, Tensor};
use burn_cubecl::tensor::CubeTensor;
use burn_cubecl::{CubeBackend, CubeDevice};
use cubek::attention::kernels::plan::{
    AttentionCall, AttentionPlan, CacheRead, FloatAttentionCall, KernelLead,
};
use cubek::attention::kernels::select::problem::{KvKind, QueryPositions};
use cubek::attention::kernels::select::selector::select;
use cubek::attention::kernels::select::{
    AttentionKernel, AttentionKernelHeuristic, AttentionOpStrategy,
};
use cubek::attention::kernels::{
    AttentionScoring, AttentionTuneInputs, AttentionVisibility, QueryPlacement, ScoreScale,
};
use cubek::matmul::kernels::tensor::PlainTensor;
use cubek::std::plan::Plan;
use cubek::std::Hardware;

/// The attention path the harness summaries name beside the build: the direct
/// launch through cubek's selection, the fallback behind every decline.
pub const ATTENTION_PATH: &str = "direct-launch";

/// The process-wide count of calls the routines declined and burn's attention
/// served instead.
static DECLINES: AtomicU64 = AtomicU64::new(0);

/// The process-wide decline count, read by the conformance and timing
/// summaries at summary time and differenced across a timed repetition.
pub fn decline_count() -> u64 {
    DECLINES.load(Ordering::Relaxed)
}

/// The counts memo's key: the memory pool of the client that built the
/// buffer — named here by the device's key, the batch and the attended
/// KV length the counts carry. What a hit's buffer may be reused with is
/// everything the building client's pools back, not everything the device
/// names; the strict first key is the pool. The device stands in for it
/// because at the pins one device runs one service holding the GPU pool
/// the counts buffer lives in, per process: burn-cubecl reaches the client
/// only through the device (`crates/burn-cubecl/src/lib.rs:67`,
/// `crates/cubecl/src/device.rs:333-347`, cubecl
/// `1f933c32852973c052e2eac3ae08eb62235aa725`), the runtime starts one
/// server per device and refuses a second registration
/// (`crates/cubecl-runtime/src/client.rs:272-296` at the cubecl pin), and
/// the HIP stream's pool is that server's own field, built as "Main GPU
/// Memory" (`crates/cubecl-hip/src/compute/stream.rs:33-34,98-104` at the
/// cubecl pin). A device served by two pools — the case the loose term
/// would misread — is unreachable today.
type CountsKey = (CubeDevice, usize, usize);

/// The memo's bound: eight entries. A decode's steady state touches two keys
/// a step — the encoder extent (the cross-attention counts) and the current
/// self-attention length — alternating four calls each, so those two must
/// survive a step; the prefix prefill adds its own length, and the batched
/// tests interleave two batch sizes. Eight holds the stable keys of two
/// interleaved decodes (the extent, the prefill length and the current length
/// at two batch sizes) with headroom, while the per-step length stream — a
/// fresh key every step, stale at once — is evicted as it grows: the memo
/// holds at most eight `[batch]` u32 buffers, a few hundred bytes, however
/// long the decode.
const COUNTS_MEMO_CAP: usize = 8;

/// A value-keyed least-recently-used memo of built counts tensors. Generic
/// over the key and value so the host tests inject a builder that counts its
/// calls with no device; production instantiates it with the counts key and
/// cubek's `PlainTensor`.
pub struct CountsMemo<K, V> {
    cap: usize,
    /// Recency order: the least recently used entry first, the most recently
    /// used last.
    entries: Vec<(K, V)>,
}

impl<K: PartialEq, V: Clone> CountsMemo<K, V> {
    /// A memo holding at most `cap` entries.
    pub const fn new(cap: usize) -> Self {
        assert!(cap > 0, "a counts memo holds at least one entry");
        Self {
            cap,
            entries: Vec::new(),
        }
    }

    /// The value for `key`: a clone of the held value on a hit (the entry
    /// becomes the most recently used), a built one on a miss, inserted as
    /// the most recently used with the least recently used entry evicted when
    /// the memo is full. The build runs under the caller's lock, so
    /// concurrent callers on one key build once.
    pub fn get_or_build(&mut self, key: K, build: impl FnOnce() -> V) -> V {
        if let Some(position) = self.entries.iter().position(|(held, _)| *held == key) {
            let (_, value) = self.entries.remove(position);
            let out = value.clone();
            self.entries.push((key, value));
            return out;
        }
        let value = build();
        if self.entries.len() == self.cap {
            self.entries.remove(0);
        }
        let out = value.clone();
        self.entries.push((key, value));
        out
    }

    /// The number of held entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the memo holds no entry.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// The process-wide counts memo, a static behind a lock rather than a
/// caller-held handle: the greedy loop's structure and the KV cache stay
/// untouched, and the engine's tests run in parallel in one process, so every
/// caller shares one memo and the lock serializes a build — concurrent
/// callers on one key build once. The build (one upload of `[batch]` u32s)
/// runs under the lock; the hold is microseconds and one build per key is the
/// guarantee the hoist exists for.
static COUNTS: Mutex<CountsMemo<CountsKey, PlainTensor>> =
    Mutex::new(CountsMemo::new(COUNTS_MEMO_CAP));

/// The counts tensor for (device, batch, seq_kv), built once and reused: the
/// cross-attention counts once per decode, the self-attention counts once per
/// cache length and shared across the block loop. A hit clones the held
/// handle — a host-side clone, no launch, no upload (`PlainTensor` derives
/// `Clone`, VERIFIED — `crates/cubek-matmul/src/kernels/tensor/plain.rs:22-23`
/// at cubek `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`); a miss rebuilds
/// through `PlainTensor::of_u32s` exactly as the per-call path did, so
/// correctness never depends on the memo.
pub fn counts(
    client: &Client,
    device: &CubeDevice,
    batch: usize,
    seq_kv: usize,
) -> Result<PlainTensor, String> {
    let seq_kv_u32 = u32::try_from(seq_kv)
        .map_err(|_| format!("the key sequence extent {seq_kv} exceeds u32"))?;
    let key = (device.clone(), batch, seq_kv);
    let mut memo = COUNTS.lock().unwrap_or_else(|error| error.into_inner());
    Ok(memo.get_or_build(key, || {
        PlainTensor::of_u32s(client, &[batch], &vec![seq_kv_u32; batch])
    }))
}

/// One attention call's launch attempt: the cubecl bridge in production, a
/// forcing closure in the decline tests. An `Err` is a decline: the call runs
/// burn's attention and the count steps.
pub type Attempt =
    dyn Fn(Tensor<4>, Tensor<4>, Tensor<4>, AttentionModuleOptions) -> Result<Tensor<4>, String>;

/// The tensors one direct-attention call carries together: the query, key and
/// value of the current call, its mask and attention bias, and the KV cache it
/// appends to. The serving entries take them as one argument, grouped by what
/// the caller holds together.
pub struct AttentionInputs {
    /// The query of the current call, `(batch, heads, seq, dim)`.
    pub query: Tensor<4>,
    /// The key, `(batch, heads, seq, dim)`.
    pub key: Tensor<4>,
    /// The value, `(batch, heads, seq, dim)`.
    pub value: Tensor<4>,
    /// The boolean mask broadcast over heads and query positions, or none.
    pub mask: Option<Tensor<4, Bool>>,
    /// The attention bias broadcast over heads and query positions, or none.
    pub attn_bias: Option<Tensor<4>>,
    /// The cache the call appends its key and value to, or none.
    pub cache: Option<AttentionCache>,
}

/// Multi-head attention with burn's layout: the rule plan launches cubek's
/// fused routine where the call is served, and a declined call runs burn's
/// attention and is counted.
pub fn attention(inputs: AttentionInputs, options: AttentionModuleOptions) -> Tensor<4> {
    attention_with_attempt(inputs, options, &launch)
}

/// [`attention`] with the attempt injectable, so a test forces a decline by
/// construction (an attempt returning `Err`, or an input the served-check
/// refuses) and asserts the fallback's output and the count's step.
pub fn attention_with_attempt(
    inputs: AttentionInputs,
    options: AttentionModuleOptions,
    attempt: &Attempt,
) -> Tensor<4> {
    let AttentionInputs {
        query,
        key,
        value,
        mask,
        attn_bias,
        cache,
    } = inputs;
    let out = match served(
        &query,
        &key,
        &options,
        mask.is_some(),
        attn_bias.is_some(),
        cache.is_some(),
    ) {
        true => attempt(query.clone(), key.clone(), value.clone(), options).ok(),
        false => None,
    };
    match out {
        Some(out) => out,
        None => {
            DECLINES.fetch_add(1, Ordering::Relaxed);
            burn::tensor::module::attention(query, key, value, mask, attn_bias, cache, options)
        }
    }
}

/// Whether the call is one the routines can serve: no mask, no attention bias,
/// no cache, no softcap, and a visibility burn's tile path can state as one
/// query placement (VERIFIED — `forward_serves` and `visibility_serves`,
/// `crates/burn-cubecl/src/kernel/attention/tile.rs:77-106` at the burn pin).
/// The element and grouping contracts are the inputs constructor's to refuse;
/// a refusal there is an `Err` from the attempt and so a decline.
fn served(
    query: &Tensor<4>,
    key: &Tensor<4>,
    options: &AttentionModuleOptions,
    masked: bool,
    biased: bool,
    cached: bool,
) -> bool {
    let seq_q = query.dims()[2];
    let seq_k = key.dims()[2];
    !masked
        && !biased
        && !cached
        && options.softcap.is_none()
        && (options.sliding_window.is_none()
            || !options.is_causal
            || options.causal_alignment == CausalAlignment::BottomRight
            || seq_q == seq_k)
}

/// The production attempt: downcast the tensors to the cubecl primitive
/// (VERIFIED — `try_into_primitive` and `from_primitive`,
/// `crates/burn-tensor/src/tensor/api/extension.rs:95-124` at the burn pin; a
/// tensor on another backend is a `BackendMismatch` error, so the decline path
/// is exercisable on the host `flex` backend), run the bridge, and wrap the
/// output back into burn's tensor.
fn launch(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
    options: AttentionModuleOptions,
) -> Result<Tensor<4>, String> {
    let query = query
        .try_into_primitive::<CubeBackend>()
        .map_err(|error| format!("the query is not a cubecl tensor: {error:?}"))?;
    let key = key
        .try_into_primitive::<CubeBackend>()
        .map_err(|error| format!("the key is not a cubecl tensor: {error:?}"))?;
    let value = value
        .try_into_primitive::<CubeBackend>()
        .map_err(|error| format!("the value is not a cubecl tensor: {error:?}"))?;
    let out = routine(query, key, value, &options)?;
    Ok(Tensor::from_primitive::<CubeBackend>(out))
}

/// The tile heuristic's rule plan over the call's inputs: the fused routine at
/// its lead setting, the rule's fallbacks behind it, nothing measured. Every
/// dimension is read from the tensors' own metadata; the module holds no
/// shape, batch or sequence literal.
fn routine(
    query: CubeTensor,
    key: CubeTensor,
    value: CubeTensor,
    options: &AttentionModuleOptions,
) -> Result<CubeTensor, String> {
    let client = query.client.clone();
    let device = query.device.clone();
    let dtype = query.dtype;
    let [batch, _heads, seq_q, head_dim] = query.meta.shape().dims::<4>();
    let seq_kv = key.meta.shape()[2];
    let scoring = AttentionScoring {
        visibility: visibility(options),
        scale: match options.scale {
            Some(scale) => ScoreScale::Custom(scale as f32),
            None => ScoreScale::standard(head_dim),
        },
    };
    // The counts are the key tensor's own sequence extent, every sequence
    // attending every position (the value tensor holds the same extent; the
    // inputs constructor refuses a disagreement). Uploaded as `u32` — an
    // upload is not a launch (VERIFIED — `PlainTensor::of_u32s`,
    // `crates/cubek-matmul/src/kernels/tensor/plain.rs:85-101` at the cubek
    // pin) — where burn's tile path fills a device tensor (`tile.rs:161-168`
    // at the burn pin); both state the same lengths. The upload is hoisted
    // out of the per-step loop: the memo builds each (device, batch, seq_kv)
    // once and clones the held handle per call.
    let lengths = counts(&client, &device, batch, seq_kv)?;
    let inputs = AttentionTuneInputs::new(
        &client,
        query.plain(),
        key.plain(),
        value.plain(),
        None,
        lengths,
        // burn's key and value are the call's own, every position attended:
        // the depth is their extent (`tune_inputs.rs:47-51` at the cubek pin).
        seq_kv,
        None,
        scoring,
    )
    .map_err(|why| format!("attention inputs declined: {why:?}"))?;
    let hw = Hardware::from_client(&client);
    let call = AttentionCall::Float(Box::new(FloatAttentionCall {
        hw,
        device: device.clone(),
        inputs,
    }));
    let plan = select(
        AttentionOpStrategy::Heuristic(AttentionKernelHeuristic::Tile),
        QueryPositions::of(seq_q),
        KvKind::Float,
        &measured_declines,
    )
    .map_err(|why| format!("select declined: {why:?}"))?;
    let out = plan
        .launch(&call)
        .map_err(|why| format!("launch declined: {why}"))?;
    // The routines write `[b, q, h, dv]`, a token's heads adjacent; burn's
    // attention is `[b, h, q, dv]`, viewed without a copy
    // (`crates/burn-cubecl/src/kernel/attention/tile.rs:198-202` at the burn
    // pin).
    let mut meta = (*out.metadata).clone();
    meta.swap(1, 2);
    Ok(CubeTensor::new(client, out.handle, meta, device, dtype))
}

/// The measured choice `select`'s fourth argument stands for, called only for
/// a measuring choice and never under the Tile heuristic (VERIFIED —
/// `crates/cubek-attention/src/kernels/select/selector.rs:106` and
/// `select/strategy.rs:128-133` at the cubek pin). It is not a panic: the plan
/// it returns is built for the packed cache read, so a launch on a float call
/// declines with `OTHER_CACHE` (VERIFIED —
/// `crates/cubek-attention/src/kernels/plan/kernel.rs:22-24, 36-45` at the
/// cubek pin) and the call falls back instead of panicking if a later pin
/// ever measures under the Tile heuristic.
fn measured_declines(_queries: QueryPositions) -> AttentionPlan {
    Box::new(KernelLead::new(AttentionKernel::Unit, CacheRead::Packed))
}

/// Which keys `options` let a query see, mirrored from burn's tile path
/// (VERIFIED — `crates/burn-cubecl/src/kernel/attention/tile.rs:56-72` at the
/// burn pin): a sliding window is bottom-right aligned; otherwise the causal
/// edge sits where `causal_alignment` places it, `BottomRight` (the KV-cache
/// convention) placing the queries at the newest positions.
fn visibility(options: &AttentionModuleOptions) -> AttentionVisibility {
    match options.sliding_window {
        Some(window) => AttentionVisibility::Windowed {
            window: NonZeroUsize::new(window as usize)
                .expect("attention sliding_window must be at least one key"),
            queries: QueryPlacement::Last,
        },
        None => AttentionVisibility::new(
            options.is_causal,
            None,
            match options.causal_alignment {
                CausalAlignment::BottomRight => QueryPlacement::Last,
                CausalAlignment::TopLeft => QueryPlacement::First,
            },
        ),
    }
}
