//! The decoder's LayerNorm launched as one fused kernel, and the decline path
//! that runs burn's composed LayerNorm for a call the kernel does not serve.
//!
//! Every decoder LayerNorm call site dispatches here with the burn module as
//! the parameter holder. The kernel is written in CubeCL's language
//! (`#[cube(launch)]`, reached through `burn::cubecl`: burn re-exports
//! `cubecl::*`, VERIFIED — `crates/burn/src/lib.rs:299` at burn
//! `b4c723732f2819c5952df1a54b9f587b6a3e477a`) and compiled by CubeCL's
//! runtime: one cube a row, the composed path's two-pass arithmetic in F32 —
//! the mean over the last dimension, the centered variance, epsilon, square
//! root, divide, gamma, beta (VERIFIED — the composed default,
//! `crates/burn-backend/src/backend/ops/modules/base.rs:1168-1197` at the burn
//! pin) — reading F16 input, gamma and beta, widening inside itself, and
//! writing F16. The module's own `forward` widens the same dtypes around the
//! backend op (VERIFIED — `crates/burn-nn/src/modules/norm/layer.rs:99-119` at
//! the burn pin).
//!
//! The reduction grouping is the kernel's own, a different tree from the
//! composed reduction's: each unit strides the row with an F32 partial, the
//! partials sum across a plane's lanes, the plane totals meet in shared
//! memory, and every unit sums the plane slots — lanes, then planes, then the
//! cube. The composed path's means run as cubek tile reductions with a
//! hierarchical lane, plane, cube and optional split-cube grouping and
//! part-index-ordered partial merges (VERIFIED —
//! `crates/burn-cubecl/src/kernel/reduce/base.rs:637-640` at the burn pin and
//! `crates/cubek-reduce/src/kernels/select.rs:31-56` at cubek
//! `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`), so F32 rounding against the
//! composed path can differ. That difference is bounded by the numerics
//! oracles the change names — the teacher-forced and incremental logits
//! rules, the cache controls, the batched bound, the greedy transcript
//! identity — and is never required bitwise. The one-dispatch-per-row
//! precedent is cubek's RMSNorm cube scope: a cube owns a row, its planes
//! summing runs and meeting once in shared memory (VERIFIED —
//! `crates/cubek-rms-norm/src/kernels/mod.rs:1-24` at the cubek pin).
//!
//! What the kernel serves: rank-3 F16 rows, contiguous in the last dimension,
//! whose last dimension is the module's gamma dimension, with gamma and beta
//! rank-1 F16 of that extent on the cube backend. Another rank, another
//! dtype, a last dimension that is not contiguous or not the gamma dimension,
//! a missing beta, a tiled layout, or a backend that is not the cube backend
//! declines: the call runs the module's own `forward` for that call and steps
//! a process-wide count. A decline is data, never a panic.
//!
//! The launch is the engine-owned path the direct attention set: recover each
//! input with `Tensor::try_into_primitive::<CubeBackend>()` (VERIFIED —
//! `crates/burn-tensor/src/tensor/api/extension.rs:95` at the burn pin),
//! allocate the output with `TensorHandle::empty` on the tensor's client
//! (VERIFIED — `crates/cubecl-std/src/tensor/handle.rs:71` at cubecl
//! `1f933c32852973c052e2eac3ae08eb62235aa725`), call the generated launcher on
//! that client (VERIFIED — `crates/cubecl-macros/src/generate/launch.rs:81-91`
//! at the cubecl pin: it enqueues and returns `()`), rebuild with
//! `CubeTensor::new` (VERIFIED — `crates/burn-cubecl/src/tensor/base.rs:125`
//! at the burn pin) and return with `Tensor::from_primitive` (VERIFIED —
//! `crates/burn-tensor/src/tensor/api/extension.rs:116` at the burn pin). The
//! launch enqueues on the current stream without a barrier (VERIFIED —
//! `crates/cubecl-runtime/src/client.rs:1725-1727` at the cubecl pin); the
//! explicit sync is a separate call (`crates/burn-cubecl/src/backend.rs:139-147`
//! at the burn pin) and stays the greedy loop's one readback.

use std::sync::atomic::{AtomicU64, Ordering};

use burn::cubecl::ir::FloatKind;
use burn::cubecl::prelude::{CubeCount, CubeDim, ElemType};
use burn::cubecl::std::tensor::TensorHandle;
use burn::nn::{LayerNorm, LayerNormConfig};
use burn::tensor::{DType, Device, Tensor};
use burn_cubecl::tensor::CubeTensor;
use burn_cubecl::CubeBackend;

use fused::layernorm_kernel;

/// The LayerNorm path the harness summaries name beside the build: the
/// engine's fused kernel, burn's composed LayerNorm behind every decline.
pub const LAYERNORM_PATH: &str = "fused-layernorm";

/// The engine's LayerNorm epsilon: the architecture default the reference
/// implementation and burn's configuration type both apply
/// (`LayerNormConfig`'s `default = 1e-5`, VERIFIED —
/// `crates/burn-nn/src/modules/norm/layer.rs:25-27` at burn
/// `b4c723732f2819c5952df1a54b9f587b6a3e477a`); the model's configuration
/// file carries no such key. Every LayerNorm the fused kernel serves is built
/// through [`layer_norm`] with this constant, so the fused path and the
/// decline path compute with one epsilon by construction. The module's own
/// epsilon is a private field with no public accessor at the pinned revision
/// (`crates/burn-nn/src/modules/norm/layer.rs:46-53`) and is not read.
pub const LAYER_NORM_EPSILON: f64 = 1e-5;

/// The units a cube runs for one row: a multiple of the plane widths the
/// target backends run (32 and 64), so every plane reduces a full lane set.
const CUBE_UNITS: u32 = 256;

/// Build a decoder LayerNorm with the engine's epsilon, returning burn's
/// module unchanged, so the module tree and the checkpoint's state paths are
/// identical. The fused path and the decline path share one epsilon because
/// every module either serves was built here. The encoder's LayerNorms are
/// not served by the fused kernel in this change and stay as they are.
pub fn layer_norm(d_model: usize, device: &Device) -> LayerNorm {
    LayerNormConfig::new(d_model)
        .with_epsilon(LAYER_NORM_EPSILON)
        .init(device)
}

/// The process-wide count of calls the kernel declined and burn's composed
/// LayerNorm served instead.
static DECLINES: AtomicU64 = AtomicU64::new(0);

/// The process-wide decline count, read by the conformance and timing
/// summaries at summary time and differenced across a timed repetition.
pub fn decline_count() -> u64 {
    DECLINES.load(Ordering::Relaxed)
}

/// One LayerNorm call's launch attempt: the cubecl bridge in production, a
/// forcing closure in the decline tests. An `Err` is a decline: the call runs
/// the module's `forward` and the count steps.
pub type Attempt = dyn Fn(Tensor<3>, &LayerNorm) -> Result<Tensor<3>, String>;

/// LayerNorm with the engine's fused kernel: one launch where the call is
/// served, burn's composed LayerNorm for that call and a stepped count where
/// it declines.
pub fn layernorm(input: Tensor<3>, module: &LayerNorm) -> Tensor<3> {
    layernorm_with_attempt(input, module, &launch)
}

/// [`layernorm`] with the attempt injectable, so a test forces a decline by
/// construction (an attempt returning `Err`, or a tensor on the host `flex`
/// backend) and asserts the composed output and the count's step.
pub fn layernorm_with_attempt(
    input: Tensor<3>,
    module: &LayerNorm,
    attempt: &Attempt,
) -> Tensor<3> {
    // The attempt's reason is deliberately not recorded: a decline is
    // counted, not explained — as the attention path's decline is.
    match attempt(input.clone(), module).ok() {
        Some(out) => out,
        None => {
            DECLINES.fetch_add(1, Ordering::Relaxed);
            module.forward(input)
        }
    }
}

/// The production attempt: the served-checks, the downcast, the launch. Every
/// refusal is an `Err` and so a decline; nothing on this path panics.
fn launch(input: Tensor<3>, module: &LayerNorm) -> Result<Tensor<3>, String> {
    let gamma = module.gamma.val();
    let Some(beta) = module.beta.as_ref().map(|beta| beta.val()) else {
        return Err("the module carries no beta".to_owned());
    };
    // The extent is the module's gamma dimension, read as the composed
    // forward reads it (`crates/burn-nn/src/modules/norm/layer.rs:101` at the
    // burn pin); an input whose last dimension disagrees declines to the
    // composed path, which validates the same shape.
    let [extent] = gamma.dims();
    let [_, _, input_extent] = input.dims();
    if input_extent != extent {
        return Err(format!(
            "the input's last dimension {input_extent} is not the gamma dimension {extent}"
        ));
    }
    if input.dtype() != DType::F16 || gamma.dtype() != DType::F16 || beta.dtype() != DType::F16 {
        return Err("the kernel serves F16 input, gamma and beta".to_owned());
    }
    let input = input
        .try_into_primitive::<CubeBackend>()
        .map_err(|error| format!("the input is not a cubecl tensor: {error:?}"))?;
    let gamma = gamma
        .try_into_primitive::<CubeBackend>()
        .map_err(|error| format!("the gamma is not a cubecl tensor: {error:?}"))?;
    let beta = beta
        .try_into_primitive::<CubeBackend>()
        .map_err(|error| format!("the beta is not a cubecl tensor: {error:?}"))?;
    // Rows are addressed through the outer strides and the last dimension is
    // walked directly, so the last dimension must be contiguous and the
    // layout untiled; gamma and beta are walked the same way.
    if input.meta.is_tiled()
        || gamma.meta.is_tiled()
        || beta.meta.is_tiled()
        || input.meta.strides()[2] != 1
        || gamma.meta.strides()[0] != 1
        || beta.meta.strides()[0] != 1
    {
        return Err("the kernel serves untiled rows contiguous in the last dimension".to_owned());
    }

    let client = input.client.clone();
    let device = input.device.clone();
    let [batch, rows, extent] = input.meta.shape().dims::<3>();
    let storage = ElemType::Float(FloatKind::F16);
    let output = TensorHandle::empty(&client, input.meta.shape().clone(), storage);
    let output = CubeTensor::new(
        client.clone(),
        output.handle,
        *output.metadata,
        device,
        DType::F16,
    );
    let batch = u32::try_from(batch).map_err(|_| format!("the batch {batch} exceeds u32"))?;
    let rows = u32::try_from(rows).map_err(|_| format!("the row count {rows} exceeds u32"))?;
    let extent = u32::try_from(extent).map_err(|_| format!("the extent {extent} exceeds u32"))?;
    layernorm_kernel::launch(
        &client,
        CubeCount::Static(batch, rows, 1),
        CubeDim::new_1d(CUBE_UNITS),
        input.into_tensor_arg(),
        gamma.into_tensor_arg(),
        beta.into_tensor_arg(),
        output.clone().into_tensor_arg(),
        extent,
        // The epsilon rides as its F32 bits: a comptime float is not hashable
        // for the kernel identity at the cubecl pin, and the bits reconstruct
        // exactly inside the kernel.
        (LAYER_NORM_EPSILON as f32).to_bits(),
        storage,
    );
    Ok(Tensor::from_primitive::<CubeBackend>(output))
}

/// The fused kernel and its cube-scope reduction, in CubeCL's language. The
/// glob prelude import is the macro's requirement: the generated expansion
/// names the frontend's traits unqualified, and the `cubecl` alias roots the
/// absolute paths the macro emits.
mod fused {
    use burn::cubecl;
    use burn::cubecl::prelude::*;

    use super::CUBE_UNITS;

    /// The cube's sum of every unit's partial: each plane's lanes sum across
    /// the plane, the plane totals meet in shared memory, and every unit sums
    /// the slots — lanes, then planes, then the cube. One slot a unit is the
    /// bound: the plane count is a runtime fact of the launch, never more
    /// than the cube has units.
    #[cube]
    fn cube_sum(partial: f32) -> f32 {
        let plane_total = plane_sum(partial);
        let mut slots = Shared::<[f32]>::new_slice(CUBE_UNITS as usize);
        if UNIT_POS_PLANE == 0 {
            slots[PLANE_POS as usize] = plane_total;
        }
        sync_cube();
        let planes = (CUBE_DIM / PLANE_DIM) as usize;
        let mut total = 0.0f32;
        let mut plane = 0usize;
        while plane < planes {
            total += slots[plane];
            plane += 1;
        }
        sync_cube();
        total
    }

    /// One cube a row: the composed path's two-pass arithmetic in F32 from
    /// F16 input, gamma and beta, written F16. The row is read through the
    /// tensor's own outer strides; the last dimension, contiguous by the
    /// served-check, is walked directly. The epsilon arrives as its F32 bits
    /// and is reinterpreted, never converted.
    #[cube(launch)]
    pub(super) fn layernorm_kernel<F: Float>(
        input: &Tensor<F>,
        gamma: &Tensor<F>,
        beta: &Tensor<F>,
        output: &mut Tensor<F>,
        #[comptime] extent: u32,
        #[comptime] epsilon_bits: u32,
        #[define(F)] _dtype: ElemType,
    ) {
        let batch = CUBE_POS_X as usize;
        let row = CUBE_POS_Y as usize;
        let in_batch = input.stride(0);
        let in_row = input.stride(1);
        let out_batch = output.stride(0);
        let out_row = output.stride(1);
        let unit = UNIT_POS_X as usize;
        let cube_dim = CUBE_DIM_X as usize;
        let extent = extent as usize;
        let epsilon = f32::reinterpret(epsilon_bits);

        // Pass one: the row's F32 sum.
        let mut partial = 0.0f32;
        let mut index = unit;
        while index < extent {
            partial += f32::cast_from(input[batch * in_batch + row * in_row + index]);
            index += cube_dim;
        }
        let mean = cube_sum(partial) / f32::cast_from(extent);

        // Pass two: the centered square sum, the same grouping.
        let mut partial = 0.0f32;
        let mut index = unit;
        while index < extent {
            let centered = f32::cast_from(input[batch * in_batch + row * in_row + index]) - mean;
            partial += centered * centered;
            index += cube_dim;
        }
        let denominator = (cube_sum(partial) / f32::cast_from(extent) + epsilon).sqrt();

        // The pointwise tail in the composed path's order: divide, gamma,
        // beta.
        let mut index = unit;
        while index < extent {
            let centered = f32::cast_from(input[batch * in_batch + row * in_row + index]) - mean;
            let normalized = centered / denominator * f32::cast_from(gamma[index]);
            output[batch * out_batch + row * out_row + index] =
                F::cast_from(normalized + f32::cast_from(beta[index]));
            index += cube_dim;
        }
    }
}
