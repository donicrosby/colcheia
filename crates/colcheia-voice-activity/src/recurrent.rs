//! The crate's own recurrent step: burn's LSTM arithmetic over the module's
//! public gates with buffers that never take the device's default float dtype.
//!
//! `Lstm::forward` allocates its initial state and its per-step output buffer
//! with no explicit dtype (burn-nn at
//! `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
//! `crates/burn-nn/src/modules/rnn/lstm/lstm_module.rs:234-237`, and
//! `crates/burn-nn/src/modules/rnn/lstm/lstm_state.rs:38-47`), so both take
//! the device's default float dtype. The detector computes in F32 on any
//! device; this step therefore mirrors `forward_iter` operation for operation
//! over the public gate controllers, with exactly two differences: the initial
//! state, when none is passed, is built from F32 data, and the per-step
//! outputs are collected and joined instead of written into burn's buffer.
//!
//! With F32 tensors and the detector's activations, one fused kernel computes
//! a step instead: one thread owns one hidden unit end to end (all four gates'
//! input and hidden products, biases, activations, the cell update and the
//! hidden update), so no cross-thread synchronization is needed and no
//! per-step slice or join launches. The path is backend-agnostic by
//! construction — its `#[cube]` kernel is compiled for every CubeCL runtime —
//! so it runs on every CubeCL device; the runtimes it has been measured on
//! (HIP, by the parity proof; CUDA, Metal and wgpu not measured) are a
//! measurement record, not a gate. A configuration outside the kernel's F32,
//! four-gate, sigmoid/tanh form keeps the portable per-step expression.

use burn::nn::{Lstm, LstmState};
use burn::tensor::{DType, Tensor, TensorData};

pub use crate::error::RecurrentError;

#[cfg(any(feature = "accel", test))]
#[derive(Debug)]
enum Decline {
    NotAccelerator,
    UnsupportedDType,
    UnsupportedShape,
    MissingBias,
    UnsupportedActivation,
}

#[cfg(any(feature = "accel", test))]
#[derive(Debug)]
enum FusedFailure {
    #[cfg_attr(test, allow(dead_code))]
    Declined(Decline),
    DeviceMismatch,
    StepAllocation,
}

#[cfg(any(feature = "accel", test))]
impl From<Decline> for FusedFailure {
    fn from(decline: Decline) -> Self {
        Self::Declined(decline)
    }
}

#[cfg(any(feature = "accel", test))]
fn fused_or_portable<T>(
    fused_result: Result<T, FusedStepFailure>,
    portable: impl FnOnce() -> Result<T, RecurrentError>,
) -> Result<T, RecurrentError> {
    match fused_result {
        Ok(output) => Ok(output),
        Err(FusedStepFailure::StepAllocation) => Err(RecurrentError::StepAllocation),
        Err(FusedStepFailure::DeviceMismatch) => Err(RecurrentError::DeviceMismatch),
        Err(FusedStepFailure::BeforeLaunch) => portable(),
    }
}

#[cfg(any(feature = "accel", test))]
#[derive(Debug)]
enum FusedStepFailure {
    BeforeLaunch,
    DeviceMismatch,
    StepAllocation,
}

/// Run one step of the module over `[sequence, batch, input]`, returning
/// `[sequence, batch, hidden]` and the final state.
///
/// The step computes the network's own configuration: `batch_first` false, no
/// cell clip, no input-forget coupling and no reversal. Any other
/// configuration is refused by name rather than computed differently.
///
/// # Errors
///
/// Returns [`RecurrentError::BatchFirst`] when `batch_first` is true,
/// [`RecurrentError::CellClip`] when a cell clip is configured,
/// [`RecurrentError::CoupledInputForget`] when input and forget gates are
/// coupled, [`RecurrentError::Reversed`] when sequence reversal is enabled,
/// or [`RecurrentError::MissingForgetGate`] when an uncoupled LSTM has no
/// forget gate. The fused path also returns [`RecurrentError::StepAllocation`]
/// when it fails to allocate a buffer after launching its first step, and
/// [`RecurrentError::DeviceMismatch`] when its input, state and weights are
/// not all on one device.
#[cfg(feature = "accel")]
pub(crate) fn forward(
    lstm: &Lstm,
    input: Tensor<3>,
    state: Option<LstmState<2>>,
) -> Result<(Tensor<3>, LstmState<2>), RecurrentError> {
    check_supported(lstm)?;
    let fused = fused::forward(lstm, &input, state.as_ref()).map_err(|failure| match failure {
        FusedFailure::StepAllocation => FusedStepFailure::StepAllocation,
        FusedFailure::DeviceMismatch => FusedStepFailure::DeviceMismatch,
        FusedFailure::Declined(decline) => {
            let _ = decline;
            FusedStepFailure::BeforeLaunch
        }
    });
    fused_or_portable(fused, || forward_per_step(lstm, input, state))
}

#[cfg(not(feature = "accel"))]
pub(crate) fn forward(
    lstm: &Lstm,
    input: Tensor<3>,
    state: Option<LstmState<2>>,
) -> Result<(Tensor<3>, LstmState<2>), RecurrentError> {
    check_supported(lstm)?;
    forward_per_step(lstm, input, state)
}

fn check_supported(lstm: &Lstm) -> Result<(), RecurrentError> {
    if lstm.batch_first {
        return Err(RecurrentError::BatchFirst);
    }
    if lstm.clip.is_some() {
        return Err(RecurrentError::CellClip);
    }
    if lstm.input_forget {
        return Err(RecurrentError::CoupledInputForget);
    }
    if lstm.reverse {
        return Err(RecurrentError::Reversed);
    }
    Ok(())
}

fn forward_per_step(
    lstm: &Lstm,
    input: Tensor<3>,
    state: Option<LstmState<2>>,
) -> Result<(Tensor<3>, LstmState<2>), RecurrentError> {
    let [sequence, batch_size, _] = input.dims();
    let device = input.device();

    let (mut cell_state, mut hidden_state) = match state {
        Some(state) => state.unpack(),
        None => {
            let zeros = Tensor::<2>::from_data(
                TensorData::zeros::<f32, _>([batch_size, lstm.d_hidden]),
                (&device, DType::F32),
            );
            (zeros.clone(), zeros)
        }
    };

    let forget_gate = lstm
        .forget_gate
        .as_ref()
        .ok_or(RecurrentError::MissingForgetGate)?;
    let mut outputs = Vec::with_capacity(sequence);
    for input_t in input.iter_dim(0) {
        let input_t = input_t.squeeze_dim::<2>(0);

        let biased_input_gate = lstm
            .input_gate
            .gate_product(input_t.clone(), hidden_state.clone());
        let input_values = lstm.gate_activation.forward(biased_input_gate);

        let biased_forget_gate = forget_gate.gate_product(input_t.clone(), hidden_state.clone());
        let forget_values = lstm.gate_activation.forward(biased_forget_gate);

        let biased_output_gate = lstm
            .output_gate
            .gate_product(input_t.clone(), hidden_state.clone());
        let output_values = lstm.gate_activation.forward(biased_output_gate);

        let biased_cell_gate = lstm.cell_gate.gate_product(input_t, hidden_state.clone());
        let candidate_cell_values = lstm.cell_activation.forward(biased_cell_gate);

        cell_state = forget_values * cell_state + input_values * candidate_cell_values;
        hidden_state = output_values * lstm.hidden_activation.forward(cell_state.clone());
        outputs.push(hidden_state.clone().unsqueeze_dim::<3>(1));
    }

    let output = if outputs.is_empty() {
        Tensor::empty([0, batch_size, lstm.d_hidden], (&device, DType::F32))
    } else {
        Tensor::cat(outputs, 1).swap_dims(0, 1)
    };

    Ok((output, LstmState::new(cell_state, hidden_state)))
}

/// The fused step, compiled for the runtime supplied by the consumer.
///
/// VERIFIED (burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
/// `crates/burn-backend/src/backend/ops/modules/base.rs:258-282` and
/// `crates/burn-nn/src/modules/rnn/lstm/lstm_module.rs:244-287`): a gate's
/// pre-activation is `input @ weight + input_bias + hidden @ weight + hidden_bias`
/// with each weight stored `[d_input, d_output]`; the gate activations are
/// sigmoid, tanh and tanh; `cell = forget * cell + input * candidate` and
/// `hidden = output * tanh(cell)`. Output unit `unit` therefore reads
/// `weight[k * weight.stride(0) + unit * weight.stride(1)]` for input
/// feature `k`.
///
/// VERIFIED (burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
/// `crates/burn-cubecl/src/kernel/unary_float.rs:212-227`): F32 sigmoid is
/// `1.0 / (1.0 + exp(-x))` and tanh lowers through `TanhOp`.
///
/// VERIFIED (cubecl `1f933c32852973c052e2eac3ae08eb62235aa725`,
/// `crates/cubecl-core/src/frontend/container/tensor/base.rs:120-160`):
/// `Tensor` indexing reads the flat buffer and `stride` reads the tensor's
/// strides, so weights are read in place in whatever layout they are stored.
#[cfg(any(feature = "accel", test))]
mod fused {
    // The `#[cube]` expansion names frontend traits unqualified and roots
    // absolute paths at `cubecl`.
    use burn::module::Param;
    use burn::nn::activation::Activation;
    use burn::nn::{GateController, Lstm, LstmState};
    use burn::tensor::{DType, Device, Tensor as BurnTensor};
    use burn_cubecl::cubecl;
    use burn_cubecl::cubecl::calculate_cube_count_elemwise;
    use burn_cubecl::cubecl::prelude::*;
    use burn_cubecl::tensor::CubeTensor;
    use burn_cubecl::CubeBackend;

    use super::{Decline, FusedFailure};

    #[cube]
    fn sigmoid_f32(value: f32) -> f32 {
        1.0f32 / (1.0f32 + (-value).exp())
    }

    #[cube]
    fn gate_pre_activation(
        input: &Tensor<f32>,
        hidden_prev: &Tensor<f32>,
        input_weight: &Tensor<f32>,
        input_bias: &Tensor<f32>,
        hidden_weight: &Tensor<f32>,
        hidden_bias: &Tensor<f32>,
        input_offset: usize,
        hidden_offset: usize,
        unit: usize,
        input_size: usize,
        hidden_size: usize,
    ) -> f32 {
        let mut sum =
            input_bias[unit * input_bias.stride(0)] + hidden_bias[unit * hidden_bias.stride(0)];
        let input_stride = input.stride(2);
        let weight_col = unit * input_weight.stride(1);
        let weight_stride = input_weight.stride(0);
        for k in 0..input_size {
            sum += input[input_offset + k * input_stride]
                * input_weight[weight_col + k * weight_stride];
        }
        let hidden_stride = hidden_prev.stride(1);
        let hidden_weight_col = unit * hidden_weight.stride(1);
        let hidden_weight_stride = hidden_weight.stride(0);
        for k in 0..hidden_size {
            sum += hidden_prev[hidden_offset + k * hidden_stride]
                * hidden_weight[hidden_weight_col + k * hidden_weight_stride];
        }
        sum
    }

    /// One thread per `(batch, hidden unit)`; the whole step runs in registers.
    #[cube(launch)]
    fn lstm_step_f32(
        input: &Tensor<f32>,
        hidden_prev: &Tensor<f32>,
        cell_prev: &Tensor<f32>,
        input_weight_i: &Tensor<f32>,
        input_bias_i: &Tensor<f32>,
        hidden_weight_i: &Tensor<f32>,
        hidden_bias_i: &Tensor<f32>,
        input_weight_f: &Tensor<f32>,
        input_bias_f: &Tensor<f32>,
        hidden_weight_f: &Tensor<f32>,
        hidden_bias_f: &Tensor<f32>,
        input_weight_c: &Tensor<f32>,
        input_bias_c: &Tensor<f32>,
        hidden_weight_c: &Tensor<f32>,
        hidden_bias_c: &Tensor<f32>,
        input_weight_o: &Tensor<f32>,
        input_bias_o: &Tensor<f32>,
        hidden_weight_o: &Tensor<f32>,
        hidden_bias_o: &Tensor<f32>,
        output: &mut Tensor<f32>,
        hidden_next: &mut Tensor<f32>,
        cell_next: &mut Tensor<f32>,
        step: usize,
        batch_size: usize,
        hidden_size: usize,
        input_size: usize,
    ) {
        let pos = ABSOLUTE_POS;
        if pos >= batch_size * hidden_size {
            terminate!();
        }
        let batch = pos / hidden_size;
        let unit = pos % hidden_size;
        let input_offset = step * input.stride(0) + batch * input.stride(1);
        let hidden_offset = batch * hidden_prev.stride(0);

        let input_gate = gate_pre_activation(
            input,
            hidden_prev,
            input_weight_i,
            input_bias_i,
            hidden_weight_i,
            hidden_bias_i,
            input_offset,
            hidden_offset,
            unit,
            input_size,
            hidden_size,
        );
        let forget_gate = gate_pre_activation(
            input,
            hidden_prev,
            input_weight_f,
            input_bias_f,
            hidden_weight_f,
            hidden_bias_f,
            input_offset,
            hidden_offset,
            unit,
            input_size,
            hidden_size,
        );
        let cell_gate = gate_pre_activation(
            input,
            hidden_prev,
            input_weight_c,
            input_bias_c,
            hidden_weight_c,
            hidden_bias_c,
            input_offset,
            hidden_offset,
            unit,
            input_size,
            hidden_size,
        );
        let output_gate = gate_pre_activation(
            input,
            hidden_prev,
            input_weight_o,
            input_bias_o,
            hidden_weight_o,
            hidden_bias_o,
            input_offset,
            hidden_offset,
            unit,
            input_size,
            hidden_size,
        );

        let input_value = sigmoid_f32(input_gate);
        let forget_value = sigmoid_f32(forget_gate);
        let candidate = cell_gate.tanh();
        let output_value = sigmoid_f32(output_gate);

        let state_index = batch * cell_prev.stride(0) + unit * cell_prev.stride(1);
        let next_cell = forget_value * cell_prev[state_index] + input_value * candidate;
        let next_hidden = output_value * next_cell.tanh();

        let cell_next_index = batch * cell_next.stride(0) + unit * cell_next.stride(1);
        let hidden_next_index = batch * hidden_next.stride(0) + unit * hidden_next.stride(1);
        let output_index =
            step * output.stride(0) + batch * output.stride(1) + unit * output.stride(2);
        cell_next[cell_next_index] = next_cell;
        hidden_next[hidden_next_index] = next_hidden;
        output[output_index] = next_hidden;
    }

    fn matrix(param: &Param<BurnTensor<2>>, device: &Device) -> Result<CubeTensor, FusedFailure> {
        let tensor = param.val();
        if tensor.dtype() != DType::F32 {
            return Err(FusedFailure::Declined(Decline::UnsupportedDType));
        }
        if &tensor.device() != device {
            return Err(FusedFailure::DeviceMismatch);
        }
        tensor
            .try_into_primitive::<CubeBackend>()
            .map_err(|_| FusedFailure::Declined(Decline::NotAccelerator))
    }

    fn bias(
        param: &Option<Param<BurnTensor<1>>>,
        device: &Device,
    ) -> Result<CubeTensor, FusedFailure> {
        let param = param.as_ref().ok_or(Decline::MissingBias)?;
        let tensor = param.val();
        if tensor.dtype() != DType::F32 {
            return Err(FusedFailure::Declined(Decline::UnsupportedDType));
        }
        if &tensor.device() != device {
            return Err(FusedFailure::DeviceMismatch);
        }
        tensor
            .try_into_primitive::<CubeBackend>()
            .map_err(|_| FusedFailure::Declined(Decline::NotAccelerator))
    }

    fn gate(gate: &GateController, device: &Device) -> Result<[CubeTensor; 4], FusedFailure> {
        Ok([
            matrix(&gate.input_transform.weight, device)?,
            bias(&gate.input_transform.bias, device)?,
            matrix(&gate.hidden_transform.weight, device)?,
            bias(&gate.hidden_transform.bias, device)?,
        ])
    }

    /// Run one step of `lstm` in one kernel launch: a configuration this path
    /// does not implement is declined to the portable per-step expression, and
    /// tensors on more than one device are an error. Nothing is copied or
    /// launched on the decline path.
    pub(super) fn forward(
        lstm: &Lstm,
        input: &BurnTensor<3>,
        state: Option<&LstmState<2>>,
    ) -> Result<(BurnTensor<3>, LstmState<2>), FusedFailure> {
        if !matches!(&lstm.gate_activation, Activation::Sigmoid(_))
            || !matches!(&lstm.cell_activation, Activation::Tanh(_))
            || !matches!(&lstm.hidden_activation, Activation::Tanh(_))
        {
            return Err(FusedFailure::Declined(Decline::UnsupportedActivation));
        }
        let [steps, batch_size, input_size] = input.dims();
        if steps == 0 || batch_size == 0 {
            return Err(FusedFailure::Declined(Decline::UnsupportedShape));
        }
        if input.dtype() != DType::F32 {
            return Err(FusedFailure::Declined(Decline::UnsupportedDType));
        }
        let device = input.device();
        let input_prim = input
            .clone()
            .try_into_primitive::<CubeBackend>()
            .map_err(|_| Decline::NotAccelerator)?;

        let hidden_size = lstm.d_hidden;
        let (mut hidden_prev, mut cell_prev) = match state {
            Some(state) => {
                if state.hidden.dtype() != DType::F32 || state.cell.dtype() != DType::F32 {
                    return Err(FusedFailure::Declined(Decline::UnsupportedDType));
                }
                if state.hidden.device() != device || state.cell.device() != device {
                    return Err(FusedFailure::DeviceMismatch);
                }
                let [state_batch, state_hidden] = state.hidden.dims();
                let [cell_batch, cell_hidden] = state.cell.dims();
                if state_batch != batch_size
                    || cell_batch != batch_size
                    || state_hidden != hidden_size
                    || cell_hidden != hidden_size
                {
                    return Err(FusedFailure::Declined(Decline::UnsupportedShape));
                }
                let hidden = state
                    .hidden
                    .clone()
                    .try_into_primitive::<CubeBackend>()
                    .map_err(|_| Decline::NotAccelerator)?;
                let cell = state
                    .cell
                    .clone()
                    .try_into_primitive::<CubeBackend>()
                    .map_err(|_| Decline::NotAccelerator)?;
                (hidden, cell)
            }
            None => {
                let hidden =
                    BurnTensor::<2>::zeros([batch_size, hidden_size], (&device, DType::F32))
                        .try_into_primitive::<CubeBackend>()
                        .map_err(|_| Decline::NotAccelerator)?;
                let cell = BurnTensor::<2>::zeros([batch_size, hidden_size], (&device, DType::F32))
                    .try_into_primitive::<CubeBackend>()
                    .map_err(|_| Decline::NotAccelerator)?;
                (hidden, cell)
            }
        };
        let mut hidden_next =
            BurnTensor::<2>::empty([batch_size, hidden_size], (&device, DType::F32))
                .try_into_primitive::<CubeBackend>()
                .map_err(|_| Decline::NotAccelerator)?;
        let mut cell_next =
            BurnTensor::<2>::empty([batch_size, hidden_size], (&device, DType::F32))
                .try_into_primitive::<CubeBackend>()
                .map_err(|_| Decline::NotAccelerator)?;
        let output_prim =
            BurnTensor::<3>::empty([steps, batch_size, hidden_size], (&device, DType::F32))
                .try_into_primitive::<CubeBackend>()
                .map_err(|_| Decline::NotAccelerator)?;

        let forget_gate = lstm
            .forget_gate
            .as_ref()
            .ok_or(FusedFailure::Declined(Decline::UnsupportedActivation))?;
        let [input_weight_i, input_bias_i, hidden_weight_i, hidden_bias_i] =
            gate(&lstm.input_gate, &device)?;
        let [input_weight_f, input_bias_f, hidden_weight_f, hidden_bias_f] =
            gate(forget_gate, &device)?;
        let [input_weight_c, input_bias_c, hidden_weight_c, hidden_bias_c] =
            gate(&lstm.cell_gate, &device)?;
        let [input_weight_o, input_bias_o, hidden_weight_o, hidden_bias_o] =
            gate(&lstm.output_gate, &device)?;

        let client = input_prim.client.clone();
        let cube_dim = CubeDim::new(&client, batch_size * hidden_size);
        let cube_count = calculate_cube_count_elemwise(&client, batch_size * hidden_size, cube_dim);

        for step in 0..steps {
            if step == 1 {
                // Step zero reads the caller's state. Use owned output buffers
                // from here so later swaps never write into that state.
                hidden_next =
                    BurnTensor::<2>::empty([batch_size, hidden_size], (&device, DType::F32))
                        .try_into_primitive::<CubeBackend>()
                        .map_err(|_| FusedFailure::StepAllocation)?;
                cell_next =
                    BurnTensor::<2>::empty([batch_size, hidden_size], (&device, DType::F32))
                        .try_into_primitive::<CubeBackend>()
                        .map_err(|_| FusedFailure::StepAllocation)?;
            }
            lstm_step_f32::launch(
                &client,
                cube_count.clone(),
                cube_dim,
                input_prim.clone().into_tensor_arg(),
                hidden_prev.clone().into_tensor_arg(),
                cell_prev.clone().into_tensor_arg(),
                input_weight_i.clone().into_tensor_arg(),
                input_bias_i.clone().into_tensor_arg(),
                hidden_weight_i.clone().into_tensor_arg(),
                hidden_bias_i.clone().into_tensor_arg(),
                input_weight_f.clone().into_tensor_arg(),
                input_bias_f.clone().into_tensor_arg(),
                hidden_weight_f.clone().into_tensor_arg(),
                hidden_bias_f.clone().into_tensor_arg(),
                input_weight_c.clone().into_tensor_arg(),
                input_bias_c.clone().into_tensor_arg(),
                hidden_weight_c.clone().into_tensor_arg(),
                hidden_bias_c.clone().into_tensor_arg(),
                input_weight_o.clone().into_tensor_arg(),
                input_bias_o.clone().into_tensor_arg(),
                hidden_weight_o.clone().into_tensor_arg(),
                hidden_bias_o.clone().into_tensor_arg(),
                output_prim.clone().into_tensor_arg(),
                hidden_next.clone().into_tensor_arg(),
                cell_next.clone().into_tensor_arg(),
                step,
                batch_size,
                hidden_size,
                input_size,
            );
            core::mem::swap(&mut hidden_prev, &mut hidden_next);
            core::mem::swap(&mut cell_prev, &mut cell_next);
        }

        let output = BurnTensor::from_primitive::<CubeBackend>(output_prim);
        let hidden = BurnTensor::from_primitive::<CubeBackend>(hidden_prev);
        let cell = BurnTensor::from_primitive::<CubeBackend>(cell_prev);
        Ok((output, LstmState::new(cell, hidden)))
    }
}

#[cfg(test)]
mod tests {
    //! The parity test selects its runtime through `COLCHEIA_BACKEND`.

    use super::forward;
    use super::{fused_or_portable, FusedStepFailure};
    use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
    use burn::nn::Initializer;
    use burn::nn::LstmConfig;
    use burn::tensor::{DType, Device, Tensor, TensorData};
    use colcheia_test_backends::{report, Backend};
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn constructed_values(count: usize, seed: u32) -> Vec<f32> {
        (0..count)
            .map(|index| {
                let value = (index as u32)
                    .wrapping_mul(37)
                    .wrapping_add(seed.wrapping_mul(101))
                    % 1009;
                value as f32 / 1009.0 - 0.5
            })
            .collect()
    }

    fn constructed_input(
        sequence: usize,
        batch: usize,
        width: usize,
        seed: u32,
        device: &Device,
    ) -> Tensor<3> {
        Tensor::<3>::from_data(
            TensorData::new(
                constructed_values(sequence * batch * width, seed),
                [sequence, batch, width],
            ),
            (device, DType::F32),
        )
    }

    fn bits(tensor: Tensor<2>) -> Vec<u32> {
        tensor
            .into_data()
            .try_to_vec::<f32>()
            .expect("an F32 state")
            .iter()
            .map(|value| value.to_bits())
            .collect()
    }

    fn bits_3(tensor: Tensor<3>) -> Vec<u32> {
        tensor
            .into_data()
            .try_to_vec::<f32>()
            .expect("an F32 output")
            .iter()
            .map(|value| value.to_bits())
            .collect()
    }

    #[test]
    fn the_recurrence_is_burn_s_step_bit_for_bit() {
        let device = Device::flex();
        let lstm = LstmConfig::new(8, 12, true)
            .with_batch_first(false)
            .with_initializer(Initializer::Normal {
                mean: 0.0,
                std: 0.2,
            })
            .init(&device);

        let first_input = constructed_input(7, 2, 8, 17, &device);
        let (output, state) =
            forward(&lstm, first_input.clone(), None).expect("the recurrent step succeeds");
        let (burn_output, burn_state) = lstm.forward(first_input, None);

        assert_eq!(output.dims(), burn_output.dims());
        assert_eq!(
            bits_3(output),
            bits_3(burn_output),
            "the first call's output"
        );
        assert_eq!(
            bits(state.cell.clone()),
            bits(burn_state.cell.clone()),
            "the first call's cell state"
        );
        assert_eq!(
            bits(state.hidden.clone()),
            bits(burn_state.hidden.clone()),
            "the first call's hidden state"
        );

        let second_input = constructed_input(7, 2, 8, 29, &device);
        let (second_output, second_state) =
            forward(&lstm, second_input.clone(), Some(state)).expect("the recurrent step succeeds");
        let (burn_second_output, burn_second_state) = lstm.forward(second_input, Some(burn_state));

        assert_eq!(second_output.dims(), burn_second_output.dims());
        assert_eq!(
            bits_3(second_output),
            bits_3(burn_second_output),
            "the second call's output"
        );
        assert_eq!(
            bits(second_state.cell.clone()),
            bits(burn_second_state.cell),
            "the second call's cell state"
        );
        assert_eq!(
            bits(second_state.hidden),
            bits(burn_second_state.hidden),
            "the second call's hidden state"
        );
    }

    const PARITY_BOUND: f64 = 1e-5;

    /// The detector's LSTM parameters, keyed by the gate path beneath `lstm.`.
    #[derive(Default)]
    struct LstmParameters {
        path: Vec<String>,
        values: BTreeMap<String, (Vec<usize>, TensorData)>,
    }

    impl ModuleVisitor for LstmParameters {
        fn enter_module(&mut self, name: &str, container_type: &str) {
            if !container_type.starts_with("Enum:") {
                self.path.push(name.to_owned());
            }
        }

        fn exit_module(&mut self, _name: &str, container_type: &str) {
            if !container_type.starts_with("Enum:") {
                self.path.pop();
            }
        }

        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if self.path.first().map(String::as_str) != Some("lstm") {
                return;
            }
            let key = self.path[1..].join(".");
            let value = param.val();
            let shape = value.dims().to_vec();
            self.values.insert(key, (shape, value.to_data()));
        }
    }

    struct LstmParameterLoader {
        path: Vec<String>,
        values: BTreeMap<String, (Vec<usize>, TensorData)>,
        device: Device,
    }

    impl ModuleMapper for LstmParameterLoader {
        fn enter_module(&mut self, name: &str, container_type: &str) {
            if !container_type.starts_with("Enum:") {
                self.path.push(name.to_owned());
            }
        }

        fn exit_module(&mut self, _name: &str, container_type: &str) {
            if !container_type.starts_with("Enum:") {
                self.path.pop();
            }
        }

        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let key = self.path.join(".");
            let Some((shape, data)) = self.values.remove(&key) else {
                return param;
            };
            assert_eq!(param.dims().as_slice(), shape.as_slice(), "{key} shape");
            param.map(|_| Tensor::from_data(data, (&self.device, DType::F32)))
        }
    }

    /// Load the detector from a weights file and lift its LSTM out through the
    /// module's parameter visitor so the test runs the file's real gate weights.
    fn loaded_lstm(
        path: &std::path::Path,
        device: &Device,
        file: crate::WeightsFile,
    ) -> burn::nn::Lstm {
        let config = crate::DetectorConfig::for_file(file);
        let (network, _) = crate::loader::load_network(path, device, &config)
            .unwrap_or_else(|error| panic!("load {}: {error}", path.display()));
        let mut parameters = LstmParameters::default();
        network.visit(&mut parameters);
        assert_eq!(
            parameters.values.len(),
            16,
            "the detector's LSTM holds four gates times two transforms times weight and bias"
        );

        let mut loader = LstmParameterLoader {
            path: Vec::new(),
            values: parameters.values,
            device: device.clone(),
        };
        let lstm = LstmConfig::new(128, 128, true)
            .with_batch_first(false)
            .init(device)
            .map(&mut loader);
        assert!(
            loader.values.is_empty(),
            "every LSTM parameter was replaced from the weights file"
        );
        lstm
    }

    #[test]
    fn unsupported_lstm_flags_are_typed_errors() {
        let backend = report("unsupported_lstm_flags_are_typed_errors");
        let device = backend.device();
        let mut lstm = LstmConfig::new(8, 12, true)
            .with_batch_first(false)
            .init(&device);
        let input = || constructed_input(1, 1, 8, 3, &device);

        lstm.batch_first = true;
        assert_eq!(
            forward(&lstm, input(), None).err(),
            Some(super::RecurrentError::BatchFirst)
        );

        lstm.batch_first = false;
        lstm.clip = Some(1.0);
        assert_eq!(
            forward(&lstm, input(), None).err(),
            Some(super::RecurrentError::CellClip)
        );

        lstm.clip = None;
        lstm.input_forget = true;
        assert_eq!(
            forward(&lstm, input(), None).err(),
            Some(super::RecurrentError::CoupledInputForget)
        );

        lstm.input_forget = false;
        lstm.reverse = true;
        assert_eq!(
            forward(&lstm, input(), None).err(),
            Some(super::RecurrentError::Reversed)
        );
    }

    #[test]
    fn forget_gate_layout_is_a_typed_error() {
        let backend = report("forget_gate_layout_is_a_typed_error");
        let device = backend.device();
        let mut lstm = LstmConfig::new(8, 12, true)
            .with_batch_first(false)
            .init(&device);
        lstm.forget_gate = None;

        assert_eq!(
            forward(
                &lstm,
                constructed_input(1, 1, 8, 5, &device),
                None
            )
            .err(),
            Some(super::RecurrentError::MissingForgetGate)
        );
    }

    fn run_candidate(
        lstm: &burn::nn::Lstm,
        input: &Tensor<3>,
        state: Option<&burn::nn::LstmState<2>>,
        backend: Backend,
    ) -> (Tensor<3>, burn::nn::LstmState<2>) {
        match backend {
            Backend::Cpu => super::forward(lstm, input.clone(), state.cloned())
                .expect("the portable recurrent step succeeds"),
            Backend::Hip | Backend::Cuda => super::fused::forward(lstm, input, state)
                .expect("F32 tensors on a cube runtime must take the fused step"),
        }
    }

    #[test]
    fn a_fused_failure_returns_an_error_instead_of_declining() {
        let portable_calls = std::cell::Cell::new(0);
        let portable = || {
            portable_calls.set(portable_calls.get() + 1);
            Ok(7)
        };
        let result = fused_or_portable::<u8>(Err(FusedStepFailure::StepAllocation), portable);

        assert_eq!(result, Err(super::RecurrentError::StepAllocation));

        let mismatch = fused_or_portable::<u8>(Err(FusedStepFailure::DeviceMismatch), portable);
        assert_eq!(mismatch, Err(super::RecurrentError::DeviceMismatch));

        let declined = fused_or_portable::<u8>(Err(FusedStepFailure::BeforeLaunch), portable);
        assert_eq!(declined, Ok(7));
        assert_eq!(portable_calls.get(), 1);
    }

    fn flat<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor
            .into_data()
            .try_to_vec::<f32>()
            .expect("an F32 tensor")
    }

    fn flat_ref<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
        tensor.to_data().try_to_vec::<f32>().expect("an F32 tensor")
    }

    fn max_abs_diff(actual: &[f32], reference: &[f32]) -> f64 {
        assert_eq!(
            actual.len(),
            reference.len(),
            "compared tensors have equal length"
        );
        actual
            .iter()
            .zip(reference)
            .map(|(actual, reference)| {
                let diff = (*actual as f64 - *reference as f64).abs();
                assert!(
                    diff.is_finite(),
                    "non-finite parity value: actual {actual}, reference {reference}"
                );
                diff
            })
            .fold(0.0, f64::max)
    }

    fn joined(output: Tensor<3>, state: burn::nn::LstmState<2>) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        (flat(output), flat(state.cell), flat(state.hidden))
    }

    #[test]
    fn the_fused_cell_matches_burn_s_step_within_bound() {
        let backend = report("the_fused_cell_matches_burn_s_step_within_bound");
        let device = backend.device();

        let mut executed = 0usize;
        for (file, label, variable) in [
            (
                crate::WeightsFile::ReleaseSafetensors,
                "release-safetensors",
                "VOICE_ACTIVITY_RELEASE_WEIGHTS",
            ),
            (
                crate::WeightsFile::BaselineOnnx,
                "baseline-onnx",
                "VOICE_ACTIVITY_BASELINE_WEIGHTS",
            ),
        ] {
            let Some(path) = std::env::var_os(variable).map(PathBuf::from) else {
                println!(
                    "skipping the_fused_cell_matches_burn_s_step_within_bound ({label}): set {variable} to the weights file"
                );
                continue;
            };
            let lstm = loaded_lstm(&path, &device, file);
            let cases = [
                (
                    "zero-state",
                    constructed_input(7, 2, 128, 17, &device),
                    None,
                ),
                (
                    "carried-state",
                    constructed_input(9, 2, 128, 23, &device).mul_scalar(8.0),
                    Some(burn::nn::LstmState::new(
                        constructed_input(1, 2, 128, 29, &device)
                            .squeeze_dim::<2>(0)
                            .mul_scalar(4.0),
                        constructed_input(1, 2, 128, 31, &device)
                            .squeeze_dim::<2>(0)
                            .mul_scalar(2.0),
                    )),
                ),
                (
                    "single-frame-carried-state",
                    constructed_input(1, 1, 128, 37, &device).mul_scalar(4.0),
                    Some(burn::nn::LstmState::new(
                        Tensor::zeros([1, 128], (&device, DType::F32)),
                        Tensor::zeros([1, 128], (&device, DType::F32)),
                    )),
                ),
            ];

            let mut file_max_per_step = 0.0f64;
            let mut file_max_burn = 0.0f64;
            for (case, input, state) in cases {
                let state_before = state
                    .as_ref()
                    .map(|s| (flat_ref(&s.cell), flat_ref(&s.hidden)));
                let (step_output, step_state) =
                    super::forward_per_step(&lstm, input.clone(), state.clone())
                        .expect("loaded LSTM has the gate layout accepted by the recurrent step");
                let (candidate_output, candidate_state) =
                    run_candidate(&lstm, &input, state.as_ref(), backend);
                if let (Some(s), Some((before_cell, before_hidden))) =
                    (state.as_ref(), state_before)
                {
                    assert_eq!(
                        flat_ref(&s.cell),
                        before_cell,
                        "{label} / {case}: candidate step mutated the input cell state"
                    );
                    assert_eq!(
                        flat_ref(&s.hidden),
                        before_hidden,
                        "{label} / {case}: candidate step mutated the input hidden state"
                    );
                }
                let (burn_output, burn_state) = lstm.forward(input, state);

                let (candidate_out, candidate_cell, candidate_hidden) =
                    joined(candidate_output, candidate_state);
                let (step_out, step_cell, step_hidden) = joined(step_output, step_state);
                let (burn_out, burn_cell, burn_hidden) = joined(burn_output, burn_state);

                let per_step_parts = [
                    max_abs_diff(&candidate_out, &step_out),
                    max_abs_diff(&candidate_cell, &step_cell),
                    max_abs_diff(&candidate_hidden, &step_hidden),
                ];
                let burn_parts = [
                    max_abs_diff(&candidate_out, &burn_out),
                    max_abs_diff(&candidate_cell, &burn_cell),
                    max_abs_diff(&candidate_hidden, &burn_hidden),
                ];
                let step_vs_burn_parts = [
                    max_abs_diff(&step_out, &burn_out),
                    max_abs_diff(&step_cell, &burn_cell),
                    max_abs_diff(&step_hidden, &burn_hidden),
                ];
                let per_step = per_step_parts.into_iter().fold(0.0, f64::max);
                let burn_step = burn_parts.into_iter().fold(0.0, f64::max);
                let step_vs_burn = step_vs_burn_parts.into_iter().fold(0.0, f64::max);

                println!(
                    "the_fused_cell_matches_burn_s_step_within_bound [{label} / {case}]: \
                     fused vs per-step (output, cell, hidden) = ({:e}, {:e}, {:e}); \
                     fused vs burn = ({:e}, {:e}, {:e}); burn vs per-step = ({:e}, {:e}, {:e})",
                    per_step_parts[0],
                    per_step_parts[1],
                    per_step_parts[2],
                    burn_parts[0],
                    burn_parts[1],
                    burn_parts[2],
                    step_vs_burn_parts[0],
                    step_vs_burn_parts[1],
                    step_vs_burn_parts[2],
                );

                assert!(
                    per_step <= PARITY_BOUND,
                    "{label} / {case}: fused vs per-step max abs diff {per_step:e} (output, cell, hidden = ({:e}, {:e}, {:e})) exceeds {PARITY_BOUND:e}; \
                     fused vs burn = ({:e}, {:e}, {:e}); burn vs per-step = ({:e}, {:e}, {:e})",
                    per_step_parts[0],
                    per_step_parts[1],
                    per_step_parts[2],
                    burn_parts[0],
                    burn_parts[1],
                    burn_parts[2],
                    step_vs_burn_parts[0],
                    step_vs_burn_parts[1],
                    step_vs_burn_parts[2],
                );
                assert!(
                    burn_step <= PARITY_BOUND,
                    "{label} / {case}: fused vs burn LSTM step max abs diff {burn_step:e} (output, cell, hidden = ({:e}, {:e}, {:e})) exceeds {PARITY_BOUND:e}; \
                     fused vs per-step = ({:e}, {:e}, {:e}); burn vs per-step = ({:e}, {:e}, {:e})",
                    burn_parts[0],
                    burn_parts[1],
                    burn_parts[2],
                    per_step_parts[0],
                    per_step_parts[1],
                    per_step_parts[2],
                    step_vs_burn_parts[0],
                    step_vs_burn_parts[1],
                    step_vs_burn_parts[2],
                );
                assert!(
                    step_vs_burn <= PARITY_BOUND,
                    "{label} / {case}: portable per-step vs burn LSTM step max abs diff {step_vs_burn:e} (output, cell, hidden = ({:e}, {:e}, {:e})) exceeds {PARITY_BOUND:e}; \
                     fused vs per-step = ({:e}, {:e}, {:e}); fused vs burn = ({:e}, {:e}, {:e})",
                    step_vs_burn_parts[0],
                    step_vs_burn_parts[1],
                    step_vs_burn_parts[2],
                    per_step_parts[0],
                    per_step_parts[1],
                    per_step_parts[2],
                    burn_parts[0],
                    burn_parts[1],
                    burn_parts[2],
                );
                file_max_per_step = file_max_per_step.max(per_step);
                file_max_burn = file_max_burn.max(burn_step);
            }
            executed += 1;
            println!(
                "the_fused_cell_matches_burn_s_step_within_bound [{label}]: max_abs_diff vs per-step = {file_max_per_step:.6e}, vs burn LSTM step = {file_max_burn:.6e} (bound {PARITY_BOUND:.1e})"
            );
        }
        println!(
            "the_fused_cell_matches_burn_s_step_within_bound: {executed} weights files checked"
        );
    }
}
