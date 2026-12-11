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

use burn::nn::{Lstm, LstmState};
use burn::tensor::{DType, Tensor, TensorData};

/// Run one step of the module over `[sequence, batch, input]`, returning
/// `[sequence, batch, hidden]` and the final state.
///
/// The step computes the network's own configuration: `batch_first` false, no
/// cell clip, no input-forget coupling and no reversal. Any other
/// configuration is refused by name rather than computed differently.
///
/// # Panics
///
/// Panics when the module was built with `batch_first` true, a cell clip,
/// input-forget coupling or reversal, any of which this step does not
/// implement.
pub(crate) fn forward(
    lstm: &Lstm,
    input: Tensor<3>,
    state: Option<LstmState<2>>,
) -> (Tensor<3>, LstmState<2>) {
    assert!(
        !lstm.batch_first,
        "the crate's recurrent step takes `[sequence, batch, input]`; the module is batch-first"
    );
    assert!(
        lstm.clip.is_none(),
        "the crate's recurrent step does not apply the module's cell clip"
    );
    assert!(
        !lstm.input_forget,
        "the crate's recurrent step does not compute the module's coupled input-forget gate"
    );
    assert!(
        !lstm.reverse,
        "the crate's recurrent step does not process the module's reversed sequence"
    );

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

    let mut outputs = Vec::with_capacity(sequence);
    for input_t in input.iter_dim(0) {
        let input_t = input_t.squeeze_dim::<2>(0);

        let biased_input_gate = lstm
            .input_gate
            .gate_product(input_t.clone(), hidden_state.clone());
        let input_values = lstm.gate_activation.forward(biased_input_gate);

        let forget_gate = lstm
            .forget_gate
            .as_ref()
            .expect("an uncoupled LSTM has a forget gate");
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

    (output, LstmState::new(cell_state, hidden_state))
}

#[cfg(test)]
mod tests {
    use super::forward;
    use burn::nn::{Initializer, LstmConfig};
    use burn::tensor::{DType, Device, Tensor, TensorData};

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
        let (output, state) = forward(&lstm, first_input.clone(), None);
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
        let (second_output, second_state) = forward(&lstm, second_input.clone(), Some(state));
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
}
