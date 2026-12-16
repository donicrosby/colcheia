//! The ported detector network: the release operation list over one framed input.
//!
//! The forward is the detector release's form, operation for operation: the
//! spectral convolution over the framed input, the magnitude step (the square
//! root of the sum of squares, not a power), four convolutions with their
//! strides, pads and ReLUs, a recurrent step over the positions the
//! convolutions leave with the cell state carried across calls, a ReLU on the
//! recurrent output, and the projection with its sigmoid and mean over the
//! position count. The forward runs three stages in order: the encoder
//! (padding through the four convolutions), the recurrence, and the head
//! (the projection, sigmoid and mean).

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Lstm, LstmConfig, LstmState, PaddingConfig1d};
use burn::tensor::activation::{relu, sigmoid};
use burn::tensor::ops::PadMode;
use burn::tensor::{DType, Device, Tensor, TensorData};

use crate::framing::FramingConfig;
use crate::recurrent::RecurrentError;

/// The spectral convolution's filter count: 129 real and 129 imaginary bins.
const SPECTRAL_FILTERS: usize = 258;
/// The spectral convolution's kernel, stride and one-sided bin count.
const SPECTRAL_KERNEL: usize = 256;
const SPECTRAL_STRIDE: usize = 128;
const SPECTRAL_BINS: usize = 129;
/// The hidden width of every convolution after the magnitude step and of the
/// recurrent cell.
const HIDDEN_WIDTH: usize = 128;

/// The forward's intermediate tensors, in operation order.
///
/// The shape trace exists so the operation-order test reads the same forward
/// the production path runs instead of a second pipeline kept in step by hand.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the intermediate shapes are read by the operation-order test"
    )
)]
struct ForwardStages {
    padded: Tensor<3>,
    spectrum: Tensor<3>,
    magnitude: Tensor<3>,
    conv1: Tensor<3>,
    conv2: Tensor<3>,
    conv3: Tensor<3>,
    conv4: Tensor<3>,
    recurrent_input: Tensor<3>,
    recurrent_output: Tensor<3>,
    projection: Tensor<3>,
    probabilities: Tensor<2>,
}

/// The encoder's outputs, in operation order.
///
/// `recurrent_input` is `[positions, batch, hidden]`; the remaining tensors
/// are the intermediate handles the shape trace reads.
struct EncoderStages {
    padded: Tensor<3>,
    spectrum: Tensor<3>,
    magnitude: Tensor<3>,
    conv1: Tensor<3>,
    conv2: Tensor<3>,
    conv3: Tensor<3>,
    conv4: Tensor<3>,
    recurrent_input: Tensor<3>,
}

/// The head's outputs, in operation order.
struct HeadStages {
    recurrent_output: Tensor<3>,
    projection: Tensor<3>,
    probabilities: Tensor<2>,
}

/// The ported detector network, parameterized by one weights file's framing.
///
/// The parameters are the release's fifteen stored tensors, the four fused
/// recurrent tensors split into their sixteen gate parameters by the loader.
#[derive(Module, Debug)]
pub struct VoiceActivityNetwork {
    stft_conv: Conv1d,
    conv1: Conv1d,
    conv2: Conv1d,
    conv3: Conv1d,
    conv4: Conv1d,
    lstm: Lstm,
    final_conv: Conv1d,
    #[module(skip)]
    framing: FramingConfig,
}

impl VoiceActivityNetwork {
    /// Build the network with uninitialized-to-random parameters and one
    /// file's framing.
    pub fn new(device: &Device, framing: FramingConfig) -> Self {
        let stft_conv = Conv1dConfig::new(1, SPECTRAL_FILTERS, SPECTRAL_KERNEL)
            .with_stride(SPECTRAL_STRIDE)
            .with_padding(PaddingConfig1d::Valid)
            .with_bias(false)
            .init(device);
        let conv1 = Conv1dConfig::new(SPECTRAL_BINS, HIDDEN_WIDTH, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .init(device);
        let conv2 = Conv1dConfig::new(HIDDEN_WIDTH, HIDDEN_WIDTH / 2, 3)
            .with_stride(2)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .init(device);
        let conv3 = Conv1dConfig::new(HIDDEN_WIDTH / 2, HIDDEN_WIDTH / 2, 3)
            .with_stride(2)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .init(device);
        let conv4 = Conv1dConfig::new(HIDDEN_WIDTH / 2, HIDDEN_WIDTH, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .init(device);
        let lstm = LstmConfig::new(HIDDEN_WIDTH, HIDDEN_WIDTH, true)
            .with_batch_first(false)
            .init(device);
        let final_conv = Conv1dConfig::new(HIDDEN_WIDTH, 1, 1)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Valid)
            .init(device);

        Self {
            stft_conv,
            conv1,
            conv2,
            conv3,
            conv4,
            lstm,
            final_conv,
            framing,
        }
        .with_f32_parameters()
    }

    /// Rebuild every float parameter from F32 data, whatever the device's
    /// default float dtype is.
    ///
    /// An uninitialized parameter reports the device's default float dtype
    /// (`Param::lazy_dtype`), and the loader writes the files' F32 payloads
    /// over a parameter census that must say F32 on any device. A tensor
    /// created without an explicit dtype takes the device's default
    /// (`Tensor::from_data` resolves the dtype through the device settings),
    /// so each parameter is created with an explicit F32 dtype here. The
    /// parameter paths, count and shapes are unchanged.
    fn with_f32_parameters(self) -> Self {
        struct FromF32Data;

        impl ModuleMapper for FromF32Data {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                Param::from_tensor(Tensor::<D>::from_data(
                    TensorData::zeros::<f32, _>(param.lazy_shape()),
                    (&param.lazy_device(), DType::F32),
                ))
            }
        }

        self.map(&mut FromF32Data)
    }

    /// The framing the network runs with.
    pub const fn framing(&self) -> FramingConfig {
        self.framing
    }

    /// Score a batch of framed inputs.
    ///
    /// Each row is `context_samples + new_samples` samples. The state is the
    /// recurrent cell state the previous call returned; `None` starts from
    /// zeros. One probability per row is returned with the next state.
    ///
    /// # Errors
    ///
    /// Returns [`RecurrentError::StepAllocation`] when the fused path fails to
    /// allocate a buffer after launching its first step.
    pub fn forward(
        &self,
        input: Tensor<2>,
        state: Option<LstmState<2>>,
    ) -> Result<(Tensor<2>, LstmState<2>), RecurrentError> {
        let (stages, state) = self.stages(input, state)?;
        Ok((stages.probabilities, state))
    }

    /// Run the encoder over framed rows in one pass per layer.
    ///
    /// Each row is `context_samples + new_samples` samples with the framing's
    /// reflect pad applied to that row alone, so row `i` carries what
    /// [`forward`](Self::forward) computes for frame `i`. The returned
    /// sequence is `[positions, rows, width]`: one allocation, owned once, read
    /// by the recurrence row by row.
    pub(crate) fn encode_rows(&self, rows: Tensor<2>) -> Tensor<3> {
        self.encode(rows).recurrent_input
    }

    /// Run the recurrence over one row's precomputed encoder output.
    ///
    /// `encoded` is `[positions, 1, width]`, one row of what
    /// [`encode_rows`](Self::encode_rows) returns. The row's recurrent output
    /// sequence is returned with the state the next row carries.
    ///
    /// # Errors
    ///
    /// Returns [`RecurrentError::StepAllocation`] when the fused path fails to
    /// allocate a buffer after launching its first step.
    pub(crate) fn forward_encoded(
        &self,
        encoded: Tensor<3>,
        state: Option<LstmState<2>>,
    ) -> Result<(Tensor<3>, LstmState<2>), RecurrentError> {
        self.recurrence(encoded, state)
    }

    /// Project every row's recurrence output to one speech probability.
    ///
    /// The rows are joined into one `[positions, rows, width]` sequence and the
    /// head runs over all of them in one pass; one probability per row is
    /// returned, in row order.
    pub(crate) fn head_rows(&self, recurrent_outputs: Vec<Tensor<3>>) -> Tensor<2> {
        let recurrent_output = Tensor::cat(recurrent_outputs, 1);
        self.head(recurrent_output).probabilities
    }

    /// The forward's stages in order, with each intermediate tensor kept
    /// for the shape trace.
    fn stages(
        &self,
        input: Tensor<2>,
        state: Option<LstmState<2>>,
    ) -> Result<(ForwardStages, LstmState<2>), RecurrentError> {
        let encoded = self.encode(input);
        let (recurrent_output, next_state) =
            self.recurrence(encoded.recurrent_input.clone(), state)?;
        let head = self.head(recurrent_output);
        Ok((
            ForwardStages {
                padded: encoded.padded,
                spectrum: encoded.spectrum,
                magnitude: encoded.magnitude,
                conv1: encoded.conv1,
                conv2: encoded.conv2,
                conv3: encoded.conv3,
                conv4: encoded.conv4,
                recurrent_input: encoded.recurrent_input,
                recurrent_output: head.recurrent_output,
                projection: head.projection,
                probabilities: head.probabilities,
            },
            next_state,
        ))
    }

    /// Run the encoder over framed inputs: reflect padding, the spectral
    /// convolution, the magnitude step and the four convolutions with their
    /// ReLUs, returning the sequence the recurrence consumes.
    fn encode(&self, input: Tensor<2>) -> EncoderStages {
        let (left, right) = self.framing.sample_pad();
        let padded = input
            .pad([(0, 0), (left, right)], PadMode::Reflect)
            .unsqueeze_dim::<3>(1);
        let spectrum = self.stft_conv.forward(padded.clone());
        let real = spectrum.clone().narrow(1, 0, SPECTRAL_BINS);
        let imaginary = spectrum.clone().narrow(1, SPECTRAL_BINS, SPECTRAL_BINS);
        let magnitude = (real.clone() * real + imaginary.clone() * imaginary).sqrt();
        let conv1 = relu(self.conv1.forward(magnitude.clone()));
        let conv2 = relu(self.conv2.forward(conv1.clone()));
        let conv3 = relu(self.conv3.forward(conv2.clone()));
        let conv4 = relu(self.conv4.forward(conv3.clone()));
        let recurrent_input = conv4.clone().swap_dims(0, 2).swap_dims(1, 2);
        EncoderStages {
            padded,
            spectrum,
            magnitude,
            conv1,
            conv2,
            conv3,
            conv4,
            recurrent_input,
        }
    }

    /// Run the recurrent cell over `[positions, batch, input]`, returning its
    /// output sequence and the state the next call carries.
    ///
    /// # Errors
    ///
    /// Returns [`RecurrentError::StepAllocation`] when the fused path fails to
    /// allocate a buffer after launching its first step.
    fn recurrence(
        &self,
        recurrent_input: Tensor<3>,
        state: Option<LstmState<2>>,
    ) -> Result<(Tensor<3>, LstmState<2>), RecurrentError> {
        crate::recurrent::forward(&self.lstm, recurrent_input, state)
    }

    /// Project the recurrence's output sequence to one speech probability per
    /// batch row.
    fn head(&self, recurrent_output: Tensor<3>) -> HeadStages {
        let recurrent_activation = relu(recurrent_output.clone());
        let projection = self
            .final_conv
            .forward(recurrent_activation.swap_dims(0, 1).swap_dims(1, 2));
        let probabilities = sigmoid(projection.clone()).mean_dim(2).squeeze_dim::<2>(2);
        HeadStages {
            recurrent_output,
            projection,
            probabilities,
        }
    }

    /// The module's parameters, in path order, with their shapes and dtypes.
    ///
    /// Each shape is read without initializing the parameter, so the loader's
    /// key proof can run on a network whose weights are not loaded yet.
    pub(crate) fn parameter_census(&self) -> Vec<ParameterCensusEntry> {
        #[derive(Default)]
        struct Census {
            path: Vec<String>,
            entries: Vec<ParameterCensusEntry>,
        }

        impl ModuleVisitor for Census {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.entries.push(ParameterCensusEntry {
                    path: self.path.join("."),
                    shape: param.lazy_shape().iter().copied().collect(),
                    dtype: param.lazy_dtype(),
                });
            }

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
        }

        let mut census = Census::default();
        self.visit(&mut census);
        census
            .entries
            .sort_by(|left, right| left.path.cmp(&right.path));
        census.entries
    }
}

/// One module parameter's path, shape and dtype.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParameterCensusEntry {
    pub(crate) path: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: DType,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::FramingConfig;

    fn device() -> Device {
        Device::flex()
    }

    #[test]
    fn the_release_forward_is_the_release_operation_order_with_its_shapes() {
        let device = device();
        let framing = FramingConfig::release();
        let network = VoiceActivityNetwork::new(&device, framing);
        let input = Tensor::<2>::zeros([1, framing.frame_samples()], &device);
        let (stages, _state) = network
            .stages(input, None)
            .expect("the recurrent step succeeds");

        assert_eq!(stages.padded.dims().to_vec(), vec![1, 1, 640]);
        assert_eq!(stages.spectrum.dims().to_vec(), vec![1, 258, 4]);
        assert_eq!(stages.magnitude.dims().to_vec(), vec![1, 129, 4]);
        assert_eq!(stages.conv1.dims().to_vec(), vec![1, 128, 4]);
        assert_eq!(stages.conv2.dims().to_vec(), vec![1, 64, 2]);
        assert_eq!(stages.conv3.dims().to_vec(), vec![1, 64, 1]);
        assert_eq!(stages.conv4.dims().to_vec(), vec![1, 128, 1]);
        assert_eq!(stages.recurrent_input.dims().to_vec(), vec![1, 1, 128]);
        assert_eq!(stages.recurrent_output.dims().to_vec(), vec![1, 1, 128]);
        assert_eq!(stages.projection.dims().to_vec(), vec![1, 1, 1]);
        assert_eq!(stages.probabilities.dims().to_vec(), vec![1, 1]);
    }

    #[test]
    fn the_128_sample_pad_still_leaves_four_spectral_frames() {
        let device = device();
        let framing = FramingConfig::baseline_candidates()[1];
        let network = VoiceActivityNetwork::new(&device, framing);
        let input = Tensor::<2>::zeros([1, framing.frame_samples()], &device);
        let (stages, _state) = network
            .stages(input, None)
            .expect("the recurrent step succeeds");

        assert_eq!(stages.padded.dims().to_vec(), vec![1, 1, 704]);
        assert_eq!(stages.spectrum.dims().to_vec(), vec![1, 258, 4]);
        assert_eq!(stages.magnitude.dims().to_vec(), vec![1, 129, 4]);
        assert_eq!(stages.conv4.dims().to_vec(), vec![1, 128, 1]);
        assert_eq!(stages.probabilities.dims().to_vec(), vec![1, 1]);
    }

    #[test]
    fn the_parameter_census_is_the_release_shape_table() {
        let device = device();
        let network = VoiceActivityNetwork::new(&device, FramingConfig::release());
        let census = network.parameter_census();
        assert_eq!(census.len(), 27);
        let path = |name: &str| {
            census
                .iter()
                .find(|entry| entry.path == name)
                .unwrap_or_else(|| panic!("census has {name}"))
        };
        assert_eq!(path("stft_conv.weight").shape, vec![258, 1, 256]);
        assert_eq!(path("conv1.weight").shape, vec![128, 129, 3]);
        assert_eq!(path("conv4.bias").shape, vec![128]);
        assert_eq!(path("final_conv.weight").shape, vec![1, 128, 1]);
        for gate in ["input", "forget", "cell", "output"] {
            for transform in ["input", "hidden"] {
                assert_eq!(
                    path(&format!("lstm.{gate}_gate.{transform}_transform.weight")).shape,
                    vec![128, 128]
                );
                assert_eq!(
                    path(&format!("lstm.{gate}_gate.{transform}_transform.bias")).shape,
                    vec![128]
                );
            }
        }
        assert!(census.iter().all(|entry| entry.dtype == DType::F32));
    }
}
