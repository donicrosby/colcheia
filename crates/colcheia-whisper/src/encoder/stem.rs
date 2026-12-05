//! The Whisper stem uses F32 unfold + GEMM and narrows each convolution result
//! to the input dtype before GELU (spec §4.2).

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::PaddingConfig1d;
use burn::tensor::activation::gelu;
use burn::tensor::{s, DType, Device, FloatDType, Tensor};

use crate::config::WhisperModelConfig;

pub(crate) const CONV2_STRIDE: usize = 2;

/// Two strided convolutions with GELU: `(batch, num_mel_bins, frames)` ->
/// `(batch, d_model, frames / 2)` (spec §4.2).
#[derive(Module, Debug)]
pub struct ConvStem {
    pub conv1: Conv1d,
    pub conv2: Conv1d,
}

impl ConvStem {
    pub fn new(device: &Device, config: &WhisperModelConfig) -> Self {
        let num_mel_bins = config.num_mel_bins as usize;
        let d_model = config.d_model as usize;
        // conv1: Conv1d(num_mel_bins, d_model, kernel_size=3, stride=1, padding=1).
        let conv1 = Conv1dConfig::new(num_mel_bins, d_model, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .init(device);
        // conv2: Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1).
        let conv2 = Conv1dConfig::new(d_model, d_model, 3)
            .with_stride(CONV2_STRIDE)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .init(device);

        Self { conv1, conv2 }
    }

    /// Both stages use an F32 unfold + GEMM followed by narrowing and GELU.
    pub fn forward(&self, mel: Tensor<3>) -> Tensor<3> {
        let x = gelu(conv_f32_unfold_matmul(&self.conv1, mel));
        gelu(conv_f32_unfold_matmul(&self.conv2, x))
    }
}

/// Apply symmetric explicit padding, unfold kernel taps, and multiply once in F32.
///
/// Burn tensor operations used here are pinned in `burn` at
/// `b4c723732f2819c5952df1a54b9f587b6a3e477a`: `narrow` and `cat` in
/// `burn-tensor/src/tensor/api/base.rs:2755,2630`, `slice` in `base.rs:1366-1386`,
/// `swap_dims` in `base.rs:525-535`, `reshape`/`unsqueeze` in `base.rs:445,958`,
/// and `matmul` in `burn-tensor/src/tensor/api/numeric.rs:880`. F32 accumulation
/// is selected for floating-point matmul outputs at cubek
/// `736edc96064e5a5e8ac3cd19d47dd41dfef842dd`,
/// `crates/cubek-matmul/src/definition/elems.rs:29-48`.
fn conv_f32_unfold_matmul(conv: &Conv1d, input: Tensor<3>) -> Tensor<3> {
    let padding = match conv.padding {
        PaddingConfig1d::Explicit(left, right) if left == right => left,
        _ => panic!("F32 stem unfold + GEMM requires symmetric explicit padding"),
    };
    assert_eq!(conv.groups, 1, "F32 stem unfold + GEMM requires groups = 1");
    assert_eq!(
        conv.dilation, 1,
        "F32 stem unfold + GEMM requires dilation = 1"
    );

    let input_dtype = input.dtype();
    let [batch, channels, input_length] = input.dims();
    let weight = conv.weight.val();
    let [outputs, weight_channels, kernel] = weight.dims();
    assert_eq!(channels, weight_channels, "input/weight channel mismatch");
    assert_eq!(kernel, conv.kernel_size, "weight kernel mismatch");

    let output_length = (input_length + 2 * padding - kernel) / conv.stride + 1;
    let sampled_span = (output_length - 1) * conv.stride + 1;
    let x = input.cast(FloatDType::F32);
    let zero = Tensor::zeros([batch, channels, padding], (&x.device(), DType::F32));
    let padded = Tensor::cat(vec![zero.clone(), x, zero], 2);
    let mut shifted = Vec::with_capacity(kernel);
    for offset in 0..kernel {
        let window = padded
            .clone()
            .narrow(2, offset, sampled_span)
            .slice(s![.., .., ..; conv.stride]);
        shifted.push(window);
    }
    let unfolded = Tensor::cat(shifted, 1).swap_dims(1, 2);
    let flattened_weight = weight
        .cast(FloatDType::F32)
        .swap_dims(0, 2)
        .reshape([kernel * channels, outputs]);
    let mut output = unfolded
        .matmul(flattened_weight.unsqueeze::<3>())
        .swap_dims(1, 2);
    if let Some(bias) = &conv.bias {
        output = output + bias.val().cast(FloatDType::F32).reshape([1, outputs, 1]);
    }

    output.cast(input_dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::Param;
    use burn::tensor::TensorData;

    struct HostCase<'a> {
        input: &'a [f32],
        weights: &'a [f32],
        bias: &'a [f32],
        batch: usize,
        channels: usize,
        outputs: usize,
        length: usize,
        stride: usize,
        padding: usize,
    }

    fn host_reference(case: HostCase<'_>) -> Vec<f32> {
        let HostCase {
            input,
            weights,
            bias,
            batch,
            channels,
            outputs,
            length,
            stride,
            padding,
        } = case;
        let output_length = (length + 2 * padding - 3) / stride + 1;
        let mut output = vec![0.0; batch * outputs * output_length];
        for b in 0..batch {
            for out in 0..outputs {
                for pos in 0..output_length {
                    let mut sum = bias[out];
                    for channel in 0..channels {
                        for kernel in 0..3 {
                            let source = pos * stride + kernel;
                            if source >= padding && source - padding < length {
                                let input_index =
                                    (b * channels + channel) * length + source - padding;
                                let weight_index = (out * channels + channel) * 3 + kernel;
                                sum += input[input_index] * weights[weight_index];
                            }
                        }
                    }
                    output[(b * outputs + out) * output_length + pos] = sum;
                }
            }
        }
        output
    }

    fn assert_values_match_convolution(stride: usize) {
        let device = Device::flex();
        let (batch, channels, outputs, length, padding) = (2, 2, 3, 5, 1);
        let input: Vec<f32> = (0..batch * channels * length)
            .map(|index| index as f32 / 7.0 - 1.0)
            .collect();
        let weights: Vec<f32> = (0..outputs * channels * 3)
            .map(|index| index as f32 / 5.0 - 0.75)
            .collect();
        let bias: Vec<f32> = (0..outputs).map(|index| index as f32 / 3.0).collect();
        let conv = Conv1dConfig::new(channels, outputs, 3)
            .with_stride(stride)
            .with_padding(PaddingConfig1d::Explicit(padding, padding))
            .with_initializer(burn::nn::Initializer::Zeros)
            .init(&device);
        let conv = Conv1d {
            weight: Param::from_tensor(Tensor::from_data(
                TensorData::new(weights.clone(), [outputs, channels, 3]),
                &device,
            )),
            bias: Some(Param::from_tensor(Tensor::from_data(
                TensorData::new(bias.clone(), [outputs]),
                &device,
            ))),
            ..conv
        };
        let actual = conv_f32_unfold_matmul(
            &conv,
            Tensor::from_data(
                TensorData::new(input.clone(), [batch, channels, length]),
                &device,
            ),
        )
        .try_to_vec_as::<f32>()
        .expect("read host test output");
        let expected = host_reference(HostCase {
            input: &input,
            weights: &weights,
            bias: &bias,
            batch,
            channels,
            outputs,
            length,
            stride,
            padding,
        });

        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
        }
    }

    #[test]
    fn unfold_matmul_matches_host_values_at_stride_one() {
        assert_values_match_convolution(1);
    }

    #[test]
    fn unfold_matmul_matches_host_values_at_stride_two() {
        assert_values_match_convolution(2);
    }

    #[test]
    #[should_panic(expected = "symmetric explicit padding")]
    fn unfold_matmul_rejects_non_symmetric_padding() {
        let device = Device::flex();
        let conv = Conv1dConfig::new(2, 3, 3)
            .with_padding(PaddingConfig1d::Explicit(0, 1))
            .init(&device);
        let input = Tensor::zeros([1, 2, 4], &device);
        let _ = conv_f32_unfold_matmul(&conv, input);
    }
}
