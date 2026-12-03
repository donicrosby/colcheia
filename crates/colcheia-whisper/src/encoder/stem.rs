//! The Whisper conv stem (spec §4.2).

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::PaddingConfig1d;
use burn::tensor::activation::gelu;
use burn::tensor::{module::conv1d, ops::ConvOptions, Device, FloatDType, Tensor};

use super::{D_MODEL, N_MELS};

pub(crate) const CONV2_STRIDE: usize = 2;

/// Two strided convolutions with GELU: `(batch, 128, 3000)` ->
/// `(batch, 1280, 1500)` (spec §4.2).
#[derive(Module, Debug)]
pub struct ConvStem {
    pub conv1: Conv1d,
    pub conv2: Conv1d,
}

impl ConvStem {
    pub fn new(device: &Device) -> Self {
        // conv1: Conv1d(128, 1280, kernel_size=3, stride=1, padding=1).
        let conv1 = Conv1dConfig::new(N_MELS, D_MODEL, 3)
            .with_stride(1)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .init(device);
        // conv2: Conv1d(1280, 1280, kernel_size=3, stride=2, padding=1).
        let conv2 = Conv1dConfig::new(D_MODEL, D_MODEL, 3)
            .with_stride(CONV2_STRIDE)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .init(device);

        Self { conv1, conv2 }
    }

    /// Both stages run on stock Burn `conv1d` followed by GELU (spec §4.2).
    pub fn forward(&self, mel: Tensor<3>) -> Tensor<3> {
        let x = gelu(conv_f32(&self.conv1, mel));
        gelu(conv_f32(&self.conv2, x))
    }
}

/// Run a `Conv1d` in F32 arithmetic and narrow the result back to the input's
/// dtype.
///
/// The checkpoint's convolutions are F16, but the reference accumulates their
/// products in F32 before storing F16. Running the convolution in F16 on this
/// backend accumulates the products in F16, the measured source of the stem's
/// error (spec §3, §4.2).
fn conv_f32(conv: &Conv1d, input: Tensor<3>) -> Tensor<3> {
    let options =
        ConvOptions::new_with_padding([conv.stride], [(1, 1)], [conv.dilation], conv.groups);
    let narrow = input.dtype() != burn::tensor::DType::F32;
    let output = conv1d(
        input.cast(FloatDType::F32),
        conv.weight.val().cast(FloatDType::F32),
        conv.bias
            .as_ref()
            .map(|bias| bias.val().cast(FloatDType::F32)),
        options,
    );
    if narrow {
        output.cast(FloatDType::F16)
    } else {
        output
    }
}
