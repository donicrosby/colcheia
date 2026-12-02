//! The Whisper conv stem (spec §4.2).

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::PaddingConfig1d;
use burn::tensor::activation::gelu;
use burn::tensor::{Device, Tensor};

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
        let x = gelu(self.conv1.forward(mel));
        gelu(self.conv2.forward(x))
    }
}
