//! The talker's dual-track input composition.

use burn::nn::Linear;
use burn::tensor::activation::silu;
use burn::tensor::{Int, Tensor};

use super::decoder::TalkerDecoder;

/// Which of the talker's two input tracks a token is embedded on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Track {
    /// The text track: the text-vocabulary table, projected into the talker width.
    Text,
    /// The codec track: the codec table.
    Codec,
}

/// The talker's projection of the text track into the talker width.
#[derive(burn::module::Module, Debug)]
pub struct TalkerTextProjection {
    /// First projection, at the text width.
    pub linear_fc1: Linear,
    /// Second projection, into the talker width.
    pub linear_fc2: Linear,
}

impl TalkerTextProjection {
    /// Project a text-track embedding into the talker width.
    pub fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        self.linear_fc2
            .forward(silu(self.linear_fc1.forward(hidden)))
    }
}

impl TalkerDecoder {
    /// A token's embedding on the track its kind names, shaped
    /// `[batch, seq, hidden]`.
    pub fn track(&self, track: Track, tokens: Tensor<2, Int>) -> Tensor<3> {
        match track {
            Track::Text => self
                .text_projection
                .forward(self.model.text_embedding.forward(tokens)),
            Track::Codec => self.model.codec_embedding.forward(tokens),
        }
    }

    /// One step's input, shaped `[batch, 1, hidden]`: the step's token
    /// embedding added to the codec embedding of the previous pick.
    pub fn compose(
        &self,
        track: Track,
        tokens: Tensor<2, Int>,
        previous_codec: Tensor<2, Int>,
    ) -> Tensor<3> {
        self.track(track, tokens) + self.track(Track::Codec, previous_codec)
    }
}
