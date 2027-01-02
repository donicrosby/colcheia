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

    /// One step's input, shaped `[batch, 1, hidden]`: the text track's
    /// embedding added to the codec track.
    ///
    /// `codec_track` is the codec track's aggregate for the step, shaped
    /// `[batch, 1, hidden]`: the previous frame's codebook embeddings summed
    /// over the codebook groups — the group-0 pick through the talker's codec
    /// table and the fifteen code-predictor table embeddings. The code
    /// predictor owns the tables and the aggregation.
    pub fn compose(&self, text_tokens: Tensor<2, Int>, codec_track: Tensor<3>) -> Tensor<3> {
        self.track(Track::Text, text_tokens) + codec_track
    }
}

#[cfg(test)]
mod tests {
    use burn::module::Param;
    use burn::tensor::{Device, Int, Tensor, TensorData};

    use super::super::shape::TalkerShape;
    use super::TalkerDecoder;

    fn shape() -> TalkerShape {
        TalkerShape {
            hidden_size: 4,
            intermediate_size: 4,
            num_hidden_layers: 0,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 4,
            codec_vocab_size: 4,
            text_vocab_size: 3,
            text_hidden_size: 2,
            max_position_embeddings: 8,
            rms_norm_eps: 1.0e-6,
            rope_theta: 1.0e4,
            mrope_section: [1, 1, 2],
            position_id_per_seconds: None,
        }
    }

    /// A step's input is the text track's projected embedding added to the
    /// codec track the caller aggregated: compose reads the codec track as the
    /// tensor it is given, not a lookup in the talker's codec table.
    #[test]
    fn compose_adds_the_projected_text_embedding_to_the_given_codec_aggregate() {
        let device = Device::flex();
        let mut decoder = TalkerDecoder::new(&shape(), &device);
        // Text token 0 embeds at [1, 2] and token 1 at [0.5, -1]; the
        // projection is the identity fc1 through silu, then fc2 lifts
        // [x0, x1] to [x0, x1, x0, x1] at width 4.
        decoder.model.text_embedding.weight = Param::from_data(
            TensorData::new(vec![1.0_f32, 2.0, 0.5, -1.0, -1.5, 0.25], [3, 2]),
            &device,
        );
        decoder.text_projection.linear_fc1.weight = Param::from_data(
            TensorData::new(vec![1.0_f32, 0.0, 0.0, 1.0], [2, 2]),
            &device,
        );
        decoder.text_projection.linear_fc2.weight = Param::from_data(
            TensorData::new(vec![1.0_f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [2, 4]),
            &device,
        );

        let tokens = Tensor::<2, Int>::from_data(TensorData::new(vec![0_i64], [1, 1]), &device);
        let codec_track = Tensor::<3>::from_data(
            TensorData::new(vec![0.25_f32, -0.5, 1.5, 2.0], [1, 1, 4]),
            &device,
        );
        let composed = decoder.compose(tokens, codec_track);

        assert_eq!(composed.dims(), [1, 1, 4]);
        let values = composed
            .to_data()
            .try_to_vec::<f32>()
            .expect("the composed values read");
        let expected = [0.9810586_f32, 1.2615942, 2.2310586, 3.761_594];
        for (index, (actual, expected)) in values.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1.0e-5,
                "the composed value at {index} is {actual}, expected {expected}"
            );
        }

        // The other text token's projected embedding is [silu(0.5), silu(-1)]
        // lifted and added to the same aggregate.
        let other_tokens =
            Tensor::<2, Int>::from_data(TensorData::new(vec![1_i64], [1, 1]), &device);
        let other_codec = Tensor::<3>::from_data(
            TensorData::new(vec![0.25_f32, -0.5, 1.5, 2.0], [1, 1, 4]),
            &device,
        );
        let other_values = decoder
            .compose(other_tokens, other_codec)
            .to_data()
            .try_to_vec::<f32>()
            .expect("the other composed values read");
        let other_expected = [0.56122965_f32, -0.7689414, 1.8112297, 1.7310586];
        for (index, (actual, expected)) in other_values.iter().zip(other_expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1.0e-5,
                "the composed value at {index} is {actual}, expected {expected}"
            );
        }
    }
}
