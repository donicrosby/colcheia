//! The talker's interleaved multi-section rotary embedding.

use burn::tensor::{s, DType, Device, Int, Tensor, TensorData};

use super::shape::TalkerShape;

/// The rotary's parameters and the inverse frequencies built from them.
///
/// The reference applies the three configured section lengths to a three-row
/// position tensor. For each half-head frequency index, the section layout
/// chooses the row whose position produces the cosine and sine for both halves
/// of that index.
#[derive(Debug, Clone)]
pub struct TalkerRotary {
    /// The inverse frequencies, one per half-head-width index.
    inv_freq: Tensor<1>,
    /// The section sizes the interleaved layout reads.
    sections: [usize; 3],
    /// The width of one head.
    head_dim: usize,
}

impl TalkerRotary {
    /// Build the embedding from the record's talker section.
    pub fn new(shape: &TalkerShape, device: &Device) -> Self {
        let half = shape.head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|index| {
                1.0 / (shape.rope_theta as f32).powf(2.0 * index as f32 / shape.head_dim as f32)
            })
            .collect();
        Self {
            inv_freq: Tensor::from_data(TensorData::new(inv_freq, [half]), (device, DType::F32)),
            sections: shape.mrope_section,
            head_dim: shape.head_dim,
        }
    }

    /// The number of position rows the rotary reads: one per section.
    pub fn section_count(&self) -> usize {
        self.sections.len()
    }

    /// The cosine and sine for `positions`, shaped `[1, batch, seq, head_dim]`.
    ///
    /// `positions` is the three-row position index the model builds, shaped
    /// `[3, batch, seq]`, one row per rotary section.
    pub fn cos_sin(&self, positions: &Tensor<3, Int>) -> (Tensor<4>, Tensor<4>) {
        let [rows, batch, seq] = positions.dims();
        debug_assert_eq!(
            rows,
            self.sections.len(),
            "the position index carries one row per rotary section"
        );
        let half = self.head_dim / 2;
        let positions = positions.clone().float().reshape([rows, batch, seq, 1]);
        let frequencies = self.inv_freq.clone().reshape([1, 1, 1, half]);
        let frequencies = positions * frequencies;
        let cosine = self.interleave(frequencies.clone().cos(), batch, seq);
        let sine = self.interleave(frequencies.sin(), batch, seq);
        (cosine, sine)
    }

    /// Fold the section rows into one half-head row and repeat the half into
    /// both halves of the head.
    ///
    /// This is the reference's interleaved layout: row 0 fills every index,
    /// then row `i` overwrites the indices congruent to `i` modulo the row
    /// count below `sections[i] * rows`.
    fn interleave(&self, values: Tensor<4>, batch: usize, seq: usize) -> Tensor<4> {
        let rows = self.sections.len();
        let half = self.head_dim / 2;
        let mut interleaved = values
            .clone()
            .slice(s![0..1, .., .., ..])
            .reshape([batch, seq, half]);
        for (row, section) in self.sections.iter().enumerate().skip(1) {
            let end = (section * rows).min(half);
            if row >= end {
                continue;
            }
            let source = values
                .clone()
                .slice(s![row..row + 1, .., .., ..])
                .reshape([batch, seq, half]);
            interleaved = interleaved.slice_assign(
                s![.., .., row..end; rows],
                source.slice(s![.., .., row..end; rows]),
            );
        }
        Tensor::cat(vec![interleaved.clone(), interleaved], 2).reshape([
            1,
            batch,
            seq,
            self.head_dim,
        ])
    }

    /// Apply the embedding to a query and a key, both `[batch, heads, seq, head_dim]`.
    pub fn apply(
        &self,
        query: Tensor<4>,
        key: Tensor<4>,
        cosine: &Tensor<4>,
        sine: &Tensor<4>,
    ) -> (Tensor<4>, Tensor<4>) {
        (rotate(query, cosine, sine), rotate(key, cosine, sine))
    }
}

/// The three-row position index the talker consumes.
///
/// Its rows all carry the same value for a text or codec token; the three
/// rows keep the model open to the multi-section position index multimodal
/// callers produce.
pub fn position_rows(positions: &[usize], batch: usize, device: &Device) -> Tensor<3, Int> {
    let seq = positions.len();
    let values: Vec<i64> = (0..3)
        .flat_map(|_| (0..batch).flat_map(|_| positions.iter().map(|p| *p as i64)))
        .collect();
    Tensor::from_data(TensorData::new(values, [3, batch, seq]), device)
}

/// `x * cos + rotate_half(x) * sin`, the reference's rotation.
fn rotate(x: Tensor<4>, cosine: &Tensor<4>, sine: &Tensor<4>) -> Tensor<4> {
    let half = x.dims()[3] / 2;
    let first = x.clone().slice(s![.., .., .., 0..half]);
    let second = x.clone().slice(s![.., .., .., half..]);
    let rotated = Tensor::cat(vec![second.neg(), first], 3);
    x * cosine.clone() + rotated * sine.clone()
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Device, Int, Tensor, TensorData};

    use super::super::shape::TalkerShape;
    use super::TalkerRotary;

    fn shape(head_dim: usize, rope_theta: f64, mrope_section: [usize; 3]) -> TalkerShape {
        TalkerShape {
            hidden_size: 4,
            intermediate_size: 4,
            num_hidden_layers: 0,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim,
            codec_vocab_size: 4,
            text_vocab_size: 4,
            text_hidden_size: 2,
            max_position_embeddings: 64,
            rms_norm_eps: 1.0e-6,
            rope_theta,
            mrope_section,
            position_id_per_seconds: None,
        }
    }

    /// Three distinct positions per token, with distinct batch rows, so an
    /// interleaved and a contiguous section layout cannot coincide.
    #[test]
    fn the_interleaved_layout_selects_section_rows_by_stride_and_mirrors_the_half() {
        let device = Device::flex();
        // theta 16 at head_dim 8 gives the inverse frequencies [1, 1/2, 1/4, 1/8];
        // sections [1, 1, 2] over three rows select row 0 at half indices 0 and
        // 3, row 1 at index 1, and row 2 at index 2.
        let rotary = TalkerRotary::new(&shape(8, 16.0, [1, 1, 2]), &device);
        let positions = Tensor::<3, Int>::from_data(
            TensorData::new(vec![7_i64, 17, 11, 19, 13, 23], [3, 2, 1]),
            &device,
        );
        let (cosine, sine) = rotary.cos_sin(&positions);
        assert_eq!(cosine.dims(), [1, 2, 1, 8]);
        assert_eq!(sine.dims(), [1, 2, 1, 8]);
        let cosine = cosine.to_data().try_to_vec::<f32>().expect("cosine values");
        let sine = sine.to_data().try_to_vec::<f32>().expect("sine values");

        let expected_cosine = [
            0.75390226_f32,
            0.708_669_8,
            -0.99412966,
            0.640_996_9,
            0.75390226,
            0.708_669_8,
            -0.99412966,
            0.640_996_9,
            -0.27516335,
            -0.997_172_2,
            0.861_192_4,
            -0.52626634,
            -0.27516335,
            -0.997_172_2,
            0.861_192_4,
            -0.52626634,
        ];
        let expected_sine = [
            0.656_986_6_f32,
            -0.7055403,
            -0.10819513,
            0.767_543_5,
            0.656_986_6,
            -0.7055403,
            -0.10819513,
            0.767_543_5,
            -0.96139747,
            -0.075_151_12,
            -0.508_279_1,
            0.8503198,
            -0.96139747,
            -0.075_151_12,
            -0.508_279_1,
            0.8503198,
        ];
        for (index, (((actual_cos, expected_cos), actual_sin), expected_sin)) in cosine
            .iter()
            .zip(expected_cosine)
            .zip(sine.iter())
            .zip(expected_sine)
            .enumerate()
        {
            assert!(
                (actual_cos - expected_cos).abs() <= 1.0e-5,
                "cosine at index {index} is {actual_cos}, expected {expected_cos}"
            );
            assert!(
                (actual_sin - expected_sin).abs() <= 1.0e-5,
                "sine at index {index} is {actual_sin}, expected {expected_sin}"
            );
        }
        for batch in 0..2 {
            let row = &cosine[batch * 8..batch * 8 + 8];
            assert_eq!(&row[0..4], &row[4..8], "batch {batch} mirrors the half");
        }
    }

    /// The record's sections [24, 20, 20] at head_dim 128: half indices below
    /// 60 read the row congruent to them modulo three, the rest read row 0.
    #[test]
    fn the_record_layout_reads_every_half_index_from_its_section_row() {
        let device = Device::flex();
        let theta = 1.0e6_f64;
        let rotary = TalkerRotary::new(&shape(128, theta, [24, 20, 20]), &device);
        let rows = [[3_i64, 11], [29, 47], [61, 83]];
        let positions = Tensor::<3, Int>::from_data(
            TensorData::new(
                rows.iter()
                    .flat_map(|row| row.iter().copied())
                    .collect::<Vec<_>>(),
                [3, 2, 1],
            ),
            &device,
        );
        let (cosine, sine) = rotary.cos_sin(&positions);
        assert_eq!(cosine.dims(), [1, 2, 1, 128]);
        let cosine = cosine.to_data().try_to_vec::<f32>().expect("cosine values");
        let sine = sine.to_data().try_to_vec::<f32>().expect("sine values");
        for batch in 0..2 {
            for index in 0..64 {
                let row = if index < 60 { index % 3 } else { 0 };
                let angle = rows[row][batch] as f64 * theta.powf(-2.0 * index as f64 / 128.0);
                let expected_cos = angle.cos() as f32;
                let expected_sin = angle.sin() as f32;
                let at = batch * 128 + index;
                assert!(
                    (cosine[at] - expected_cos).abs() <= 1.0e-4,
                    "cosine at batch {batch} index {index} is {}, expected {expected_cos}",
                    cosine[at]
                );
                assert!(
                    (sine[at] - expected_sin).abs() <= 1.0e-4,
                    "sine at batch {batch} index {index} is {}, expected {expected_sin}",
                    sine[at]
                );
                assert_eq!(
                    cosine[at],
                    cosine[batch * 128 + index + 64],
                    "the second half mirrors index {index}"
                );
            }
        }
    }
}
