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
