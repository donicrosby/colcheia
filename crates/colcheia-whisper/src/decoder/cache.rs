//! Incremental key/value state for the Whisper decoder.
//!
//! On the HIP backend at Burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
//! `slice_assign` writes into and returns the destination tensor
//! (VERIFIED — `crates/burn-cubecl/src/ops/tensor.rs:269-275` and
//! `crates/burn-cubecl/src/kernel/index/slice_assign.rs:111-115,166-181`).
//! Whether that destination can be mutated in place depends on CubeTensor
//! ownership, so in-place aliasing remains ASSUMED; the decoder cache identity
//! conformance test compares cached and uncached logits.

use burn::tensor::{DType, Device, Int, Tensor, TensorData};

use crate::config::WhisperModelConfig;

/// Pre-allocated self- and cross-attention state for incremental decoding.
///
/// The self-attention buffers are allocated at `batch` rows (one per beam
/// during beam decoding). Each layer's cross-attention keys and values are
/// stored once, at batch 1 when the encoder output is shared by every beam,
/// and broadcast across the batch on read.
#[derive(Debug)]
pub struct KVCache {
    self_keys: Vec<Tensor<4>>,
    self_values: Vec<Tensor<4>>,
    cross_keys: Vec<Option<Tensor<4>>>,
    cross_values: Vec<Option<Tensor<4>>>,
    batch: usize,
    len: usize,
    capacity: usize,
}

impl KVCache {
    /// Allocate zero-filled self-attention buffers for `config.max_target_positions`
    /// decoder positions, in the device's configured float dtype (F16 once the
    /// decoder is built or loaded).
    pub fn new(batch: usize, device: &Device, config: &WhisperModelConfig) -> Self {
        Self::allocate(
            batch,
            config.decoder_layers as usize,
            config.decoder_attention_heads as usize,
            config.max_target_positions as usize,
            config.decoder_head_dim(),
            device,
            device.settings().float_dtype.into(),
        )
    }

    pub(super) fn allocate(
        batch: usize,
        layers: usize,
        heads: usize,
        capacity: usize,
        head_dim: usize,
        device: &Device,
        dtype: DType,
    ) -> Self {
        let self_keys = (0..layers)
            .map(|_| Tensor::zeros([batch, heads, capacity, head_dim], (device, dtype)))
            .collect();
        let self_values = (0..layers)
            .map(|_| Tensor::zeros([batch, heads, capacity, head_dim], (device, dtype)))
            .collect();
        Self {
            self_keys,
            self_values,
            cross_keys: (0..layers).map(|_| None).collect(),
            cross_values: (0..layers).map(|_| None).collect(),
            batch,
            len: 0,
            capacity,
        }
    }

    /// Number of self-attention rows carried per step (one per beam).
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Number of self-attention positions committed before the next decoder forward.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the cache has no committed positions.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum number of self-attention positions the buffers can hold.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Commit the position written by the preceding decoder forward.
    pub fn advance(&mut self) -> Result<(), CacheError> {
        if self.len >= self.capacity {
            return Err(CacheError::CapacityExceeded {
                capacity: self.capacity,
            });
        }
        self.len += 1;
        Ok(())
    }

    /// Overwrite every self-attention slot at or beyond `len` with `value`.
    ///
    /// The attention read window is `[0, len + 1)`; the cache-length invariance property
    /// asserts that unfilled slots cannot leak into attention, so its test fills them with a
    /// non-zero value and requires the result to stay bitwise identical to a clean run. A
    /// zero fill does not discriminate — a zero key rounds quiet in F16.
    pub fn fill_unfilled_self_slots(&mut self, value: f32) -> Result<(), CacheError> {
        let start = self.len;
        let capacity = self.capacity;
        if start >= capacity {
            return Ok(());
        }
        for keys in &mut self.self_keys {
            *keys = fill_tail(keys, start, capacity, value);
        }
        for values in &mut self.self_values {
            *values = fill_tail(values, start, capacity, value);
        }
        Ok(())
    }

    /// Return the slot to its fresh state: the committed length is zero and
    /// every unfilled self-attention position is re-filled with zero.
    ///
    /// The cross-attention cache needs no clearing: the next decode's first
    /// forward stores every layer's cross keys and values anew.
    pub fn reset(&mut self) -> Result<(), CacheError> {
        self.len = 0;
        self.fill_unfilled_self_slots(0.0)
    }

    pub(super) fn write_self(
        &mut self,
        layer: usize,
        key: Tensor<4>,
        value: Tensor<4>,
    ) -> Result<(Tensor<4>, Tensor<4>), CacheError> {
        let Some(keys) = self.self_keys.get_mut(layer) else {
            return Err(CacheError::InvalidLayer { layer });
        };
        let Some(values) = self.self_values.get_mut(layer) else {
            return Err(CacheError::InvalidLayer { layer });
        };
        let [batch, heads, positions, head_dim] = key.dims();
        if positions != 1
            || batch != keys.dims()[0]
            || heads != keys.dims()[1]
            || head_dim != keys.dims()[3]
        {
            return Err(CacheError::InvalidSelfInput);
        }
        if value.dims() != key.dims() {
            return Err(CacheError::InvalidSelfInput);
        }
        let end = self
            .len
            .checked_add(positions)
            .filter(|end| *end <= self.capacity)
            .ok_or(CacheError::CapacityExceeded {
                capacity: self.capacity,
            })?;
        let start = self.len;
        *keys = keys
            .clone()
            .slice_assign([0..batch, 0..heads, start..end, 0..head_dim], key);
        *values = values
            .clone()
            .slice_assign([0..batch, 0..heads, start..end, 0..head_dim], value);
        Ok((
            keys.clone().narrow(2, 0, end),
            values.clone().narrow(2, 0, end),
        ))
    }

    /// Return the layer's cross-attention keys and values, broadcast to the
    /// cache's batch when they were stored from a single shared encoder output.
    ///
    /// The broadcast is a stride-0 metadata view (`Tensor::expand`), not a copy.
    pub(super) fn cross(&self, layer: usize) -> Result<Option<(Tensor<4>, Tensor<4>)>, CacheError> {
        let Some(key) = self.cross_keys.get(layer) else {
            return Err(CacheError::InvalidLayer { layer });
        };
        let Some(value) = self.cross_values.get(layer) else {
            return Err(CacheError::InvalidLayer { layer });
        };
        Ok(key.clone().zip(value.clone()).map(|(key, value)| {
            if self.batch > 1 && key.dims()[0] == 1 {
                let [_, heads, seq, head_dim] = key.dims();
                (
                    key.expand([self.batch, heads, seq, head_dim]),
                    value.expand([self.batch, heads, seq, head_dim]),
                )
            } else {
                (key, value)
            }
        }))
    }

    pub(super) fn store_cross(
        &mut self,
        layer: usize,
        key: Tensor<4>,
        value: Tensor<4>,
    ) -> Result<(), CacheError> {
        let Some(cross_key) = self.cross_keys.get_mut(layer) else {
            return Err(CacheError::InvalidLayer { layer });
        };
        let Some(cross_value) = self.cross_values.get_mut(layer) else {
            return Err(CacheError::InvalidLayer { layer });
        };
        if key.dims() != value.dims() || (key.dims()[0] != 1 && key.dims()[0] != self.batch) {
            return Err(CacheError::InvalidCrossInput);
        }
        *cross_key = Some(key);
        *cross_value = Some(value);
        Ok(())
    }

    /// Permute every layer's self-attention keys and values so slot `s` takes
    /// parent `parents[s]`'s rows along dim 0.
    ///
    /// Several slots may name the same parent (the first beam expansion does).
    /// The committed length and the shared cross-attention tensors are
    /// unchanged. An identity mapping leaves the buffers untouched.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::InvalidBeamMapping`] when `parents` does not hold
    /// exactly `batch` entries or names a row outside `[0, batch)`.
    pub fn reorder_beams(&mut self, parents: &[usize]) -> Result<(), CacheError> {
        if parents.len() != self.batch || parents.iter().any(|&parent| parent >= self.batch) {
            return Err(CacheError::InvalidBeamMapping);
        }
        if parents
            .iter()
            .enumerate()
            .all(|(slot, &parent)| slot == parent)
        {
            return Ok(());
        }
        let Some(first) = self.self_keys.first() else {
            return Ok(());
        };
        let device = first.device();
        let raw_indices = parents
            .iter()
            .map(|&parent| i64::try_from(parent))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CacheError::InvalidBeamMapping)?;
        let indices =
            Tensor::<1, Int>::from_data(TensorData::new(raw_indices, [parents.len()]), &device);
        for (keys, values) in self.self_keys.iter_mut().zip(self.self_values.iter_mut()) {
            *keys = keys.clone().select(0, indices.clone());
            *values = values.clone().select(0, indices.clone());
        }
        Ok(())
    }
}

/// Fill every position at or beyond `start` with `value`.
fn fill_tail(tensor: &Tensor<4>, start: usize, capacity: usize, value: f32) -> Tensor<4> {
    let [batch, heads, _, head_dim] = tensor.dims();
    let device = tensor.device();
    let fill: Tensor<4> = Tensor::full(
        [batch, heads, capacity - start, head_dim],
        value,
        (&device, tensor.dtype()),
    );
    tensor
        .clone()
        .slice_assign([0..batch, 0..heads, start..capacity, 0..head_dim], fill)
}

/// Failure to access or advance a decoder cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheError {
    /// The decoder attempted to write or advance beyond the allocated sequence length.
    CapacityExceeded { capacity: usize },
    /// A requested decoder block is not represented in this cache.
    InvalidLayer { layer: usize },
    /// Key/value tensors do not match the self-cache layout.
    InvalidSelfInput,
    /// Cross-attention key/value tensors have different shapes.
    InvalidCrossInput,
    /// A beam mapping does not match the cache's batch or names an invalid row.
    InvalidBeamMapping,
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CapacityExceeded { capacity } => {
                write!(f, "decoder cache capacity {capacity} exceeded")
            }
            Self::InvalidLayer { layer } => {
                write!(f, "decoder cache layer {layer} is out of range")
            }
            Self::InvalidSelfInput => {
                f.write_str("self-attention cache input has an invalid shape")
            }
            Self::InvalidCrossInput => f.write_str("cross-attention cache key/value shapes differ"),
            Self::InvalidBeamMapping => {
                f.write_str("beam mapping does not match the cache's beam batch")
            }
        }
    }
}

impl std::error::Error for CacheError {}

#[cfg(test)]
mod tests {
    use burn::tensor::{DType, Device, Tensor, TensorData};

    use super::KVCache;

    #[test]
    fn cache_writes_at_len_and_narrow_includes_the_new_position() {
        let device = Device::flex();
        let mut cache = KVCache::allocate(1, 1, 1, 3, 2, &device, DType::F32);

        let first_key =
            Tensor::from_data(TensorData::new(vec![1.0_f32, 2.0], [1, 1, 1, 2]), &device);
        let first_value =
            Tensor::from_data(TensorData::new(vec![3.0_f32, 4.0], [1, 1, 1, 2]), &device);
        let (keys, values) = cache
            .write_self(0, first_key, first_value)
            .expect("first cache write");

        assert_eq!(keys.dims(), [1, 1, 1, 2]);
        assert_eq!(
            keys.to_data().try_to_vec::<f32>().expect("key values"),
            vec![1.0, 2.0]
        );
        assert_eq!(
            values.to_data().try_to_vec::<f32>().expect("value values"),
            vec![3.0, 4.0]
        );
        assert_eq!(cache.len(), 0, "writing does not advance the cache");

        cache.advance().expect("first advance");
        let second_key =
            Tensor::from_data(TensorData::new(vec![5.0_f32, 6.0], [1, 1, 1, 2]), &device);
        let second_value =
            Tensor::from_data(TensorData::new(vec![7.0_f32, 8.0], [1, 1, 1, 2]), &device);
        let (keys, values) = cache
            .write_self(0, second_key, second_value)
            .expect("second cache write");

        assert_eq!(keys.dims(), [1, 1, 2, 2]);
        assert_eq!(
            keys.to_data().try_to_vec::<f32>().expect("key values"),
            vec![1.0, 2.0, 5.0, 6.0]
        );
        assert_eq!(
            values.to_data().try_to_vec::<f32>().expect("value values"),
            vec![3.0, 4.0, 7.0, 8.0]
        );
        assert_eq!(cache.len(), 1, "writing does not advance the cache");
    }

    #[test]
    fn cache_write_rejects_multi_position_incremental_input() {
        let device = Device::flex();
        let mut cache = KVCache::allocate(1, 1, 1, 3, 2, &device, DType::F32);
        let key = Tensor::from_data(
            TensorData::new(vec![1.0_f32, 2.0, 3.0, 4.0], [1, 1, 2, 2]),
            &device,
        );
        let value = Tensor::from_data(
            TensorData::new(vec![5.0_f32, 6.0, 7.0, 8.0], [1, 1, 2, 2]),
            &device,
        );

        assert!(matches!(
            cache.write_self(0, key, value),
            Err(super::CacheError::InvalidSelfInput)
        ));
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn cache_advance_refuses_to_exceed_capacity() {
        let device = Device::flex();
        let mut cache = KVCache::allocate(1, 1, 1, 1, 2, &device, DType::F32);

        cache.advance().expect("advance to capacity");
        assert!(
            cache.advance().is_err(),
            "advance beyond capacity must fail"
        );
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn reset_zeroes_the_committed_length_and_refills_every_unfilled_position() {
        let device = Device::flex();
        let mut cache = KVCache::allocate(1, 1, 1, 3, 2, &device, DType::F32);

        let key = Tensor::from_data(TensorData::new(vec![1.0_f32, 2.0], [1, 1, 1, 2]), &device);
        let value = Tensor::from_data(TensorData::new(vec![3.0_f32, 4.0], [1, 1, 1, 2]), &device);
        cache.write_self(0, key, value).expect("prime the slot");
        cache.advance().expect("advance the slot");
        assert_eq!(cache.len(), 1);

        cache.reset().expect("reset the slot");

        assert_eq!(cache.len(), 0, "the committed length returns to zero");
        assert_eq!(cache.batch(), 1);
        let keys: Vec<f32> = cache.self_keys[0]
            .to_data()
            .try_to_vec()
            .expect("read the key buffer back");
        let values: Vec<f32> = cache.self_values[0]
            .to_data()
            .try_to_vec()
            .expect("read the value buffer back");
        assert_eq!(
            keys,
            vec![0.0; 6],
            "every unfilled key position is re-filled with zero"
        );
        assert_eq!(
            values,
            vec![0.0; 6],
            "every unfilled value position is re-filled with zero"
        );
    }

    #[test]
    fn reorder_beams_follows_the_mapping() {
        let device = Device::flex();
        let mut cache = KVCache::allocate(4, 2, 1, 3, 1, &device, DType::F32);

        // Commit two positions whose rows name their layer, beam and position.
        for pos in 0..2 {
            for layer in 0..2 {
                let keys: Vec<f32> = (0..4)
                    .map(|beam| (100 * (layer + 1) + 10 * (beam + 1) + pos) as f32)
                    .collect();
                let values: Vec<f32> = keys.iter().map(|key| key + 0.5).collect();
                let key = Tensor::from_data(TensorData::new(keys.clone(), [4, 1, 1, 1]), &device);
                let value = Tensor::from_data(TensorData::new(values, [4, 1, 1, 1]), &device);
                cache
                    .write_self(layer, key, value)
                    .expect("beam batch self write");
            }
            cache.advance().expect("advance beam batch");
        }
        for layer in 0..2 {
            let cross_key = Tensor::from_data(
                TensorData::new(
                    vec![1000.0 + layer as f32, 2000.0 + layer as f32],
                    [1, 1, 2, 1],
                ),
                &device,
            );
            let cross_value = Tensor::from_data(
                TensorData::new(
                    vec![3000.0 + layer as f32, 4000.0 + layer as f32],
                    [1, 1, 2, 1],
                ),
                &device,
            );
            cache
                .store_cross(layer, cross_key, cross_value)
                .expect("shared cross store");
        }

        let snapshot = |cache: &KVCache| {
            let keys: Vec<Vec<u32>> = (0..2)
                .map(|layer| {
                    cache.self_keys[layer]
                        .clone()
                        .narrow(2, 0, cache.len())
                        .to_data()
                        .try_to_vec::<f32>()
                        .expect("keys")
                        .into_iter()
                        .map(f32::to_bits)
                        .collect()
                })
                .collect();
            let values: Vec<Vec<u32>> = (0..2)
                .map(|layer| {
                    cache.self_values[layer]
                        .clone()
                        .narrow(2, 0, cache.len())
                        .to_data()
                        .try_to_vec::<f32>()
                        .expect("values")
                        .into_iter()
                        .map(f32::to_bits)
                        .collect()
                })
                .collect();
            let cross: Vec<(Vec<u32>, Vec<u32>)> = (0..2)
                .map(|layer| {
                    let stored_key = cache.cross_keys[layer].as_ref().expect("stored cross key");
                    let stored_value = cache.cross_values[layer]
                        .as_ref()
                        .expect("stored cross value");
                    assert_eq!(stored_key.dims(), [1, 1, 2, 1]);
                    assert_eq!(stored_value.dims(), [1, 1, 2, 1]);
                    // The attention read broadcasts the one stored copy to the batch.
                    let (read_key, _) = cache.cross(layer).expect("cross").expect("stored");
                    assert_eq!(read_key.dims(), [4, 1, 2, 1]);
                    (
                        stored_key
                            .to_data()
                            .try_to_vec::<f32>()
                            .expect("cross key")
                            .into_iter()
                            .map(f32::to_bits)
                            .collect(),
                        stored_value
                            .to_data()
                            .try_to_vec::<f32>()
                            .expect("cross value")
                            .into_iter()
                            .map(f32::to_bits)
                            .collect(),
                    )
                })
                .collect();
            (keys, values, cross)
        };

        let initial = snapshot(&cache);

        // The identity mapping is a bitwise no-op.
        cache
            .reorder_beams(&[0, 1, 2, 3])
            .expect("identity reorder");
        assert_eq!(cache.len(), 2);
        assert_eq!(snapshot(&cache), initial);

        // Beam 3 survives in slot 0 and beam 0 in slot 1.
        cache
            .reorder_beams(&[3, 0, 1, 2])
            .expect("rotation reorder");
        assert_eq!(
            cache.len(),
            2,
            "reorder leaves the committed length unchanged"
        );
        let rotated = snapshot(&cache);
        for layer in 0..2 {
            let base = (100 * (layer + 1)) as f32;
            let expected_keys: Vec<u32> = [3_usize, 0, 1, 2]
                .into_iter()
                .flat_map(|beam| {
                    [
                        base + 10.0 * (beam + 1) as f32,
                        base + 10.0 * (beam + 1) as f32 + 1.0,
                    ]
                })
                .map(f32::to_bits)
                .collect();
            let expected_values: Vec<u32> = expected_keys
                .iter()
                .map(|&bits| (f32::from_bits(bits) + 0.5).to_bits())
                .collect();
            assert_eq!(
                rotated.0[layer], expected_keys,
                "layer {layer} keys follow parents"
            );
            assert_eq!(
                rotated.1[layer], expected_values,
                "layer {layer} values follow parents"
            );
        }
        assert_eq!(rotated.2, initial.2, "cross tensors are untouched");

        // Rotating back restores the original beam order.
        cache
            .reorder_beams(&[1, 2, 3, 0])
            .expect("inverse rotation reorder");
        assert_eq!(snapshot(&cache), initial);

        // Two slots continuing the same parent both receive its rows.
        cache
            .reorder_beams(&[3, 3, 0, 1])
            .expect("duplicate-parent reorder");
        assert_eq!(cache.len(), 2);
        let duplicated = snapshot(&cache);
        assert_eq!(duplicated.0[0][0..2], initial.0[0][6..8]);
        assert_eq!(duplicated.0[0][2..4], initial.0[0][6..8]);
        assert_eq!(duplicated.0[0][4..6], initial.0[0][0..2]);
        assert_eq!(duplicated.0[0][6..8], initial.0[0][2..4]);
        assert_eq!(duplicated.2, initial.2, "cross tensors stay shared");

        // Out-of-range parents and wrong-width mappings are rejected.
        assert!(matches!(
            cache.reorder_beams(&[0, 1, 2, 4]),
            Err(super::CacheError::InvalidBeamMapping)
        ));
        assert!(matches!(
            cache.reorder_beams(&[0, 1]),
            Err(super::CacheError::InvalidBeamMapping)
        ));
        assert_eq!(snapshot(&cache), duplicated);
    }
}
