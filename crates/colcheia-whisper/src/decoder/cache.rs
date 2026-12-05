//! Incremental key/value state for the Whisper decoder.
//!
//! On the HIP backend at Burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
//! `slice_assign` writes into and returns the destination tensor
//! (VERIFIED — `crates/burn-cubecl/src/ops/tensor.rs:269-275` and
//! `crates/burn-cubecl/src/kernel/index/slice_assign.rs:111-115,166-181`).
//! Whether that destination can be mutated in place depends on CubeTensor
//! ownership, so in-place aliasing remains ASSUMED; the decoder cache identity
//! conformance test compares cached and uncached logits.

use burn::tensor::{DType, Device, Tensor};

use crate::config::WhisperModelConfig;

/// Pre-allocated self- and cross-attention state for incremental decoding.
#[derive(Debug)]
pub struct KVCache {
    self_keys: Vec<Tensor<4>>,
    self_values: Vec<Tensor<4>>,
    cross_keys: Vec<Option<Tensor<4>>>,
    cross_values: Vec<Option<Tensor<4>>>,
    len: usize,
    capacity: usize,
}

impl KVCache {
    /// Allocate zero-filled self-attention buffers for `config.max_target_positions`
    /// decoder positions.
    pub fn new(batch: usize, device: &Device, config: &WhisperModelConfig) -> Self {
        Self::allocate(
            batch,
            config.decoder_layers as usize,
            config.decoder_attention_heads as usize,
            config.max_target_positions as usize,
            config.decoder_head_dim(),
            device,
            DType::F16,
        )
    }

    fn allocate(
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
            len: 0,
            capacity,
        }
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

    pub(super) fn cross(&self, layer: usize) -> Result<Option<(Tensor<4>, Tensor<4>)>, CacheError> {
        let Some(key) = self.cross_keys.get(layer) else {
            return Err(CacheError::InvalidLayer { layer });
        };
        let Some(value) = self.cross_values.get(layer) else {
            return Err(CacheError::InvalidLayer { layer });
        };
        Ok(key.clone().zip(value.clone()))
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
        if key.dims() != value.dims() {
            return Err(CacheError::InvalidCrossInput);
        }
        *cross_key = Some(key);
        *cross_value = Some(value);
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
        (&device, DType::F16),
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
}
