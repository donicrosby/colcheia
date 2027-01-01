//! Incremental key/value state for autoregressive decoding.
//!
//! On the HIP backend at Burn `b4c723732f2819c5952df1a54b9f587b6a3e477a`,
//! `slice_assign` writes into and returns the destination tensor
//! (VERIFIED — `crates/burn-cubecl/src/ops/tensor.rs:269-275` and
//! `crates/burn-cubecl/src/kernel/index/slice_assign.rs:111-115,166-181`).
//! Whether that destination can be mutated in place depends on CubeTensor
//! ownership, so in-place aliasing remains ASSUMED; the decoder cache identity
//! conformance test compares cached and uncached logits.

use burn::tensor::module::AttentionCache;
use burn::tensor::{DType, Device, Int, Tensor, TensorData};

/// Pre-allocated self- and cross-attention state for incremental decoding.
///
/// The self-attention buffers are allocated at `batch` rows (one per beam
/// during beam decoding) and at the full positional capacity. A step reads a
/// layer's buffers through the smallest position bucket that holds the filled
/// length, so the attention extent changes only at the bucket ends. Each
/// layer's cross-attention keys and values are stored once, at batch 1 when the
/// encoder output is shared by every beam, and broadcast across the batch on
/// read.
#[derive(Debug)]
pub struct KVCache {
    self_keys: Vec<Tensor<4>>,
    self_values: Vec<Tensor<4>>,
    cross_keys: Vec<Option<Tensor<4>>>,
    cross_values: Vec<Option<Tensor<4>>>,
    buckets: Vec<usize>,
    batch: usize,
    len: usize,
    capacity: usize,
}

/// Ends of the decoder self-attention position buckets for a cache of
/// `capacity` positions: 16, 32, 64, 128 and 256 where each lies strictly below
/// `capacity`, then `capacity` itself, sorted ascending and deduplicated.
///
/// A step that has written `L` positions reads the smallest bucket end at
/// least `L`; every bucket is one fixed attention extent, so a decode meets a
/// new extent only at these boundaries. A 448-position decoder therefore reads
/// 16, 32, 64, 128, 256 and 448 positions.
pub fn position_bucket_ends(capacity: usize) -> Vec<usize> {
    let mut ends: Vec<usize> = [16, 32, 64, 128, 256]
        .into_iter()
        .filter(|&end| end < capacity)
        .collect();
    ends.push(capacity);
    ends.sort_unstable();
    ends.dedup();
    ends
}

/// The self-attention operands of one cache write.
///
/// `key` and `value` are the layer's buffers viewed at the bucket end that
/// holds the written position, `[batch, heads, bucket, head_dim]`.
///
/// `cache` is the fixed-depth attention cache the call reads: its `lengths`
/// tensor carries the filled length `L` as data and its `depth` is the bucket
/// end. The portable fallback builds the `[batch, heads, seq_q, bucket]`
/// boolean mask from `lengths` and masks every position at or beyond `L` — the
/// unfilled tail, whose values never reach the scores (VERIFIED —
/// `AttentionCache`, `crates/burn-tensor/src/tensor/module.rs:1322-1352`;
/// `attention_fallback_over_cache` and `hidden_keys`,
/// `crates/burn-backend/src/backend/ops/modules/attention.rs:156-189,230-274`;
/// and the dispatch to it in `crates/burn-cubecl/src/kernel/attention/base.rs:36-68`,
/// at the burn pin).
pub struct SelfAttentionStep {
    /// Bucket-sized view of the layer's key buffer.
    pub key: Tensor<4>,
    /// Bucket-sized view of the layer's value buffer.
    pub value: Tensor<4>,
    /// The fixed-depth attention cache that reads the filled prefix and masks
    /// the rest of the bucket.
    pub cache: AttentionCache,
}

impl KVCache {
    /// Allocate zero-filled self-attention buffers for `capacity`
    /// decoder positions, in the device's configured float dtype (F16 once the
    /// decoder is built or loaded).
    pub fn new(
        batch: usize,
        layers: usize,
        heads: usize,
        capacity: usize,
        head_dim: usize,
        device: &Device,
    ) -> Self {
        Self::allocate(
            batch,
            layers,
            heads,
            capacity,
            head_dim,
            device,
            device.settings().float_dtype.into(),
        )
    }

    pub fn allocate(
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
            buckets: position_bucket_ends(capacity),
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

    /// Ascending ends of the position buckets this cache reads through.
    pub fn bucket_ends(&self) -> &[usize] {
        &self.buckets
    }

    /// The bucket end that holds a step which has written `filled` positions:
    /// the smallest bucket end at least `filled`.
    pub fn bucket_end(&self, filled: usize) -> Result<usize, CacheError> {
        if filled == 0 {
            return Err(CacheError::InvalidSelfInput);
        }
        if filled > self.capacity {
            return Err(CacheError::CapacityExceeded {
                capacity: self.capacity,
            });
        }
        self.buckets
            .iter()
            .copied()
            .find(|&end| end >= filled)
            .ok_or(CacheError::CapacityExceeded {
                capacity: self.capacity,
            })
    }

    /// Commit the position written by the preceding decoder forward.
    pub fn advance(&mut self) -> Result<(), CacheError> {
        self.advance_by(1)
    }

    /// Commit the `positions` positions written by a prefix forward.
    ///
    /// The committed length must stay at or below the capacity; a block
    /// larger than the room left is refused by [`Self::write_self_prefix`]
    /// before any slot is written.
    pub fn advance_by(&mut self, positions: usize) -> Result<(), CacheError> {
        self.len = self
            .len
            .checked_add(positions)
            .filter(|end| *end <= self.capacity)
            .ok_or(CacheError::CapacityExceeded {
                capacity: self.capacity,
            })?;
        Ok(())
    }

    /// Overwrite every self-attention slot at or beyond `len` with `value`.
    ///
    /// The attention view is the bucket-sized `[0, bucket)` slice and its mask
    /// excludes every position at or beyond `len + 1`, so the unfilled slots
    /// sit inside the view and must not reach the result; the cache-length
    /// invariance property fills them with a non-zero finite value and requires
    /// the result to stay bitwise identical to a clean run. A zero fill does
    /// not discriminate — a zero key rounds quiet in F16.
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

    /// Return the slot to its fresh state: the committed length is zero, every
    /// unfilled self-attention position is re-filled with zero, and every
    /// layer's cross-attention cache is dropped so the next window's encoder
    /// output is stored anew. No state from a previous window survives the
    /// reset.
    pub fn reset(&mut self) -> Result<(), CacheError> {
        self.len = 0;
        for slot in &mut self.cross_keys {
            *slot = None;
        }
        for slot in &mut self.cross_values {
            *slot = None;
        }
        self.fill_unfilled_self_slots(0.0)
    }

    /// Write one position into `layer`'s self-attention buffers and return the
    /// bucket-sized view and the fixed-depth attention cache for the step.
    ///
    /// The position lands at the committed length. The returned view covers
    /// `[0, bucket)` where `bucket` is the smallest bucket end at least the new
    /// length, and the returned attention cache carries the new length as its
    /// `lengths` data with `bucket` as its `depth`. Call [`Self::advance`]
    /// after the decoder forward succeeds.
    pub fn write_self(
        &mut self,
        layer: usize,
        key: Tensor<4>,
        value: Tensor<4>,
    ) -> Result<SelfAttentionStep, CacheError> {
        let [batch, heads, positions, head_dim] = key.dims();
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
        let bucket = self.bucket_end(end)?;
        let Some(keys) = self.self_keys.get_mut(layer) else {
            return Err(CacheError::InvalidLayer { layer });
        };
        let Some(values) = self.self_values.get_mut(layer) else {
            return Err(CacheError::InvalidLayer { layer });
        };
        if positions != 1
            || batch != keys.dims()[0]
            || heads != keys.dims()[1]
            || head_dim != keys.dims()[3]
        {
            return Err(CacheError::InvalidSelfInput);
        }
        let device = keys.device();
        let start = self.len;
        *keys = keys
            .clone()
            .slice_assign([0..batch, 0..heads, start..end, 0..head_dim], key);
        *values = values
            .clone()
            .slice_assign([0..batch, 0..heads, start..end, 0..head_dim], value);
        let lengths = Tensor::<1, Int>::from_data(
            TensorData::new(vec![end as i64; self.batch], [self.batch]),
            &device,
        );
        Ok(SelfAttentionStep {
            key: keys.clone().narrow(2, 0, bucket),
            value: values.clone().narrow(2, 0, bucket),
            cache: AttentionCache::new(lengths, bucket),
        })
    }

    /// Write `positions` positions into `layer`'s self-attention buffers and
    /// return the bucket-sized view and the fixed-depth attention cache for
    /// the forward pass that reads them.
    ///
    /// The block lands at the committed length, `[len, len + positions)`, with
    /// no gap. The returned view covers `[0, bucket)` where `bucket` is the
    /// smallest bucket end at least the new length, and the returned attention
    /// cache carries the new length as its `lengths` data with `bucket` as its
    /// `depth`, so every slot past the block is masked out of the result. The
    /// write does not advance the cache: call [`Self::advance_by`] with
    /// `positions` after the decoder forward succeeds. Any positive number of
    /// positions is accepted while the block fits the capacity.
    pub fn write_self_prefix(
        &mut self,
        layer: usize,
        key: Tensor<4>,
        value: Tensor<4>,
    ) -> Result<SelfAttentionStep, CacheError> {
        let [batch, heads, positions, head_dim] = key.dims();
        if positions == 0 || value.dims() != key.dims() {
            return Err(CacheError::InvalidSelfInput);
        }
        let end = self
            .len
            .checked_add(positions)
            .filter(|end| *end <= self.capacity)
            .ok_or(CacheError::CapacityExceeded {
                capacity: self.capacity,
            })?;
        let bucket = self.bucket_end(end)?;
        let Some(keys) = self.self_keys.get_mut(layer) else {
            return Err(CacheError::InvalidLayer { layer });
        };
        let Some(values) = self.self_values.get_mut(layer) else {
            return Err(CacheError::InvalidLayer { layer });
        };
        if batch != keys.dims()[0] || heads != keys.dims()[1] || head_dim != keys.dims()[3] {
            return Err(CacheError::InvalidSelfInput);
        }
        let device = keys.device();
        let start = self.len;
        *keys = keys
            .clone()
            .slice_assign([0..batch, 0..heads, start..end, 0..head_dim], key);
        *values = values
            .clone()
            .slice_assign([0..batch, 0..heads, start..end, 0..head_dim], value);
        let lengths = Tensor::<1, Int>::from_data(
            TensorData::new(vec![end as i64; self.batch], [self.batch]),
            &device,
        );
        Ok(SelfAttentionStep {
            key: keys.clone().narrow(2, 0, bucket),
            value: values.clone().narrow(2, 0, bucket),
            cache: AttentionCache::new(lengths, bucket),
        })
    }

    /// Return the layer's cross-attention keys and values, broadcast to the
    /// cache's batch when they were stored from a single shared encoder output.
    ///
    /// The broadcast is a stride-0 metadata view (`Tensor::expand`), not a copy.
    pub fn cross(&self, layer: usize) -> Result<Option<(Tensor<4>, Tensor<4>)>, CacheError> {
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

    pub fn store_cross(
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
    fn cache_write_views_the_bucket_holding_the_new_position() {
        let device = Device::flex();
        let mut cache = KVCache::allocate(1, 1, 1, 3, 2, &device, DType::F32);

        let first_key =
            Tensor::from_data(TensorData::new(vec![1.0_f32, 2.0], [1, 1, 1, 2]), &device);
        let first_value =
            Tensor::from_data(TensorData::new(vec![3.0_f32, 4.0], [1, 1, 1, 2]), &device);
        let first = cache
            .write_self(0, first_key, first_value)
            .expect("first cache write");

        assert_eq!(
            first.key.dims(),
            [1, 1, 3, 2],
            "capacity 3 is its own bucket"
        );
        assert_eq!(
            first.key.to_data().try_to_vec::<f32>().expect("key values"),
            vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            "the written position is at the front of the bucket view"
        );
        assert_eq!(
            first
                .value
                .to_data()
                .try_to_vec::<f32>()
                .expect("value values"),
            vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(first.cache.depth, 3);
        assert_eq!(
            first
                .cache
                .lengths
                .to_data()
                .try_to_vec::<i32>()
                .expect("lengths"),
            vec![1]
        );
        assert_eq!(cache.len(), 0, "writing does not advance the cache");

        cache.advance().expect("first advance");
        let second_key =
            Tensor::from_data(TensorData::new(vec![5.0_f32, 6.0], [1, 1, 1, 2]), &device);
        let second_value =
            Tensor::from_data(TensorData::new(vec![7.0_f32, 8.0], [1, 1, 1, 2]), &device);
        let second = cache
            .write_self(0, second_key, second_value)
            .expect("second cache write");

        assert_eq!(second.key.dims(), [1, 1, 3, 2]);
        assert_eq!(
            second
                .key
                .to_data()
                .try_to_vec::<f32>()
                .expect("key values"),
            vec![1.0, 2.0, 5.0, 6.0, 0.0, 0.0]
        );
        assert_eq!(
            second
                .value
                .to_data()
                .try_to_vec::<f32>()
                .expect("value values"),
            vec![3.0, 4.0, 7.0, 8.0, 0.0, 0.0]
        );
        assert_eq!(
            second
                .cache
                .lengths
                .to_data()
                .try_to_vec::<i32>()
                .expect("lengths"),
            vec![2]
        );
        assert_eq!(cache.len(), 1, "writing does not advance the cache");
    }

    #[test]
    fn bucket_ends_keep_the_power_of_two_ends_below_the_capacity() {
        use super::position_bucket_ends;

        assert_eq!(position_bucket_ends(1), vec![1]);
        assert_eq!(position_bucket_ends(16), vec![16]);
        assert_eq!(position_bucket_ends(17), vec![16, 17]);
        assert_eq!(position_bucket_ends(32), vec![16, 32]);
        assert_eq!(position_bucket_ends(48), vec![16, 32, 48]);
        assert_eq!(position_bucket_ends(100), vec![16, 32, 64, 100]);
        assert_eq!(position_bucket_ends(256), vec![16, 32, 64, 128, 256]);
        assert_eq!(position_bucket_ends(448), vec![16, 32, 64, 128, 256, 448]);
        assert_eq!(position_bucket_ends(512), vec![16, 32, 64, 128, 256, 512]);

        let device = Device::flex();
        let cache = KVCache::allocate(1, 1, 1, 448, 1, &device, DType::F32);
        assert_eq!(cache.bucket_ends(), [16, 32, 64, 128, 256, 448]);
        let mut expected = 16usize;
        for filled in 1..=448 {
            if filled > expected {
                expected = *cache
                    .bucket_ends()
                    .iter()
                    .find(|&&end| end >= filled)
                    .expect("a bucket holds every length up to the capacity");
            }
            assert_eq!(
                cache.bucket_end(filled).expect("bucket end"),
                expected,
                "length {filled} reads the smallest bucket end at least it"
            );
        }
        assert!(matches!(
            cache.bucket_end(449),
            Err(super::CacheError::CapacityExceeded { capacity: 448 })
        ));
        assert!(matches!(
            cache.bucket_end(0),
            Err(super::CacheError::InvalidSelfInput)
        ));
    }

    #[test]
    fn self_write_views_each_bucket_end_and_masks_the_unfilled_tail() {
        let device = Device::flex();
        let mut cache = KVCache::allocate(1, 1, 2, 48, 1, &device, DType::F32);
        assert_eq!(cache.bucket_ends(), [16, 32, 48]);

        for position in 0..48usize {
            let filled = position + 1;
            let bucket = match filled {
                1..=16 => 16,
                17..=32 => 32,
                _ => 48,
            };
            let key = Tensor::from_data(
                TensorData::new(vec![position as f32, -(position as f32)], [1, 2, 1, 1]),
                &device,
            );
            let value = Tensor::from_data(
                TensorData::new(vec![100.0_f32 + position as f32; 2], [1, 2, 1, 1]),
                &device,
            );
            let step = cache
                .write_self(0, key, value)
                .expect("self write at every length");

            assert_eq!(
                step.key.dims(),
                [1, 2, bucket, 1],
                "length {filled} hands attention a bucket-sized view"
            );
            assert_eq!(step.cache.depth, bucket);
            assert_eq!(
                step.cache
                    .lengths
                    .to_data()
                    .try_to_vec::<i32>()
                    .expect("lengths"),
                vec![filled as i32]
            );
            let keys = step.key.to_data().try_to_vec::<f32>().expect("key view");
            assert_eq!(keys.len(), 2 * bucket);
            for written in 0..filled {
                assert_eq!(keys[written], written as f32, "head 0 slot {written}");
                assert_eq!(
                    keys[bucket + written],
                    -(written as f32),
                    "head 1 slot {written}"
                );
            }
            for tail in filled..bucket {
                assert_eq!(keys[tail], 0.0, "unfilled head-0 slot {tail} stays clean");
                assert_eq!(
                    keys[bucket + tail],
                    0.0,
                    "unfilled head-1 slot {tail} stays clean"
                );
            }
            cache.advance().expect("advance after each write");
        }
        assert_eq!(cache.len(), 48);
    }

    #[test]
    fn prefix_write_views_the_full_bucket_and_masks_the_unfilled_tail() {
        let device = Device::flex();
        let mut cache = KVCache::allocate(1, 1, 2, 48, 1, &device, DType::F32);
        assert_eq!(cache.bucket_ends(), [16, 32, 48]);

        let prefix = 5usize;
        let keys: Vec<f32> = (0..2 * prefix).map(|slot| slot as f32 + 1.0).collect();
        let values: Vec<f32> = keys.iter().map(|key| key + 100.0).collect();
        let key = Tensor::from_data(TensorData::new(keys.clone(), [1, 2, prefix, 1]), &device);
        let value = Tensor::from_data(TensorData::new(values.clone(), [1, 2, prefix, 1]), &device);
        let step = cache
            .write_self_prefix(0, key, value)
            .expect("prefix write inside the first bucket");

        assert_eq!(
            step.key.dims(),
            [1, 2, 16, 1],
            "the view is the bucket that holds the written block"
        );
        assert_eq!(step.cache.depth, 16);
        assert_eq!(
            step.cache
                .lengths
                .to_data()
                .try_to_vec::<i32>()
                .expect("lengths"),
            vec![prefix as i32],
            "lengths carry the filled count so attention masks the unfilled tail"
        );
        for (label, tensor, expected) in
            [("key", &step.key, &keys), ("value", &step.value, &values)]
        {
            let viewed = tensor.to_data().try_to_vec::<f32>().expect("bucket view");
            for head in 0..2 {
                for slot in 0..16 {
                    let got = viewed[head * 16 + slot];
                    if slot < prefix {
                        assert_eq!(
                            got,
                            expected[head * prefix + slot],
                            "{label} head {head} slot {slot}"
                        );
                    } else {
                        assert_eq!(
                            got, 0.0,
                            "unfilled {label} head {head} slot {slot} stays zero"
                        );
                    }
                }
            }
        }
        assert_eq!(cache.len(), 0, "a prefix write does not advance the cache");

        cache.advance_by(prefix).expect("commit the prefix");
        assert_eq!(cache.len(), prefix);

        let next_key =
            Tensor::from_data(TensorData::new(vec![7.0_f32, 8.0], [1, 2, 1, 1]), &device);
        let next_value =
            Tensor::from_data(TensorData::new(vec![9.0_f32, 10.0], [1, 2, 1, 1]), &device);
        let step = cache
            .write_self(0, next_key, next_value)
            .expect("a step after the prefix lands at the committed length");
        let viewed = step
            .key
            .to_data()
            .try_to_vec::<f32>()
            .expect("key view after the prefix");
        assert_eq!(
            viewed[prefix], 7.0,
            "the next write lands right after the block"
        );
        assert_eq!(viewed[16 + prefix], 8.0, "second head after the block");
        assert_eq!(
            step.cache
                .lengths
                .to_data()
                .try_to_vec::<i32>()
                .expect("lengths"),
            vec![(prefix + 1) as i32]
        );
    }

    #[test]
    fn prefix_write_places_the_block_at_a_bucket_end_and_refuses_past_capacity() {
        let device = Device::flex();
        let mut cache = KVCache::allocate(1, 1, 1, 32, 1, &device, DType::F32);
        assert_eq!(cache.bucket_ends(), [16, 32]);

        let key16 = Tensor::from_data(
            TensorData::new(
                (0..16).map(|slot| slot as f32).collect::<Vec<_>>(),
                [1, 1, 16, 1],
            ),
            &device,
        );
        let step = cache
            .write_self_prefix(0, key16.clone(), key16)
            .expect("a block that fills the first bucket exactly");
        assert_eq!(step.key.dims(), [1, 1, 16, 1]);
        assert_eq!(
            step.cache
                .lengths
                .to_data()
                .try_to_vec::<i32>()
                .expect("lengths"),
            vec![16]
        );
        cache.advance_by(16).expect("commit the full bucket");
        assert_eq!(cache.len(), 16);

        let too_long =
            Tensor::from_data(TensorData::new(vec![1.0_f32; 17], [1, 1, 17, 1]), &device);
        assert!(matches!(
            cache.write_self_prefix(0, too_long.clone(), too_long),
            Err(super::CacheError::CapacityExceeded { capacity: 32 })
        ));
        assert_eq!(
            cache.len(),
            16,
            "a refused write leaves the cache untouched"
        );

        let key2 = Tensor::from_data(TensorData::new(vec![1.0_f32, 2.0], [1, 1, 2, 1]), &device);
        let step = cache
            .write_self_prefix(0, key2.clone(), key2)
            .expect("a block crossing the bucket end views the larger bucket");
        assert_eq!(step.key.dims(), [1, 1, 32, 1]);
        assert_eq!(step.cache.depth, 32);
        assert_eq!(
            step.cache
                .lengths
                .to_data()
                .try_to_vec::<i32>()
                .expect("lengths"),
            vec![18]
        );
        let viewed = step.key.to_data().try_to_vec::<f32>().expect("key view");
        assert_eq!(viewed[0], 0.0);
        assert_eq!(viewed[15], 15.0);
        assert_eq!(viewed[16], 1.0);
        assert_eq!(viewed[17], 2.0);
        assert_eq!(viewed[18], 0.0);
        cache.advance_by(2).expect("commit the crossing block");
        assert_eq!(cache.len(), 18);
        assert!(matches!(
            cache.advance_by(15),
            Err(super::CacheError::CapacityExceeded { capacity: 32 })
        ));
        assert_eq!(cache.len(), 18, "a refused advance leaves the length alone");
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
    fn reset_drops_every_layers_cross_attention_cache() {
        let device = Device::flex();
        let mut cache = KVCache::allocate(1, 2, 1, 3, 1, &device, DType::F32);

        for layer in 0..2 {
            let key = Tensor::from_data(
                TensorData::new(vec![1.0_f32 + layer as f32, 2.0], [1, 1, 2, 1]),
                &device,
            );
            let value = Tensor::from_data(
                TensorData::new(vec![3.0_f32 + layer as f32, 4.0], [1, 1, 2, 1]),
                &device,
            );
            cache.store_cross(layer, key, value).expect("store cross");
            assert!(cache.cross(layer).expect("read cross").is_some());
        }

        cache.reset().expect("reset the slot");

        for layer in 0..2 {
            assert!(
                cache.cross(layer).expect("read cross").is_none(),
                "a reset drops layer {layer}'s previous-window cross-attention"
            );
        }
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
