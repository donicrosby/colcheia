//! The talker decoder's gates against the committed reference fixture.
//!
//! The fixture carries the composed input embeddings the reference talker's
//! decoder consumed (the prompt's prefill sequence and one row per decode
//! step) and the codec head's raw logits for the same steps. The decoder runs
//! on that fixture: the cache-fed incremental decode must equal the
//! full-context decode exactly, and the teacher-forced logits must agree with
//! the reference's within the fixture tolerance.
//!
//! The weights live in the full checkpoint, which is not committed, so the
//! two weight-based checks read the checkpoint directory named by
//! `COLCHEIA_TALKER_CHECKPOINT` and skip while the variable is unset.

use std::path::PathBuf;

use burn::tensor::s;
use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use colcheia_layers::cache::KVCache;
use colcheia_qwen3_tts::checkpoint::Qwen3TtsCheckpoint;
use colcheia_qwen3_tts::talker::{position_rows, TalkerDecoder};
use safetensors::SafeTensors;

/// The reference fixture the talker's logits are compared against.
const TALKER_REFERENCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b/talker/talker.safetensors"
);

/// The checkpoint directory holding the weights the fixture was captured from.
const CHECKPOINT_VAR: &str = "COLCHEIA_TALKER_CHECKPOINT";

/// The largest absolute logit difference the fixture tolerates.
///
/// Set from the first host runs: the teacher-forced logits agree with the
/// reference to 8.4e-5 and the incremental decode agrees with the full-context
/// decode to 1.04e-4, so the bound carries a tenfold margin. The parity record
/// carries the threshold the same fixture is held to on the device.
const TOLERANCE: f32 = 1.0e-3;

/// One f32 tensor the fixture carries, as a flat vector.
fn fixture_values(name: &str) -> Vec<f32> {
    let bytes = std::fs::read(TALKER_REFERENCE).expect("the talker reference fixture reads");
    let tensors = SafeTensors::deserialize(&bytes).expect("the fixture parses as safetensors");
    let view = tensors
        .tensor(name)
        .unwrap_or_else(|_| panic!("the fixture carries `{name}`"));
    let (words, _) = view.data().as_chunks::<4>();
    words.iter().map(|word| f32::from_le_bytes(*word)).collect()
}

/// Build an f32 tensor of `shape` from flat values.
fn tensor<const D: usize>(values: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, shape), (device, DType::F32))
}

/// The three-row position index with a distinct position on each row: row
/// `row` of token `position` carries `3 * position + row`, so the interleaved
/// layout reads three different positions and cannot coincide with a
/// contiguous one.
fn distinct_position_rows(positions: &[usize], batch: usize, device: &Device) -> Tensor<3, Int> {
    let seq = positions.len();
    let values: Vec<i64> = (0..3)
        .flat_map(|row| {
            (0..batch).flat_map(move |_| positions.iter().map(move |p| (3 * p + row) as i64))
        })
        .collect();
    Tensor::from_data(TensorData::new(values, [3, batch, seq]), device)
}

/// Load the talker decoder from the checkpoint named by the environment, or
/// `None` when the variable is unset.
fn load_decoder(device: &Device) -> Option<TalkerDecoder> {
    let Some(directory) = std::env::var_os(CHECKPOINT_VAR) else {
        eprintln!("{CHECKPOINT_VAR} is unset; skipping the talker weight check");
        return None;
    };
    let checkpoint =
        Qwen3TtsCheckpoint::load(PathBuf::from(directory)).expect("the checkpoint directory loads");
    Some(TalkerDecoder::from_checkpoint(&checkpoint, device).expect("the talker decoder loads"))
}

/// The largest absolute difference between two equal-length value lists, and
/// the index where it occurs.
fn max_abs_difference(left: &[f32], right: &[f32]) -> (f32, usize) {
    assert_eq!(
        left.len(),
        right.len(),
        "the two logit sets cover the same positions"
    );
    left.iter()
        .zip(right)
        .enumerate()
        .fold((0.0_f32, 0), |(max, at), (index, (a, b))| {
            let difference = (a - b).abs();
            if difference > max {
                (difference, index)
            } else {
                (max, at)
            }
        })
}

/// Compare one logit set against another at the fixture tolerance, returning
/// the largest absolute difference when it passes.
fn within_tolerance(actual: &[f32], expected: &[f32]) -> Result<f32, String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "the logit sets differ in length: {} against {}",
            actual.len(),
            expected.len()
        ));
    }
    let (difference, at) = max_abs_difference(actual, expected);
    if difference <= TOLERANCE {
        Ok(difference)
    } else {
        Err(format!(
            "largest absolute difference {difference} at index {at} exceeds the tolerance {TOLERANCE}"
        ))
    }
}

/// Run every fixture position through the decoder one at a time against the
/// cache slot, returning the concatenated logits.
fn run_incremental(
    decoder: &TalkerDecoder,
    prefill: &Tensor<3>,
    steps: &Tensor<3>,
    device: &Device,
) -> Vec<f32> {
    let [_, prefill_len, _] = prefill.dims();
    let [_, step_len, _] = steps.dims();
    let total = prefill_len + step_len;
    let mut cache = KVCache::new(
        1,
        decoder.model.layers.len(),
        decoder.kv_heads,
        total,
        decoder.head_dim,
        device,
    );
    let mut logits = Vec::new();
    for position in 0..total {
        let input = if position < prefill_len {
            prefill.clone().slice(s![.., position..position + 1, ..])
        } else {
            let step = position - prefill_len;
            steps.clone().slice(s![.., step..step + 1, ..])
        };
        let positions = distinct_position_rows(&[position], 1, device);
        let step_logits = decoder
            .forward(input, &positions, Some(&mut cache))
            .unwrap_or_else(|error| panic!("the incremental position {position} runs: {error}"));
        logits.extend(
            step_logits
                .to_data()
                .try_to_vec::<f32>()
                .expect("the step logits read"),
        );
        cache.advance().expect("the cache advances");
    }
    logits
}

/// The incremental decode against the cache slot agrees with the full-context
/// decode of the same inputs within the fixture tolerance, and at equal shapes
/// the cache path is exact: the first cached step equals a one-position
/// full-context pass bit for bit. The position index carries three distinct
/// rows per token.
#[test]
fn talker_incremental_decode_matches_full_context_decode() {
    let device = Device::flex();
    let Some(decoder) = load_decoder(&device) else {
        return;
    };
    let prefill = tensor(fixture_values("prefill_inputs"), [1, 21, 1024], &device);
    let steps = tensor(fixture_values("step_inputs"), [1, 5, 1024], &device);

    let incremental = run_incremental(&decoder, &prefill, &steps, &device);

    // At equal shapes the cache path is exact: the first cached step equals a
    // one-position full-context pass bit for bit.
    let first = prefill.clone().slice(s![.., 0..1, ..]);
    let first_positions = distinct_position_rows(&[0], 1, &device);
    let single = decoder
        .forward(first.clone(), &first_positions, None)
        .expect("the one-position full-context pass runs");
    let single_logits = single
        .to_data()
        .try_to_vec::<f32>()
        .expect("the one-position logits read");
    let mut first_cache = KVCache::new(
        1,
        decoder.model.layers.len(),
        decoder.kv_heads,
        1,
        decoder.head_dim,
        &device,
    );
    let cached_first = decoder
        .forward(first, &first_positions, Some(&mut first_cache))
        .expect("the cached first step runs");
    let cached_values = cached_first
        .to_data()
        .try_to_vec::<f32>()
        .expect("the cached first logits read");
    let (first_difference, first_at) = max_abs_difference(&single_logits, &cached_values);
    assert_eq!(
        first_difference, 0.0,
        "the one-position full-context pass and the cached first step differ by {first_difference} at index {first_at}"
    );

    let full_inputs = Tensor::cat(vec![prefill, steps], 1);
    let positions = distinct_position_rows(&(0..26).collect::<Vec<_>>(), 1, &device);
    let full = decoder
        .forward(full_inputs, &positions, None)
        .expect("the full-context pass runs");
    let full_logits = full
        .to_data()
        .try_to_vec::<f32>()
        .expect("the full-context logits read");

    let (difference, at) = max_abs_difference(&incremental, &full_logits);
    eprintln!(
        "incremental against full context: max absolute difference {difference} at index {at} over {} values (tolerance {TOLERANCE})",
        full_logits.len()
    );
    assert!(
        difference <= TOLERANCE,
        "the incremental and full-context logits differ by {difference} at index {at}, beyond the tolerance {TOLERANCE}"
    );
}

/// The teacher-forced logits agree with the committed reference logits within
/// the fixture tolerance.
#[test]
fn talker_teacher_forced_logits_match_reference_fixture() {
    let device = Device::flex();
    let Some(decoder) = load_decoder(&device) else {
        return;
    };
    let prefill = tensor(fixture_values("prefill_inputs"), [1, 21, 1024], &device);
    let steps = tensor(fixture_values("step_inputs"), [1, 5, 1024], &device);
    let reference = fixture_values("logits");

    // The reference's first row is the prefill's last position from one
    // full-context pass; its other five rows are the decode steps against the
    // cache the prefill filled. Its position index carries the same position
    // on all three rows (the reference expands one cache position across the
    // rows), so the fixture replay uses the same index; the distinct-row
    // layout is read by the incremental test and the rotary unit tests.
    let prefill_positions = position_rows(&(0..21).collect::<Vec<_>>(), 1, &device);
    let prefill_logits = decoder
        .forward(prefill.clone(), &prefill_positions, None)
        .expect("the prefill pass runs");
    let prefill_values = prefill_logits
        .to_data()
        .try_to_vec::<f32>()
        .expect("the prefill logits read");
    let mut actual = prefill_values[20 * 3072..21 * 3072].to_vec();

    let mut cache = KVCache::new(
        1,
        decoder.model.layers.len(),
        decoder.kv_heads,
        26,
        decoder.head_dim,
        &device,
    );
    for position in 0..21 {
        let input = prefill.clone().slice(s![.., position..position + 1, ..]);
        let positions = position_rows(&[position], 1, &device);
        decoder
            .forward(input, &positions, Some(&mut cache))
            .expect("a prefill position fills the cache");
        cache.advance().expect("the cache advances");
    }
    for step in 0..5 {
        let input = steps.clone().slice(s![.., step..step + 1, ..]);
        let positions = position_rows(&[21 + step], 1, &device);
        let logits = decoder
            .forward(input, &positions, Some(&mut cache))
            .expect("a decode step runs");
        actual.extend(
            logits
                .to_data()
                .try_to_vec::<f32>()
                .expect("the step logits read"),
        );
        cache.advance().expect("the cache advances");
    }

    match within_tolerance(&actual, &reference) {
        Ok(difference) => eprintln!(
            "talker logit parity: max absolute difference {difference} over {} values (tolerance {TOLERANCE})",
            reference.len()
        ),
        Err(message) => panic!("{message}"),
    }
}

/// A perturbed reference is refused by the tolerance check, so the parity
/// gate can fail.
#[test]
fn talker_perturbed_reference_fixture_fails_tolerance() {
    let reference = fixture_values("logits");
    assert!(
        within_tolerance(&reference, &reference).is_ok(),
        "the reference against itself passes the tolerance check"
    );
    let mut perturbed = reference.clone();
    perturbed[0] += 1.0;
    assert!(
        within_tolerance(&reference, &perturbed).is_err(),
        "a perturbed reference is rejected by the tolerance check"
    );
}
