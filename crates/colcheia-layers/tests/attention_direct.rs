//! The decline path's host proof: a declined call runs burn's attention for
//! that call and the process-wide count steps by exactly one, on the host
//! `flex` backend, with no device. The count is process-wide, so the tests
//! serialize on a lock and every test reads a before/after difference; the
//! documented gate runs the binary with `--test-threads=1` as well.

use std::sync::Mutex;

use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Device, Tensor, TensorData};
use colcheia_layers::attention_direct::{
    attention, attention_with_attempt, decline_count, AttentionInputs,
};

/// Serializes the decline tests: the count is process-wide, so a parallel
/// test's increment would race another test's before/after difference.
static COUNT_LOCK: Mutex<()> = Mutex::new(());

/// Deterministic `[1, 2, 3, 4]` query, key and value on the host backend.
fn inputs() -> (Tensor<4>, Tensor<4>, Tensor<4>) {
    let device = Device::flex();
    let values = |start: f32| {
        Tensor::from_data(
            TensorData::new(
                (0..24)
                    .map(|index| start + index as f32 * 0.25)
                    .collect::<Vec<f32>>(),
                [1, 2, 3, 4],
            ),
            &device,
        )
    };
    (values(0.0), values(1.0), values(2.0))
}

fn values(tensor: Tensor<4>) -> Vec<f32> {
    tensor.to_data().try_to_vec::<f32>().expect("f32 values")
}

/// The launch-decline branch, forced by construction: the injected attempt
/// returns `Err`, so the call runs burn's attention and the count steps.
#[test]
fn decline_runs_burn_attention_and_counts() {
    let _guard = COUNT_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let (query, key, value) = inputs();
    let options = AttentionModuleOptions::default();
    let expected = burn::tensor::module::attention(
        query.clone(),
        key.clone(),
        value.clone(),
        None,
        None,
        None,
        options,
    );
    let before = decline_count();
    let out = attention_with_attempt(
        AttentionInputs {
            query,
            key,
            value,
            mask: None,
            attn_bias: None,
            cache: None,
        },
        options,
        &|_, _, _, _| Err("the attempt declines, forced by construction".to_owned()),
    );
    assert_eq!(
        decline_count() - before,
        1,
        "the decline increments the process-wide count by exactly one"
    );
    assert_eq!(
        values(out),
        values(expected),
        "the declined call returns burn's attention's output"
    );
}

/// The served-check branch: an attention bias is declined before the attempt
/// runs, and burn's attention serves the bias.
#[test]
fn bias_declines_to_burn_attention_and_counts() {
    let _guard = COUNT_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let (query, key, value) = inputs();
    let device = Device::flex();
    let bias = Tensor::from_data(
        TensorData::new(
            (0..18)
                .map(|index| index as f32 * 0.125)
                .collect::<Vec<f32>>(),
            [1, 2, 3, 3],
        ),
        &device,
    );
    let options = AttentionModuleOptions::default();
    let expected = burn::tensor::module::attention(
        query.clone(),
        key.clone(),
        value.clone(),
        None,
        Some(bias.clone()),
        None,
        options,
    );
    let before = decline_count();
    let out = attention_with_attempt(
        AttentionInputs {
            query,
            key,
            value,
            mask: None,
            attn_bias: Some(bias),
            cache: None,
        },
        options,
        &|_, _, _, _| panic!("the served-check declines before the attempt runs"),
    );
    assert_eq!(
        decline_count() - before,
        1,
        "the decline increments the process-wide count by exactly one"
    );
    assert_eq!(
        values(out),
        values(expected),
        "the declined call returns burn's attention's output, bias included"
    );
}

/// The inputs-decline branch: the real attempt on a non-CubeCL backend fails
/// the downcast (`BackendMismatch`), so the call runs burn's attention.
#[test]
fn non_cubecl_backend_declines_and_counts() {
    let _guard = COUNT_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let (query, key, value) = inputs();
    let options = AttentionModuleOptions::default();
    let expected = burn::tensor::module::attention(
        query.clone(),
        key.clone(),
        value.clone(),
        None,
        None,
        None,
        options,
    );
    let before = decline_count();
    let out = attention(
        AttentionInputs {
            query,
            key,
            value,
            mask: None,
            attn_bias: None,
            cache: None,
        },
        options,
    );
    assert_eq!(
        decline_count() - before,
        1,
        "the decline increments the process-wide count by exactly one"
    );
    assert_eq!(
        values(out),
        values(expected),
        "the declined call returns burn's attention's output"
    );
}
