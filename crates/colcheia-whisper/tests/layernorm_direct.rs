//! The decline path's host proof and the constructor's epsilon binding: a
//! declined call runs burn's composed LayerNorm for that call and the
//! process-wide count steps by exactly one, on the host `flex` backend, with
//! no device. The count is process-wide, so the tests serialize on a lock and
//! every test reads a before/after difference; the documented gate runs the
//! binary with `--test-threads=1` as well.

use std::sync::Mutex;

use burn::nn::LayerNormConfig;
use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData};
use colcheia_whisper::layernorm_direct::{
    decline_count, layer_norm, layernorm, layernorm_with_attempt, LAYER_NORM_EPSILON,
};
use colcheia_whisper::WhisperModelConfig;

/// Serializes the decline tests: the count is process-wide, so a parallel
/// test's increment would race another test's before/after difference.
static COUNT_LOCK: Mutex<()> = Mutex::new(());

/// Deterministic `[2, 3, 8]` rows on the given backend.
fn rows(device: &Device) -> Tensor<3> {
    Tensor::from_data(
        TensorData::new(
            (0..48)
                .map(|index| index as f32 * 0.25 - 6.0)
                .collect::<Vec<f32>>(),
            [2, 3, 8],
        ),
        device,
    )
}

fn values(tensor: Tensor<3>) -> Vec<f32> {
    tensor.to_data().try_to_vec::<f32>().expect("f32 values")
}

/// The launch-decline branch, forced by construction: the injected attempt
/// returns `Err`, so the call runs burn's composed LayerNorm and the count
/// steps.
#[test]
fn decline_runs_composed_layernorm_and_counts() {
    let _guard = COUNT_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let device = Device::flex();
    let module = layer_norm(8, &device);
    let input = rows(&device);
    let expected = module.forward(input.clone());
    let before = decline_count();
    let out = layernorm_with_attempt(input, &module, &|_, _| {
        Err("the attempt declines, forced by construction".to_owned())
    });
    assert_eq!(
        decline_count() - before,
        1,
        "the decline increments the process-wide count by exactly one"
    );
    assert_eq!(
        values(out),
        values(expected),
        "the declined call returns burn's composed LayerNorm's output"
    );
}

/// The backend-decline branch: the real attempt on a non-CubeCL backend fails
/// the downcast (`BackendMismatch`), so the call runs burn's composed
/// LayerNorm.
#[test]
fn non_cubecl_backend_declines_and_counts() {
    let _guard = COUNT_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let device = Device::flex();
    let module = layer_norm(8, &device);
    let input = rows(&device);
    let expected = module.forward(input.clone());
    let before = decline_count();
    let out = layernorm(input, &module);
    assert_eq!(
        decline_count() - before,
        1,
        "the decline increments the process-wide count by exactly one"
    );
    assert_eq!(
        values(out),
        values(expected),
        "the declined call returns burn's composed LayerNorm's output"
    );
}

/// The fused formula in plain f64: the composed path's two-pass arithmetic
/// with gamma 1 and beta 0 (the constructor's initial values) and the
/// architecture's epsilon written here, not read from the constant.
fn fused_formula_f64(input: &[f32], extent: usize, epsilon: f64) -> Vec<f64> {
    input
        .chunks_exact(extent)
        .flat_map(|row| {
            let row: Vec<f64> = row.iter().map(|value| f64::from(*value)).collect();
            let n = extent as f64;
            let mean = row.iter().sum::<f64>() / n;
            let variance = row
                .iter()
                .map(|value| (value - mean) * (value - mean))
                .sum::<f64>()
                / n;
            let denominator = (variance + epsilon).sqrt();
            row.iter()
                .map(|value| (value - mean) / denominator)
                .collect::<Vec<f64>>()
        })
        .collect()
}

/// The constructor binds the architecture's epsilon: a module built through
/// it matches the fused formula evaluated in plain f64 with 1e-5 within F32
/// roundoff, and a module built with another epsilon does not. The tolerance
/// is 1e-5 absolute: the F32 chain (two means, the square, the root, the
/// divide) rounds each step to half an F32 ulp, about 3e-7 relative on these
/// O(1) values, so 1e-5 leaves an order of magnitude of headroom while the
/// 0.5-epsilon arm shifts the outputs by about a fifth of their magnitude,
/// four orders above the line.
#[test]
fn constructor_binds_the_architecture_epsilon() {
    let device = Device::flex();
    let input = rows(&device);
    let input_values = values(input.clone());
    let expected = fused_formula_f64(&input_values, 8, 1e-5);

    let module = layer_norm(8, &device);
    let out = values(module.forward(input.clone()));
    for (index, (got, want)) in out.iter().zip(&expected).enumerate() {
        assert!(
            (f64::from(*got) - want).abs() <= 1e-5,
            "element {index}: the constructor's module produced {got}, the f64 formula {want}"
        );
    }

    let other = LayerNormConfig::new(8).with_epsilon(0.5).init(&device);
    let out_other = values(other.forward(input));
    assert!(
        out_other
            .iter()
            .zip(&expected)
            .any(|(got, want)| (f64::from(*got) - want).abs() > 1e-5),
        "a module built with epsilon 0.5 must not match the 1e-5 formula"
    );

    // The constant the constructor applies is the architecture's 1e-5.
    assert_eq!(LAYER_NORM_EPSILON, 1e-5);
}

/// Run the fused kernel against burn's composed LayerNorm on representative
/// decoder row counts, reading dimensions from the committed checkpoint. The
/// memory probe starts from the measurement tooling mounted read-only at
/// `/tooling`:
///
/// ```sh
/// docker run --rm \
///   --device /dev/kfd --device /dev/dri \
///   --group-add video --group-add "${WHISPER_GPU_GID}" \
///   --memory=6g --memory-swap=6g \
///   --workdir /repo/crates/colcheia-whisper \
///   -e XDG_CACHE_HOME=/cache \
///   -e LD_LIBRARY_PATH=/opt/rocm/core-7.13/lib \
///   -e WHISPER_CHECKPOINT=/checkpoint \
///   -e WHISPER_PROBE_MAX_RSS_BYTES=3221225472 \
///   -e WHISPER_PROBE_MAX_GTT_DELTA_BYTES=6442450944 \
///   -v "${WHISPER_CHECKPOINT}:/checkpoint:ro" \
///   -v "${XDG_CACHE_HOME_HOST}:/cache" \
///   -v "${WHISPER_REPO_HOST}:/repo:ro" \
///   -v "${WHISPER_TOOLING_HOST}:/tooling:ro" \
///   -v "${WHISPER_TARGET}/debug/deps:/test-bin:ro" \
///   "${WHISPER_IMAGE}" sh -c '
///     mkdir -p /cache/cubecl
///     python3 /tooling/whisper_memory_probe.py \
///       /tmp/whisper-memory.jsonl -- \
///       /test-bin/layernorm_direct-<test-hash> \
///       device_fused_layernorm_matches_composed \
///       --exact --ignored --test-threads=1 --nocapture'
/// ```
#[test]
#[ignore = "requires a ROCm/HIP device and the memory-limited container invocation above"]
fn device_fused_layernorm_matches_composed() {
    let mut device = Device::rocm(0);
    device
        .configure(FloatDType::F16)
        .expect("configure device for the checkpoint dtype");
    let checkpoint = std::env::var_os("WHISPER_CHECKPOINT")
        .map(std::path::PathBuf::from)
        .expect("set WHISPER_CHECKPOINT to the checkpoint directory");
    let config = WhisperModelConfig::from_checkpoint_dir(checkpoint)
        .expect("the committed checkpoint config parses");
    let extent = config.d_model as usize;
    let mut module = layer_norm(extent, &device);
    let beta = module
        .beta
        .take()
        .expect("the architecture's LayerNorm has a beta");
    module.beta = Some(beta.map(|value| value + 0.125));

    for (shape_name, batch, rows) in [("one-row", 1, 1), ("prefill", 1, 7), ("batch-two", 2, 3)] {
        let elements = batch * rows * extent;
        let values = (0..elements)
            .map(|index| ((index * 37 % 1021) as f32 - 510.0) / 257.0)
            .collect::<Vec<_>>();
        let input = Tensor::<3>::from_data(
            TensorData::new(values, [batch, rows, extent]),
            (&device, DType::F16),
        );
        let composed = values_f32(module.forward(input.clone()));
        let before = decline_count();
        let fused = layernorm(input, &module);
        let after = decline_count();
        assert_eq!(
            after, before,
            "the fused call for {shape_name} must not decline"
        );
        let fused = values_f32(fused);
        assert_eq!(fused.len(), composed.len());

        let mut one_ulp_away = 0;
        let mut different = 0;
        let mut largest_difference = 0.0_f32;
        for (index, (got, expected)) in fused.iter().zip(&composed).enumerate() {
            assert!(
                got.is_finite(),
                "{shape_name} element {index} is not finite: {got}"
            );
            assert!(
                expected.is_finite(),
                "{shape_name} composed element {index} is not finite: {expected}"
            );
            let difference = (got - expected).abs();
            largest_difference = largest_difference.max(difference);
            let magnitude = got.abs().max(expected.abs());
            let ulp = f16_ulp(magnitude);
            assert!(
                difference <= ulp,
                "{shape_name} element {index}: fused {got}, composed {expected}, difference {difference}, one F16 ulp {ulp}"
            );
            if difference > 0.0 {
                different += 1;
                if difference == ulp {
                    one_ulp_away += 1;
                }
            }
        }
        println!(
            "layernorm_numerics: shape={shape_name} batch={batch} rows={rows} extent={extent} one_ulp_away_elements={one_ulp_away} different_elements={different} total_elements={} largest_abs_difference={largest_difference} decline_count_delta={}",
            fused.len(),
            after - before
        );
    }
}

fn values_f32(tensor: Tensor<3>) -> Vec<f32> {
    tensor
        .cast(FloatDType::F32)
        .to_data()
        .try_to_vec::<f32>()
        .expect("read back LayerNorm output as f32")
}

fn f16_ulp(magnitude: f32) -> f32 {
    if magnitude < 2.0_f32.powi(-14) {
        return 2.0_f32.powi(-24);
    }
    let exponent = ((magnitude.to_bits() >> 23) & 0xff) as i32 - 127;
    2.0_f32.powi(exponent - 10)
}
