//! The fused-versus-composed LayerNorm device match at the served width,
//! isolated in its own process.
//!
//! The test reads the served width from the committed checkpoint
//! configuration, so it stays with the model crate while the kernel it
//! exercises lives in the shared layers crate.

use std::path::PathBuf;

use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData};
use colcheia_executor::test_support;
use colcheia_layers::layernorm_direct::{decline_count, layer_norm, layernorm};
use colcheia_whisper::WhisperModelConfig;

/// The checkpoint directory through the serving binary's model-input
/// resolve; an absent model input reports the skip instead of failing.
fn checkpoint_directory() -> Option<PathBuf> {
    match test_support::checkpoint_directory_from_env() {
        Ok(Some(directory)) => Some(directory),
        Ok(None) => {
            eprintln!(
                "set {} to the checkpoint directory; ignoring",
                test_support::MODEL_VAR
            );
            None
        }
        Err(error) => panic!("{error}"),
    }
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
///   -e MODEL=/checkpoint \
///   -e ENGINE=whisper \
///   -e WHISPER_PROBE_MAX_RSS_BYTES=3221225472 \
///   -e WHISPER_PROBE_MAX_GTT_DELTA_BYTES=6442450944 \
///   -v "${MODEL}:/checkpoint:ro" \
///   -v "${XDG_CACHE_HOME_HOST}:/cache" \
///   -v "${WHISPER_REPO_HOST}:/repo:ro" \
///   -v "${WHISPER_TOOLING_HOST}:/tooling:ro" \
///   -v "${WHISPER_TARGET}/debug/deps:/test-bin:ro" \
///   "${WHISPER_IMAGE}" sh -c '
///     mkdir -p /cache/cubecl
///     python3 /tooling/whisper_memory_probe.py \
///       /tmp/whisper-memory.jsonl -- \
///       /test-bin/layernorm_device-<test-hash> \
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
    let checkpoint = checkpoint_directory().expect("the model input resolves");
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
