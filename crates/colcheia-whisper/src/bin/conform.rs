//! The conformance harness binary (`openspec/specs/conformance-harness/spec.md`).
//!
//! Conformance subcommands print a JSON summary to stdout, write their candidate tensor under
//! `results/raw/<subcommand>/<run-id>/`, and exit nonzero on failure:
//!
//! * `golden`   — §6.1: the F16 encoder against the torch fp32 reference on the
//!   committed golden mel, with the torch F16 output as the tolerance baseline.
//! * `frontend` — §6.2: the f32 log-mel frontend against the torch fp64
//!   reference, with the torch fp32 output as the baseline.
//! * `property` — §6.3: determinism, no non-finite values, and batch invariance on a short mel.
//! * `loader --check-all-keys` — proves both loader passes account for all checkpoint tensors.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use burn::tensor::{DType, Device, FloatDType, Int, Tensor, TensorData};
use colcheia_whisper::{
    beam_decode, decode_transcript, greedy_decode, guard_config_provenance, load_decoder,
    load_decoder_report, load_encoder, load_encoder_report, KVCache, WhisperCheckpointConfig,
    WhisperDecoder, WhisperFrontend, WhisperModelConfig, WhisperPreprocessorConfig,
};

/// The short (2 s) mel used by the property tests: 200 frames -> 100 positions.
const SHORT_FRAMES: usize = 200;
const SHORT_POSITIONS: usize = 100;
const SHORT_BATCH: usize = 16;
/// The RFE denominator epsilon (spec §6.1).
const RFE_EPSILON: f64 = 1e-8;
/// The reference's effective length penalty: transformers 4.57.3's
/// `GenerationConfig` class default (`configuration_utils.py:365`), absent from
/// the checkpoint's `generation_config.json` and recorded as `length_penalty`
/// in every beam entry of `golden/PROVENANCE.json`.
const REFERENCE_LENGTH_PENALTY: f32 = 1.0;
/// The per-token normalized-score bound of the beam conformance rule.
const BEAM_SCORE_TOLERANCE: f64 = 1e-3;
/// The usage line every argument error prints before exiting with code 2.
const USAGE: &str = "usage: whisper-conform <golden|frontend|property|loader --check-all-keys|decoder-golden [--layers DIR]|decoder-golden-incremental|decoder-cache-identity [--beams <width>]|decoder-greedy|decoder-beam <width>|decoder-batch-invariance>";

/// The expected encoder and frontend shapes, read from the configuration record.
#[derive(Clone, Copy)]
struct Shapes {
    /// Encoder output positions, `config.max_source_positions`.
    encoder_rows: usize,
    /// Encoder output width, `config.d_model`.
    encoder_cols: usize,
    /// Frontend mel bands, `config.num_mel_bins`.
    frontend_rows: usize,
    /// Frontend frames for the committed window; the stem halves the frame
    /// axis once, so the mel carries twice the encoder's positions.
    frontend_cols: usize,
}

impl Shapes {
    fn from_config(config: &WhisperModelConfig) -> Self {
        let encoder_rows = config.max_source_positions as usize;
        Self {
            encoder_rows,
            encoder_cols: config.d_model as usize,
            frontend_rows: config.num_mel_bins as usize,
            frontend_cols: encoder_rows * 2,
        }
    }
}

/// The checkpoint's model configuration, built from the `WHISPER_CHECKPOINT` directory.
fn checkpoint_config() -> Result<WhisperModelConfig, String> {
    let directory = env::var_os("WHISPER_CHECKPOINT")
        .map(PathBuf::from)
        .ok_or("set WHISPER_CHECKPOINT to the checkpoint directory")?;
    WhisperModelConfig::from_checkpoint_dir(&directory).map_err(|error| error.to_string())
}

/// The checkpoint's preprocessor configuration, built from the `WHISPER_CHECKPOINT` directory.
fn checkpoint_preprocessor() -> Result<WhisperPreprocessorConfig, String> {
    let directory = env::var_os("WHISPER_CHECKPOINT")
        .map(PathBuf::from)
        .ok_or("set WHISPER_CHECKPOINT to the checkpoint directory")?;
    WhisperPreprocessorConfig::from_checkpoint_dir(&directory).map_err(|error| error.to_string())
}

/// The checkpoint's model and generation records, built from the `WHISPER_CHECKPOINT` directory.
fn checkpoint_record() -> Result<WhisperCheckpointConfig, String> {
    let directory = env::var_os("WHISPER_CHECKPOINT")
        .map(PathBuf::from)
        .ok_or("set WHISPER_CHECKPOINT to the checkpoint directory")?;
    WhisperCheckpointConfig::from_checkpoint_dir(&directory).map_err(|error| error.to_string())
}

/// Resolve the golden root from its environment override or the default directory.
fn golden_root() -> PathBuf {
    env::var_os("CONFORM_GOLDEN_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("golden"))
}

/// Select fixture provenance first, then root provenance, preserving the fixture path on absence.
fn provenance_path(golden_directory: &Path, golden_root: &Path) -> PathBuf {
    let fixture_provenance = golden_directory.join("PROVENANCE.json");
    if fixture_provenance.is_file() {
        return fixture_provenance;
    }

    let root_provenance = golden_root.join("PROVENANCE.json");
    if root_provenance.is_file() {
        root_provenance
    } else {
        fixture_provenance
    }
}

/// Refuse a run when the checkpoint's `config.json` is not the golden fixture's.
///
/// The guard reads the selected golden provenance's `config_sha256` (or the pinned value
/// while the field is absent) and compares it against the checkpoint's `config.json`
/// before any sub-test runs a forward. Without `WHISPER_CHECKPOINT` there is nothing
/// to guard; the sub-test's own argument check reports the missing variable.
fn enforce_config_provenance() -> Result<(), String> {
    let Some(directory) = env::var_os("WHISPER_CHECKPOINT").map(PathBuf::from) else {
        return Ok(());
    };
    let provenance = provenance_path(&golden_dir(), &golden_root());
    guard_config_provenance(directory.join("config.json"), &provenance)
        .map_err(|error| error.to_string())
}

enum ConformMode {
    Golden(Option<PathBuf>),
    Frontend,
    Property,
    Loader,
    DecoderGolden(Option<PathBuf>),
    DecoderGoldenIncremental,
    DecoderCacheIdentity(Option<usize>),
    DecoderGreedy,
    DecoderBeam(usize),
    DecoderBatchInvariance,
}

/// Parse a beam width argument: a decimal integer of at least 1.
fn parse_beam_width(argument: Option<&str>) -> Option<usize> {
    argument?.parse::<usize>().ok().filter(|&width| width >= 1)
}

/// Parse `decoder-cache-identity`'s arguments after the sub-test's word: no
/// argument is the one-row form, and `--beams <width>` runs at `width` rows.
fn parse_cache_identity_args(arguments: &[String]) -> Option<Option<usize>> {
    match arguments {
        [] => Some(None),
        [flag, width] if flag == "--beams" => parse_beam_width(Some(width)).map(Some),
        _ => None,
    }
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let subcommand = args.next().unwrap_or_default();
    let mode = match subcommand.as_str() {
        "golden" => match args.next() {
            Some(flag) if flag == "--layers" => match args.next() {
                Some(path) if args.next().is_none() => {
                    ConformMode::Golden(Some(PathBuf::from(path)))
                }
                _ => {
                    eprintln!("usage: whisper-conform golden [--layers DIR]");
                    return ExitCode::from(2);
                }
            },
            None => ConformMode::Golden(None),
            Some(_) => {
                eprintln!("usage: whisper-conform golden [--layers DIR]");
                return ExitCode::from(2);
            }
        },
        "frontend" if args.next().is_none() => ConformMode::Frontend,
        "property" if args.next().is_none() => ConformMode::Property,
        "loader" if args.next().as_deref() == Some("--check-all-keys") && args.next().is_none() => {
            ConformMode::Loader
        }
        "decoder-golden" => match args.next() {
            Some(flag) if flag == "--layers" => match args.next() {
                Some(path) if args.next().is_none() => {
                    ConformMode::DecoderGolden(Some(PathBuf::from(path)))
                }
                _ => {
                    eprintln!("usage: whisper-conform decoder-golden [--layers DIR]");
                    return ExitCode::from(2);
                }
            },
            None => ConformMode::DecoderGolden(None),
            Some(_) => {
                eprintln!("usage: whisper-conform decoder-golden [--layers DIR]");
                return ExitCode::from(2);
            }
        },
        "decoder-golden-incremental" if args.next().is_none() => {
            ConformMode::DecoderGoldenIncremental
        }
        "decoder-cache-identity" => {
            let remaining: Vec<String> = args.collect();
            match parse_cache_identity_args(&remaining) {
                Some(num_beams) => ConformMode::DecoderCacheIdentity(num_beams),
                None => {
                    eprintln!("{USAGE}");
                    return ExitCode::from(2);
                }
            }
        }
        "decoder-greedy" if args.next().is_none() => ConformMode::DecoderGreedy,
        "decoder-beam" => match parse_beam_width(args.next().as_deref()) {
            Some(width) if args.next().is_none() => ConformMode::DecoderBeam(width),
            _ => {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            }
        },
        "decoder-batch-invariance" if args.next().is_none() => ConformMode::DecoderBatchInvariance,
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    if let Err(error) = enforce_config_provenance() {
        eprintln!("error: {error}");
        return ExitCode::from(2);
    }
    let run_id = run_id();
    let outcome = match mode {
        ConformMode::Golden(layers_dir) => golden(&run_id, layers_dir.as_deref()),
        ConformMode::Frontend => frontend(&run_id),
        ConformMode::Property => property(&run_id),
        ConformMode::Loader => loader_check(),
        ConformMode::DecoderGolden(layers_dir) => decoder_golden(&run_id, layers_dir.as_deref()),
        ConformMode::DecoderGoldenIncremental => decoder_golden_incremental(&run_id),
        ConformMode::DecoderCacheIdentity(num_beams) => decoder_cache_identity(&run_id, num_beams),
        ConformMode::DecoderGreedy => decoder_greedy(&run_id),
        ConformMode::DecoderBeam(width) => decoder_beam(&run_id, width),
        ConformMode::DecoderBatchInvariance => decoder_batch_invariance(&run_id),
    };
    match outcome {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(2)
        }
    }
}

/// §6.1 — the F16 encoder against the torch fp32 reference.
fn golden(run_id: &str, layers_dir: Option<&Path>) -> Result<bool, String> {
    let device = Device::rocm(0);
    let config = checkpoint_config()?;
    let shapes = Shapes::from_config(&config);
    let encoder =
        load_encoder(checkpoint_file()?, &device, &config).map_err(|error| error.to_string())?;

    let golden_dir = golden_dir();
    let mel = Npy::load(&golden_dir.join("mel_input_f16.npy"))?;
    let reference = Npy::load(&golden_dir.join("encoder_out_fp32.npy"))?;
    let baseline = Npy::load(&golden_dir.join("encoder_out_f16.npy"))?;
    mel.expect_shape(&[1, shapes.frontend_rows, shapes.frontend_cols])?;
    reference.expect_shape(&[1, shapes.encoder_rows, shapes.encoder_cols])?;
    baseline.expect_shape(&[1, shapes.encoder_rows, shapes.encoder_cols])?;
    let reference = reference.f64_values();
    let baseline = baseline.f32_values();

    let mel_tensor = Tensor::<3>::from_data(
        TensorData::from_bytes_vec(
            mel.bytes.clone(),
            [1, shapes.frontend_rows, shapes.frontend_cols],
            DType::F16,
        ),
        (&device, DType::F16),
    );
    if let Some(directory) = layers_dir {
        fs::create_dir_all(directory)
            .map_err(|error| format!("create {}: {error}", directory.display()))?;
    }
    let mut layer_error = None;
    let output = encoder.forward_with_layer_observer(mel_tensor, |index, hidden| {
        if let Some(directory) = layers_dir {
            if layer_error.is_none() {
                match hidden.clone().cast(FloatDType::F32).try_to_vec_as::<f32>() {
                    Ok(values) => {
                        if let Err(error) = write_npy_f32(
                            &directory.join(format!("candidate_{index:02}.npy")),
                            &values,
                            &[1, shapes.encoder_rows, shapes.encoder_cols],
                        ) {
                            layer_error = Some(error);
                        }
                    }
                    Err(error) => layer_error = Some(readback_error(error)),
                }
            }
        }
        hidden.clone()
    });
    if let Some(error) = layer_error {
        return Err(error);
    }
    let candidate = output.try_to_vec_as::<f32>().map_err(readback_error)?;
    let (nan, inf) = nonfinite(&candidate);

    let candidate_rfe = per_row_rfe(
        &candidate,
        &reference,
        shapes.encoder_rows,
        shapes.encoder_cols,
    );
    let baseline_rfe = per_row_rfe(
        &baseline,
        &reference,
        shapes.encoder_rows,
        shapes.encoder_cols,
    );
    let candidate_p = percentiles(&candidate_rfe);
    let baseline_p = percentiles(&baseline_rfe);
    let pass = candidate_p[0] <= 2.0 * baseline_p[0] && nan == 0 && inf == 0;

    let dir = results_dir("golden", run_id)?;
    write_npy_f32(
        &dir.join("candidate.npy"),
        &candidate,
        &[1, shapes.encoder_rows, shapes.encoder_cols],
    )?;

    let summary = summary_json()
        .string("subcommand", "golden")
        .string("run_id", run_id)
        .string("device", "rocm:0")
        .string("checkpoint", "model.safetensors")
        .nested("candidate", &percentile_json(&candidate_p))
        .nested("baseline", &percentile_json(&baseline_p))
        .num("ratio", candidate_p[0] / baseline_p[0])
        .int("nan", nan)
        .int("inf", inf)
        .flag("pass", pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    if let Some(directory) = layers_dir {
        print_layer_table(directory, shapes, config.encoder_layers as usize)?;
    }
    Ok(pass)
}

fn print_layer_table(
    directory: &Path,
    shapes: Shapes,
    encoder_layers: usize,
) -> Result<(), String> {
    println!("layer  candidate_vs_fp32_rfe  f16_vs_fp32_rfe  ratio");
    for index in 0..=encoder_layers {
        let name = format!("hidden_{index:02}.npy");
        let candidate = Npy::load(&directory.join(format!("candidate_{index:02}.npy")))?;
        let reference = Npy::load(&directory.join("fp32").join(&name))?;
        let baseline = Npy::load(&directory.join("f16").join(&name))?;
        for tensor in [&candidate, &reference, &baseline] {
            tensor.expect_shape(&[1, shapes.encoder_rows, shapes.encoder_cols])?;
        }
        let candidate = candidate.f32_values();
        let reference = reference.f64_values();
        let baseline = baseline.f32_values();
        let candidate_rfe = percentiles(&per_row_rfe(
            &candidate,
            &reference,
            shapes.encoder_rows,
            shapes.encoder_cols,
        ))[0];
        let baseline_rfe = percentiles(&per_row_rfe(
            &baseline,
            &reference,
            shapes.encoder_rows,
            shapes.encoder_cols,
        ))[0];
        println!(
            "{index:02}     {candidate_rfe:.8e}          {baseline_rfe:.8e}     {:.4}",
            candidate_rfe / baseline_rfe
        );
    }
    Ok(())
}

fn loader_check() -> Result<bool, String> {
    let device = Device::rocm(0);
    let checkpoint = checkpoint_file()?;
    let config = checkpoint_config()?;
    let (_encoder, encoder_counts) =
        load_encoder_report(&checkpoint, &device, &config).map_err(|error| error.to_string())?;
    let (_decoder, decoder_counts) =
        load_decoder_report(&checkpoint, &device, &config).map_err(|error| error.to_string())?;

    // Each pass applies its own half of the checkpoint and leaves the other half unused;
    // every tensor one pass leaves unused is applied by the other, so the full load leaves
    // none. The counts are measured from the store's application results, not assumed.
    let applied = encoder_counts
        .applied
        .checked_add(decoder_counts.applied)
        .ok_or_else(|| "loader state count overflow".to_owned())?;
    let unused = encoder_counts
        .unused
        .saturating_sub(decoder_counts.applied)
        .checked_add(decoder_counts.unused.saturating_sub(encoder_counts.applied))
        .ok_or_else(|| "loader unused count overflow".to_owned())?;
    let missing = encoder_counts
        .missing
        .checked_add(decoder_counts.missing)
        .ok_or_else(|| "loader missing count overflow".to_owned())?;
    let check_all_keys = unused == 0 && missing == 0;
    let summary = summary_json()
        .string("subcommand", "loader")
        .int("applied", applied)
        .int("unused", unused)
        .int("missing", missing)
        .flag("check_all_keys", check_all_keys);
    println!("{}", summary.render());
    Ok(check_all_keys)
}

/// §6.2 — the f32 log-mel frontend against the torch fp64 reference.
fn frontend(run_id: &str) -> Result<bool, String> {
    let device = Device::rocm(0);
    let config = checkpoint_config()?;
    let preprocessor = checkpoint_preprocessor()?;
    let shapes = Shapes::from_config(&config);
    let golden_dir = golden_dir();
    let waveform = Npy::load(&golden_dir.join("waveform_f32.npy"))?;
    let reference = Npy::load(&golden_dir.join("frontend_logmel_fp64.npy"))?;
    let baseline = Npy::load(&golden_dir.join("frontend_logmel_fp32.npy"))?;
    waveform.expect_shape(&[1, 480_000])?;
    reference.expect_shape(&[1, shapes.frontend_rows, shapes.frontend_cols])?;
    baseline.expect_shape(&[1, shapes.frontend_rows, shapes.frontend_cols])?;
    let reference = reference.f64_values();
    let baseline = baseline.f32_values();

    let audio = Tensor::<2>::from_data(
        TensorData::new(waveform.f32_values(), [1, 480_000]),
        (&device, DType::F32),
    );
    let frontend =
        WhisperFrontend::new(&device, &config, &preprocessor).map_err(|error| error.to_string())?;
    let output = frontend
        .log_mel_f32(audio)
        .map_err(|error| error.to_string())?;
    let candidate = output.try_to_vec_as::<f32>().map_err(readback_error)?;
    let (nan, inf) = nonfinite(&candidate);

    let candidate_rfe = per_row_rfe(
        &candidate,
        &reference,
        shapes.frontend_rows,
        shapes.frontend_cols,
    );
    let baseline_rfe = per_row_rfe(
        &baseline,
        &reference,
        shapes.frontend_rows,
        shapes.frontend_cols,
    );
    let candidate_p = percentiles(&candidate_rfe);
    let baseline_p = percentiles(&baseline_rfe);
    let pass = candidate_p[0] <= 2.0 * baseline_p[0] && nan == 0 && inf == 0;

    let dir = results_dir("frontend", run_id)?;
    write_npy_f32(
        &dir.join("candidate.npy"),
        &candidate,
        &[1, shapes.frontend_rows, shapes.frontend_cols],
    )?;

    let summary = summary_json()
        .string("subcommand", "frontend")
        .string("run_id", run_id)
        .string("device", "rocm:0")
        .nested("candidate", &percentile_json(&candidate_p))
        .nested("baseline", &percentile_json(&baseline_p))
        .num("ratio", candidate_p[0] / baseline_p[0])
        .int("nan", nan)
        .int("inf", inf)
        .flag("pass", pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(pass)
}

/// §6.3 — determinism, no non-finite values, and batch invariance.
fn property(run_id: &str) -> Result<bool, String> {
    let device = Device::rocm(0);
    let config = checkpoint_config()?;
    let shapes = Shapes::from_config(&config);
    let encoder =
        load_encoder(checkpoint_file()?, &device, &config).map_err(|error| error.to_string())?;

    // Determinism: two forwards on the same short window, compared byte for byte.
    let window = short_window(0, shapes);
    let mel = Tensor::<3>::from_data(
        TensorData::new(window, [1, shapes.frontend_rows, SHORT_FRAMES]),
        (&device, DType::F16),
    );
    let first = encoder.forward(mel.clone());
    let second = encoder.forward(mel);
    let first_bytes = first.clone().into_data().into_bytes().to_vec();
    let second_bytes = second.clone().into_data().into_bytes().to_vec();
    let deterministic = first_bytes == second_bytes;
    let first_values = first.try_to_vec_as::<f32>().map_err(readback_error)?;
    let (nan, inf) = nonfinite(&first_values);

    // Batch invariance: each window at batch 1 against the same window inside a
    // batch of sixteen distinct seeded windows.
    let windows: Vec<Vec<f32>> = (0..SHORT_BATCH as u64)
        .map(|seed| short_window(seed, shapes))
        .collect();
    let batched: Vec<f32> = windows.iter().flatten().copied().collect();
    let mel_batch = Tensor::<3>::from_data(
        TensorData::new(batched, [SHORT_BATCH, shapes.frontend_rows, SHORT_FRAMES]),
        (&device, DType::F16),
    );
    let batch_output = encoder.forward(mel_batch);
    let batch_values = batch_output
        .try_to_vec_as::<f32>()
        .map_err(readback_error)?;
    let (batch_nan, batch_inf) = nonfinite(&batch_values);

    let mut per_window = Vec::with_capacity(SHORT_BATCH);
    for (index, window) in windows.into_iter().enumerate() {
        let start = index * SHORT_POSITIONS * shapes.encoder_cols;
        let end = start + SHORT_POSITIONS * shapes.encoder_cols;
        let reference: Vec<f64> = batch_values[start..end]
            .iter()
            .map(|value| *value as f64)
            .collect();
        let mel = Tensor::<3>::from_data(
            TensorData::new(window, [1, shapes.frontend_rows, SHORT_FRAMES]),
            (&device, DType::F16),
        );
        let output = encoder.forward(mel);
        let values = output.try_to_vec_as::<f32>().map_err(readback_error)?;
        let rfe = per_row_rfe(&values, &reference, SHORT_POSITIONS, shapes.encoder_cols);
        per_window.push(rfe.iter().copied().fold(0.0_f64, f64::max));
    }
    let batch_max = per_window.iter().copied().fold(0.0_f64, f64::max);

    let pass = deterministic && nan == 0 && inf == 0 && batch_nan == 0 && batch_inf == 0;

    let dir = results_dir("property", run_id)?;
    write_npy_f32(
        &dir.join("batch.npy"),
        &batch_values,
        &[SHORT_BATCH, SHORT_POSITIONS, shapes.encoder_cols],
    )?;

    let summary = summary_json()
        .string("subcommand", "property")
        .string("run_id", run_id)
        .string("device", "rocm:0")
        .flag("determinism_bytes_equal", deterministic)
        .int("nan", nan)
        .int("inf", inf)
        .int("batch_nan", batch_nan)
        .int("batch_inf", batch_inf)
        .num("batch_max_rfe", batch_max)
        .nested("batch_per_window_rfe", &number_array(&per_window))
        .flag("pass", pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(pass)
}

/// Load the encoder and run it on the committed golden mel (spec §6.1).
fn encoder_output(device: &Device, config: &WhisperModelConfig) -> Result<Tensor<3>, String> {
    let shapes = Shapes::from_config(config);
    let encoder =
        load_encoder(checkpoint_file()?, device, config).map_err(|error| error.to_string())?;
    let mel = Npy::load(&golden_dir().join("mel_input_f16.npy"))?;
    mel.expect_shape(&[1, shapes.frontend_rows, shapes.frontend_cols])?;
    let mel_tensor = Tensor::<3>::from_data(
        TensorData::from_bytes_vec(
            mel.bytes.clone(),
            [1, shapes.frontend_rows, shapes.frontend_cols],
            DType::F16,
        ),
        (device, DType::F16),
    );
    Ok(encoder.forward(mel_tensor))
}

/// Load the committed decoder input ids as a `(1, seq)` integer tensor.
fn decoder_input_ids(device: &Device) -> Result<(Tensor<2, Int>, Vec<i64>), String> {
    let npy = Npy::load(&golden_dir().join("decoder_input_ids.npy"))?;
    if npy.shape.len() != 2 || npy.shape[0] != 1 {
        return Err(format!(
            "decoder_input_ids.npy must have shape (1, seq), found {:?}",
            npy.shape
        ));
    }
    let sequence = npy.shape[1];
    let values = npy.i64_values()?;
    let tensor =
        Tensor::<2, Int>::from_data(TensorData::new(values.clone(), [1, sequence]), device);
    Ok((tensor, values))
}

/// A single-token `(1, 1)` integer tensor.
fn token_tensor(token: i64, device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(vec![token], [1, 1]), device)
}

/// Carry a `[1, n]` token tensor to `width` identical rows (`[width, n]`).
fn repeat_token_rows(ids: &Tensor<2, Int>, width: usize) -> Tensor<2, Int> {
    if width == 1 {
        return ids.clone();
    }
    Tensor::cat(vec![ids.clone(); width], 0)
}

/// Carry a `[1, s, d]` encoder output to `width` identical rows (`[width, s, d]`).
fn repeat_encoder_rows(encoder_hidden: &Tensor<3>, width: usize) -> Tensor<3> {
    if width == 1 {
        return encoder_hidden.clone();
    }
    Tensor::cat(vec![encoder_hidden.clone(); width], 0)
}

/// Read a float tensor back as plain `f32` values in row-major order.
fn read_f32(tensor: Tensor<3>) -> Result<Vec<f32>, String> {
    tensor
        .cast(FloatDType::F32)
        .try_to_vec_as::<f32>()
        .map_err(readback_error)
}

/// The teacher-forced pass collecting the embedding output, each block's output and the
/// post-LayerNorm hidden state.
fn teacher_forced_layers(
    decoder: &WhisperDecoder,
    input_ids: Tensor<2, Int>,
    encoder_hidden_states: Tensor<3>,
    decoder_layers: usize,
) -> Result<(Vec<Tensor<3>>, Tensor<3>), String> {
    let mut layers: Vec<Option<Tensor<3>>> = vec![None; decoder_layers + 1];
    let final_hidden = decoder
        .forward_with_layer_observer(input_ids, encoder_hidden_states, None, |index, hidden| {
            layers[index] = Some(hidden.clone());
        })
        .map_err(|error| error.to_string())?;
    let layers = layers
        .into_iter()
        .enumerate()
        .map(|(index, layer)| {
            layer.ok_or_else(|| format!("decoder observer index {index} was never written"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((layers, final_hidden))
}

/// How an incremental decode allocates its cache and records its outputs.
#[derive(Clone, Copy)]
struct IncrementalOptions {
    batch: usize,
    poison: bool,
    collect_logits: bool,
}

/// The incremental decode collecting each step's embedding and block outputs per layer and
/// the post-LayerNorm hidden state; optionally poison every unfilled self-attention slot
/// before each step.
fn incremental_layers(
    decoder: &WhisperDecoder,
    tokens: &[i64],
    encoder_hidden_states: Tensor<3>,
    device: &Device,
    config: &WhisperModelConfig,
    options: IncrementalOptions,
) -> Result<(Vec<Tensor<3>>, Tensor<3>, Option<Tensor<3>>), String> {
    let mut cache = KVCache::new(options.batch, device, config);
    let mut layers: Vec<Vec<Tensor<3>>> = (0..=config.decoder_layers as usize)
        .map(|_| Vec::new())
        .collect();
    let mut final_steps = Vec::with_capacity(tokens.len());
    let mut logit_steps = Vec::with_capacity(tokens.len());
    for token in tokens {
        if options.poison {
            cache
                .fill_unfilled_self_slots(1.0)
                .map_err(|error| error.to_string())?;
        }
        let input_ids = repeat_token_rows(&token_tensor(*token, device), options.batch);
        let mut step = Vec::with_capacity(config.decoder_layers as usize + 1);
        let final_hidden = decoder
            .forward_with_layer_observer(
                input_ids,
                encoder_hidden_states.clone(),
                Some(&mut cache),
                |index, hidden| step.push((index, hidden.clone())),
            )
            .map_err(|error| error.to_string())?;
        cache.advance().map_err(|error| error.to_string())?;
        if options.collect_logits {
            logit_steps.push(decoder.logits(final_hidden.clone()));
        }
        for (index, hidden) in step {
            layers[index].push(hidden);
        }
        final_steps.push(final_hidden);
    }
    let layers = layers
        .into_iter()
        .map(|layer| Tensor::cat(layer, 1))
        .collect();
    let logits = options.collect_logits.then(|| Tensor::cat(logit_steps, 1));
    Ok((layers, Tensor::cat(final_steps, 1), logits))
}

/// The first row whose values differ between two equal-shape arrays.
fn first_diverging_row(left: &[f32], right: &[f32], cols: usize) -> Option<usize> {
    if cols == 0 || left.len() != right.len() {
        return None;
    }
    (0..left.len() / cols).find(|row| {
        let base = row * cols;
        left[base..base + cols] != right[base..base + cols]
    })
}

/// Render a boolean array as a JSON array.
fn bool_array(values: &[bool]) -> String {
    let body = values
        .iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("[{body}]")
}

/// Largest absolute difference between two equal-length value arrays.
fn max_abs_diff(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (*left as f64 - *right as f64).abs())
        .fold(0.0_f64, f64::max)
}

fn elapsed_seconds(started: SystemTime) -> f64 {
    SystemTime::now()
        .duration_since(started)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or(0.0)
}

/// §6.1 — the decoder teacher-forced logits against the torch fp32 reference.
/// The pinned autotune-off production path uses Burn's composed fallback attention (separate
/// score and value matmuls, scalar scaling and the decomposed softmax), not the fused tile-DSL
/// kernel. VERIFIED at burn b4c723732: AttentionStrategy::default in
/// `crates/burn-cubecl/src/kernel/attention/base.rs:22-30`; `ops/module.rs:491-510` passes
/// `Default::default()`; the composed sequence is in `crates/burn-backend/src/backend/ops/modules/attention.rs:394-560`.
fn decoder_golden(run_id: &str, layers_dir: Option<&Path>) -> Result<bool, String> {
    let started = SystemTime::now();
    let device = Device::rocm(0);
    let config = checkpoint_config()?;
    let d_model = config.d_model as usize;
    let expected_vocab = config.vocab_size as usize;
    let encoder_hidden = encoder_output(&device, &config)?;
    let decoder =
        load_decoder(checkpoint_file()?, &device, &config).map_err(|error| error.to_string())?;
    let (ids, _) = decoder_input_ids(&device)?;

    let golden_dir = golden_dir();
    let reference = Npy::load(&golden_dir.join("decoder_logits_fp32.npy"))?;
    let baseline = Npy::load(&golden_dir.join("decoder_logits_f16.npy"))?;
    if reference.shape.len() != 3 {
        return Err(format!(
            "decoder_logits_fp32.npy must be 3-D, found {:?}",
            reference.shape
        ));
    }
    let [batch, positions, vocab] = [reference.shape[0], reference.shape[1], reference.shape[2]];
    reference.expect_shape(&[batch, positions, vocab])?;
    baseline.expect_shape(&[batch, positions, vocab])?;
    if vocab != expected_vocab {
        return Err(format!(
            "decoder logits vocabulary {vocab} does not match {expected_vocab}"
        ));
    }
    let reference_values = reference.f64_values();
    let baseline_values = baseline.f32_values();

    let mut layer_error = None;
    let final_hidden = if let Some(directory) = layers_dir {
        fs::create_dir_all(directory)
            .map_err(|error| format!("create {}: {error}", directory.display()))?;
        decoder
            .forward_with_layer_observer(
                ids.clone(),
                encoder_hidden.clone(),
                None,
                |index, hidden| {
                    if layer_error.is_none() {
                        match hidden.clone().cast(FloatDType::F32).try_to_vec_as::<f32>() {
                            Ok(values) => {
                                if let Err(error) = write_npy_f32(
                                    &directory.join(format!("candidate_{index:02}.npy")),
                                    &values,
                                    &[batch, positions, d_model],
                                ) {
                                    layer_error = Some(error);
                                }
                            }
                            Err(error) => layer_error = Some(readback_error(error)),
                        }
                    }
                },
            )
            .map_err(|error| error.to_string())?
    } else {
        decoder
            .forward(ids.clone(), encoder_hidden.clone(), None)
            .map_err(|error| error.to_string())?
    };
    if let Some(error) = layer_error {
        return Err(error);
    }

    let logits = decoder.logits(final_hidden);
    let candidate = logits
        .cast(FloatDType::F32)
        .try_to_vec_as::<f32>()
        .map_err(readback_error)?;
    let (nan, inf) = nonfinite(&candidate);

    let candidate_rfe = per_row_rfe(&candidate, &reference_values, positions, vocab);
    let baseline_rfe = per_row_rfe(&baseline_values, &reference_values, positions, vocab);
    let candidate_p = percentiles(&candidate_rfe);
    let baseline_p = percentiles(&baseline_rfe);
    let pass = candidate_p[0] <= 2.0 * baseline_p[0] && nan == 0 && inf == 0;

    let dir = results_dir("decoder-golden", run_id)?;
    write_npy_f32(
        &dir.join("candidate.npy"),
        &candidate,
        &[batch, positions, vocab],
    )?;

    let summary = summary_json()
        .string("subcommand", "decoder-golden")
        .string("run_id", run_id)
        .string("device", "rocm:0")
        .nested("candidate", &percentile_json(&candidate_p))
        .nested("baseline", &percentile_json(&baseline_p))
        .num("ratio", candidate_p[0] / baseline_p[0])
        .int("nan", nan)
        .int("inf", inf)
        .int("positions", positions)
        .num("wall_seconds", elapsed_seconds(started))
        .flag("pass", pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    if let Some(directory) = layers_dir {
        print_decoder_layer_table(directory, &config)?;
    }
    Ok(pass)
}

fn print_decoder_layer_table(directory: &Path, config: &WhisperModelConfig) -> Result<(), String> {
    let d_model = config.d_model as usize;
    println!("layer  candidate_vs_fp32_rfe  f16_vs_fp32_rfe  ratio");
    for index in 0..=config.decoder_layers as usize {
        let name = format!("decoder_hidden_{index:02}.npy");
        let candidate = Npy::load(&directory.join(format!("candidate_{index:02}.npy")))?;
        let reference = Npy::load(&directory.join("fp32").join(&name))?;
        let baseline = Npy::load(&directory.join("f16").join(&name))?;
        let positions = candidate.shape[1];
        for tensor in [&candidate, &reference, &baseline] {
            tensor.expect_shape(&[1, positions, d_model])?;
        }
        let candidate_rfe = percentiles(&per_row_rfe(
            &candidate.f32_values(),
            &reference.f64_values(),
            positions,
            d_model,
        ))[0];
        let baseline_rfe = percentiles(&per_row_rfe(
            &baseline.f32_values(),
            &reference.f64_values(),
            positions,
            d_model,
        ))[0];
        println!(
            "{index:02}     {candidate_rfe:.8e}          {baseline_rfe:.8e}     {:.4}",
            candidate_rfe / baseline_rfe
        );
    }
    Ok(())
}

/// §6.3 — the bitwise cache controls and the batched-versus-incremental regression bound.
///
/// Assertion 1: poisoning every unfilled self-attention slot leaves every observed layer and the
/// final hidden state bitwise identical to the clean incremental decode (cache-length invariance).
/// Assertion 4: the cache's first incremental step is bitwise identical to a one-position
/// teacher-forced query. Assertion 3: the batched and incremental F16 forwards differ by at most
/// four F16 ulps at magnitude 1 (2^-8) per observed element — the measured regression bound for
/// the query-row-count hypothesis, never a bitwise-equality requirement. Assertion 2 (the
/// incremental logits against the reference) is the separate `decoder-golden-incremental`
/// sub-test.
///
/// With `--beams <width>` every arm runs at `width` rows, over a cache allocated at `width`,
/// each row carrying the committed input sequence. Beam decode's shared single-row cross pair,
/// broadcast on read, is not what this sub-test measures: every arm here carries its own rows'
/// pair, and `decoder-beam`'s identity run measures the shared read.
fn decoder_cache_identity(run_id: &str, num_beams: Option<usize>) -> Result<bool, String> {
    let started = SystemTime::now();
    let batch = num_beams.unwrap_or(1);
    let device = Device::rocm(0);
    let config = checkpoint_config()?;
    let d_model = config.d_model as usize;
    let encoder_hidden = encoder_output(&device, &config)?;
    let decoder =
        load_decoder(checkpoint_file()?, &device, &config).map_err(|error| error.to_string())?;
    let (ids, tokens) = decoder_input_ids(&device)?;
    let positions = tokens.len();

    let (teacher_layers, teacher_final) = teacher_forced_layers(
        &decoder,
        repeat_token_rows(&ids, batch),
        repeat_encoder_rows(&encoder_hidden, batch),
        config.decoder_layers as usize,
    )?;
    let (incremental_per_layer, incremental_final, _) = incremental_layers(
        &decoder,
        &tokens,
        repeat_encoder_rows(&encoder_hidden, batch),
        &device,
        &config,
        IncrementalOptions {
            batch,
            poison: false,
            collect_logits: false,
        },
    )?;
    let (poisoned_layers, poisoned_final, _) = incremental_layers(
        &decoder,
        &tokens,
        repeat_encoder_rows(&encoder_hidden, batch),
        &device,
        &config,
        IncrementalOptions {
            batch,
            poison: true,
            collect_logits: false,
        },
    )?;

    let first_position_ids = repeat_token_rows(&ids.narrow(1, 0, 1), batch);
    let first_position_hidden = decoder
        .forward(
            first_position_ids,
            repeat_encoder_rows(&encoder_hidden, batch),
            None,
        )
        .map_err(|error| error.to_string())?;

    let dir = results_dir("decoder-cache-identity", run_id)?;
    let mut teacher_arm = CacheIdentityArm {
        layers: Vec::with_capacity(teacher_layers.len()),
        final_hidden: Vec::new(),
    };
    let mut incremental_arm = CacheIdentityArm {
        layers: Vec::with_capacity(incremental_per_layer.len()),
        final_hidden: Vec::new(),
    };
    let mut poisoned_arm = CacheIdentityArm {
        layers: Vec::with_capacity(poisoned_layers.len()),
        final_hidden: Vec::new(),
    };
    for (index, ((teacher, incremental), poisoned)) in teacher_layers
        .into_iter()
        .zip(incremental_per_layer)
        .zip(poisoned_layers)
        .enumerate()
    {
        let teacher_values = read_f32(teacher)?;
        let incremental_values = read_f32(incremental)?;
        let poisoned_values = read_f32(poisoned)?;
        write_npy_f32(
            &dir.join(format!("teacher_layer_{index:02}.npy")),
            &teacher_values,
            &[batch, positions, d_model],
        )?;
        write_npy_f32(
            &dir.join(format!("incremental_layer_{index:02}.npy")),
            &incremental_values,
            &[batch, positions, d_model],
        )?;
        teacher_arm.layers.push(teacher_values);
        incremental_arm.layers.push(incremental_values);
        poisoned_arm.layers.push(poisoned_values);
    }
    teacher_arm.final_hidden = read_f32(teacher_final)?;
    incremental_arm.final_hidden = read_f32(incremental_final)?;
    poisoned_arm.final_hidden = read_f32(poisoned_final)?;
    let one_position_values = read_f32(first_position_hidden)?;

    let verdict = cache_identity_verdict(
        &teacher_arm,
        &incremental_arm,
        &poisoned_arm,
        &one_position_values,
        [batch, positions, d_model],
    );

    let mut summary = summary_json()
        .string("subcommand", "decoder-cache-identity")
        .string("run_id", run_id)
        .string("device", "rocm:0");
    if let Some(num_beams) = num_beams {
        summary = summary.int("num_beams", num_beams);
    }
    let summary = summary
        .flag(
            "batched_incremental_bitwise_equal",
            verdict.batched_incremental_bitwise_equal,
        )
        .flag(
            "poisoned_vs_batched_bitwise_equal",
            verdict.poisoned_vs_batched_bitwise_equal,
        )
        .flag(
            "cache_length_invariant_bitwise",
            verdict.cache_length_invariant_bitwise,
        )
        .flag(
            "one_position_query_bitwise_equal",
            verdict.one_position_query_bitwise_equal,
        )
        .num(
            "one_position_query_max_difference",
            verdict.one_position_query_max_difference,
        )
        .raw_value(
            "layer_bitwise_equal",
            bool_array(&verdict.layer_bitwise_equal),
        )
        .raw_value(
            "layer_within_bound",
            bool_array(&verdict.layer_within_bound),
        )
        .nested(
            "layer_max_ulp_ratio",
            &number_array(&verdict.layer_max_ulp_ratio),
        )
        .num("max_ulp_ratio", verdict.max_ulp_ratio)
        .opt_int("first_diverging_layer", verdict.first_diverging_layer)
        .opt_int("first_diverging_position", verdict.first_diverging_position)
        .num("max_layer_abs_difference", verdict.max_layer_abs_difference)
        .num("max_abs_difference", verdict.max_abs_difference)
        .num(
            "max_abs_difference_poisoned",
            verdict.max_abs_difference_poisoned,
        )
        .int("nan", verdict.nan)
        .int("inf", verdict.inf)
        .int("positions", positions)
        .num("wall_seconds", elapsed_seconds(started))
        .flag("pass", verdict.pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(verdict.pass)
}

/// One arm's observed values on the host: the embedding output and each block's
/// output per layer, and the post-LayerNorm hidden state, in row-major
/// `(batch, positions, d_model)` order.
#[derive(Clone, Debug)]
struct CacheIdentityArm {
    layers: Vec<Vec<f32>>,
    final_hidden: Vec<f32>,
}

/// The cache controls' comparisons over the teacher-forced pass, the clean and
/// poisoned incremental decodes, and the one-position control at one width.
struct CacheIdentityVerdict {
    batched_incremental_bitwise_equal: bool,
    poisoned_vs_batched_bitwise_equal: bool,
    cache_length_invariant_bitwise: bool,
    one_position_query_bitwise_equal: bool,
    one_position_query_max_difference: f64,
    layer_bitwise_equal: Vec<bool>,
    layer_within_bound: Vec<bool>,
    layer_max_ulp_ratio: Vec<f64>,
    max_ulp_ratio: f64,
    first_diverging_layer: Option<usize>,
    first_diverging_position: Option<usize>,
    max_layer_abs_difference: f64,
    max_abs_difference: f64,
    max_abs_difference_poisoned: f64,
    nan: usize,
    inf: usize,
    pass: bool,
}

/// Bitwise equality of two equal-length `f32` slices, preserving NaN payloads
/// and the sign of zero as the tensor byte comparison does.
fn bitwise_equal(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(&left, &right)| left.to_bits() == right.to_bits())
}

/// Compare the four arms of `decoder-cache-identity` on plain `f32` arrays at
/// one batch shape `[batch, positions, d_model]` and decide the conjunction of
/// the three cache controls and the non-finite check.
fn cache_identity_verdict(
    teacher: &CacheIdentityArm,
    incremental: &CacheIdentityArm,
    poisoned: &CacheIdentityArm,
    one_position: &[f32],
    [batch, positions, d_model]: [usize; 3],
) -> CacheIdentityVerdict {
    let layer_len = batch * positions * d_model;
    let first_step_len = batch * d_model;
    let same_layer_count = teacher.layers.len() == incremental.layers.len()
        && poisoned.layers.len() == incremental.layers.len();

    let mut first_diverging_layer = None;
    let mut first_diverging_position = None;
    let mut layer_bitwise_equal = Vec::with_capacity(teacher.layers.len());
    let mut max_layer_abs_difference = 0.0_f64;
    let mut layer_within_bound = Vec::with_capacity(teacher.layers.len());
    let mut layer_max_ulp_ratio = Vec::with_capacity(teacher.layers.len());
    let mut max_ulp_ratio = 0.0_f64;
    for (index, (teacher_layer, incremental_layer)) in
        teacher.layers.iter().zip(&incremental.layers).enumerate()
    {
        let shape_matches =
            teacher_layer.len() == layer_len && incremental_layer.len() == layer_len;
        let equal = shape_matches && bitwise_equal(teacher_layer, incremental_layer);
        layer_bitwise_equal.push(equal);
        if !equal && first_diverging_layer.is_none() {
            first_diverging_layer = Some(index);
            first_diverging_position =
                first_diverging_row(teacher_layer, incremental_layer, d_model);
        }
        max_layer_abs_difference =
            max_layer_abs_difference.max(max_abs_diff(teacher_layer, incremental_layer));
        let (within, ulp_ratio) = within_cache_identity_bound(teacher_layer, incremental_layer);
        layer_within_bound.push(shape_matches && within);
        layer_max_ulp_ratio.push(ulp_ratio);
        max_ulp_ratio = max_ulp_ratio.max(ulp_ratio);
    }

    let batched_incremental_bitwise_equal = teacher.final_hidden.len() == layer_len
        && bitwise_equal(&teacher.final_hidden, &incremental.final_hidden);
    let poisoned_vs_batched_bitwise_equal = teacher.final_hidden.len() == layer_len
        && bitwise_equal(&teacher.final_hidden, &poisoned.final_hidden);
    let layers_invariant = poisoned.layers.len() == incremental.layers.len()
        && poisoned.layers.iter().zip(&incremental.layers).all(
            |(poisoned_layer, incremental_layer)| {
                poisoned_layer.len() == layer_len
                    && bitwise_equal(poisoned_layer, incremental_layer)
            },
        );
    let final_invariant = poisoned.final_hidden.len() == layer_len
        && bitwise_equal(&poisoned.final_hidden, &incremental.final_hidden);
    let cache_length_invariant_bitwise = same_layer_count && layers_invariant && final_invariant;

    let mut first_step = Vec::with_capacity(first_step_len);
    if positions > 0 && incremental.final_hidden.len() == layer_len {
        for row in incremental.final_hidden.chunks_exact(positions * d_model) {
            first_step.extend_from_slice(&row[..d_model]);
        }
    }
    let one_position_query_bitwise_equal =
        one_position.len() == first_step_len && bitwise_equal(one_position, &first_step);
    let one_position_query_max_difference = max_abs_diff(one_position, &first_step);

    let max_abs_difference = max_abs_diff(&teacher.final_hidden, &incremental.final_hidden);
    let max_abs_difference_poisoned = max_abs_diff(&teacher.final_hidden, &poisoned.final_hidden);
    let mut nan = 0;
    let mut inf = 0;
    for arm in [teacher, incremental, poisoned] {
        for values in arm
            .layers
            .iter()
            .map(Vec::as_slice)
            .chain(std::iter::once(arm.final_hidden.as_slice()))
        {
            let (arm_nan, arm_inf) = nonfinite(values);
            nan += arm_nan;
            inf += arm_inf;
        }
    }
    let (one_position_nan, one_position_inf) = nonfinite(one_position);
    nan += one_position_nan;
    inf += one_position_inf;

    let pass = same_layer_count
        && teacher.final_hidden.len() == layer_len
        && incremental.final_hidden.len() == layer_len
        && poisoned.final_hidden.len() == layer_len
        && cache_length_invariant_bitwise
        && one_position_query_bitwise_equal
        && layer_within_bound.iter().all(|value| *value)
        && nan == 0
        && inf == 0;

    CacheIdentityVerdict {
        batched_incremental_bitwise_equal,
        poisoned_vs_batched_bitwise_equal,
        cache_length_invariant_bitwise,
        one_position_query_bitwise_equal,
        one_position_query_max_difference,
        layer_bitwise_equal,
        layer_within_bound,
        layer_max_ulp_ratio,
        max_ulp_ratio,
        first_diverging_layer,
        first_diverging_position,
        max_layer_abs_difference,
        max_abs_difference,
        max_abs_difference_poisoned,
        nan,
        inf,
        pass,
    }
}

/// §6.3 assertion 2 — the incremental path against the reference.
///
/// Under teacher forcing over the committed §6.1 input IDs, each one-position incremental forward's
/// logits are collected step by step and compared against `decoder_logits_fp32.npy` and the torch
/// F16 baseline `decoder_logits_f16.npy`. The §6.1 per-row rule is applied at every percentile:
/// `RFE_candidate <= 2 x RFE_baseline`, with no NaN and no Inf.
fn decoder_golden_incremental(run_id: &str) -> Result<bool, String> {
    let started = SystemTime::now();
    let device = Device::rocm(0);
    let config = checkpoint_config()?;
    let vocab_size = config.vocab_size as usize;
    let encoder_hidden = encoder_output(&device, &config)?;
    let decoder =
        load_decoder(checkpoint_file()?, &device, &config).map_err(|error| error.to_string())?;
    let (_, tokens) = decoder_input_ids(&device)?;
    let positions = tokens.len();

    let (_, _, logits) = incremental_layers(
        &decoder,
        &tokens,
        encoder_hidden,
        &device,
        &config,
        IncrementalOptions {
            batch: 1,
            poison: false,
            collect_logits: true,
        },
    )?;
    let incremental = logits.ok_or("incremental logits were not collected")?;
    let incremental_values = incremental
        .cast(FloatDType::F32)
        .try_to_vec_as::<f32>()
        .map_err(readback_error)?;

    let golden_dir = golden_dir();
    let reference = Npy::load(&golden_dir.join("decoder_logits_fp32.npy"))?;
    let baseline = Npy::load(&golden_dir.join("decoder_logits_f16.npy"))?;
    reference.expect_shape(&[1, positions, vocab_size])?;
    baseline.expect_shape(&[1, positions, vocab_size])?;
    let reference_values = reference.f64_values();
    let baseline_values = baseline.f32_values();

    let (nan, inf) = nonfinite(&incremental_values);
    let candidate_p = percentiles(&per_row_rfe(
        &incremental_values,
        &reference_values,
        positions,
        vocab_size,
    ));
    let baseline_p = percentiles(&per_row_rfe(
        &baseline_values,
        &reference_values,
        positions,
        vocab_size,
    ));
    let ratio = std::array::from_fn::<_, 4, _>(|index| candidate_p[index] / baseline_p[index]);
    let pass = ratio.iter().all(|ratio| *ratio <= 2.0) && nan == 0 && inf == 0;

    let dir = results_dir("decoder-golden-incremental", run_id)?;
    let summary = summary_json()
        .string("subcommand", "decoder-golden-incremental")
        .string("run_id", run_id)
        .string("device", "rocm:0")
        .int("positions", positions)
        .nested("candidate", &percentile_json(&candidate_p))
        .nested("baseline", &percentile_json(&baseline_p))
        .nested("ratio", &percentile_json(&ratio))
        .int("nan", nan)
        .int("inf", inf)
        .num("wall_seconds", elapsed_seconds(started))
        .flag("pass", pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(pass)
}

/// Whether outputs agree within four F16 ulps at magnitude 1 at every observed layer.
///
/// The absolute bound is `|a - b| <= 2^-8`; its ratio remains measured against 2^-10, one F16 ulp
/// at magnitude 1, so a ratio at or below four is within it. This allows rounding variation from
/// the different query row counts without requiring bitwise equality. The bound is not keyed to
/// each element's magnitude: near-zero F16 values have a much smaller local ulp, so their absolute
/// differences can span many local ulps.
fn within_cache_identity_bound(left: &[f32], right: &[f32]) -> (bool, f64) {
    const BOUND: f64 = 1.0 / 256.0; // 2^-8
    const ONE_ULP_AT_ONE: f64 = 1.0 / 1024.0; // 2^-10
    let mut within = true;
    let mut maximum_ratio = 0.0_f64;
    for (&left, &right) in left.iter().zip(right) {
        if !left.is_finite() || !right.is_finite() {
            within = false;
            maximum_ratio = f64::INFINITY;
            continue;
        }
        let difference = (f64::from(left) - f64::from(right)).abs();
        let ratio = difference / ONE_ULP_AT_ONE;
        maximum_ratio = maximum_ratio.max(ratio);
        within &= difference <= BOUND;
    }
    (within, maximum_ratio)
}

#[cfg(test)]
mod tests {
    use super::{
        beam_verdict, cache_identity_verdict, first_difference, parse_beam_width,
        parse_cache_identity_args, provenance_path, repeat_encoder_rows, repeat_token_rows,
        summary_json, within_cache_identity_bound, CacheIdentityArm, Npy, USAGE,
    };
    use burn::tensor::{Device, Int, Tensor, TensorData};
    use std::fs;
    use std::path::{Path, PathBuf};

    fn window_fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("golden/voice/librispeech-scarlet-letter-window")
            .join(name)
    }

    fn fixture_score(name: &str) -> f64 {
        let values = Npy::load(&window_fixture(name))
            .expect("load committed score")
            .f32_values();
        assert_eq!(values.len(), 1);
        f64::from(values[0])
    }

    fn fixture_ids(name: &str) -> Vec<i64> {
        Npy::load(&window_fixture(name))
            .expect("load committed ids")
            .i64_values()
            .expect("committed ids are int64")
    }

    fn temp_dir(name: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("whisper-conform-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temporary directory");
        path
    }

    #[test]
    fn fixture_provenance_takes_precedence_over_root_provenance() {
        let root = temp_dir("fixture-provenance-precedence");
        let fixture = root.join("voice");
        fs::create_dir_all(&fixture).expect("create voice fixture directory");
        let fixture_path = fixture.join("PROVENANCE.json");
        let root_path = root.join("PROVENANCE.json");
        fs::write(&fixture_path, "{}").expect("write fixture provenance");
        fs::write(&root_path, "{}").expect("write root provenance");

        assert_eq!(provenance_path(&fixture, &root), fixture_path);
        fs::remove_dir_all(root).expect("remove temporary directory");
    }

    #[test]
    fn root_provenance_is_used_when_fixture_provenance_is_absent() {
        let root = temp_dir("root-provenance-fallback");
        let fixture = root.join("voice");
        fs::create_dir_all(&fixture).expect("create voice fixture directory");
        let root_path = root.join("PROVENANCE.json");
        fs::write(&root_path, "{}").expect("write root provenance");

        assert_eq!(provenance_path(&fixture, &root), root_path);
        fs::remove_dir_all(root).expect("remove temporary directory");
    }

    #[test]
    fn missing_provenance_keeps_the_fixture_path_for_the_error() {
        let root = temp_dir("missing-provenance");
        let fixture = root.join("voice");
        fs::create_dir_all(&fixture).expect("create voice fixture directory");
        let root_provenance = root.join("PROVENANCE.json");
        fs::create_dir_all(&root_provenance).expect("create non-file root provenance path");
        let expected = fixture.join("PROVENANCE.json");

        assert_eq!(provenance_path(&fixture, &root), expected);
        assert!(!Path::new(&expected).exists());
        fs::remove_dir_all(root).expect("remove temporary directory");
    }

    #[test]
    fn configured_golden_root_overrides_the_default_root() {
        let configured_root = temp_dir("configured-golden-root");
        let fixture = configured_root.join("voice");
        fs::create_dir_all(&fixture).expect("create voice fixture directory");
        let expected = configured_root.join("PROVENANCE.json");
        fs::write(&expected, "{}").expect("write configured root provenance");
        let previous = std::env::var_os("CONFORM_GOLDEN_ROOT");
        std::env::set_var("CONFORM_GOLDEN_ROOT", &configured_root);

        let actual = provenance_path(&fixture, &super::golden_root());

        match previous {
            Some(value) => std::env::set_var("CONFORM_GOLDEN_ROOT", value),
            None => std::env::remove_var("CONFORM_GOLDEN_ROOT"),
        }
        assert_eq!(actual, expected);
        fs::remove_dir_all(configured_root).expect("remove temporary directory");
    }

    #[test]
    fn summary_carries_the_layernorm_path_and_both_decline_counts() {
        let json: serde_json::Value = serde_json::from_str(&summary_json().render())
            .expect("the sub-test summary serializes as JSON");
        assert_eq!(json["attention_path"], "direct-launch");
        assert_eq!(
            json["decline_count"],
            colcheia_whisper::attention_direct::decline_count()
        );
        assert_eq!(json["layernorm_path"], "fused-layernorm");
        assert_eq!(
            json["layernorm_decline_count"],
            colcheia_whisper::layernorm_direct::decline_count()
        );
        assert!(json.get("engine_commit").is_none());
    }

    #[test]
    fn bound_passes_at_four_ulps_and_fails_above() {
        let (within, ratio) = within_cache_identity_bound(&[0.0], &[1.0 / 256.0]);
        assert!(within);
        assert_eq!(ratio, 4.0);

        let (within, ratio) =
            within_cache_identity_bound(&[0.0], &[1.0 / 256.0 + 1.0 / 1_048_576.0]);
        assert!(!within);
        assert!(ratio > 4.0);
    }

    #[test]
    fn bound_passes_at_one_ulp() {
        let (within, ratio) = within_cache_identity_bound(&[0.0], &[1.0 / 1024.0]);
        assert!(within);
        assert_eq!(ratio, 1.0);
    }

    #[test]
    fn bound_rejects_non_finite_values_with_infinite_ratio() {
        let (within, ratio) = within_cache_identity_bound(&[0.0], &[f32::INFINITY]);
        assert!(!within);
        assert!(ratio.is_infinite());
    }

    #[test]
    fn beam_verdict_passes_the_reference_against_itself() {
        let reference = fixture_ids("decoder_beam_w5_fp32.npy");
        let score = fixture_score("decoder_beam_w5_score_fp32.npy");
        assert_eq!(reference.len(), 23);

        let verdict = beam_verdict(&reference, &reference, score, Some(score), None);

        assert_eq!(verdict.generated_len, 23);
        assert_eq!(verdict.reference_len, 23);
        assert_eq!(verdict.first_difference, 23);
        assert_eq!(verdict.beam_score_difference, Some(0.0));
        assert_eq!(verdict.matches_greedy, None);
        assert!(verdict.pass);
    }

    #[test]
    fn beam_verdict_reports_the_first_differing_position() {
        let candidate = fixture_ids("decoder_greedy_fp32.npy");
        let reference = fixture_ids("decoder_beam_w5_fp32.npy");
        let score = fixture_score("decoder_beam_w5_score_fp32.npy");
        assert_eq!(candidate.len(), 20);
        assert_eq!(reference.len(), 23);

        let verdict = beam_verdict(&candidate, &reference, score, Some(score), None);

        assert!(!verdict.pass);
        assert_eq!(verdict.first_difference, 6);
        assert_eq!(verdict.beam_score_difference, Some(0.0));

        // A prefix of the reference matches at every shared position; only the
        // length clause refuses it.
        let prefix = &reference[..candidate.len()];
        assert_eq!(first_difference(prefix, &reference), prefix.len());
        let short = beam_verdict(prefix, &reference, score, Some(score), None);
        assert_eq!(short.first_difference, short.generated_len);
        assert!(!short.pass);
    }

    #[test]
    fn beam_score_rule_fails_above_one_thousandth() {
        let ids = fixture_ids("decoder_beam_w5_fp32.npy");
        let reference_score = fixture_score("decoder_beam_w5_score_fp32.npy");

        let above = beam_verdict(
            &ids,
            &ids,
            reference_score - 2e-3,
            Some(reference_score),
            None,
        );
        assert!((above.beam_score_difference.expect("score difference") - 2e-3).abs() < 1e-12);
        assert!(!above.pass);

        let within = beam_verdict(
            &ids,
            &ids,
            reference_score - 5e-4,
            Some(reference_score),
            None,
        );
        assert!((within.beam_score_difference.expect("score difference") - 5e-4).abs() < 1e-12);
        assert!(within.pass);
    }

    #[test]
    fn one_beam_verdict_requires_the_greedy_sequence() {
        let ids = fixture_ids("decoder_greedy_fp32.npy");
        let score = fixture_score("decoder_beam_w5_score_fp32.npy");

        // Width 1 has no committed score file; its score fields are absent and
        // the greedy-sequence equality is what gates the verdict.
        let equal = beam_verdict(&ids, &ids, score, None, Some(true));
        assert_eq!(equal.beam_score_difference, None);
        assert!(equal.pass);

        let diverged = beam_verdict(&ids, &ids, score, None, Some(false));
        assert!(!diverged.pass);

        // Above width 1 the sub-test does not run the greedy loop.
        let wider = beam_verdict(&ids, &ids, score, Some(score), None);
        assert_eq!(wider.matches_greedy, None);
        assert!(wider.pass);
    }

    #[test]
    fn beam_width_argument_is_parsed_and_refused() {
        assert_eq!(parse_beam_width(Some("5")), Some(5));
        assert_eq!(parse_beam_width(Some("2")), Some(2));
        assert_eq!(parse_beam_width(Some("1")), Some(1));
        assert_eq!(parse_beam_width(Some("0")), None);
        assert_eq!(parse_beam_width(Some("x")), None);
        assert_eq!(parse_beam_width(None), None);
    }

    #[test]
    fn cache_identity_width_argument_is_parsed_and_refused() {
        let parse = |arguments: &[&str]| {
            let owned: Vec<String> = arguments
                .iter()
                .map(|argument| (*argument).to_owned())
                .collect();
            parse_cache_identity_args(&owned)
        };

        assert_eq!(parse(&[]), Some(None));
        assert_eq!(parse(&["--beams", "5"]), Some(Some(5)));
        assert_eq!(parse(&["--beams", "2"]), Some(Some(2)));
        assert_eq!(parse(&["--beams", "1"]), Some(Some(1)));
        assert_eq!(parse(&["--beams", "0"]), None);
        assert_eq!(parse(&["--beams", "x"]), None);
        assert_eq!(parse(&["--beams"]), None);
        assert_eq!(parse(&["5"]), None);
        assert_eq!(parse(&["--unknown", "5"]), None);
        assert_eq!(parse(&["--beams", "5", "2"]), None);
        assert!(USAGE.contains("decoder-cache-identity [--beams <width>]"));
    }

    #[test]
    fn cache_identity_verdict_separates_the_three_controls() {
        const SHAPE: [usize; 3] = [2, 3, 2];
        const ROW_LEN: usize = SHAPE[1] * SHAPE[2];
        let layer_len = SHAPE.iter().product::<usize>();
        let teacher = CacheIdentityArm {
            layers: vec![
                (0..layer_len)
                    .map(|index| index as f32 * 0.25 - 1.0)
                    .collect(),
                (0..layer_len)
                    .map(|index| index as f32 * 0.5 + 0.5)
                    .collect(),
            ],
            final_hidden: (0..layer_len)
                .map(|index| index as f32 * 0.125 - 0.5)
                .collect(),
        };
        let incremental = teacher.clone();
        let poisoned = teacher.clone();
        let one_position: Vec<f32> = incremental
            .final_hidden
            .as_chunks::<ROW_LEN>()
            .0
            .iter()
            .flat_map(|row| row[..SHAPE[2]].iter().copied())
            .collect();

        let equal = cache_identity_verdict(&teacher, &incremental, &poisoned, &one_position, SHAPE);
        assert!(equal.pass);
        assert!(equal.cache_length_invariant_bitwise);
        assert!(equal.one_position_query_bitwise_equal);
        assert!(equal.batched_incremental_bitwise_equal);
        assert!(equal.poisoned_vs_batched_bitwise_equal);
        assert_eq!(equal.layer_within_bound, vec![true, true]);
        assert_eq!(equal.max_ulp_ratio, 0.0);
        assert_eq!((equal.nan, equal.inf), (0, 0));

        let mut poisoned_layer = poisoned.clone();
        poisoned_layer.layers[1][5] += 0.25;
        let verdict = cache_identity_verdict(
            &teacher,
            &incremental,
            &poisoned_layer,
            &one_position,
            SHAPE,
        );
        assert!(!verdict.pass);
        assert!(!verdict.cache_length_invariant_bitwise);
        assert!(verdict.one_position_query_bitwise_equal);
        assert_eq!(verdict.layer_within_bound, vec![true, true]);

        let mut poisoned_final = poisoned.clone();
        poisoned_final.final_hidden[0] += 0.25;
        let verdict = cache_identity_verdict(
            &teacher,
            &incremental,
            &poisoned_final,
            &one_position,
            SHAPE,
        );
        assert!(!verdict.pass);
        assert!(!verdict.cache_length_invariant_bitwise);
        assert!(verdict.one_position_query_bitwise_equal);
        assert_eq!(verdict.layer_within_bound, vec![true, true]);

        let mut moved_control = one_position.clone();
        moved_control[1] += 0.25;
        let verdict =
            cache_identity_verdict(&teacher, &incremental, &poisoned, &moved_control, SHAPE);
        assert!(!verdict.pass);
        assert!(verdict.cache_length_invariant_bitwise);
        assert!(!verdict.one_position_query_bitwise_equal);
        assert_eq!(verdict.one_position_query_max_difference, 0.25);
        assert_eq!(verdict.layer_within_bound, vec![true, true]);

        let mut teacher_above = teacher.clone();
        teacher_above.layers[0][0] += 1.0 / 128.0; // 2^-7 = eight 2^-10 ulps
        let verdict = cache_identity_verdict(
            &teacher_above,
            &incremental,
            &poisoned,
            &one_position,
            SHAPE,
        );
        assert!(!verdict.pass);
        assert!(verdict.cache_length_invariant_bitwise);
        assert!(verdict.one_position_query_bitwise_equal);
        assert_eq!(verdict.layer_within_bound, vec![false, true]);
        assert_eq!(verdict.max_ulp_ratio, 8.0);

        let mut teacher_within = teacher.clone();
        teacher_within.layers[0][0] += 1.0 / 512.0; // 2^-9 = two 2^-10 ulps
        let verdict = cache_identity_verdict(
            &teacher_within,
            &incremental,
            &poisoned,
            &one_position,
            SHAPE,
        );
        assert!(verdict.pass);
        assert_eq!(verdict.layer_within_bound, vec![true, true]);
        assert_eq!(verdict.max_ulp_ratio, 2.0);
        assert_eq!(verdict.layer_bitwise_equal, vec![false, true]);

        let mut nan_incremental = incremental.clone();
        nan_incremental.final_hidden[0] = f32::NAN;
        let verdict =
            cache_identity_verdict(&teacher, &nan_incremental, &poisoned, &one_position, SHAPE);
        assert!(!verdict.pass);
        assert_eq!((verdict.nan, verdict.inf), (1, 0));

        let mut nan_teacher = teacher.clone();
        nan_teacher.final_hidden[3] = f32::NAN;
        let verdict =
            cache_identity_verdict(&nan_teacher, &incremental, &poisoned, &one_position, SHAPE);
        assert!(!verdict.pass);
        assert_eq!((verdict.nan, verdict.inf), (1, 0));

        let mut inf_poisoned = poisoned.clone();
        inf_poisoned.final_hidden[2] = f32::INFINITY;
        let verdict =
            cache_identity_verdict(&teacher, &incremental, &inf_poisoned, &one_position, SHAPE);
        assert!(!verdict.pass);
        assert_eq!((verdict.nan, verdict.inf), (0, 1));

        // Swapping two batch rows of the clean decode is caught row-wise.
        let mut swapped = incremental.clone();
        for row in &mut swapped.layers {
            for column in 0..SHAPE[2] {
                row.swap(column, SHAPE[1] * SHAPE[2] + column);
            }
        }
        for column in 0..SHAPE[2] {
            swapped
                .final_hidden
                .swap(column, SHAPE[1] * SHAPE[2] + column);
        }
        let verdict = cache_identity_verdict(&teacher, &swapped, &poisoned, &one_position, SHAPE);
        assert!(!verdict.pass);
        assert!(!verdict.cache_length_invariant_bitwise);
        assert!(!verdict.one_position_query_bitwise_equal);
        assert_eq!(verdict.layer_within_bound, vec![false, false]);
    }

    #[test]
    fn beam_batch_inputs_repeat_every_row() {
        let device = Device::flex();
        let ids =
            Tensor::<2, Int>::from_data(TensorData::new(vec![11_i64, 12, 13, 14], [1, 4]), &device);
        let encoder_values: Vec<f32> = (0..12).map(|index| index as f32 * 0.5).collect();
        let encoder =
            Tensor::<3>::from_data(TensorData::new(encoder_values.clone(), [1, 4, 3]), &device);

        for width in [1, 2, 5] {
            let repeated_ids = repeat_token_rows(&ids, width);
            assert_eq!(repeated_ids.dims(), [width, 4]);
            assert_eq!(
                repeated_ids
                    .to_data()
                    .try_to_vec_as::<i64>()
                    .expect("read repeated ids"),
                [11, 12, 13, 14].repeat(width)
            );

            let repeated_encoder = repeat_encoder_rows(&encoder, width);
            assert_eq!(repeated_encoder.dims(), [width, 4, 3]);
            assert_eq!(
                repeated_encoder
                    .to_data()
                    .try_to_vec_as::<f32>()
                    .expect("read repeated encoder output"),
                encoder_values.repeat(width)
            );
        }
    }
}

/// The first differing position between two token sequences, or the shorter
/// length when one is a prefix of the other.
fn first_difference(candidate: &[i64], expected: &[i64]) -> usize {
    candidate
        .iter()
        .zip(expected.iter())
        .position(|(candidate, reference)| candidate != reference)
        .unwrap_or_else(|| candidate.len().min(expected.len()))
}

/// A beam decode's pure comparison against its committed reference.
struct BeamVerdict {
    generated_len: usize,
    reference_len: usize,
    first_difference: usize,
    normalized_score: f64,
    reference_normalized_score: Option<f64>,
    // Both scores are already per token — each is the cumulative log-softmax
    // sum divided by the generated length at penalty 1.0 — so their absolute
    // difference is the per-token figure the score requirement names.
    beam_score_difference: Option<f64>,
    matches_greedy: Option<bool>,
    pass: bool,
}

/// Compare a beam decode's top beam against its committed reference on plain
/// host data: token identity first, then the per-token score bound when a
/// reference score exists, then width 1's equality with the greedy loop.
fn beam_verdict(
    candidate: &[i64],
    reference: &[i64],
    normalized_score: f64,
    reference_normalized_score: Option<f64>,
    matches_greedy: Option<bool>,
) -> BeamVerdict {
    let first_difference = first_difference(candidate, reference);
    let beam_score_difference = reference_normalized_score
        .map(|reference_score| (normalized_score - reference_score).abs());
    let identical = candidate.len() == reference.len() && first_difference == candidate.len();
    let score_within_bound =
        beam_score_difference.is_none_or(|difference| difference <= BEAM_SCORE_TOLERANCE);
    let one_beam_matches = matches_greedy.is_none_or(|equal| equal);
    let pass = identical && score_within_bound && one_beam_matches;
    BeamVerdict {
        generated_len: candidate.len(),
        reference_len: reference.len(),
        first_difference,
        normalized_score,
        reference_normalized_score,
        beam_score_difference,
        matches_greedy,
        pass,
    }
}

/// §6.2 — production greedy token identity against the reference's greedy output.
fn decoder_greedy(run_id: &str) -> Result<bool, String> {
    let device = Device::rocm(0);
    let record = checkpoint_record()?;
    let encoder_hidden = encoder_output(&device, &record.model)?;
    let decoder = load_decoder(checkpoint_file()?, &device, &record.model)
        .map_err(|error| error.to_string())?;
    let expected = Npy::load(&golden_dir().join("decoder_greedy_fp32.npy"))?.i64_values()?;
    let prefix = record
        .generation
        .forced_prefix()
        .map_err(|error| error.to_string())?;
    let max_length = record.generation.max_length as usize;

    let started = SystemTime::now();
    let tokens = greedy_decode(&decoder, encoder_hidden, &record)?;
    let decode_wall = elapsed_seconds(started);
    let generated = &tokens[prefix.len()..];
    let generated_ids: Vec<i64> = generated.iter().map(|token| i64::from(*token)).collect();
    let first_difference = first_difference(&generated_ids, &expected);
    let pass = generated_ids.len() == expected.len() && first_difference == generated_ids.len();
    let transcript = decode_transcript(&record.model, generated)?;
    let per_step_seconds = decode_wall / generated.len().max(1) as f64;
    let stop = if generated.last() == Some(&record.generation.eos_token_id) {
        "eos"
    } else if tokens.len() == max_length {
        "max_length"
    } else {
        "other"
    };

    let dir = results_dir("decoder-greedy", run_id)?;
    write_npy_i64(
        &dir.join("tokens.npy"),
        &generated_ids,
        &[generated_ids.len()],
    )?;
    fs::write(dir.join("transcript.txt"), &transcript)
        .map_err(|error| format!("write transcript: {error}"))?;
    let summary = summary_json()
        .string("subcommand", "decoder-greedy")
        .string("run_id", run_id)
        .string("device", "rocm:0")
        .int("generated_len", generated_ids.len())
        .int("reference_len", expected.len())
        .int("first_difference", first_difference)
        .string("stop", stop)
        .num("decode_wall_seconds", decode_wall)
        .num("per_step_seconds", per_step_seconds)
        .raw_value(
            "transcript",
            serde_json::to_string(&transcript).map_err(|error| error.to_string())?,
        )
        .flag("pass", pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(pass)
}

/// Beam token identity, normalized score and width-1 greedy equality against
/// the committed reference at `num_beams`.
fn decoder_beam(run_id: &str, num_beams: usize) -> Result<bool, String> {
    let golden_dir = golden_dir();
    let (reference_ids_file, reference_score_file) = match num_beams {
        1 => (golden_dir.join("decoder_greedy_fp32.npy"), None),
        2 | 5 => (
            golden_dir.join(format!("decoder_beam_w{num_beams}_fp32.npy")),
            Some(golden_dir.join(format!("decoder_beam_w{num_beams}_score_fp32.npy"))),
        ),
        other => {
            return Err(format!(
                "no committed beam reference for width {other} in {}",
                golden_dir.display()
            ));
        }
    };
    let expected = Npy::load(&reference_ids_file)?.i64_values()?;
    let reference_score = reference_score_file
        .map(|path| {
            let values = Npy::load(&path)?.f32_values();
            let [score] = values.as_slice() else {
                return Err(format!(
                    "{} must hold one normalized score, found {} values",
                    path.display(),
                    values.len()
                ));
            };
            Ok(f64::from(*score))
        })
        .transpose()?;

    let device = Device::rocm(0);
    let record = checkpoint_record()?;
    let encoder_hidden = encoder_output(&device, &record.model)?;
    let decoder = load_decoder(checkpoint_file()?, &device, &record.model)
        .map_err(|error| error.to_string())?;
    let prefix = record
        .generation
        .forced_prefix()
        .map_err(|error| error.to_string())?;
    let max_length = record.generation.max_length as usize;

    let started = SystemTime::now();
    let outcome = beam_decode(
        &decoder,
        encoder_hidden.clone(),
        &record,
        &prefix,
        num_beams,
        max_length,
        REFERENCE_LENGTH_PENALTY,
    )?;
    let matches_greedy = if num_beams == 1 {
        let greedy = greedy_decode(&decoder, encoder_hidden, &record)?;
        Some(outcome.hypothesis.tokens == greedy[prefix.len()..])
    } else {
        None
    };
    let decode_wall = elapsed_seconds(started);

    let generated = &outcome.hypothesis.tokens;
    let generated_ids: Vec<i64> = generated.iter().map(|token| i64::from(*token)).collect();
    let verdict = beam_verdict(
        &generated_ids,
        &expected,
        f64::from(outcome.hypothesis.normalized_score),
        reference_score,
        matches_greedy,
    );
    let transcript = decode_transcript(&record.model, generated)?;
    let per_step_seconds = decode_wall / generated_ids.len().max(1) as f64;
    let stop = if generated.last() == Some(&record.generation.eos_token_id) {
        "eos"
    } else if prefix.len() + generated.len() == max_length {
        "max_length"
    } else {
        "other"
    };

    let dir = results_dir("decoder-beam", run_id)?;
    write_npy_i64(
        &dir.join("tokens.npy"),
        &generated_ids,
        &[generated_ids.len()],
    )?;
    fs::write(dir.join("transcript.txt"), &transcript)
        .map_err(|error| format!("write transcript: {error}"))?;
    let mut summary = summary_json()
        .string("subcommand", "decoder-beam")
        .string("run_id", run_id)
        .string("device", "rocm:0")
        .int("num_beams", num_beams)
        .int("generated_len", verdict.generated_len)
        .int("reference_len", verdict.reference_len)
        .int("first_difference", verdict.first_difference)
        .string("stop", stop)
        .int("finished_set_size", outcome.finished_set_size)
        .num("normalized_score", verdict.normalized_score)
        .opt_num(
            "reference_normalized_score",
            verdict.reference_normalized_score,
        )
        .opt_num("beam_score_difference", verdict.beam_score_difference);
    if let Some(matches_greedy) = verdict.matches_greedy {
        summary = summary.flag("matches_greedy", matches_greedy);
    }
    let summary = summary
        .num("decode_wall_seconds", decode_wall)
        .num("per_step_seconds", per_step_seconds)
        .raw_value(
            "transcript",
            serde_json::to_string(&transcript).map_err(|error| error.to_string())?,
        )
        .flag("pass", verdict.pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(verdict.pass)
}

/// §6.5 — batch invariance: one sequence at batch 1 against the same inside batch 2.
fn decoder_batch_invariance(run_id: &str) -> Result<bool, String> {
    let started = SystemTime::now();
    let device = Device::rocm(0);
    let config = checkpoint_config()?;
    let d_model = config.d_model as usize;
    let encoder_hidden = encoder_output(&device, &config)?;
    let decoder =
        load_decoder(checkpoint_file()?, &device, &config).map_err(|error| error.to_string())?;
    let (ids, _) = decoder_input_ids(&device)?;
    let [_, positions] = ids.dims();

    let single = decoder
        .forward(ids.clone(), encoder_hidden.clone(), None)
        .map_err(|error| error.to_string())?;
    let single_values = single
        .cast(FloatDType::F32)
        .try_to_vec_as::<f32>()
        .map_err(readback_error)?;
    let (nan, inf) = nonfinite(&single_values);

    let ids_batched = Tensor::cat(vec![ids.clone(), ids], 0);
    let encoder_batched = Tensor::cat(vec![encoder_hidden.clone(), encoder_hidden], 0);
    let batched = decoder
        .forward(ids_batched, encoder_batched, None)
        .map_err(|error| error.to_string())?;
    let batched_values = batched
        .cast(FloatDType::F32)
        .try_to_vec_as::<f32>()
        .map_err(readback_error)?;
    let (batch_nan, batch_inf) = nonfinite(&batched_values);

    let reference: Vec<f64> = single_values.iter().map(|value| *value as f64).collect();
    let mut per_sequence = Vec::with_capacity(2);
    for sequence in 0..2 {
        let start = sequence * positions * d_model;
        let end = start + positions * d_model;
        let rfe = per_row_rfe(&batched_values[start..end], &reference, positions, d_model);
        per_sequence.push(rfe.iter().copied().fold(0.0_f64, f64::max));
    }
    let max_rfe = per_sequence.iter().copied().fold(0.0_f64, f64::max);
    let pass = nan == 0 && inf == 0 && batch_nan == 0 && batch_inf == 0;

    let dir = results_dir("decoder-batch-invariance", run_id)?;
    let summary = summary_json()
        .string("subcommand", "decoder-batch-invariance")
        .string("run_id", run_id)
        .string("device", "rocm:0")
        .int("nan", nan)
        .int("inf", inf)
        .int("batch_nan", batch_nan)
        .int("batch_inf", batch_inf)
        .num("max_per_row_rfe", max_rfe)
        .nested("per_sequence_rfe", &number_array(&per_sequence))
        .num("wall_seconds", elapsed_seconds(started))
        .flag("pass", pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(pass)
}

/// A deterministic short mel window (`[128, 200]`) from a seed.
///
/// A splitmix64 stream mapped to `[-1, 1)`; the sixteen windows differ only in
/// their seed (spec §6.3).
fn short_window(seed: u64, shapes: Shapes) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0x1234_5678_9ABC_DEF0);
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    (0..shapes.frontend_rows * SHORT_FRAMES)
        .map(|_| ((next() >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0)
        .collect()
}

/// Per-row relative Frobenius error (spec §6.1): `||c - r|| / (||r|| + 1e-8)`.
fn per_row_rfe(candidate: &[f32], reference: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..rows)
        .map(|row| {
            let base = row * cols;
            let mut numerator = 0.0_f64;
            let mut denominator = 0.0_f64;
            for column in 0..cols {
                let difference = candidate[base + column] as f64 - reference[base + column];
                numerator += difference * difference;
                denominator += reference[base + column] * reference[base + column];
            }
            numerator.sqrt() / (denominator.sqrt() + RFE_EPSILON)
        })
        .collect()
}

/// `[P50, P95, P99, P100]` with numpy's default linear interpolation.
fn percentiles(values: &[f64]) -> [f64; 4] {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    [50.0, 95.0, 99.0, 100.0].map(|q| percentile(&sorted, q))
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = q / 100.0 * (sorted.len() as f64 - 1.0);
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    let fraction = rank - lower as f64;
    sorted[lower] + fraction * (sorted[upper] - sorted[lower])
}

/// Count NaN and infinite values.
fn nonfinite(values: &[f32]) -> (usize, usize) {
    let mut nan = 0;
    let mut inf = 0;
    for value in values {
        if value.is_nan() {
            nan += 1;
        } else if value.is_infinite() {
            inf += 1;
        }
    }
    (nan, inf)
}

fn readback_error(error: impl std::fmt::Display) -> String {
    format!("tensor readback: {error}")
}

fn checkpoint_file() -> Result<PathBuf, String> {
    let directory = env::var_os("WHISPER_CHECKPOINT")
        .map(PathBuf::from)
        .ok_or("set WHISPER_CHECKPOINT to the checkpoint directory")?;
    Ok(directory.join("model.safetensors"))
}

fn golden_dir() -> PathBuf {
    env::var_os("CONFORM_GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("golden"))
}

fn run_id() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);
    format!("run-{seconds}-{}", std::process::id())
}

fn results_dir(subcommand: &str, run_id: &str) -> Result<PathBuf, String> {
    let base = env::var_os("CONFORM_RESULTS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("results/raw"));
    let directory = base.join(subcommand).join(run_id);
    fs::create_dir_all(&directory)
        .map_err(|error| format!("create {}: {error}", directory.display()))?;
    Ok(directory)
}

fn write_summary(directory: &Path, summary: &Json) -> Result<(), String> {
    let path = directory.join("summary.json");
    fs::write(&path, summary.render()).map_err(|error| format!("write {}: {error}", path.display()))
}

/// A sub-test summary's opening fields: the build, the attention path and the
/// process-wide decline count read at summary time, and the LayerNorm path
/// with its decline count beside them
/// (`openspec/specs/rtf-measurement/spec.md`, the summary requirement).
fn summary_json() -> Json {
    Json::new()
        .string("build", "Burn autotune-off")
        .string(
            "attention_path",
            colcheia_whisper::attention_direct::ATTENTION_PATH,
        )
        .uint(
            "decline_count",
            colcheia_whisper::attention_direct::decline_count(),
        )
        .string(
            "layernorm_path",
            colcheia_whisper::layernorm_direct::LAYERNORM_PATH,
        )
        .uint(
            "layernorm_decline_count",
            colcheia_whisper::layernorm_direct::decline_count(),
        )
}

fn percentile_json(values: &[f64; 4]) -> Json {
    Json::new()
        .num("p50", values[0])
        .num("p95", values[1])
        .num("p99", values[2])
        .num("p100", values[3])
}

fn number_array(values: &[f64]) -> Json {
    let body = values
        .iter()
        .map(|value| {
            if value.is_finite() {
                format!("{value}")
            } else {
                "null".to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(",");
    Json::raw(format!("[{body}]"))
}

/// A minimal `.npy` reader for little-endian f16/f32/f64, C order.
struct Npy {
    dtype: NpyDtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
    fortran_order: bool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum NpyDtype {
    F16,
    F32,
    F64,
    I64,
}

impl Npy {
    fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
        if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
            return Err(format!("{} is not a .npy file", path.display()));
        }
        let major = bytes[6];
        let (header_offset, header_len) = if major == 1 {
            (10usize, u16::from_le_bytes([bytes[8], bytes[9]]) as usize)
        } else {
            (
                12,
                u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            )
        };
        let header = std::str::from_utf8(&bytes[header_offset..header_offset + header_len])
            .map_err(|error| format!("{} header: {error}", path.display()))?;
        let dtype = if header.contains("'<f2'") {
            NpyDtype::F16
        } else if header.contains("'<f4'") {
            NpyDtype::F32
        } else if header.contains("'<f8'") {
            NpyDtype::F64
        } else if header.contains("'<i8'") {
            NpyDtype::I64
        } else {
            return Err(format!("{}: unsupported dtype in {header}", path.display()));
        };
        if !header.contains("'fortran_order': False") && !header.contains("'fortran_order': True") {
            return Err(format!("{}: unsupported order in {header}", path.display()));
        }
        let fortran_order = header.contains("'fortran_order': True");
        let shape = parse_shape(header)?;
        let payload = bytes[header_offset + header_len..].to_vec();
        let count: usize = shape.iter().product();
        let width = match dtype {
            NpyDtype::F16 => 2,
            NpyDtype::F32 => 4,
            NpyDtype::F64 => 8,
            NpyDtype::I64 => 8,
        };
        if payload.len() != count * width {
            return Err(format!(
                "{}: payload {} bytes does not match {count} elements of {width} bytes",
                path.display(),
                payload.len()
            ));
        }
        Ok(Self {
            dtype,
            shape,
            bytes: payload,
            fortran_order,
        })
    }

    fn expect_shape(&self, expected: &[usize]) -> Result<(), String> {
        if self.shape != expected {
            return Err(format!(
                "expected shape {expected:?}, found {:?}",
                self.shape
            ));
        }
        Ok(())
    }

    fn f32_values(&self) -> Vec<f32> {
        let values = match self.dtype {
            NpyDtype::F16 => self
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| f16_to_f32(u16::from_le_bytes(*chunk)))
                .collect(),
            NpyDtype::F32 => self
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect(),
            NpyDtype::F64 => self
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| f64::from_le_bytes(*chunk) as f32)
                .collect(),
            NpyDtype::I64 => self
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| i64::from_le_bytes(*chunk) as f32)
                .collect(),
        };
        self.logical_order(values)
    }

    fn f64_values(&self) -> Vec<f64> {
        let values = match self.dtype {
            NpyDtype::F16 => self
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| f16_to_f32(u16::from_le_bytes(*chunk)) as f64)
                .collect(),
            NpyDtype::F32 => self
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk) as f64)
                .collect(),
            NpyDtype::F64 => self
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| f64::from_le_bytes(*chunk))
                .collect(),
            NpyDtype::I64 => self
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| i64::from_le_bytes(*chunk) as f64)
                .collect(),
        };
        self.logical_order(values)
    }

    fn i64_values(&self) -> Result<Vec<i64>, String> {
        if self.dtype != NpyDtype::I64 {
            return Err(format!("expected an int64 array, found {:?}", self.dtype));
        }
        let values = self
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| i64::from_le_bytes(*chunk))
            .collect();
        Ok(self.logical_order(values))
    }

    fn logical_order<T: Copy>(&self, values: Vec<T>) -> Vec<T> {
        if !self.fortran_order || self.shape.len() < 2 {
            return values;
        }

        if values.is_empty() {
            return values;
        }
        let mut logical = vec![values[0]; values.len()];
        let mut indices = vec![0; self.shape.len()];
        for (flat, value) in values.into_iter().enumerate() {
            let mut remainder = flat;
            for (index, dimension) in indices.iter_mut().zip(&self.shape) {
                *index = remainder % dimension;
                remainder /= dimension;
            }
            let mut c_offset = 0;
            for (index, dimension) in indices.iter().zip(&self.shape) {
                c_offset = c_offset * dimension + index;
            }
            logical[c_offset] = value;
        }
        logical
    }
}

fn parse_shape(header: &str) -> Result<Vec<usize>, String> {
    let start = header.find("'shape': (").ok_or("npy header has no shape")? + "'shape': (".len();
    let rest = &header[start..];
    let end = rest.find(')').ok_or("npy header shape is not closed")?;
    rest[..end]
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(|entry| entry.parse::<usize>().map_err(|error| error.to_string()))
        .collect()
}

/// IEEE-754 binary16 to f32.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) & 1;
    let exponent = (bits >> 10) & 0x1F;
    let fraction = bits & 0x3FF;
    let magnitude = if exponent == 0 {
        (fraction as f32) * 2.0_f32.powi(-24)
    } else if exponent == 0x1F {
        if fraction == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + fraction as f32 / 1024.0) * 2.0_f32.powi(exponent as i32 - 15)
    };
    if sign == 1 {
        -magnitude
    } else {
        magnitude
    }
}

/// Write a C-order little-endian f32 `.npy`.
fn write_npy_i64(path: &Path, values: &[i64], shape: &[usize]) -> Result<(), String> {
    let shape_text = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let mut header =
        format!("{{'descr': '<i8', 'fortran_order': False, 'shape': ({shape_text},), }}");
    let prefix = 10;
    let padding = (64 - ((prefix + header.len() + 1) % 64)) % 64;
    header.push_str(&" ".repeat(padding));
    header.push('\n');
    let mut bytes = Vec::with_capacity(prefix + header.len() + values.len() * 8);
    bytes.extend_from_slice(b"\x93NUMPY");
    bytes.extend_from_slice(&[1, 0]);
    bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|error| format!("write {}: {error}", path.display()))
}

fn write_npy_f32(path: &Path, values: &[f32], shape: &[usize]) -> Result<(), String> {
    let shape_text = shape
        .iter()
        .map(|dimension| dimension.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({shape_text},), }}");
    let prefix = 10;
    let total = prefix + header.len() + 1;
    let padding = (64 - (total % 64)) % 64;
    header.push_str(&" ".repeat(padding));
    header.push('\n');

    let mut out = Vec::with_capacity(prefix + header.len() + values.len() * 4);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, out).map_err(|error| format!("write {}: {error}", path.display()))
}

/// A minimal JSON object builder.
struct Json {
    fields: Vec<(String, String)>,
}

impl Json {
    fn new() -> Self {
        Self { fields: Vec::new() }
    }

    fn raw(rendered: String) -> Self {
        Self {
            fields: vec![(String::new(), rendered)],
        }
    }

    fn push(mut self, key: &str, value: String) -> Self {
        self.fields.push((key.to_owned(), value));
        self
    }

    fn num(self, key: &str, value: f64) -> Self {
        let rendered = if value.is_finite() {
            format!("{value}")
        } else {
            "null".to_owned()
        };
        self.push(key, rendered)
    }

    fn int(self, key: &str, value: usize) -> Self {
        self.push(key, value.to_string())
    }

    fn uint(self, key: &str, value: u64) -> Self {
        self.push(key, value.to_string())
    }

    fn flag(self, key: &str, value: bool) -> Self {
        self.push(key, value.to_string())
    }

    /// Push an already-rendered JSON value under `key` (arrays, nested literals).
    fn raw_value(self, key: &str, rendered: String) -> Self {
        self.push(key, rendered)
    }

    /// Push an integer or JSON `null`.
    fn opt_int(self, key: &str, value: Option<usize>) -> Self {
        let rendered = value.map_or_else(|| "null".to_owned(), |value| value.to_string());
        self.push(key, rendered)
    }

    /// Push a finite float or JSON `null`.
    fn opt_num(self, key: &str, value: Option<f64>) -> Self {
        match value {
            Some(value) => self.num(key, value),
            None => self.push(key, "null".to_owned()),
        }
    }

    fn string(self, key: &str, value: &str) -> Self {
        self.push(key, format!("\"{}\"", escape(value)))
    }

    fn nested(self, key: &str, value: &Json) -> Self {
        self.push(key, value.render())
    }

    fn render(&self) -> String {
        if self.fields.len() == 1 && self.fields[0].0.is_empty() {
            return self.fields[0].1.clone();
        }
        let body = self
            .fields
            .iter()
            .map(|(key, value)| format!("\"{}\":{}", escape(key), value))
            .collect::<Vec<_>>()
            .join(",");
        format!("{{{body}}}")
    }
}

fn escape(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}
