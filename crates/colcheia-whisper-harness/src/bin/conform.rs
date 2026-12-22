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
//! * `decoder-timestamped`, `frontend-short`, `long-form` and `detector` — the
//!   long-form change's additions: the timestamped decode against each voice
//!   fixture set, the whole log-mel including a short window's padding region,
//!   the long-form entry point against the per-window references, and the
//!   detector's device proof against its oracle dumps.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use colcheia_whisper_harness::{
    environment, fixtures, flags, result_keys, stop_reason, subcommands,
};

use burn::tensor::{DType, Device, FloatDType, Int, Tensor, TensorData};
use colcheia_speech_windowing::{speech_chunks, BoundaryOptions, SpeechChunk, WindowingError};
use colcheia_voice_activity::{DetectorConfig, VoiceActivityDetector, WeightsFile};
use colcheia_whisper::{
    beam_decode, build_timestamped_segments, decode_transcript, device_configured_for_checkpoint,
    greedy_decode, greedy_decode_timestamped, guard_config_provenance, load_decoder,
    load_decoder_report, load_encoder, load_encoder_report, sha256_hex,
    transcribe_long_form_windows, KVCache, LongFormOptions, LongFormPieces, TimestampedSegment,
    TranscribedSegment, WhisperCheckpointConfig, WhisperDecoder, WhisperFrontend,
    WhisperGenerationConfig, WhisperModelConfig, WhisperPreprocessorConfig, WhisperTokenizer,
};
use serde::Deserialize;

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
/// The timestamp resolution of a timestamp token: 0.02 s
/// (`models/whisper/generation_whisper.py:407` at transformers 4.57.3 in the
/// pinned reference image).
const TIMESTAMP_PRECISION: f64 = 0.02;
/// A window's length in timestamp units: 3000 log-mel frames at 0.01 s each
/// divided by the 0.02 s timestamp resolution
/// (`models/whisper/generation_whisper.py:2075`).
const WINDOW_TIMESTAMP_UNITS: f64 = 1500.0;
/// The short-frontend fixture's waveform: the window set's six seconds.
const SHORT_WAVEFORM_SAMPLES: usize = 96_000;
/// The first log-mel frame whose 400-sample window starts at or past the short
/// waveform's last sample, so the content cannot reach it: the STFT centers
/// with 200 samples of padding at hop 160, so frame `f` covers original
/// samples `[160 f − 200, 160 f + 200)`; 160 × 601 − 200 = 95960 still holds
/// sample 95999 and 160 × 602 − 200 = 96120 does not.
const PADDING_FIRST_FRAME: usize = 602;
/// The frontend rule's ratio line: the candidate's P50 is at most this times
/// the baseline's P50. Derived from the measured spread of the committed
/// clips (2026-12-11): 1.811 on the thirty-second waveform, 2.298 on the
/// window fixture's content frames, 2.36 on the quietest class of value
/// (`openspec/changes/vad-chunked-long-form-transcription/specs/conformance-harness/spec.md`,
/// "The frontend tolerance rule compares whole frontends").
const FRONTEND_RATIO_LIMIT: f64 = 2.5;
/// The frontend rule's absolute line: the candidate's P50 is at most this.
/// It sits 9.0 times above the largest P50 a float32 frontend measured on
/// content frames and 3.4 times below the window fixture's float16 mel P50,
/// so it refuses a half-precision frontend and admits the float32 one.
const FRONTEND_CANDIDATE_LIMIT: f64 = 1e-5;
/// The detector's device rule: the port's per-frame probabilities differ from
/// its oracle's by at most 1e-4 in absolute value, with no NaN or Inf
/// (`openspec/changes/vad-chunked-long-form-transcription/specs/voice-activity-detection/spec.md`,
/// the device scenario's re-derived rule).
const DETECTOR_DEVICE_RULE: f32 = 1e-4;
/// The speech-windowing machine's rate, shared by the detector and the machine.
const SPEECH_SAMPLING_RATE: usize = 16_000;
/// The usage line every argument error prints before exiting with code 2.
fn usage_line() -> String {
    format!(
        "usage: whisper-conform <{golden}|{frontend}|{property}|{loader} {check_all_keys}|{decoder_golden} [{layers} DIR]|{decoder_golden_incremental}|{decoder_cache_identity} [{beams} <width>]|{decoder_greedy}|{decoder_beam} <width>|{decoder_batch_invariance}|{decoder_timestamped}|{frontend_short}|{long_form}|{detector}>",
        golden = subcommands::GOLDEN,
        frontend = subcommands::FRONTEND,
        property = subcommands::PROPERTY,
        loader = subcommands::LOADER,
        check_all_keys = flags::CHECK_ALL_KEYS,
        decoder_golden = subcommands::DECODER_GOLDEN,
        layers = flags::LAYERS,
        decoder_golden_incremental = subcommands::DECODER_GOLDEN_INCREMENTAL,
        decoder_cache_identity = subcommands::DECODER_CACHE_IDENTITY,
        beams = flags::BEAMS,
        decoder_greedy = subcommands::DECODER_GREEDY,
        decoder_beam = subcommands::DECODER_BEAM,
        decoder_batch_invariance = subcommands::DECODER_BATCH_INVARIANCE,
        decoder_timestamped = subcommands::DECODER_TIMESTAMPED,
        frontend_short = subcommands::FRONTEND_SHORT,
        long_form = subcommands::LONG_FORM,
        detector = subcommands::DETECTOR,
    )
}

fn layers_usage(subcommand: &str) -> String {
    format!(
        "usage: whisper-conform {subcommand} [{layers} DIR]",
        layers = flags::LAYERS,
    )
}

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
    let directory = env::var_os(environment::CHECKPOINT)
        .map(PathBuf::from)
        .ok_or_else(|| {
            format!(
                "set {} to the checkpoint directory",
                environment::CHECKPOINT
            )
        })?;
    WhisperModelConfig::from_checkpoint_dir(&directory).map_err(|error| error.to_string())
}

/// The checkpoint's preprocessor configuration, built from the `WHISPER_CHECKPOINT` directory.
fn checkpoint_preprocessor() -> Result<WhisperPreprocessorConfig, String> {
    let directory = env::var_os(environment::CHECKPOINT)
        .map(PathBuf::from)
        .ok_or_else(|| {
            format!(
                "set {} to the checkpoint directory",
                environment::CHECKPOINT
            )
        })?;
    WhisperPreprocessorConfig::from_checkpoint_dir(&directory).map_err(|error| error.to_string())
}

/// The checkpoint's model and generation records, built from the `WHISPER_CHECKPOINT` directory.
fn checkpoint_record() -> Result<WhisperCheckpointConfig, String> {
    let directory = env::var_os(environment::CHECKPOINT)
        .map(PathBuf::from)
        .ok_or_else(|| {
            format!(
                "set {} to the checkpoint directory",
                environment::CHECKPOINT
            )
        })?;
    WhisperCheckpointConfig::from_checkpoint_dir(&directory).map_err(|error| error.to_string())
}

/// Resolve the golden root from its environment override or the default directory.
fn golden_root() -> PathBuf {
    env::var_os(environment::CONFORM_GOLDEN_ROOT)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(fixtures::GOLDEN_DIR))
}

/// Select fixture provenance first, then root provenance, preserving the fixture path on absence.
fn provenance_path(golden_directory: &Path, golden_root: &Path) -> PathBuf {
    let fixture_provenance = golden_directory.join(fixtures::PROVENANCE);
    if fixture_provenance.is_file() {
        return fixture_provenance;
    }

    let root_provenance = golden_root.join(fixtures::PROVENANCE);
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
    let Some(directory) = env::var_os(environment::CHECKPOINT).map(PathBuf::from) else {
        return Ok(());
    };
    let provenance = provenance_path(&golden_dir(), &golden_root());
    guard_config_provenance(directory.join(fixtures::CHECKPOINT_CONFIG), &provenance)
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
    DecoderTimestamped,
    FrontendShort,
    LongForm,
    Detector,
}

/// What the argument list says to run, or the usage line to print.
enum ParsedArguments {
    Mode(ConformMode),
    Usage(String),
}

/// The sub-test's arguments after its own word must be exactly `rest`.
fn no_arguments(rest: &[String]) -> Option<()> {
    rest.is_empty().then_some(())
}

/// Parse the whole argument list (the binary's name excluded) into a mode.
fn parse_arguments(arguments: &[String]) -> ParsedArguments {
    let Some((subcommand, rest)) = arguments.split_first() else {
        return ParsedArguments::Usage(usage_line());
    };
    let mode = match subcommand.as_str() {
        subcommands::GOLDEN => match rest {
            [] => Some(ConformMode::Golden(None)),
            [flag, path] if flag == flags::LAYERS => {
                Some(ConformMode::Golden(Some(PathBuf::from(path))))
            }
            _ => return ParsedArguments::Usage(layers_usage(subcommands::GOLDEN)),
        },
        subcommands::FRONTEND if no_arguments(rest).is_some() => Some(ConformMode::Frontend),
        subcommands::PROPERTY if no_arguments(rest).is_some() => Some(ConformMode::Property),
        subcommands::LOADER if rest.len() == 1 && rest[0] == flags::CHECK_ALL_KEYS => {
            Some(ConformMode::Loader)
        }
        subcommands::DECODER_GOLDEN => match rest {
            [] => Some(ConformMode::DecoderGolden(None)),
            [flag, path] if flag == flags::LAYERS => {
                Some(ConformMode::DecoderGolden(Some(PathBuf::from(path))))
            }
            _ => return ParsedArguments::Usage(layers_usage(subcommands::DECODER_GOLDEN)),
        },
        subcommands::DECODER_GOLDEN_INCREMENTAL if no_arguments(rest).is_some() => {
            Some(ConformMode::DecoderGoldenIncremental)
        }
        subcommands::DECODER_CACHE_IDENTITY => {
            parse_cache_identity_args(rest).map(ConformMode::DecoderCacheIdentity)
        }
        subcommands::DECODER_GREEDY if no_arguments(rest).is_some() => {
            Some(ConformMode::DecoderGreedy)
        }
        subcommands::DECODER_BEAM => match rest {
            [width] => parse_beam_width(Some(width)).map(ConformMode::DecoderBeam),
            _ => None,
        },
        subcommands::DECODER_BATCH_INVARIANCE if no_arguments(rest).is_some() => {
            Some(ConformMode::DecoderBatchInvariance)
        }
        subcommands::DECODER_TIMESTAMPED if no_arguments(rest).is_some() => {
            Some(ConformMode::DecoderTimestamped)
        }
        subcommands::FRONTEND_SHORT if no_arguments(rest).is_some() => {
            Some(ConformMode::FrontendShort)
        }
        subcommands::LONG_FORM if no_arguments(rest).is_some() => Some(ConformMode::LongForm),
        subcommands::DETECTOR if no_arguments(rest).is_some() => Some(ConformMode::Detector),
        _ => None,
    };
    match mode {
        Some(mode) => ParsedArguments::Mode(mode),
        None => ParsedArguments::Usage(usage_line()),
    }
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
        [flag, width] if flag == flags::BEAMS => parse_beam_width(Some(width)).map(Some),
        _ => None,
    }
}

fn main() -> ExitCode {
    let arguments: Vec<String> = env::args().skip(1).collect();
    let mode = match parse_arguments(&arguments) {
        ParsedArguments::Mode(mode) => mode,
        ParsedArguments::Usage(line) => {
            eprintln!("{line}");
            return ExitCode::from(2);
        }
    };
    if let Err(error) = enforce_config_provenance() {
        eprintln!("error: {error}");
        return ExitCode::from(2);
    }
    let run_id = run_id();
    match mode {
        ConformMode::Golden(layers_dir) => finish(golden(&run_id, layers_dir.as_deref())),
        ConformMode::Frontend => finish(frontend(&run_id)),
        ConformMode::Property => finish(property(&run_id)),
        ConformMode::Loader => finish(loader_check()),
        ConformMode::DecoderGolden(layers_dir) => {
            finish(decoder_golden(&run_id, layers_dir.as_deref()))
        }
        ConformMode::DecoderGoldenIncremental => finish(decoder_golden_incremental(&run_id)),
        ConformMode::DecoderCacheIdentity(num_beams) => {
            finish(decoder_cache_identity(&run_id, num_beams))
        }
        ConformMode::DecoderGreedy => finish(decoder_greedy(&run_id)),
        ConformMode::DecoderBeam(width) => finish(decoder_beam(&run_id, width)),
        ConformMode::DecoderBatchInvariance => finish(decoder_batch_invariance(&run_id)),
        ConformMode::DecoderTimestamped => finish(decoder_timestamped(&run_id)),
        ConformMode::FrontendShort => finish(frontend_short(&run_id)),
        ConformMode::LongForm => finish(long_form(&run_id)),
        ConformMode::Detector => finish(detector(&run_id)),
    }
}

/// Turn a conformance subcommand's outcome into the process's exit code.
fn finish<E: std::fmt::Display>(outcome: Result<bool, E>) -> ExitCode {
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
    let mel = Npy::load(&golden_dir.join(fixtures::MEL_INPUT))?;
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

    let dir = results_dir(subcommands::GOLDEN, run_id)?;
    write_npy_f32(
        &dir.join(fixtures::CANDIDATE),
        &candidate,
        &[1, shapes.encoder_rows, shapes.encoder_cols],
    )?;

    let summary = summary_json()
        .string(result_keys::SUBCOMMAND, subcommands::GOLDEN)
        .string(result_keys::RUN_ID, run_id)
        .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE)
        .string(result_keys::CHECKPOINT, fixtures::CHECKPOINT_WEIGHTS)
        .nested(result_keys::CANDIDATE, &percentile_json(&candidate_p))
        .nested(result_keys::BASELINE, &percentile_json(&baseline_p))
        .num(result_keys::RATIO, candidate_p[0] / baseline_p[0])
        .int(result_keys::NAN, nan)
        .int(result_keys::INF, inf)
        .flag(result_keys::PASS, pass);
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
        .string(result_keys::SUBCOMMAND, subcommands::LOADER)
        .int(result_keys::APPLIED, applied)
        .int(result_keys::UNUSED, unused)
        .int(result_keys::MISSING, missing)
        .flag(result_keys::CHECK_ALL_KEYS, check_all_keys);
    println!("{}", summary.render());
    Ok(check_all_keys)
}

/// The frontend conformance rule, one line for the `frontend` and
/// `frontend_short` sub-tests: the candidate's P50 is at most
/// [`FRONTEND_RATIO_LIMIT`] times the baseline's P50 and at most
/// [`FRONTEND_CANDIDATE_LIMIT`], with no NaN or Inf in the output checked by
/// the caller.
///
/// Serves `openspec/specs/conformance-harness/spec.md`, "The frontend
/// tolerance rule compares whole frontends". The line is derived from the
/// measured spread of the two committed clips (2026-12-11) in
/// `crates/colcheia-whisper/results/conformance.md`, "Frontend rule
/// re-derived (2026-12-11)".
fn frontend_rule(candidate_p50: f64, baseline_p50: f64) -> bool {
    candidate_p50 <= FRONTEND_RATIO_LIMIT * baseline_p50
        && candidate_p50 <= FRONTEND_CANDIDATE_LIMIT
}

/// §6.2 — the f32 log-mel frontend against the torch fp64 reference.
fn frontend(run_id: &str) -> Result<bool, String> {
    let device = Device::rocm(0);
    let config = checkpoint_config()?;
    let preprocessor = checkpoint_preprocessor()?;
    let shapes = Shapes::from_config(&config);
    let golden_dir = golden_dir();
    let waveform = Npy::load(&golden_dir.join(fixtures::WAVEFORM_F32))?;
    let reference = Npy::load(&golden_dir.join(fixtures::FRONTEND_LOGMEL_FP64))?;
    let baseline = Npy::load(&golden_dir.join(fixtures::FRONTEND_LOGMEL_FP32))?;
    waveform.expect_shape(&[1, 480_000])?;
    reference.expect_shape(&[1, shapes.frontend_rows, shapes.frontend_cols])?;
    baseline.expect_shape(&[1, shapes.frontend_rows, shapes.frontend_cols])?;
    let reference = reference.f64_values();
    let baseline = baseline.f32_values();

    let audio = Tensor::<2>::from_data(
        TensorData::new(waveform.f32_values(), [1, 480_000]),
        (&device, DType::F32),
    );
    let frontend = WhisperFrontend::new(
        &device,
        config.num_mel_bins,
        preprocessor.n_fft,
        preprocessor.n_samples,
    )
    .map_err(|error| error.to_string())?;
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
    let pass = frontend_rule(candidate_p[0], baseline_p[0]) && nan == 0 && inf == 0;

    let dir = results_dir(subcommands::FRONTEND, run_id)?;
    write_npy_f32(
        &dir.join(fixtures::CANDIDATE),
        &candidate,
        &[1, shapes.frontend_rows, shapes.frontend_cols],
    )?;

    let summary = summary_json()
        .string(result_keys::SUBCOMMAND, subcommands::FRONTEND)
        .string(result_keys::RUN_ID, run_id)
        .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE)
        .nested(result_keys::CANDIDATE, &percentile_json(&candidate_p))
        .nested(result_keys::BASELINE, &percentile_json(&baseline_p))
        .num(result_keys::RATIO, candidate_p[0] / baseline_p[0])
        .num(result_keys::RATIO_LIMIT, FRONTEND_RATIO_LIMIT)
        .num(result_keys::CANDIDATE_P50_LIMIT, FRONTEND_CANDIDATE_LIMIT)
        .int(result_keys::NAN, nan)
        .int(result_keys::INF, inf)
        .flag(result_keys::PASS, pass);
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

    let dir = results_dir(subcommands::PROPERTY, run_id)?;
    write_npy_f32(
        &dir.join("batch.npy"),
        &batch_values,
        &[SHORT_BATCH, SHORT_POSITIONS, shapes.encoder_cols],
    )?;

    let summary = summary_json()
        .string(result_keys::SUBCOMMAND, subcommands::PROPERTY)
        .string(result_keys::RUN_ID, run_id)
        .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE)
        .flag(result_keys::DETERMINISM_BYTES_EQUAL, deterministic)
        .int(result_keys::NAN, nan)
        .int(result_keys::INF, inf)
        .int(result_keys::BATCH_NAN, batch_nan)
        .int(result_keys::BATCH_INF, batch_inf)
        .num(result_keys::BATCH_MAX_RFE, batch_max)
        .nested(
            result_keys::BATCH_PER_WINDOW_RFE,
            &number_array(&per_window),
        )
        .flag(result_keys::PASS, pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(pass)
}

/// Load the encoder and run it on the committed golden mel (spec §6.1).
fn encoder_output(device: &Device, config: &WhisperModelConfig) -> Result<Tensor<3>, String> {
    let shapes = Shapes::from_config(config);
    let encoder =
        load_encoder(checkpoint_file()?, device, config).map_err(|error| error.to_string())?;
    let mel = Npy::load(&golden_dir().join(fixtures::MEL_INPUT))?;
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
    let reference = Npy::load(&golden_dir.join(fixtures::DECODER_LOGITS_FP32))?;
    let baseline = Npy::load(&golden_dir.join(fixtures::DECODER_LOGITS_F16))?;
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

    let dir = results_dir(subcommands::DECODER_GOLDEN, run_id)?;
    write_npy_f32(
        &dir.join(fixtures::CANDIDATE),
        &candidate,
        &[batch, positions, vocab],
    )?;

    let summary = summary_json()
        .string(result_keys::SUBCOMMAND, subcommands::DECODER_GOLDEN)
        .string(result_keys::RUN_ID, run_id)
        .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE)
        .nested(result_keys::CANDIDATE, &percentile_json(&candidate_p))
        .nested(result_keys::BASELINE, &percentile_json(&baseline_p))
        .num(result_keys::RATIO, candidate_p[0] / baseline_p[0])
        .int(result_keys::NAN, nan)
        .int(result_keys::INF, inf)
        .int(result_keys::POSITIONS, positions)
        .num(result_keys::WALL_SECONDS, elapsed_seconds(started))
        .flag(result_keys::PASS, pass);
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

    let dir = results_dir(subcommands::DECODER_CACHE_IDENTITY, run_id)?;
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
        .string(result_keys::SUBCOMMAND, subcommands::DECODER_CACHE_IDENTITY)
        .string(result_keys::RUN_ID, run_id)
        .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE);
    if let Some(num_beams) = num_beams {
        summary = summary.int(result_keys::NUM_BEAMS, num_beams);
    }
    let summary = summary
        .flag(
            result_keys::BATCHED_INCREMENTAL_BITWISE_EQUAL,
            verdict.batched_incremental_bitwise_equal,
        )
        .flag(
            result_keys::POISONED_VS_BATCHED_BITWISE_EQUAL,
            verdict.poisoned_vs_batched_bitwise_equal,
        )
        .flag(
            result_keys::CACHE_LENGTH_INVARIANT_BITWISE,
            verdict.cache_length_invariant_bitwise,
        )
        .flag(
            result_keys::ONE_POSITION_QUERY_BITWISE_EQUAL,
            verdict.one_position_query_bitwise_equal,
        )
        .num(
            result_keys::ONE_POSITION_QUERY_MAX_DIFFERENCE,
            verdict.one_position_query_max_difference,
        )
        .raw_value(
            result_keys::LAYER_BITWISE_EQUAL,
            bool_array(&verdict.layer_bitwise_equal),
        )
        .raw_value(
            result_keys::LAYER_WITHIN_BOUND,
            bool_array(&verdict.layer_within_bound),
        )
        .nested(
            result_keys::LAYER_MAX_ULP_RATIO,
            &number_array(&verdict.layer_max_ulp_ratio),
        )
        .num(result_keys::MAX_ULP_RATIO, verdict.max_ulp_ratio)
        .opt_int(
            result_keys::FIRST_DIVERGING_LAYER,
            verdict.first_diverging_layer,
        )
        .opt_int(
            result_keys::FIRST_DIVERGING_POSITION,
            verdict.first_diverging_position,
        )
        .num(
            result_keys::MAX_LAYER_ABS_DIFFERENCE,
            verdict.max_layer_abs_difference,
        )
        .num(result_keys::MAX_ABS_DIFFERENCE, verdict.max_abs_difference)
        .num(
            result_keys::MAX_ABS_DIFFERENCE_POISONED,
            verdict.max_abs_difference_poisoned,
        )
        .int(result_keys::NAN, verdict.nan)
        .int(result_keys::INF, verdict.inf)
        .int(result_keys::POSITIONS, positions)
        .num(result_keys::WALL_SECONDS, elapsed_seconds(started))
        .flag(result_keys::PASS, verdict.pass);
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
    let reference = Npy::load(&golden_dir.join(fixtures::DECODER_LOGITS_FP32))?;
    let baseline = Npy::load(&golden_dir.join(fixtures::DECODER_LOGITS_F16))?;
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

    let dir = results_dir(subcommands::DECODER_GOLDEN_INCREMENTAL, run_id)?;
    let summary = summary_json()
        .string(
            result_keys::SUBCOMMAND,
            subcommands::DECODER_GOLDEN_INCREMENTAL,
        )
        .string(result_keys::RUN_ID, run_id)
        .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE)
        .int(result_keys::POSITIONS, positions)
        .nested(result_keys::CANDIDATE, &percentile_json(&candidate_p))
        .nested(result_keys::BASELINE, &percentile_json(&baseline_p))
        .nested(result_keys::RATIO, &percentile_json(&ratio))
        .int(result_keys::NAN, nan)
        .int(result_keys::INF, inf)
        .num(result_keys::WALL_SECONDS, elapsed_seconds(started))
        .flag(result_keys::PASS, pass);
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
        beam_verdict, cache_identity_verdict, detector_device_summary, detector_input_summary,
        detector_verdict, first_difference, first_value_difference, frontend_rule, load_reference,
        padding_max_abs_difference, parse_arguments, parse_beam_width, parse_cache_identity_args,
        provenance_path, repeat_encoder_rows, repeat_token_rows, restored_first_difference,
        segment_first_difference, summary_json, two_decimals, usage_line, waveform_samples,
        window_comparison, within_cache_identity_bound, write_npy_f32, CacheIdentityArm,
        ConformMode, DetectorGolden, DetectorVerdict, Npy, ParsedArguments,
        RestoredSegmentReference, RestoredWindowsReference, SegmentRecord, SpeechChunk,
        TimestampedSegmentsReference, TimestampedWindowsReference, TranscribedSegment,
        WindowSummary, DETECTOR_DEVICE_RULE, FRONTEND_CANDIDATE_LIMIT, FRONTEND_RATIO_LIMIT,
        LONG_FORM_BOUNDARY_TOLERANCE_SECONDS, PADDING_FIRST_FRAME, SHORT_WAVEFORM_SAMPLES,
    };
    use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};
    use colcheia_speech_windowing::WindowingError;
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
    fn the_detector_summary_is_json() {
        let verdict = DetectorVerdict {
            frames: 777,
            oracle_frames: 777,
            candidate_chunks: vec![
                SpeechChunk {
                    start: 2816,
                    end: 397600,
                },
                SpeechChunk {
                    start: 500000,
                    end: 600000,
                },
            ],
            oracle_chunks: vec![SpeechChunk {
                start: 3328,
                end: 397600,
            }],
            chunks_equal: false,
            max_abs_diff: 0.0,
            at_frame: 0,
            nan: 0,
            inf: 0,
            failures: Vec::new(),
            pass: false,
        };
        let input: serde_json::Value = serde_json::from_str(
            &detector_input_summary(
                "human-clip",
                "release",
                "probabilities_release_human-clip.f32",
                &verdict,
            )
            .render(),
        )
        .expect("the detector's per-input summary is JSON");
        assert_eq!(
            input["candidate_chunks"],
            serde_json::json!([[2816, 397600], [500000, 600000]])
        );
        assert_eq!(input["oracle_chunks"], serde_json::json!([[3328, 397600]]));

        let cut = [
            SpeechChunk {
                start: 100,
                end: 200,
            },
            SpeechChunk {
                start: 300,
                end: 400,
            },
        ];
        let window = WindowSummary {
            position: 0,
            reference_index: 0,
            chunk_cut_equal: true,
            chunk_cut: &cut,
            audio_length_equal: true,
            generated_length_equal: true,
            generated_len: 20,
            reference_len: 20,
            ids_equal: true,
            first_difference: None,
            stop: "eos",
            reference_stop: "eos",
            texts_equal: true,
            words_equal: true,
            segment_count_equal: true,
            max_boundary_difference: Some(0.0),
            restored_difference: None,
            pass: true,
        };
        let summary: serde_json::Value = serde_json::from_str(&window.json().render())
            .expect("the long-form per-window summary is JSON");
        assert_eq!(
            summary["chunk_cut"],
            serde_json::json!([[100, 200], [300, 400]])
        );
    }

    #[test]
    fn the_detector_summary_names_the_device_s_default_float_dtype() {
        let f16 = detector_device_summary(Some(FloatDType::F16)).render();
        assert!(
            f16.contains("\"device_default_float_dtype\":\"F16\""),
            "the builder names the F16 default: {f16}"
        );
        let f32 = detector_device_summary(Some(FloatDType::F32)).render();
        assert!(
            f32.contains("\"device_default_float_dtype\":\"F32\""),
            "the builder names the F32 default: {f32}"
        );
        let unset = detector_device_summary(None).render();
        assert!(
            unset.contains("\"device_default_float_dtype\":\"not set\""),
            "the builder names a settings value with no dtype: {unset}"
        );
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
        assert!(usage_line().contains("decoder-cache-identity [--beams <width>]"));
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
                    .expect("read encoder output"),
                encoder_values.repeat(width)
            );
        }
    }

    /// The four long-form sub-tests parse by name, an extra argument is refused,
    /// and the usage line names each of them.
    #[test]
    fn the_four_new_subcommands_are_parsed_and_the_usage_names_them() {
        let parse = |arguments: &[&str]| {
            let owned: Vec<String> = arguments
                .iter()
                .map(|argument| (*argument).to_owned())
                .collect();
            parse_arguments(&owned)
        };

        assert!(matches!(
            parse(&["decoder-timestamped"]),
            ParsedArguments::Mode(ConformMode::DecoderTimestamped)
        ));
        assert!(matches!(
            parse(&["frontend-short"]),
            ParsedArguments::Mode(ConformMode::FrontendShort)
        ));
        assert!(matches!(
            parse(&["long-form"]),
            ParsedArguments::Mode(ConformMode::LongForm)
        ));
        assert!(matches!(
            parse(&["detector"]),
            ParsedArguments::Mode(ConformMode::Detector)
        ));
        for name in [
            "decoder-timestamped",
            "frontend-short",
            "long-form",
            "detector",
        ] {
            assert!(usage_line().contains(name), "the usage line names {name}");
        }
        assert!(matches!(
            parse(&["decoder-timestamped", "extra"]),
            ParsedArguments::Usage(_)
        ));
        assert!(matches!(parse(&[]), ParsedArguments::Usage(_)));

        // The existing sub-tests keep their parsing.
        assert!(matches!(
            parse(&["frontend"]),
            ParsedArguments::Mode(ConformMode::Frontend)
        ));
        assert!(matches!(
            parse(&["decoder-greedy"]),
            ParsedArguments::Mode(ConformMode::DecoderGreedy)
        ));
        assert!(matches!(
            parse(&["decoder-beam", "5"]),
            ParsedArguments::Mode(ConformMode::DecoderBeam(5))
        ));
    }

    /// One small constructed file per reader: every field the committed files
    /// carry parses, and a missing field is refused naming the file and the
    /// field.
    #[test]
    fn each_reference_reader_parses_a_constructed_file_and_refuses_a_missing_field() {
        let directory = temp_dir("reference-readers");
        let segments_body = r#"{
                "fixture": "constructed",
                "prompt": [50258, 50259, 50360],
                "max_positions": 448,
                "generated_length": 3,
                "stop_reason": "eos",
                "segments": [{"start": 0.0, "end": 1.2, "text": " hello", "tokens": [50365, 100, 50425]}]
            }"#;
        let windows_body = r#"{
                "fixture": "constructed",
                "window_max_seconds": 30.0,
                "prompt": [50258, 50259, 50360],
                "max_positions": 448,
                "chunk_list": {"path": "chunks/constructed.txt", "sha256": "00", "chunks": [[0, 96000]]},
                "input": {"path": "inputs/constructed.f32", "sha256": "11", "samples": 96000},
                "windows": [{
                    "index": 0,
                    "chunks": [[0, 96000]],
                    "audio_length_samples": 96000,
                    "generated_length": 3,
                    "stop_reason": "eos",
                    "ids": [50365, 100, 50257],
                    "segments": [{"start": 0.0, "end": 1.2, "text": " hello", "tokens": [50365, 100, 50425]}]
                }]
            }"#;
        let restored_body = r#"{
                "fixture": "constructed",
                "sampling_rate": 16000,
                "library": {"name": "faster_whisper", "version": "1.2.1", "pin": "tag v1.2.1"},
                "rounding": "two decimals, the library's get_original_time",
                "windows": [{"index": 0, "segments": [{"start": 0.0, "end": 1.2, "text": " hello"}]}]
            }"#;
        let detector_body = r#"{
                "inputs": {"constructed": {"waveform_sha256": "aa", "samples": 4, "frames": 1, "kind": "constructed"}},
                "arrays": {"probabilities_release_constructed.f32": {"sha256": "bb", "frames": 1, "oracle": "release", "input": "constructed", "dtype": "float32"}}
            }"#;

        let segments_path = directory.join("segments.json");
        fs::write(&segments_path, segments_body).expect("write segments");
        let segments: TimestampedSegmentsReference =
            load_reference(&segments_path).expect("the segments reader parses");
        assert_eq!(segments.fixture, "constructed");
        assert_eq!(segments.segments[0].tokens, vec![50365, 100, 50425]);
        assert_eq!(segments.generated_length, 3);

        let windows_path = directory.join("windows.json");
        fs::write(&windows_path, windows_body).expect("write windows");
        let windows: TimestampedWindowsReference =
            load_reference(&windows_path).expect("the windows reader parses");
        assert_eq!(windows.chunk_list.chunks, vec![[0, 96000]]);
        assert_eq!(windows.input.samples, 96000);
        assert_eq!(windows.windows[0].audio_length_samples, 96000);
        assert_eq!(windows.windows[0].ids, vec![50365, 100, 50257]);

        let restored_path = directory.join("restored.json");
        fs::write(&restored_path, restored_body).expect("write restored");
        let restored: RestoredWindowsReference =
            load_reference(&restored_path).expect("the restored reader parses");
        assert_eq!(restored.sampling_rate, 16000);
        assert_eq!(restored.windows[0].segments[0].end, 1.2);

        let detector_path = directory.join("detector.json");
        fs::write(&detector_path, detector_body).expect("write detector provenance");
        let detector: DetectorGolden =
            load_reference(&detector_path).expect("the detector provenance reader parses");
        assert_eq!(detector.inputs["constructed"].frames, 1);
        assert_eq!(
            detector.arrays["probabilities_release_constructed.f32"].oracle,
            "release"
        );

        // Missing fields are refused by name, with the file named too.
        let missing = |filename: &str, body: &str, field: &str| {
            let path = directory.join(filename);
            fs::write(&path, body).expect("write malformed reference");
            let errors = [
                load_reference::<TimestampedSegmentsReference>(&path).err(),
                load_reference::<TimestampedWindowsReference>(&path).err(),
                load_reference::<RestoredWindowsReference>(&path).err(),
                load_reference::<DetectorGolden>(&path).err(),
            ];
            let error = errors
                .iter()
                .flatten()
                .find(|error| error.contains(field))
                .unwrap_or_else(|| panic!("no reader refuses the missing {field}: {errors:?}"));
            assert!(
                error.contains(filename),
                "the error names the file: {error}"
            );
        };
        missing(
            "segments-missing.json",
            &segments_body.replace("\"stop_reason\": \"eos\",", ""),
            "stop_reason",
        );
        missing(
            "windows-missing.json",
            &windows_body.replace("\"audio_length_samples\": 96000,", ""),
            "audio_length_samples",
        );
        missing(
            "restored-missing.json",
            &restored_body.replace("\"sampling_rate\": 16000,", ""),
            "sampling_rate",
        );
        missing(
            "detector-missing.json",
            &detector_body.replace("\"frames\": 1, \"oracle\"", "\"oracle\""),
            "frames",
        );
        fs::remove_dir_all(directory).expect("remove temporary directory");
    }

    /// The readers parse the committed voice references and the detector's
    /// committed provenance as they are, so the structs are the files' shape
    /// before any device run reads them.
    #[test]
    fn the_readers_parse_the_committed_references() {
        for set in [
            "librispeech-scarlet-letter",
            "librispeech-scarlet-letter-window",
            "kokoro-pride-and-prejudice",
        ] {
            let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("golden/voice")
                .join(set);
            let segments: TimestampedSegmentsReference =
                load_reference(&directory.join("decoder_timestamped_segments.json"))
                    .expect("the committed segments reference parses");
            let windows: TimestampedWindowsReference =
                load_reference(&directory.join("decoder_timestamped_windows.json"))
                    .expect("the committed windows reference parses");
            let restored: RestoredWindowsReference =
                load_reference(&directory.join("decoder_timestamped_windows_restored.json"))
                    .expect("the committed restored reference parses");
            assert_eq!(segments.fixture, set);
            assert_eq!(windows.fixture, set);
            assert_eq!(restored.fixture, set);
            assert_eq!(
                windows.windows.len(),
                restored.windows.len(),
                "{set}: every window has a restored reference"
            );
            assert!(!windows.windows.is_empty());
        }

        let detector: DetectorGolden = load_reference(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../colcheia-voice-activity/golden/PROVENANCE.json"),
        )
        .expect("the detector's committed provenance parses");
        assert_eq!(detector.inputs.len(), 2, "two committed detector inputs");
        assert_eq!(detector.arrays.len(), 4, "two oracles by two inputs");
    }

    /// The numeric literals that follow a JSON key, in the file's own text.
    ///
    /// The parse test below compares the struct's values with Rust's standard
    /// `str::parse` of these literals, so the file's text is read directly and
    /// never through the deserializer the struct came from.
    fn number_literals(text: &str, key: &str) -> Vec<f64> {
        let mut values = Vec::new();
        let mut cursor = 0;
        while let Some(position) = text[cursor..].find(key) {
            let after = cursor + position + key.len();
            let literal: String = text[after..]
                .chars()
                .skip_while(|character| character.is_whitespace())
                .take_while(|character| {
                    character.is_ascii_digit() || matches!(character, '-' | '+' | '.' | 'e' | 'E')
                })
                .collect();
            values.push(
                literal
                    .parse::<f64>()
                    .unwrap_or_else(|error| panic!("parse {literal}: {error}")),
            );
            cursor = after;
        }
        values
    }

    /// The committed reference times parse to the f64 the engine computes: the
    /// file's own text through the standard library's correctly rounded parser
    /// equals the value `serde_json` produced, bit for bit.
    #[test]
    fn the_reference_times_parse_to_the_engine_s_own_values() {
        for set in [
            "librispeech-scarlet-letter",
            "librispeech-scarlet-letter-window",
            "kokoro-pride-and-prejudice",
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("golden/voice")
                .join(set)
                .join("decoder_timestamped_segments.json");
            let reference: TimestampedSegmentsReference =
                load_reference(&path).expect("the committed segments reference parses");
            let text = fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
            let starts = number_literals(&text, "\"start\":");
            let ends = number_literals(&text, "\"end\":");
            assert_eq!(
                starts.len(),
                reference.segments.len(),
                "{set}: every segment states a start"
            );
            assert_eq!(
                ends.len(),
                reference.segments.len(),
                "{set}: every segment states an end"
            );
            for (index, segment) in reference.segments.iter().enumerate() {
                assert_eq!(
                    segment.start.to_bits(),
                    starts[index].to_bits(),
                    "{set} segment {index}: the parsed start is the file's own f64"
                );
                assert_eq!(
                    segment.end.to_bits(),
                    ends[index].to_bits(),
                    "{set} segment {index}: the parsed end is the file's own f64"
                );
            }
        }

        let passage: TimestampedSegmentsReference = load_reference(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("golden/voice/kokoro-pride-and-prejudice/decoder_timestamped_segments.json"),
        )
        .expect("the synthesized passage's reference parses");
        assert_eq!(
            passage.segments[2].start.to_bits(),
            (652.0f64 * 0.02).to_bits(),
            "the passage's segment at index 2 starts at 652 frames of 0.02 seconds"
        );
    }

    /// The detector oracle reader finds the dump its provenance names, asserts
    /// its bytes and frame count, and refuses a dump whose digest differs.
    #[test]
    fn the_detector_oracle_reader_reads_its_dump_and_refuses_a_foreign_digest() {
        let directory = temp_dir("detector-oracle");
        fs::create_dir_all(directory.join("inputs")).expect("create inputs directory");
        let samples = [0.0_f32, 0.5, 0.25];
        let raw: Vec<u8> = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        fs::write(
            directory.join("probabilities_release_constructed.f32"),
            &raw,
        )
        .expect("write the oracle dump");
        let digest = colcheia_whisper::sha256_hex(&raw);
        let provenance = |sha256: &str| {
            format!(
                r#"{{"inputs": {{}}, "arrays": {{"probabilities_release_constructed.f32": {{"sha256": "{sha256}", "frames": 3, "oracle": "release", "input": "constructed"}}}}}}"#
            )
        };
        let path = directory.join("PROVENANCE.json");
        fs::write(&path, provenance(&digest)).expect("write the provenance");
        let golden: DetectorGolden = load_reference(&path).expect("the provenance parses");
        let (name, values) = golden
            .oracle(&directory, "constructed", "release")
            .expect("the named dump reads");
        assert_eq!(name, "probabilities_release_constructed.f32");
        assert_eq!(values, samples.to_vec());

        fs::write(&path, provenance("0000")).expect("write the mismatched provenance");
        let golden: DetectorGolden = load_reference(&path).expect("the provenance parses");
        let error = golden
            .oracle(&directory, "constructed", "release")
            .expect_err("a dump whose digest differs is refused");
        assert!(
            error.contains(&digest),
            "the error names the actual digest: {error}"
        );
        assert!(
            error.contains("0000"),
            "the error names the recorded digest: {error}"
        );
        fs::remove_dir_all(directory).expect("remove temporary directory");
    }

    /// The comparison helpers report the first difference with its index and
    /// both values, for ids, segments and restored times.
    #[test]
    fn the_comparison_helpers_report_index_and_both_values() {
        let value =
            first_value_difference(&[10, 11, 12], &[10, 99, 12]).expect("a differing id is found");
        assert_eq!(
            (value.index, value.candidate, value.reference),
            (1, Some(11), Some(99))
        );
        let prefix =
            first_value_difference(&[1, 2], &[1, 2, 3]).expect("a missing tail id is found");
        assert_eq!(
            (prefix.index, prefix.candidate, prefix.reference),
            (2, None, Some(3))
        );

        let segment = |start: f64, end: f64, text: &str, tokens: Vec<u32>| SegmentRecord {
            start,
            end,
            text: text.to_owned(),
            tokens,
        };
        let candidate = vec![segment(0.0, 1.0, "x", vec![1])];
        let reference = vec![segment(0.0, 1.02, "x", vec![1])];
        let difference = segment_first_difference(&candidate, &reference).expect("the end differs");
        assert_eq!((difference.index, difference.field), (0, "end"));
        assert!(difference.candidate.contains('1') && difference.reference.contains("1.02"));
        let count =
            segment_first_difference(&candidate, &[candidate[0].clone(), candidate[0].clone()])
                .expect("the counts differ");
        assert_eq!((count.index, count.field), (1, "count"));

        let restored_candidate = vec![TranscribedSegment {
            start: 0.21,
            end: 11.27,
            text: "x".to_owned(),
        }];
        let restored_reference = vec![RestoredSegmentReference {
            start: 0.21,
            end: 11.28,
            text: "x".to_owned(),
        }];
        let restored = restored_first_difference(&restored_candidate, &restored_reference)
            .expect("the restored end differs");
        assert_eq!((restored.index, restored.field), (0, "end"));
        assert!((restored.candidate - 11.27).abs() < 1e-12);
        assert!((restored.reference - 11.28).abs() < 1e-12);
        assert_eq!(two_decimals(0.214), two_decimals(0.21));
        assert!(restored_first_difference(
            &restored_candidate,
            &[RestoredSegmentReference {
                start: 0.214,
                end: 11.27,
                text: "x".to_owned(),
            }],
        )
        .is_none());
    }

    /// The waveform guard refuses a sample file whose bytes hash differently,
    /// naming both digests, and a wrong shape by name.
    #[test]
    fn the_waveform_guard_refuses_a_foreign_digest_and_a_wrong_shape() {
        let directory = temp_dir("waveform-guard");
        let path = directory.join("waveform.npy");
        write_npy_f32(&path, &[0.0, 0.25], &[1, 2]).expect("write the waveform");
        let waveform = Npy::load(&path).expect("the waveform reads");
        let digest = colcheia_whisper::sha256_hex(&waveform.bytes);
        assert_eq!(
            waveform_samples(&waveform, &digest).expect("the right digest passes"),
            vec![0.0, 0.25]
        );
        let error = waveform_samples(&waveform, "0000").expect_err("a foreign digest is refused");
        assert!(
            error.contains(&digest),
            "the error names the actual digest: {error}"
        );
        assert!(
            error.contains("0000"),
            "the error names the expected digest: {error}"
        );

        let wrong = directory.join("wrong-shape.npy");
        write_npy_f32(&wrong, &[0.0, 0.25, 0.5, 0.75], &[2, 2]).expect("write the wrong shape");
        let wrong = Npy::load(&wrong).expect("the wrong-shape array reads");
        let error = waveform_samples(&wrong, &digest).expect_err("a wrong shape is refused");
        assert!(
            error.contains("[2, 2]"),
            "the error names the shape: {error}"
        );
        fs::remove_dir_all(directory).expect("remove temporary directory");
    }

    /// The padding region starts at the first frame whose 400-sample window
    /// begins at or past the short waveform's last sample, and the reported
    /// maximum ignores earlier frames.
    #[test]
    fn the_padding_region_starts_at_frame_602() {
        let hop = 160_usize;
        let centre_padding = 200_usize;
        let content = SHORT_WAVEFORM_SAMPLES;
        assert!(hop * 601 - centre_padding < content);
        assert!(hop * 602 - centre_padding >= content);
        assert_eq!(PADDING_FIRST_FRAME, 602);

        let rows = 1;
        let cols = 604;
        let reference = vec![0.0_f64; rows * cols];
        let mut candidate = vec![0.0_f32; rows * cols];
        candidate[601] = 1.0;
        candidate[602] = 0.5;
        let maximum =
            padding_max_abs_difference(&candidate, &reference, rows, cols, PADDING_FIRST_FRAME);
        assert_eq!(maximum, 0.5);
    }

    /// The detector comparison fails by name for a differing chunk list, a
    /// difference over the rule and a NaN.
    #[test]
    fn the_detector_comparison_fails_by_name() -> Result<(), WindowingError> {
        // 2048 samples: four frames plus the machine's full extra frame = 5.
        let speech = vec![0.9_f32; 5];
        let silence = vec![0.0_f32; 5];
        let passed = detector_verdict(&speech, &speech, 2048)?;
        assert!(
            passed.pass,
            "identical probabilities pass: {:?}",
            passed.failures
        );

        let chunks = detector_verdict(&speech, &silence, 2048)?;
        assert!(!chunks.pass);
        assert!(chunks.failures.contains(&"chunk lists differ"));

        let mut close = speech.clone();
        close[2] = 0.89;
        let over = detector_verdict(&close, &speech, 2048)?;
        assert!(!over.pass);
        assert!(over
            .failures
            .contains(&"maximum absolute difference above the rule"));
        assert!(over.max_abs_diff > f64::from(DETECTOR_DEVICE_RULE));
        assert!(over.max_abs_diff <= 0.02);

        let mut nan = speech.clone();
        nan[1] = f32::NAN;
        let nonfinite = detector_verdict(&nan, &speech, 2048)?;
        assert!(!nonfinite.pass);
        assert!(nonfinite.failures.contains(&"NaN"));
        Ok(())
    }

    /// The two measured pairs pass: the thirty-second waveform's P50 against
    /// its baseline, and the six-second window fixture's whole-mel P50 against
    /// its baseline.
    #[test]
    fn the_frontend_rule_admits_both_measured_clips() {
        assert!(
            frontend_rule(7.160292e-08, 3.953915e-08),
            "the thirty-second waveform's measured pair passes"
        );
        assert!(
            frontend_rule(1.969525e-07, 9.558065e-08),
            "the window fixture's measured pair passes"
        );
    }

    /// A candidate under the absolute cap but over the ratio line is refused
    /// by the ratio alone.
    #[test]
    fn the_frontend_rule_refuses_by_the_ratio_alone() {
        let candidate_p50 = 1.969525e-07;
        let baseline_p50 = 7.0e-08;
        assert!(candidate_p50 <= FRONTEND_CANDIDATE_LIMIT);
        assert!(candidate_p50 > FRONTEND_RATIO_LIMIT * baseline_p50);
        assert!(!frontend_rule(candidate_p50, baseline_p50));
    }

    /// A candidate inside the ratio line but over the absolute cap is refused
    /// by the cap alone, and the window fixture's float16 mel is refused.
    #[test]
    fn the_frontend_rule_refuses_by_the_cap_alone() {
        let baseline_p50 = 6.0e-06;
        let candidate_p50 = 1.2e-05;
        assert!(candidate_p50 <= FRONTEND_RATIO_LIMIT * baseline_p50);
        assert!(candidate_p50 > FRONTEND_CANDIDATE_LIMIT);
        assert!(!frontend_rule(candidate_p50, baseline_p50));

        assert!(!frontend_rule(3.433400e-05, 9.558065e-08));
    }

    /// One paired segment at the given bounds and text.
    fn segment(start: f64, end: f64, text: &str) -> SegmentRecord {
        SegmentRecord {
            start,
            end,
            text: text.to_owned(),
            tokens: Vec::new(),
        }
    }

    /// The amended window rule's fixture: the synthesized passage's 87
    /// candidate ids against the reference's 88 and both arms' five segments,
    /// window-relative, exactly as the fourth device run returned them.
    fn synthetic_passage() -> (Vec<i64>, Vec<i64>, Vec<SegmentRecord>, Vec<SegmentRecord>) {
        let candidate_ids = vec![
            50365, 467, 307, 257, 3494, 43995, 27262, 11, 300, 257, 2167, 587, 294, 20935, 295,
            257, 665, 16531, 50636, 50636, 1633, 312, 294, 528, 295, 257, 3836, 13, 50745, 50745,
            2908, 707, 2570, 264, 6640, 420, 6809, 295, 1270, 257, 587, 815, 312, 322, 702, 700,
            11104, 50960, 50960, 257, 7630, 11, 341, 3494, 307, 370, 731, 6806, 294, 264, 9634,
            295, 264, 11498, 4466, 300, 51218, 51218, 415, 307, 4888, 382, 264, 558, 906, 4707,
            295, 512, 472, 420, 661, 295, 641, 17070, 13, 51426, 50257,
        ];
        let reference_ids = vec![
            50365, 467, 307, 257, 3494, 43995, 27262, 11, 300, 257, 2167, 587, 294, 20935, 295,
            257, 665, 16531, 50613, 50613, 1633, 312, 294, 528, 295, 257, 3836, 13, 50704, 50741,
            2908, 707, 2570, 264, 6640, 420, 6809, 295, 1270, 257, 587, 815, 312, 322, 702, 700,
            11104, 50959, 50959, 257, 7630, 11, 341, 3494, 307, 370, 731, 6806, 294, 264, 9634,
            295, 264, 11498, 4466, 11, 51187, 51187, 300, 415, 307, 4888, 382, 264, 558, 906, 4707,
            295, 512, 472, 420, 661, 295, 641, 17070, 13, 51415, 50257,
        ];
        let candidate_segments = vec![
            segment(0.0, 5.42, " It is a truth universally acknowledged, that a single man in possession of a good fortune"),
            segment(5.42, 7.6, " must be in want of a wife."),
            segment(7.6, 11.9, " However little known the feelings or views of such a man may be on his first entering"),
            segment(11.9, 17.06, " a neighborhood, this truth is so well fixed in the minds of the surrounding families that"),
            segment(17.06, 21.22, " he is considered as the rightful property of some one or other of their daughters."),
        ];
        let reference_segments = vec![
            segment(0.0, 4.96, " It is a truth universally acknowledged, that a single man in possession of a good fortune"),
            segment(4.96, 6.78, " must be in want of a wife."),
            segment(7.52, 11.88, " However little known the feelings or views of such a man may be on his first entering"),
            segment(11.88, 16.44, " a neighborhood, this truth is so well fixed in the minds of the surrounding families,"),
            segment(16.44, 21.0, " that he is considered as the rightful property of some one or other of their daughters."),
        ];
        (
            candidate_ids,
            reference_ids,
            candidate_segments,
            reference_segments,
        )
    }

    /// The amended rule passes the measured divergence: the timestamp tokens
    /// and one comma differ, the words and the segment count agree, and the
    /// largest boundary shift is 0.82 s.
    #[test]
    fn the_amended_window_rule_passes_the_measured_synthetic_passage() {
        let (candidate_ids, reference_ids, candidate_segments, reference_segments) =
            synthetic_passage();
        let comparison = window_comparison(
            &candidate_ids,
            &reference_ids,
            &candidate_segments,
            &reference_segments,
            true,
        );
        assert!(!comparison.ids_equal, "87 ids against the reference's 88");
        assert_eq!(
            comparison
                .first_difference
                .as_ref()
                .map(|difference| difference.index),
            Some(18)
        );
        assert!(!comparison.texts_equal, "the strict texts differ");
        assert!(comparison.words_equal);
        assert!(comparison.segment_count_equal);
        let difference = comparison.max_boundary_difference.expect("paired segments");
        assert!(
            difference > 0.8 && difference <= LONG_FORM_BOUNDARY_TOLERANCE_SECONDS,
            "the largest shift {difference} lies above 0.8 s and inside the tolerance"
        );
        assert!(comparison.pass);
    }

    /// One word changed fails the amended rule on the words alone.
    #[test]
    fn the_amended_window_rule_refuses_one_word_changed() {
        let (candidate_ids, reference_ids, mut candidate_segments, reference_segments) =
            synthetic_passage();
        candidate_segments[0].text = candidate_segments[0].text.replace("fortune", "fortunes");
        let comparison = window_comparison(
            &candidate_ids,
            &reference_ids,
            &candidate_segments,
            &reference_segments,
            true,
        );
        assert!(!comparison.words_equal);
        assert!(!comparison.pass);
    }

    /// One segment fewer fails the amended rule: the counts differ.
    #[test]
    fn the_amended_window_rule_refuses_one_segment_fewer() {
        let (candidate_ids, reference_ids, mut candidate_segments, reference_segments) =
            synthetic_passage();
        candidate_segments.pop();
        let comparison = window_comparison(
            &candidate_ids,
            &reference_ids,
            &candidate_segments,
            &reference_segments,
            true,
        );
        assert!(!comparison.segment_count_equal);
        assert!(!comparison.pass);
    }

    /// A boundary moved 1.2 s from its paired segment's fails the amended
    /// rule: beyond the 1.00 s tolerance.
    #[test]
    fn the_amended_window_rule_refuses_a_boundary_past_the_tolerance() {
        let (candidate_ids, reference_ids, mut candidate_segments, reference_segments) =
            synthetic_passage();
        candidate_segments[1].start = reference_segments[1].start + 1.2;
        let comparison = window_comparison(
            &candidate_ids,
            &reference_ids,
            &candidate_segments,
            &reference_segments,
            true,
        );
        assert!(comparison.words_equal);
        let difference = comparison.max_boundary_difference.expect("paired segments");
        assert!(difference > LONG_FORM_BOUNDARY_TOLERANCE_SECONDS);
        assert!(!comparison.pass);
    }

    /// An unequal chunk list fails the amended rule whatever the segments say.
    #[test]
    fn the_amended_window_rule_refuses_an_unequal_chunk_list() {
        let (candidate_ids, reference_ids, candidate_segments, reference_segments) =
            synthetic_passage();
        let comparison = window_comparison(
            &candidate_ids,
            &reference_ids,
            &candidate_segments,
            &reference_segments,
            false,
        );
        assert!(comparison.words_equal && comparison.segment_count_equal);
        assert!(!comparison.pass);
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
    let expected = Npy::load(&golden_dir().join(fixtures::DECODER_GREEDY_FP32))?.i64_values()?;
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
        stop_reason::EOS
    } else if tokens.len() == max_length {
        stop_reason::MAX_LENGTH
    } else {
        stop_reason::OTHER
    };

    let dir = results_dir(subcommands::DECODER_GREEDY, run_id)?;
    write_npy_i64(
        &dir.join(fixtures::TOKENS),
        &generated_ids,
        &[generated_ids.len()],
    )?;
    fs::write(dir.join(fixtures::TRANSCRIPT), &transcript)
        .map_err(|error| format!("write transcript: {error}"))?;
    let summary = summary_json()
        .string(result_keys::SUBCOMMAND, subcommands::DECODER_GREEDY)
        .string(result_keys::RUN_ID, run_id)
        .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE)
        .int(result_keys::GENERATED_LEN, generated_ids.len())
        .int(result_keys::REFERENCE_LEN, expected.len())
        .int(result_keys::FIRST_DIFFERENCE, first_difference)
        .string(result_keys::STOP, stop)
        .num(result_keys::DECODE_WALL_SECONDS, decode_wall)
        .num(result_keys::PER_STEP_SECONDS, per_step_seconds)
        .raw_value(
            result_keys::TRANSCRIPT,
            serde_json::to_string(&transcript).map_err(|error| error.to_string())?,
        )
        .flag(result_keys::PASS, pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(pass)
}

/// Beam token identity, normalized score and width-1 greedy equality against
/// the committed reference at `num_beams`.
fn decoder_beam(run_id: &str, num_beams: usize) -> Result<bool, String> {
    let golden_dir = golden_dir();
    let (reference_ids_file, reference_score_file) = match num_beams {
        1 => (golden_dir.join(fixtures::DECODER_GREEDY_FP32), None),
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
        stop_reason::EOS
    } else if prefix.len() + generated.len() == max_length {
        stop_reason::MAX_LENGTH
    } else {
        stop_reason::OTHER
    };

    let dir = results_dir(subcommands::DECODER_BEAM, run_id)?;
    write_npy_i64(
        &dir.join(fixtures::TOKENS),
        &generated_ids,
        &[generated_ids.len()],
    )?;
    fs::write(dir.join(fixtures::TRANSCRIPT), &transcript)
        .map_err(|error| format!("write transcript: {error}"))?;
    let mut summary = summary_json()
        .string(result_keys::SUBCOMMAND, subcommands::DECODER_BEAM)
        .string(result_keys::RUN_ID, run_id)
        .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE)
        .int(result_keys::NUM_BEAMS, num_beams)
        .int(result_keys::GENERATED_LEN, verdict.generated_len)
        .int(result_keys::REFERENCE_LEN, verdict.reference_len)
        .int(result_keys::FIRST_DIFFERENCE, verdict.first_difference)
        .string(result_keys::STOP, stop)
        .int(result_keys::FINISHED_SET_SIZE, outcome.finished_set_size)
        .num(result_keys::NORMALIZED_SCORE, verdict.normalized_score)
        .opt_num(
            result_keys::REFERENCE_NORMALIZED_SCORE,
            verdict.reference_normalized_score,
        )
        .opt_num(
            result_keys::BEAM_SCORE_DIFFERENCE,
            verdict.beam_score_difference,
        );
    if let Some(matches_greedy) = verdict.matches_greedy {
        summary = summary.flag(result_keys::MATCHES_GREEDY, matches_greedy);
    }
    let summary = summary
        .num(result_keys::DECODE_WALL_SECONDS, decode_wall)
        .num(result_keys::PER_STEP_SECONDS, per_step_seconds)
        .raw_value(
            result_keys::TRANSCRIPT,
            serde_json::to_string(&transcript).map_err(|error| error.to_string())?,
        )
        .flag(result_keys::PASS, verdict.pass);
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

    let dir = results_dir(subcommands::DECODER_BATCH_INVARIANCE, run_id)?;
    let summary = summary_json()
        .string(
            result_keys::SUBCOMMAND,
            subcommands::DECODER_BATCH_INVARIANCE,
        )
        .string(result_keys::RUN_ID, run_id)
        .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE)
        .int(result_keys::NAN, nan)
        .int(result_keys::INF, inf)
        .int(result_keys::BATCH_NAN, batch_nan)
        .int(result_keys::BATCH_INF, batch_inf)
        .num(result_keys::MAX_PER_ROW_RFE, max_rfe)
        .nested(result_keys::PER_SEQUENCE_RFE, &number_array(&per_sequence))
        .num(result_keys::WALL_SECONDS, elapsed_seconds(started))
        .flag(result_keys::PASS, pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(pass)
}

/// The stop reason of a decoded sequence: `eos`, `max_length` or `other`, the
/// names the decode sub-tests report.
fn stop_reason(
    generated: &[u32],
    generation: &WhisperGenerationConfig,
    prefix_length: usize,
) -> &'static str {
    if generated.last() == Some(&generation.eos_token_id) {
        stop_reason::EOS
    } else if prefix_length + generated.len() == generation.max_length as usize {
        stop_reason::MAX_LENGTH
    } else {
        stop_reason::OTHER
    }
}

/// The generated ids with a trailing end token dropped, the segment builder's
/// input.
fn without_trailing_end_token(generated: &[u32], eos: u32) -> Vec<u32> {
    let mut ids = generated.to_vec();
    if ids.last() == Some(&eos) {
        ids.pop();
    }
    ids
}

/// A whole-fixture timestamped decode against a voice fixture set: token
/// identity, then paired-segment identity, through the golden directory.
fn decoder_timestamped(run_id: &str) -> Result<bool, String> {
    let device = Device::rocm(0);
    let record = checkpoint_record()?;
    let encoder_hidden = encoder_output(&device, &record.model)?;
    let decoder = load_decoder(checkpoint_file()?, &device, &record.model)
        .map_err(|error| error.to_string())?;
    let golden = golden_dir();
    let expected = Npy::load(&golden.join("decoder_timestamped_fp32.npy"))?.i64_values()?;
    let reference = load_reference::<TimestampedSegmentsReference>(
        &golden.join("decoder_timestamped_segments.json"),
    )?;

    let prefix = record
        .generation
        .timestamped_prefix()
        .map_err(|error| error.to_string())?;
    if reference.prompt != prefix {
        return Err(format!(
            "the reference's prompt {:?} is not the checkpoint's timestamped prefix {prefix:?}",
            reference.prompt
        ));
    }
    if reference.max_positions != record.generation.max_length as usize {
        return Err(format!(
            "the reference's max_positions {} is not the generation record's {}",
            reference.max_positions, record.generation.max_length
        ));
    }

    let started = SystemTime::now();
    let tokens = greedy_decode_timestamped(&decoder, encoder_hidden, &record)?;
    let decode_wall = elapsed_seconds(started);
    if !tokens.starts_with(prefix.as_slice()) {
        return Err("the timestamped decode does not start from its prefix".to_owned());
    }
    let generated = &tokens[prefix.len()..];
    let generated_ids: Vec<i64> = generated.iter().map(|token| i64::from(*token)).collect();
    let difference = first_value_difference(&generated_ids, &expected);
    let identical = generated_ids.len() == expected.len() && difference.is_none();
    let stop = stop_reason(generated, &record.generation, prefix.len());
    if reference.generated_length != expected.len() {
        return Err(format!(
            "the reference records {} generated ids but its array holds {}",
            reference.generated_length,
            expected.len()
        ));
    }

    let timestamp_begin = record
        .generation
        .timestamp_begin()
        .map_err(|error| error.to_string())?;
    let tokenizer =
        WhisperTokenizer::from_config(&record.model).map_err(|error| error.to_string())?;
    let pairs = without_trailing_end_token(generated, record.generation.eos_token_id);
    let engine_segments: Vec<SegmentRecord> = build_timestamped_segments(
        &pairs,
        timestamp_begin,
        TIMESTAMP_PRECISION,
        WINDOW_TIMESTAMP_UNITS,
        &tokenizer,
    )?
    .iter()
    .map(SegmentRecord::from)
    .collect();
    let segment_difference = segment_first_difference(&engine_segments, &reference.segments);
    let pass = identical && segment_difference.is_none();

    let dir = results_dir(subcommands::DECODER_TIMESTAMPED, run_id)?;
    write_npy_i64(
        &dir.join(fixtures::TOKENS),
        &generated_ids,
        &[generated_ids.len()],
    )?;
    let summary = summary_json()
        .string(result_keys::SUBCOMMAND, subcommands::DECODER_TIMESTAMPED)
        .string(result_keys::RUN_ID, run_id)
        .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE)
        .string(result_keys::FIXTURE, &reference.fixture)
        .int(result_keys::GENERATED_LEN, generated_ids.len())
        .int(result_keys::REFERENCE_LEN, expected.len())
        .int(
            result_keys::FIRST_DIFFERENCE,
            difference
                .as_ref()
                .map_or(generated_ids.len(), |difference| difference.index),
        )
        .raw_value(
            result_keys::FIRST_DIFFERENCE_CANDIDATE,
            option_i64_json(difference.as_ref().and_then(|value| value.candidate)),
        )
        .raw_value(
            result_keys::FIRST_DIFFERENCE_REFERENCE,
            option_i64_json(difference.as_ref().and_then(|value| value.reference)),
        )
        .string(result_keys::STOP, stop)
        .string(result_keys::REFERENCE_STOP, &reference.stop_reason)
        .int(result_keys::SEGMENTS_GENERATED, engine_segments.len())
        .int(result_keys::SEGMENTS_REFERENCE, reference.segments.len())
        .raw_value(
            result_keys::SEGMENT_DIFFERENCE,
            segment_difference
                .as_ref()
                .map_or_else(|| "null".to_owned(), SegmentDifference::render),
        )
        .num(result_keys::DECODE_WALL_SECONDS, decode_wall)
        .flag(result_keys::PASS, pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(pass)
}

/// The short-fixture frontend comparison: the whole log-mel including the
/// padding region, under the frontend rule (the candidate's P50 at most 2.5×
/// the baseline's and at most 1e-5, no NaN or Inf) against the fp64
/// reference, with the padding region's maximum absolute difference reported.
fn frontend_short(run_id: &str) -> Result<bool, String> {
    let device = Device::rocm(0);
    let config = checkpoint_config()?;
    let preprocessor = checkpoint_preprocessor()?;
    let shapes = Shapes::from_config(&config);
    let golden = golden_dir();
    let waveform = Npy::load(&golden.join(fixtures::WAVEFORM_F32))?;
    let reference = Npy::load(&golden.join(fixtures::FRONTEND_LOGMEL_FP64))?;
    let baseline = Npy::load(&golden.join(fixtures::FRONTEND_LOGMEL_FP32))?;
    waveform.expect_shape(&[1, SHORT_WAVEFORM_SAMPLES])?;
    reference.expect_shape(&[1, shapes.frontend_rows, shapes.frontend_cols])?;
    baseline.expect_shape(&[1, shapes.frontend_rows, shapes.frontend_cols])?;
    let reference = reference.f64_values();
    let baseline = baseline.f32_values();

    let audio = Tensor::<2>::from_data(
        TensorData::new(waveform.f32_values(), [1, SHORT_WAVEFORM_SAMPLES]),
        (&device, DType::F32),
    );
    let frontend = WhisperFrontend::new(
        &device,
        config.num_mel_bins,
        preprocessor.n_fft,
        preprocessor.n_samples,
    )
    .map_err(|error| error.to_string())?;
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
    let padding_max = padding_max_abs_difference(
        &candidate,
        &reference,
        shapes.frontend_rows,
        shapes.frontend_cols,
        PADDING_FIRST_FRAME,
    );
    let pass = frontend_rule(candidate_p[0], baseline_p[0]) && nan == 0 && inf == 0;

    let dir = results_dir(subcommands::FRONTEND_SHORT, run_id)?;
    write_npy_f32(
        &dir.join(fixtures::CANDIDATE),
        &candidate,
        &[1, shapes.frontend_rows, shapes.frontend_cols],
    )?;
    let summary = summary_json()
        .string(result_keys::SUBCOMMAND, subcommands::FRONTEND_SHORT)
        .string(result_keys::RUN_ID, run_id)
        .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE)
        .nested(result_keys::CANDIDATE, &percentile_json(&candidate_p))
        .nested(result_keys::BASELINE, &percentile_json(&baseline_p))
        .num(result_keys::RATIO, candidate_p[0] / baseline_p[0])
        .num(result_keys::RATIO_LIMIT, FRONTEND_RATIO_LIMIT)
        .num(result_keys::CANDIDATE_P50_LIMIT, FRONTEND_CANDIDATE_LIMIT)
        .num(result_keys::PADDING_MAX_ABS_DIFF, padding_max)
        .int(result_keys::PADDING_FIRST_FRAME, PADDING_FIRST_FRAME)
        .int(result_keys::FRAMES, shapes.frontend_cols)
        .int(result_keys::NAN, nan)
        .int(result_keys::INF, inf)
        .flag(result_keys::PASS, pass);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(pass)
}

/// The waveform guard: refuse anything but a `(1, N)` little-endian f32 array
/// whose data bytes are the recorded input's, and return its samples.
///
/// The data bytes are the `.npy` payload, the raw little-endian f32 samples, so
/// the digest is the one the reference recorded for the file the windows were
/// cut from.
fn waveform_samples(waveform: &Npy, expected_sha256: &str) -> Result<Vec<f32>, String> {
    if waveform.dtype != NpyDtype::F32 {
        return Err(format!(
            "the waveform must hold little-endian f32 samples, found {:?}",
            waveform.dtype
        ));
    }
    if waveform.shape.len() != 2 || waveform.shape[0] != 1 {
        return Err(format!(
            "the waveform must hold a (1, N) array, found shape {:?}",
            waveform.shape
        ));
    }
    let data_sha256 = sha256_hex(&waveform.bytes);
    if data_sha256 != expected_sha256 {
        return Err(format!(
            "the waveform's data bytes are sha256 {data_sha256}, not the reference's recorded input sha256 {expected_sha256} ({} bytes)",
            waveform.bytes.len()
        ));
    }
    Ok(waveform.f32_values())
}

/// The largest allowed window-relative difference between a segment bound and
/// its paired reference's, in seconds.
///
/// One second lies above the largest shift the timestamp near-tie produced on
/// the committed fixtures (0.82 s) and below what a systematic drift produces:
/// a clock or silence-map error moves every boundary the same way, and the
/// human clip's three boundaries are exact (record:
/// crates/colcheia-whisper/results/conformance.md, "Long-form conformance
/// under the amended boundary rule (2026-12-12)").
const LONG_FORM_BOUNDARY_TOLERANCE_SECONDS: f64 = 1.0;

/// The characters the amended rule removes before comparing a window's words.
const LONG_FORM_IGNORED_PUNCTUATION: [char; 6] = [',', '.', '?', '!', ';', ':'];

/// A text's words: the ignored punctuation removed, whitespace runs collapsed
/// to single spaces, leading and trailing whitespace dropped.
fn normalized_words(text: &str) -> String {
    let stripped: String = text
        .chars()
        .filter(|character| !LONG_FORM_IGNORED_PUNCTUATION.contains(character))
        .collect();
    stripped.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A window's text as its segments spell it, words only.
fn window_words(segments: &[SegmentRecord]) -> String {
    normalized_words(
        &segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect::<Vec<_>>()
            .join(" "),
    )
}

/// The largest `|candidate − reference|` over paired segments' start and end,
/// window-relative; `None` when the counts differ.
fn max_boundary_difference(
    candidate: &[SegmentRecord],
    reference: &[SegmentRecord],
) -> Option<f64> {
    if candidate.len() != reference.len() {
        return None;
    }
    let mut maximum = 0.0_f64;
    for (candidate, reference) in candidate.iter().zip(reference) {
        maximum = maximum.max((candidate.start - reference.start).abs());
        maximum = maximum.max((candidate.end - reference.end).abs());
    }
    Some(maximum)
}

/// One window under the amended conformance rule: the strict facts beside the
/// verdict.
///
/// `ids_equal`, `first_difference` and `texts_equal` are reported, never
/// gated; `pass` follows the amended rule alone — equal chunk lists, equal
/// words, an equal segment count, and every window-relative segment bound
/// within [`LONG_FORM_BOUNDARY_TOLERANCE_SECONDS`] of its paired reference's.
struct WindowComparison {
    ids_equal: bool,
    first_difference: Option<ValueDifference>,
    texts_equal: bool,
    words_equal: bool,
    segment_count_equal: bool,
    max_boundary_difference: Option<f64>,
    pass: bool,
}

/// The amended per-window rule: a pure function of the two id lists and the
/// two segment lists, with the chunk and audio-length equality the caller
/// holds.
fn window_comparison(
    candidate_ids: &[i64],
    reference_ids: &[i64],
    candidate_segments: &[SegmentRecord],
    reference_segments: &[SegmentRecord],
    chunk_lists_equal: bool,
) -> WindowComparison {
    let first_difference = first_value_difference(candidate_ids, reference_ids);
    let ids_equal = candidate_ids.len() == reference_ids.len() && first_difference.is_none();
    let texts_equal = candidate_segments
        .iter()
        .map(|segment| segment.text.as_str())
        .eq(reference_segments
            .iter()
            .map(|segment| segment.text.as_str()));
    let words_equal = window_words(candidate_segments) == window_words(reference_segments);
    let segment_count_equal = candidate_segments.len() == reference_segments.len();
    let max_boundary_difference = max_boundary_difference(candidate_segments, reference_segments);
    let pass = chunk_lists_equal
        && words_equal
        && segment_count_equal
        && max_boundary_difference
            .is_some_and(|difference| difference <= LONG_FORM_BOUNDARY_TOLERANCE_SECONDS);
    WindowComparison {
        ids_equal,
        first_difference,
        texts_equal,
        words_equal,
        segment_count_equal,
        max_boundary_difference,
        pass,
    }
}

/// The long-form entry point against the per-window references: the waveform
/// guard, then each window's ids, segment texts and restored times.
///
/// The run uses [`LongFormOptions::default`], whose maximum-speech cut is
/// thirty seconds; the per-window references were cut under the library's
/// default (no maximum-speech cut), and the host test
/// `the_voice_fixtures_chunk_lists_are_unaffected_by_the_maximum_speech_default`
/// in `long_form.rs` asserts the two chunk lists agree on the windowing
/// goldens' committed probability dumps.
fn long_form(run_id: &str) -> Result<bool, String> {
    let golden = golden_dir();
    let reference = load_reference::<TimestampedWindowsReference>(
        &golden.join("decoder_timestamped_windows.json"),
    )?;
    let restored = load_reference::<RestoredWindowsReference>(
        &golden.join("decoder_timestamped_windows_restored.json"),
    )?;
    if reference.fixture != restored.fixture {
        return Err(format!(
            "the windows file names {} and the restored file names {}",
            reference.fixture, restored.fixture
        ));
    }
    if restored.sampling_rate != SPEECH_SAMPLING_RATE {
        return Err(format!(
            "the restored reference's rate {} is not the engine's {SPEECH_SAMPLING_RATE}",
            restored.sampling_rate
        ));
    }

    let waveform_path = env::var_os(environment::CONFORM_WAVEFORM)
        .map(PathBuf::from)
        .ok_or("set CONFORM_WAVEFORM to the fixture's (1, N) little-endian f32 .npy waveform")?;
    let waveform = Npy::load(&waveform_path)?;
    let waveform_sha256 = sha256_hex(&waveform.bytes);
    let samples = waveform_samples(&waveform, &reference.input.sha256)?;
    if samples.len() != reference.input.samples {
        return Err(format!(
            "the waveform holds {} samples, not the reference's recorded {}",
            samples.len(),
            reference.input.samples
        ));
    }

    let weights_variable = environment::VOICE_ACTIVITY_BASELINE_WEIGHTS;
    let weights = env::var_os(weights_variable)
        .map(PathBuf::from)
        .ok_or_else(|| {
            format!("set {weights_variable} to the speed baseline's bundled detector file")
        })?;
    let device = Device::rocm(0);
    let record = checkpoint_record()?;
    if reference.prompt
        != record
            .generation
            .timestamped_prefix()
            .map_err(|error| error.to_string())?
    {
        return Err("the reference's prompt is not the checkpoint's timestamped prefix".to_owned());
    }
    if reference.max_positions != record.generation.max_length as usize {
        return Err(format!(
            "the reference's max_positions {} is not the generation record's {}",
            reference.max_positions, record.generation.max_length
        ));
    }
    if reference.window_max_seconds != LongFormOptions::default().max_window_seconds {
        return Err(format!(
            "the reference's window maximum {} is not the long-form default {}",
            reference.window_max_seconds,
            LongFormOptions::default().max_window_seconds
        ));
    }
    let preprocessor = checkpoint_preprocessor()?;
    let mut pieces = LongFormPieces::load(
        &device,
        &weights,
        checkpoint_file()?,
        &record,
        &preprocessor,
    )
    .map_err(|error| error.to_string())?;

    // The one composition: the library's long-form entry point.
    let windows = transcribe_long_form_windows(
        &mut pieces.detector,
        &pieces.encoder,
        &pieces.decoder,
        &pieces.frontend,
        &record,
        &samples,
        LongFormOptions::default(),
    )
    .map_err(|error| error.to_string())?;

    let dir = results_dir(subcommands::LONG_FORM, run_id)?;
    let mut per_window = Vec::with_capacity(windows.len());
    let mut concatenated = Vec::new();
    let mut all_match =
        windows.len() == reference.windows.len() && windows.len() == restored.windows.len();
    for (position, window) in windows.iter().enumerate() {
        let candidate = match (
            reference.windows.get(position),
            restored.windows.get(position),
        ) {
            (Some(expected), Some(expected_restored)) => (expected, expected_restored),
            _ => {
                all_match = false;
                per_window.push(
                    Json::new()
                        .int(result_keys::WINDOW, position)
                        .flag(result_keys::MISSING_REFERENCE, true),
                );
                continue;
            }
        };
        let (expected, expected_restored) = candidate;
        let expected_ids: Vec<i64> = if expected
            .ids
            .iter()
            .any(|id| *id < 0 || *id > i64::from(u32::MAX))
        {
            return Err(format!(
                "reference window {position} carries an id outside u32"
            ));
        } else {
            expected.ids.clone()
        };
        let candidate_ids: Vec<i64> = window.ids.iter().map(|token| i64::from(*token)).collect();
        let stop = stop_reason(&window.ids, &record.generation, reference.prompt.len());
        let reference_cut: Vec<SpeechChunk> = expected
            .chunks
            .iter()
            .map(|[start, end]| SpeechChunk {
                start: *start,
                end: *end,
            })
            .collect();
        let cut_equal = window.chunks == reference_cut;
        let audio_length_equal = window.audio_samples == expected.audio_length_samples;
        let generated_length_equal = expected.generated_length == expected_ids.len();
        let candidate_segments: Vec<SegmentRecord> = window
            .window_segments
            .iter()
            .map(|segment| SegmentRecord {
                start: segment.start,
                end: segment.end,
                text: segment.text.clone(),
                tokens: Vec::new(),
            })
            .collect();
        let restored_difference =
            restored_first_difference(&window.segments, &expected_restored.segments);
        let comparison = window_comparison(
            &candidate_ids,
            &expected_ids,
            &candidate_segments,
            &expected.segments,
            cut_equal
                && audio_length_equal
                && window.index == expected.index
                && expected.index == expected_restored.index,
        );
        let window_pass = comparison.pass;
        all_match &= window_pass;

        let ids_path = dir.join(format!("ids_window_{position:02}.npy"));
        write_npy_i64(&ids_path, &candidate_ids, &[candidate_ids.len()])?;
        for segment in &window.segments {
            concatenated.push(
                Json::new()
                    .num(result_keys::START, segment.start)
                    .num(result_keys::END, segment.end)
                    .string(result_keys::TEXT, &segment.text),
            );
        }
        per_window.push(
            WindowSummary {
                position,
                reference_index: expected.index,
                chunk_cut_equal: cut_equal,
                chunk_cut: &window.chunks,
                audio_length_equal,
                generated_length_equal,
                generated_len: candidate_ids.len(),
                reference_len: expected_ids.len(),
                ids_equal: comparison.ids_equal,
                first_difference: comparison.first_difference.as_ref(),
                stop,
                reference_stop: &expected.stop_reason,
                texts_equal: comparison.texts_equal,
                words_equal: comparison.words_equal,
                segment_count_equal: comparison.segment_count_equal,
                max_boundary_difference: comparison.max_boundary_difference,
                restored_difference: restored_difference.as_ref(),
                pass: window_pass,
            }
            .json(),
        );
    }

    let flattened: Vec<[usize; 2]> = windows
        .iter()
        .flat_map(|window| window.chunks.iter().map(|chunk| [chunk.start, chunk.end]))
        .collect();
    let chunk_list_equal = flattened == reference.chunk_list.chunks;
    all_match &= chunk_list_equal;

    let summary = summary_json()
        .string(result_keys::SUBCOMMAND, subcommands::LONG_FORM)
        .string(result_keys::RUN_ID, run_id)
        .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE)
        .string(result_keys::FIXTURE, &reference.fixture)
        .string(result_keys::WAVEFORM_SHA256, &waveform_sha256)
        .string(result_keys::REFERENCE_INPUT_SHA256, &reference.input.sha256)
        .string(result_keys::CHUNK_LIST_SHA256, &reference.chunk_list.sha256)
        .string(result_keys::CHUNK_LIST_PATH, &reference.chunk_list.path)
        .string(result_keys::INPUT_PATH, &reference.input.path)
        .int(result_keys::INPUT_SAMPLES, reference.input.samples)
        .flag(result_keys::CHUNK_LIST_EQUAL, chunk_list_equal)
        .int(result_keys::WINDOWS, windows.len())
        .int(result_keys::REFERENCE_WINDOWS, reference.windows.len())
        .raw_value(
            result_keys::WINDOW,
            format!(
                "[{}]",
                per_window
                    .iter()
                    .map(Json::render)
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        )
        .raw_value(
            result_keys::SEGMENTS,
            format!(
                "[{}]",
                concatenated
                    .iter()
                    .map(Json::render)
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        )
        .string(result_keys::RESTORED_ROUNDING, &restored.rounding)
        .raw_value(
            result_keys::RESTORED_LIBRARY,
            serde_json::to_string(&restored.library).map_err(|error| error.to_string())?,
        )
        .flag(result_keys::PASS, all_match);
    write_summary(&dir, &summary)?;
    println!("{}", summary.render());
    Ok(all_match)
}

/// Why the detector conformance subcommand could not finish.
enum DetectorRunError {
    /// The windowing machine refused the detector's probability sequence.
    Windowing(WindowingError),
    /// A message the subcommand formatted.
    Message(String),
}

impl std::fmt::Display for DetectorRunError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Windowing(error) => error.fmt(formatter),
            Self::Message(message) => formatter.write_str(message),
        }
    }
}

impl From<WindowingError> for DetectorRunError {
    fn from(error: WindowingError) -> Self {
        Self::Windowing(error)
    }
}

impl From<String> for DetectorRunError {
    fn from(message: String) -> Self {
        Self::Message(message)
    }
}

impl From<&str> for DetectorRunError {
    fn from(message: &str) -> Self {
        Self::Message(message.to_owned())
    }
}

/// The detector's device proof: each requested weights file against its own
/// committed oracle dumps, with the chunk lists derived on both sides.
fn detector(run_id: &str) -> Result<bool, DetectorRunError> {
    let golden_directory = env::var_os(environment::VOICE_ACTIVITY_GOLDEN_DIR)
        .map(PathBuf::from)
        .ok_or("set VOICE_ACTIVITY_GOLDEN_DIR to the detector crate's golden directory")?;
    let golden = DetectorGolden::load(&golden_directory.join(fixtures::PROVENANCE))?;

    let mut requested: Vec<(PathBuf, WeightsFile)> = Vec::new();
    if let Some(path) = env::var_os(environment::VOICE_ACTIVITY_RELEASE_WEIGHTS) {
        requested.push((PathBuf::from(path), WeightsFile::ReleaseSafetensors));
    }
    if let Some(path) = env::var_os(environment::VOICE_ACTIVITY_BASELINE_WEIGHTS) {
        requested.push((PathBuf::from(path), WeightsFile::BaselineOnnx));
    }
    if requested.is_empty() {
        return Err(
            "set VOICE_ACTIVITY_RELEASE_WEIGHTS and/or VOICE_ACTIVITY_BASELINE_WEIGHTS to the weights file(s)"
                .to_owned()
                .into(),
        );
    }

    let device =
        device_configured_for_checkpoint(&Device::rocm(0)).map_err(|error| error.to_string())?;
    // At burn's pin `DeviceSettings::float_dtype` is a resolved `FloatDType`
    // (`crates/burn-std/src/device_settings.rs`, `DeviceSettings`), so a
    // device's settings always name the dtype it uses; the summary builder
    // still renders `not set` for a settings value that names none.
    let device_default_float_dtype = Some(device.settings().float_dtype);
    let mut all_pass = true;
    for (weights_path, file) in requested {
        let (label, oracle) = match file {
            WeightsFile::ReleaseSafetensors => ("release", "release"),
            WeightsFile::BaselineOnnx => ("baseline", "baseline"),
        };
        let weights_bytes =
            fs::read(&weights_path).map_err(|error| format!("read the weights file: {error}"))?;
        let weights_sha256 = sha256_hex(&weights_bytes);
        let config = DetectorConfig::for_file(file);
        let mut detector = VoiceActivityDetector::from_file(&weights_path, &device, &config)
            .map_err(|error| error.to_string())?;
        let dir = results_dir(subcommands::DETECTOR, &format!("{run_id}-{label}"))?;

        let mut per_input = Vec::new();
        let mut file_pass = true;
        for name in golden.inputs.keys() {
            let (samples, frames) = golden.input(&golden_directory, name)?;
            let (dump_name, oracle_probabilities) =
                golden.oracle(&golden_directory, name, oracle)?;
            let probabilities = detector
                .score_recording(&samples)
                .map_err(|error| error.to_string())?;
            if probabilities.len() != frames {
                return Err(format!(
                    "the port scored {} frames on {name}, not the golden's {frames}",
                    probabilities.len()
                )
                .into());
            }
            let verdict = detector_verdict(&probabilities, &oracle_probabilities, samples.len())?;
            let input_dir = dir.join(name);
            fs::create_dir_all(&input_dir)
                .map_err(|error| format!("create {}: {error}", input_dir.display()))?;
            write_npy_f32(
                &input_dir.join("probabilities.npy"),
                &probabilities,
                &[probabilities.len()],
            )?;
            let input_summary = detector_input_summary(name, oracle, &dump_name, &verdict);
            write_summary(&input_dir, &input_summary)?;
            file_pass &= verdict.pass;
            per_input.push(input_summary);
        }

        let summary = summary_json()
            .string(result_keys::SUBCOMMAND, subcommands::DETECTOR)
            .string(result_keys::RUN_ID, run_id)
            .string(result_keys::DEVICE, fixtures::GOLDEN_DEVICE)
            .merge(detector_device_summary(device_default_float_dtype))
            .string(result_keys::WEIGHTS_FILE, label)
            .string(result_keys::WEIGHTS_SHA256, &weights_sha256)
            .num(result_keys::RULE, f64::from(DETECTOR_DEVICE_RULE))
            .raw_value(
                result_keys::INPUT,
                format!(
                    "[{}]",
                    per_input
                        .iter()
                        .map(Json::render)
                        .collect::<Vec<_>>()
                        .join(",")
                ),
            )
            .flag(result_keys::PASS, file_pass);
        write_summary(&dir, &summary)?;
        println!("{}", summary.render());
        all_pass &= file_pass;
    }
    Ok(all_pass)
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
    let directory = env::var_os(environment::CHECKPOINT)
        .map(PathBuf::from)
        .ok_or_else(|| {
            format!(
                "set {} to the checkpoint directory",
                environment::CHECKPOINT
            )
        })?;
    Ok(directory.join(fixtures::CHECKPOINT_WEIGHTS))
}

fn golden_dir() -> PathBuf {
    env::var_os(environment::CONFORM_GOLDEN_DIR)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(fixtures::GOLDEN_DIR))
}

fn run_id() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);
    format!("run-{seconds}-{}", std::process::id())
}

fn results_dir(subcommand: &str, run_id: &str) -> Result<PathBuf, String> {
    let base = env::var_os(environment::CONFORM_RESULTS_DIR)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("results/raw"));
    let directory = base.join(subcommand).join(run_id);
    fs::create_dir_all(&directory)
        .map_err(|error| format!("create {}: {error}", directory.display()))?;
    Ok(directory)
}

fn write_summary(directory: &Path, summary: &Json) -> Result<(), String> {
    let path = directory.join(fixtures::SUMMARY);
    fs::write(&path, summary.render()).map_err(|error| format!("write {}: {error}", path.display()))
}

/// A sub-test summary's opening fields: the build, the attention path and the
/// process-wide decline count read at summary time, and the LayerNorm path
/// with its decline count beside them
/// (`openspec/specs/rtf-measurement/spec.md`, the summary requirement).
fn summary_json() -> Json {
    Json::new()
        .string(result_keys::BUILD, "Burn autotune-off")
        .string(
            result_keys::ATTENTION_PATH,
            colcheia_whisper::attention_direct::ATTENTION_PATH,
        )
        .uint(
            result_keys::DECLINE_COUNT,
            colcheia_whisper::attention_direct::decline_count(),
        )
        .string(
            result_keys::LAYERNORM_PATH,
            colcheia_whisper::layernorm_direct::LAYERNORM_PATH,
        )
        .uint(
            result_keys::LAYERNORM_DECLINE_COUNT,
            colcheia_whisper::layernorm_direct::decline_count(),
        )
}

fn percentile_json(values: &[f64; 4]) -> Json {
    Json::new()
        .num(result_keys::P50, values[0])
        .num(result_keys::P95, values[1])
        .num(result_keys::P99, values[2])
        .num(result_keys::P100, values[3])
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

/// A finite integer as a JSON number, or `null`.
fn option_i64_json(value: Option<i64>) -> String {
    value.map_or_else(|| "null".to_owned(), |value| value.to_string())
}

/// The first token position at which two id sequences differ, with both
/// values; `None` is the value of a side that ran out.
#[derive(Debug, Clone, PartialEq)]
struct ValueDifference {
    index: usize,
    candidate: Option<i64>,
    reference: Option<i64>,
}

impl ValueDifference {
    fn render(&self) -> String {
        Json::new()
            .int(result_keys::INDEX, self.index)
            .raw_value(result_keys::CANDIDATE, option_i64_json(self.candidate))
            .raw_value(result_keys::REFERENCE, option_i64_json(self.reference))
            .render()
    }
}

/// The first differing position of two id sequences: a differing value, or
/// the shorter length when one sequence is a prefix of the other.
fn first_value_difference(candidate: &[i64], reference: &[i64]) -> Option<ValueDifference> {
    let common = candidate.len().min(reference.len());
    for index in 0..common {
        if candidate[index] != reference[index] {
            return Some(ValueDifference {
                index,
                candidate: Some(candidate[index]),
                reference: Some(reference[index]),
            });
        }
    }
    (candidate.len() != reference.len()).then(|| ValueDifference {
        index: common,
        candidate: candidate.get(common).copied(),
        reference: reference.get(common).copied(),
    })
}

/// One paired segment as the reference files carry it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct SegmentRecord {
    start: f64,
    end: f64,
    text: String,
    tokens: Vec<u32>,
}

impl From<&TimestampedSegment> for SegmentRecord {
    fn from(segment: &TimestampedSegment) -> Self {
        Self {
            start: segment.start,
            end: segment.end,
            text: segment.text.clone(),
            tokens: segment.tokens.clone(),
        }
    }
}

/// The first differing segment of two segment lists, with the field and both
/// values: the count when the lists differ in length.
#[derive(Debug, Clone, PartialEq)]
struct SegmentDifference {
    index: usize,
    field: &'static str,
    candidate: String,
    reference: String,
}

impl SegmentDifference {
    fn render(&self) -> String {
        Json::new()
            .int(result_keys::INDEX, self.index)
            .string(result_keys::FIELD, self.field)
            .string(result_keys::CANDIDATE, &self.candidate)
            .string(result_keys::REFERENCE, &self.reference)
            .render()
    }
}

/// The first differing segment position: `start`, `end`, `tokens` or `text`
/// within a segment, or `count` when the lists differ in length.
fn segment_first_difference(
    candidate: &[SegmentRecord],
    reference: &[SegmentRecord],
) -> Option<SegmentDifference> {
    if candidate.len() != reference.len() {
        return Some(SegmentDifference {
            index: candidate.len().min(reference.len()),
            field: result_keys::COUNT,
            candidate: candidate.len().to_string(),
            reference: reference.len().to_string(),
        });
    }
    for index in 0..candidate.len() {
        let (candidate, reference) = (&candidate[index], &reference[index]);
        let compare = |field: &'static str,
                       candidate_value: String,
                       reference_value: String|
         -> Option<SegmentDifference> {
            (candidate_value != reference_value).then_some(SegmentDifference {
                index,
                field,
                candidate: candidate_value,
                reference: reference_value,
            })
        };
        // Rust's shortest round-trip formatting prints equal strings exactly
        // when the two f64 values are equal, so this compares the times exactly.
        if let Some(difference) = compare(
            result_keys::START,
            format!("{}", candidate.start),
            format!("{}", reference.start),
        ) {
            return Some(difference);
        }
        if let Some(difference) = compare(
            result_keys::END,
            format!("{}", candidate.end),
            format!("{}", reference.end),
        ) {
            return Some(difference);
        }
        if let Some(difference) = compare(
            result_keys::TOKENS,
            format!("{:?}", candidate.tokens),
            format!("{:?}", reference.tokens),
        ) {
            return Some(difference);
        }
        if let Some(difference) = compare(
            result_keys::TEXT,
            format!("{:?}", candidate.text),
            format!("{:?}", reference.text),
        ) {
            return Some(difference);
        }
    }
    None
}

/// One segment of a restored-times reference: recording time at two decimals.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct RestoredSegmentReference {
    start: f64,
    end: f64,
    text: String,
}

/// The first differing restored time of two segment lists, with both values:
/// `start` or `end` at two decimals, or `count` when the lists differ.
#[derive(Debug, Clone, PartialEq)]
struct RestoredDifference {
    index: usize,
    field: &'static str,
    candidate: f64,
    reference: f64,
}

impl RestoredDifference {
    fn render(&self) -> String {
        Json::new()
            .int(result_keys::INDEX, self.index)
            .string(result_keys::FIELD, self.field)
            .num(result_keys::CANDIDATE, self.candidate)
            .num(result_keys::REFERENCE, self.reference)
            .render()
    }
}

/// A time at the reference's two-decimal precision, as an integer of
/// hundredths.
fn two_decimals(value: f64) -> i64 {
    (value * 100.0).round() as i64
}

/// The first differing restored time: `start` or `end` compared at two
/// decimals (the library's `round(value, 2)`), or `count` when the lists
/// differ in length.
fn restored_first_difference(
    candidate: &[TranscribedSegment],
    reference: &[RestoredSegmentReference],
) -> Option<RestoredDifference> {
    if candidate.len() != reference.len() {
        return Some(RestoredDifference {
            index: candidate.len().min(reference.len()),
            field: result_keys::COUNT,
            candidate: candidate.len() as f64,
            reference: reference.len() as f64,
        });
    }
    for index in 0..candidate.len() {
        let (candidate, reference) = (&candidate[index], &reference[index]);
        if two_decimals(candidate.start) != two_decimals(reference.start) {
            return Some(RestoredDifference {
                index,
                field: result_keys::START,
                candidate: candidate.start,
                reference: reference.start,
            });
        }
        if two_decimals(candidate.end) != two_decimals(reference.end) {
            return Some(RestoredDifference {
                index,
                field: result_keys::END,
                candidate: candidate.end,
                reference: reference.end,
            });
        }
    }
    None
}

/// The largest `|candidate − reference|` over the frames from `first_frame`
/// on, both arrays laid out as `[rows, cols]` row-major with the frame axis
/// last.
fn padding_max_abs_difference(
    candidate: &[f32],
    reference: &[f64],
    rows: usize,
    cols: usize,
    first_frame: usize,
) -> f64 {
    let mut maximum = 0.0_f64;
    for frame in first_frame..cols {
        for row in 0..rows {
            let index = row * cols + frame;
            let difference = (candidate[index] as f64 - reference[index]).abs();
            if difference > maximum {
                maximum = difference;
            }
        }
    }
    maximum
}

/// A detector run's comparison against its oracle, with every failing
/// condition named.
#[derive(Debug, Clone, PartialEq)]
struct DetectorVerdict {
    frames: usize,
    oracle_frames: usize,
    candidate_chunks: Vec<SpeechChunk>,
    oracle_chunks: Vec<SpeechChunk>,
    chunks_equal: bool,
    max_abs_diff: f64,
    at_frame: usize,
    nan: usize,
    inf: usize,
    failures: Vec<&'static str>,
    pass: bool,
}

/// Render a chunk list as a JSON array of two-integer arrays.
///
/// The shape is `[[start, end], ...]`, the one the reference files carry, so
/// every reader parses the document as JSON.
fn chunk_list_json(chunks: &[SpeechChunk]) -> String {
    let pairs: Vec<[usize; 2]> = chunks
        .iter()
        .map(|chunk| [chunk.start, chunk.end])
        .collect();
    serde_json::to_string(&pairs).expect("a chunk list of integers serializes")
}

/// The device configuration a detector run measured, as the summary's
/// `device_default_float_dtype` field: the dtype's own name, or `not set` when
/// the settings name none.
fn detector_device_summary(dtype: Option<FloatDType>) -> Json {
    let name = match dtype {
        Some(dtype) => format!("{dtype:?}"),
        None => "not set".to_owned(),
    };
    Json::new().string(result_keys::DEVICE_DEFAULT_FLOAT_DTYPE, &name)
}

/// The detector sub-test's per-input summary document.
fn detector_input_summary(
    name: &str,
    oracle: &str,
    oracle_file: &str,
    verdict: &DetectorVerdict,
) -> Json {
    Json::new()
        .string(result_keys::INPUT, name)
        .string(result_keys::ORACLE, oracle)
        .string(result_keys::ORACLE_FILE, oracle_file)
        .int(result_keys::FRAMES, verdict.frames)
        .int(result_keys::ORACLE_FRAMES, verdict.oracle_frames)
        .raw_value(
            result_keys::CANDIDATE_CHUNKS,
            chunk_list_json(&verdict.candidate_chunks),
        )
        .raw_value(
            result_keys::ORACLE_CHUNKS,
            chunk_list_json(&verdict.oracle_chunks),
        )
        .flag(result_keys::CHUNKS_EQUAL, verdict.chunks_equal)
        .num(result_keys::MAX_ABS_DIFF, verdict.max_abs_diff)
        .int(result_keys::AT_FRAME, verdict.at_frame)
        .int(result_keys::NAN, verdict.nan)
        .int(result_keys::INF, verdict.inf)
        .raw_value(
            result_keys::FAILURES,
            format!(
                "[{}]",
                verdict
                    .failures
                    .iter()
                    .map(|failure| format!("\"{failure}\""))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        )
        .flag(result_keys::PASS, verdict.pass)
}

/// One window's summary document: the long-form sub-test's per-window entry.
struct WindowSummary<'a> {
    position: usize,
    reference_index: usize,
    chunk_cut_equal: bool,
    chunk_cut: &'a [SpeechChunk],
    audio_length_equal: bool,
    generated_length_equal: bool,
    generated_len: usize,
    reference_len: usize,
    ids_equal: bool,
    first_difference: Option<&'a ValueDifference>,
    stop: &'a str,
    reference_stop: &'a str,
    texts_equal: bool,
    words_equal: bool,
    segment_count_equal: bool,
    max_boundary_difference: Option<f64>,
    restored_difference: Option<&'a RestoredDifference>,
    pass: bool,
}

impl WindowSummary<'_> {
    fn json(&self) -> Json {
        Json::new()
            .int(result_keys::WINDOW, self.position)
            .int(result_keys::REFERENCE_INDEX, self.reference_index)
            .flag(result_keys::CHUNK_CUT_EQUAL, self.chunk_cut_equal)
            .raw_value(result_keys::CHUNK_CUT, chunk_list_json(self.chunk_cut))
            .flag(result_keys::AUDIO_LENGTH_EQUAL, self.audio_length_equal)
            .flag(
                result_keys::REFERENCE_GENERATED_LENGTH_EQUAL,
                self.generated_length_equal,
            )
            .int(result_keys::GENERATED_LEN, self.generated_len)
            .int(result_keys::REFERENCE_LEN, self.reference_len)
            .flag(result_keys::IDS_EQUAL, self.ids_equal)
            .raw_value(
                result_keys::FIRST_DIFFERENCE,
                self.first_difference
                    .map_or_else(|| "null".to_owned(), ValueDifference::render),
            )
            .string(result_keys::STOP, self.stop)
            .string(result_keys::REFERENCE_STOP, self.reference_stop)
            .flag(result_keys::TEXTS_EQUAL, self.texts_equal)
            .flag(result_keys::WORDS_EQUAL, self.words_equal)
            .flag(result_keys::SEGMENT_COUNT_EQUAL, self.segment_count_equal)
            .raw_value(
                result_keys::MAX_BOUNDARY_DIFFERENCE_SECONDS,
                self.max_boundary_difference
                    .map_or_else(|| "null".to_owned(), |difference| difference.to_string()),
            )
            .raw_value(
                result_keys::RESTORED_DIFFERENCE,
                self.restored_difference
                    .map_or_else(|| "null".to_owned(), RestoredDifference::render),
            )
            .flag(result_keys::PASS, self.pass)
    }
}

/// Compare a detector run with its oracle dump: the chunk lists derived on
/// both sides with the windowing machine's library defaults, the maximum
/// absolute difference frame by frame, and the non-finite counts.
fn detector_verdict(
    candidate: &[f32],
    oracle: &[f32],
    audio_samples: usize,
) -> Result<DetectorVerdict, WindowingError> {
    let options = BoundaryOptions::default();
    let candidate_chunks = speech_chunks(candidate, audio_samples, SPEECH_SAMPLING_RATE, &options)?;
    let oracle_chunks = speech_chunks(oracle, audio_samples, SPEECH_SAMPLING_RATE, &options)?;
    let chunks_equal = candidate_chunks == oracle_chunks;
    let (nan, inf) = nonfinite(candidate);
    let mut max_abs_diff = 0.0_f64;
    let mut at_frame = 0usize;
    for (frame, (candidate, oracle)) in candidate.iter().zip(oracle).enumerate() {
        let difference = (*candidate as f64 - *oracle as f64).abs();
        if difference > max_abs_diff {
            max_abs_diff = difference;
            at_frame = frame;
        }
    }
    let mut failures = Vec::new();
    if candidate.len() != oracle.len() {
        failures.push("frame counts differ");
    }
    if !chunks_equal {
        failures.push("chunk lists differ");
    }
    if max_abs_diff > f64::from(DETECTOR_DEVICE_RULE) {
        failures.push("maximum absolute difference above the rule");
    }
    if nan > 0 {
        failures.push("NaN");
    }
    if inf > 0 {
        failures.push("Inf");
    }
    Ok(DetectorVerdict {
        frames: candidate.len(),
        oracle_frames: oracle.len(),
        candidate_chunks,
        oracle_chunks,
        chunks_equal,
        max_abs_diff,
        at_frame,
        nan,
        inf,
        pass: failures.is_empty(),
        failures,
    })
}

/// The whole-fixture timestamped reference as its committed file carries it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct TimestampedSegmentsReference {
    fixture: String,
    prompt: Vec<u32>,
    max_positions: usize,
    generated_length: usize,
    stop_reason: String,
    segments: Vec<SegmentRecord>,
}

/// The committed chunk list a voice set's windows were cut by.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChunkListReference {
    path: String,
    sha256: String,
    chunks: Vec<[usize; 2]>,
}

/// The waveform a voice set's windows were cut from.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct WindowInputReference {
    path: String,
    sha256: String,
    samples: usize,
}

/// One window of the per-window timestamped reference.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct WindowReference {
    index: usize,
    chunks: Vec<[usize; 2]>,
    audio_length_samples: usize,
    generated_length: usize,
    stop_reason: String,
    ids: Vec<i64>,
    segments: Vec<SegmentRecord>,
}

/// The per-window timestamped reference as its committed file carries it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct TimestampedWindowsReference {
    fixture: String,
    window_max_seconds: f64,
    prompt: Vec<u32>,
    max_positions: usize,
    chunk_list: ChunkListReference,
    input: WindowInputReference,
    windows: Vec<WindowReference>,
}

/// One window of the restored-times reference.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct RestoredWindowReference {
    index: usize,
    segments: Vec<RestoredSegmentReference>,
}

/// The restored-times reference as its committed file carries it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct RestoredWindowsReference {
    fixture: String,
    sampling_rate: usize,
    library: serde_json::Value,
    rounding: String,
    windows: Vec<RestoredWindowReference>,
}

/// Read one committed reference file, naming the file and the parse error.
fn load_reference<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text =
        fs::read_to_string(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    serde_json::from_str(&text).map_err(|error| format!("parse {}: {error}", path.display()))
}

/// One committed detector input.
#[derive(Debug, Clone, PartialEq, Deserialize)]
struct DetectorGoldenInput {
    waveform_sha256: String,
    samples: usize,
    frames: usize,
    #[serde(flatten)]
    rest: BTreeMap<String, serde_json::Value>,
}

/// One committed detector oracle dump.
#[derive(Debug, Clone, PartialEq, Deserialize)]
struct DetectorGoldenArray {
    sha256: String,
    frames: usize,
    oracle: String,
    input: String,
    #[serde(flatten)]
    rest: BTreeMap<String, serde_json::Value>,
}

/// The detector's committed golden record, every field carried.
#[derive(Debug, Clone, PartialEq, Deserialize)]
struct DetectorGolden {
    inputs: BTreeMap<String, DetectorGoldenInput>,
    arrays: BTreeMap<String, DetectorGoldenArray>,
    #[serde(flatten)]
    rest: BTreeMap<String, serde_json::Value>,
}

impl DetectorGolden {
    fn load(path: &Path) -> Result<Self, String> {
        load_reference(path)
    }

    /// One input's waveform samples and its recorded frame count, the bytes
    /// asserted against the record's sha256.
    fn input(&self, root: &Path, name: &str) -> Result<(Vec<f32>, usize), String> {
        let entry = self
            .inputs
            .get(name)
            .ok_or_else(|| format!("the golden records no input {name}"))?;
        let path = root.join("inputs").join(format!("{name}.f32"));
        let raw = fs::read(&path).map_err(|error| format!("read {}: {error}", path.display()))?;
        let actual = sha256_hex(&raw);
        if actual != entry.waveform_sha256 {
            return Err(format!(
                "{} holds sha256 {actual}, not the golden's recorded {}",
                path.display(),
                entry.waveform_sha256
            ));
        }
        let (words, remainder) = raw.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(format!("{} holds a partial f32 sample", path.display()));
        }
        let samples: Vec<f32> = words.iter().map(|word| f32::from_le_bytes(*word)).collect();
        if samples.len() != entry.samples {
            return Err(format!(
                "{} holds {} samples, not the golden's recorded {}",
                path.display(),
                samples.len(),
                entry.samples
            ));
        }
        Ok((samples, entry.frames))
    }

    /// One oracle's dump for an input: the file whose provenance entry names
    /// that oracle and input, its bytes and frame count asserted.
    fn oracle(&self, root: &Path, input: &str, oracle: &str) -> Result<(String, Vec<f32>), String> {
        let (filename, entry) = self
            .arrays
            .iter()
            .find(|(_, entry)| entry.oracle == oracle && entry.input == input)
            .ok_or_else(|| format!("the golden records no {oracle} dump for {input}"))?;
        let path = root.join(filename);
        let raw = fs::read(&path).map_err(|error| format!("read {}: {error}", path.display()))?;
        let actual = sha256_hex(&raw);
        if actual != entry.sha256 {
            return Err(format!(
                "{} holds sha256 {actual}, not the golden's recorded {}",
                path.display(),
                entry.sha256
            ));
        }
        let (words, remainder) = raw.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(format!("{} holds a partial f32 sample", path.display()));
        }
        let probabilities: Vec<f32> = words.iter().map(|word| f32::from_le_bytes(*word)).collect();
        if probabilities.len() != entry.frames {
            return Err(format!(
                "{} holds {} frames, not the golden's recorded {}",
                path.display(),
                probabilities.len(),
                entry.frames
            ));
        }
        Ok((filename.clone(), probabilities))
    }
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

    /// Append another object's fields after this one's.
    fn merge(mut self, other: Json) -> Self {
        self.fields.extend(other.fields);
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
