//! Encoder-only timing comparison for the Burn and CTranslate2 Whisper encoders.
//!
//! Timed full forwards are separate from the synchronized stage and block
//! breakdown. Results are written to `results/raw/rtf/<run-id>/`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::Parser;
use colcheia_whisper_harness::{
    checkpoint_directory, checkpoint_directory_for, environment, fixtures, operations, result_keys,
    stop_reason, subcommands,
};

use burn::cubecl::logging::{Execution, ExecutionKind, ExecutionObservation, ExecutionObserver};
use burn::cubecl::{self, Device as CubeDevice};
use burn::tensor::{DType, Device, Tensor, TensorData};
use colcheia_executor::decode::{DecodeWithSlot, LogitMarginCapture, TimestampedDecodeEvent};
use colcheia_executor::{
    LongFormOptions, LongFormTimingEvent, TranscribedSegment, TranscribedWindow,
};
use colcheia_layers::attention_direct::{decline_count, ATTENTION_PATH};
use colcheia_layers::layernorm_direct::{decline_count as layernorm_decline_count, LAYERNORM_PATH};
use colcheia_voice_activity::VoiceActivityDetector;
use colcheia_whisper::{
    beam_decode, decode_transcript, greedy_decode_observed, greedy_decode_with_length,
    load_decoder, load_encoder, long_form_setup, new_cache, sha256_hex,
    transcribe_long_form_windows, transcribe_long_form_windows_observed, EncoderBlockStage,
    EncoderStage, EncoderTimingEvent, LongFormPieces, LongFormSetup, WhisperCheckpointConfig,
    WhisperDecoder, WhisperEncoder, WhisperFrontend, WhisperModelConfig, WhisperPreprocessorConfig,
};

const BATCHES: [usize; 2] = [1, 16];
const WARMUPS: usize = 10;
const REPETITIONS: usize = 5;

const OBSERVED_BLOCK: usize = 0;
const DEFAULT_CHECKPOINT: &str = fixtures::CHECKPOINT_WEIGHTS;
const DEFAULT_GOLDEN: &str = "golden/mel_input_f16.npy";
const DEFAULT_OUTPUT: &str = "results/raw/rtf";
/// The reference's effective length penalty, shared with the `decoder-beam`
/// conformance sub-test: transformers 4.57.3's `GenerationConfig` class default
/// (`configuration_utils.py:365`), absent from the checkpoint's
/// `generation_config.json` and recorded as `length_penalty` in every beam
/// entry of `golden/PROVENANCE.json`.
const REFERENCE_LENGTH_PENALTY: f32 = 1.0;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(2)
        }
    }
}

/// The timing binary's command line: one mode subcommand.
#[derive(Parser)]
#[command(
    name = "whisper-rtf",
    version,
    about = "The Whisper engine's timing harness"
)]
struct Cli {
    #[command(subcommand)]
    mode: TimingMode,
}

/// The timing modes, one variant per subcommand; the subcommand spellings
/// match the `subcommands` result-key module.
#[derive(clap::Subcommand, Debug)]
enum TimingMode {
    /// The encoder-only line: one timed full forward per batch, plus the breakdown.
    Run,
    /// The encoder's serve protocol over stdin.
    Serve,
    /// The one-shot decode line.
    Decode(DecodeConfig),
    /// The decode serve protocol over stdin.
    DecodeServe(DecodeConfig),
    /// The long-form serve protocol over stdin.
    LongFormServe(LongFormConfig),
    /// The one-shot slot-decode line: decode once on a fresh cache and again
    /// on the reset slot, timing the cache spans.
    SlotDecode(SlotDecodeConfig),
}

fn run() -> Result<(), String> {
    match Cli::parse().mode {
        TimingMode::Run => run_encoder(subcommands::RUN),
        TimingMode::Serve => run_encoder(subcommands::SERVE),
        TimingMode::Decode(config) => decode_once_shot(&config),
        TimingMode::DecodeServe(config) => {
            if config.beams.is_some() {
                return Err("--beams is supported only on the one-shot decode line".to_owned());
            }
            decode_serve(&config)
        }
        TimingMode::LongFormServe(config) => long_form_serve(&config),
        TimingMode::SlotDecode(config) => slot_decode(config),
    }
}

/// The encoder-only line: one timed full forward per batch, plus the breakdown.
fn run_encoder(mode: &str) -> Result<(), String> {
    let device = Device::rocm(0);
    let config = checkpoint_config()?;
    let features = config.num_mel_bins as usize;
    // The stem halves the frame axis once, so the mel carries twice the
    // encoder's source positions.
    let frames = config.max_source_positions as usize * 2;
    let encoder =
        load_encoder(checkpoint_path()?, &device, &config).map_err(|error| error.to_string())?;
    let cube_device = CubeDevice::rocm(0).map_err(|error| error.to_string())?;
    let client = cube_device.client();
    let input = Npy::load(&golden_path()?)?;
    input.expect_shape(&[1, features, frames])?;

    if mode == subcommands::SERVE {
        return serve(encoder, &client, &input, &device, features, frames);
    }

    let mut results = Vec::with_capacity(BATCHES.len());
    for batch in BATCHES {
        let mel = mel_for_batch(&input, batch, &device, features, frames);
        let timings = time_forward(&encoder, &client, mel.clone())?;
        let breakdown = time_breakdown(&encoder, &client, mel.clone())?;
        results.push(BatchResult {
            batch,
            timings,
            breakdown,
        });
    }

    let summary = Summary {
        run_id: run_id(),
        device: client.name().to_owned(),
        candidate_build: "Burn autotune-off".to_owned(),
        attention_path: ATTENTION_PATH,
        decline_count: decline_count(),
        layernorm_path: LAYERNORM_PATH,
        layernorm_decline_count: layernorm_decline_count(),
        timings: results,
    };
    let output = output_dir(&summary.run_id)?;
    fs::write(output.join(fixtures::SUMMARY), summary.json())
        .map_err(|error| format!("write summary: {error}"))?;
    let table = summary.markdown();
    fs::write(output.join(fixtures::SUMMARY_MARKDOWN), &table)
        .map_err(|error| format!("write markdown: {error}"))?;
    println!("{}", summary.json());
    println!("{table}");
    Ok(())
}

/// The serve protocol's ready line: one JSON object naming the device.
fn ready_line(device: &str) -> String {
    format!(
        "{{\"{EVENT}\":\"{READY}\",\"{DEVICE}\":{}}}",
        json_string(device),
        DEVICE = result_keys::DEVICE,
        EVENT = result_keys::EVENT,
        READY = result_keys::READY
    )
}

fn serve(
    encoder: WhisperEncoder,
    client: &cubecl::client::Client,
    input: &Npy,
    device: &Device,
    features: usize,
    frames: usize,
) -> Result<(), String> {
    use std::io::{self, BufRead, Write};

    let mut batches: Vec<(usize, Tensor<3>)> = Vec::with_capacity(BATCHES.len());
    let mel_input = input;
    let mut commands = io::stdin().lock();
    let mut line = String::new();
    println!("{}", ready_line(client.name()));
    io::stdout()
        .flush()
        .map_err(|error| format!("flush stdout: {error}"))?;
    loop {
        line.clear();
        if commands
            .read_line(&mut line)
            .map_err(|error| format!("read command: {error}"))?
            == 0
        {
            return Ok(());
        }
        let command: serde_json::Value =
            serde_json::from_str(&line).map_err(|error| format!("parse command: {error}"))?;
        let operation = command
            .get(result_keys::OPERATION)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "command missing operation".to_owned())?;
        if operation == operations::STOP {
            println!(
                "{{\"{EVENT}\":\"{STOPPED}\"}}",
                STOPPED = result_keys::STOPPED,
                EVENT = result_keys::EVENT
            );
            io::stdout()
                .flush()
                .map_err(|error| format!("flush stdout: {error}"))?;
            return Ok(());
        }
        let batch = command
            .get(result_keys::BATCH)
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| "command missing integer batch".to_owned())?;
        if !BATCHES.contains(&batch) {
            return Err(format!("unsupported batch {batch}"));
        }
        let mel = match batches
            .iter()
            .find(|(cached_batch, _)| *cached_batch == batch)
        {
            Some((_, mel)) => mel.clone(),
            None => {
                let mel = mel_for_batch(mel_input, batch, device, features, frames);
                batches.push((batch, mel.clone()));
                mel
            }
        };
        let response = match operation {
            operations::WARMUP => {
                for _ in 0..WARMUPS {
                    let output = encoder.forward(mel.clone());
                    sync(client)?;
                    drop(output);
                }
                format!(
                    "{{\"{EVENT}\":\"{WARMED}\",\"{BATCH}\":{batch},\"{CALLS}\":{WARMUPS}}}",
                    WARMED = result_keys::WARMED,
                    EVENT = result_keys::EVENT,
                    BATCH = result_keys::BATCH,
                    CALLS = result_keys::CALLS
                )
            }
            operations::MEASURE => {
                let declines_before = decline_count();
                let layernorm_declines_before = layernorm_decline_count();
                let elapsed = time_one_forward(&encoder, client, mel)?;
                let declines = decline_count() - declines_before;
                let layernorm_declines = layernorm_decline_count() - layernorm_declines_before;
                EncoderSample {
                    batch,
                    elapsed_seconds: elapsed,
                    decline_count: declines,
                    layernorm_decline_count: layernorm_declines,
                }
                .json()
            }
            operations::BREAKDOWN => BreakdownReply {
                batch,
                breakdown: time_breakdown(&encoder, client, mel.clone())?,
            }
            .json(),
            _ => return Err(format!("unsupported operation {operation}")),
        };
        println!("{response}");
        io::stdout()
            .flush()
            .map_err(|error| format!("flush stdout: {error}"))?;
    }
}

fn time_one_forward(
    encoder: &WhisperEncoder,
    client: &cubecl::client::Client,
    mel: Tensor<3>,
) -> Result<f64, String> {
    sync(client)?;
    let start = Instant::now();
    let output = encoder.forward(mel);
    sync(client)?;
    let elapsed = start.elapsed().as_secs_f64();
    drop(output);
    Ok(elapsed)
}

fn time_forward(
    encoder: &WhisperEncoder,
    client: &cubecl::client::Client,
    mel: Tensor<3>,
) -> Result<Vec<f64>, String> {
    for _ in 0..WARMUPS {
        let output = encoder.forward(mel.clone());
        sync(client)?;
        drop(output);
    }

    let mut samples = Vec::with_capacity(REPETITIONS);
    for _ in 0..REPETITIONS {
        sync(client)?;
        let start = Instant::now();
        let output = encoder.forward(mel.clone());
        sync(client)?;
        samples.push(start.elapsed().as_secs_f64());
        drop(output);
    }
    Ok(samples)
}

fn time_breakdown(
    encoder: &WhisperEncoder,
    client: &cubecl::client::Client,
    mel: Tensor<3>,
) -> Result<Breakdown, String> {
    let mut stage_samples = Vec::with_capacity(REPETITIONS);
    let mut branch_samples = Vec::with_capacity(REPETITIONS);
    let mut instrumented_total_samples = Vec::with_capacity(REPETITIONS);
    let mut block_samples = vec![Vec::with_capacity(REPETITIONS); encoder.block_count()];
    for _ in 0..WARMUPS {
        let output = encoder.forward_with_timing_observer(mel.clone(), OBSERVED_BLOCK, |_| {});
        sync(client)?;
        drop(output);
    }

    for _ in 0..REPETITIONS {
        sync(client)?;
        let mut events = Vec::with_capacity(40);
        let mut sync_error = None;
        let output = encoder.forward_with_timing_observer(mel.clone(), OBSERVED_BLOCK, |event| {
            if let Err(error) = sync(client) {
                sync_error = Some(error);
            }
            events.push((Instant::now(), event));
        });
        sync(client)?;
        let instrumented_total = events
            .first()
            .zip(events.last())
            .map(|(start, end)| end.0.duration_since(start.0).as_secs_f64())
            .ok_or_else(|| "timing observer emitted no events".to_owned())?;
        if let Some(error) = sync_error {
            return Err(error);
        }
        let mut stage_times = Vec::with_capacity(4);
        let mut branch_times = Vec::with_capacity(2);
        let mut stage_started = None;
        let mut branch_previous = None;
        let mut block_started = None;
        let mut block_times = vec![0.0; encoder.block_count()];
        let mut first_block_index = None;
        for (at, event) in events {
            match event {
                EncoderTimingEvent::Stage(EncoderStage::Start) => stage_started = Some(at),
                EncoderTimingEvent::Stage(EncoderStage::StemComplete) => {
                    if let Some(start) = stage_started.replace(at) {
                        stage_times.push(at.duration_since(start).as_secs_f64());
                    }
                }
                EncoderTimingEvent::Stage(EncoderStage::BlockLoopStart) => {
                    stage_started = Some(at);
                    block_started = Some(at);
                }
                EncoderTimingEvent::Stage(EncoderStage::BlockLoopComplete) => {
                    if let Some(start) = stage_started.replace(at) {
                        stage_times.push(at.duration_since(start).as_secs_f64());
                    }
                }
                EncoderTimingEvent::Stage(EncoderStage::FinalLayerNorm) => {
                    if let Some(start) = stage_started.take() {
                        stage_times.push(at.duration_since(start).as_secs_f64());
                    }
                }
                EncoderTimingEvent::Branch(EncoderBlockStage::Start) => {
                    branch_previous = Some(at);
                }
                EncoderTimingEvent::Branch(EncoderBlockStage::Attention) => {
                    if let Some(start) = branch_previous.replace(at) {
                        branch_times.push(at.duration_since(start).as_secs_f64());
                    }
                }
                EncoderTimingEvent::Branch(EncoderBlockStage::Mlp) => {
                    if let Some(start) = branch_previous.take() {
                        branch_times.push(at.duration_since(start).as_secs_f64());
                    }
                }
                EncoderTimingEvent::BlockComplete(index) => {
                    if first_block_index.is_none() {
                        first_block_index = Some(index);
                    }
                    if let Some(start) = block_started.replace(at) {
                        block_times[index] = at.duration_since(start).as_secs_f64();
                    }
                }
                EncoderTimingEvent::FirstBlockStart => {}
            }
        }
        drop(output);
        if stage_times.len() != 3 || branch_times.len() != 2 || block_times.contains(&0.0) {
            return Err("timing observer emitted an unexpected boundary count".to_owned());
        }
        if first_block_index != Some(0) {
            return Err("timing observer did not include block zero".to_owned());
        }
        instrumented_total_samples.push(instrumented_total);
        for (samples, elapsed) in block_samples.iter_mut().zip(block_times) {
            samples.push(elapsed);
        }
        stage_samples.push(stage_times);
        branch_samples.push(branch_times);
    }

    Ok(Breakdown {
        instrumented: true,
        instrumented_total: Statistic::from_values(instrumented_total_samples),
        stages: summarize_columns(&stage_samples)?,
        one_block: summarize_columns(&branch_samples)?,
        blocks: summarize_columns(&block_samples)?,
        observed_block: OBSERVED_BLOCK,
    })
}

fn sync(client: &cubecl::client::Client) -> Result<(), String> {
    cubecl::future::block_on(client.sync()).map_err(|error| format!("client.sync: {error}"))
}

fn summarize_columns(samples: &[Vec<f64>]) -> Result<Vec<Statistic>, String> {
    let Some(width) = samples.first().map(Vec::len) else {
        return Err("no breakdown samples".to_owned());
    };
    if samples.iter().any(|sample| sample.len() != width) {
        return Err("breakdown sample widths differ".to_owned());
    }
    Ok((0..width)
        .map(|index| {
            let values: Vec<f64> = samples.iter().map(|sample| sample[index]).collect();
            Statistic::from_values(values)
        })
        .collect())
}

fn mel_for_batch(
    input: &Npy,
    batch: usize,
    device: &Device,
    features: usize,
    frames: usize,
) -> Tensor<3> {
    let mut bytes = Vec::with_capacity(input.bytes.len() * batch);
    for _ in 0..batch {
        bytes.extend_from_slice(&input.bytes);
    }
    Tensor::from_data(
        TensorData::from_bytes_vec(bytes, [batch, features, frames], DType::F16),
        (device, DType::F16),
    )
}

/// The checkpoint's model configuration, built from the resolved
/// `MODEL` directory.
fn checkpoint_config() -> Result<WhisperModelConfig, String> {
    let directory = checkpoint_directory()?;
    WhisperModelConfig::from_checkpoint_dir(&directory).map_err(|error| error.to_string())
}

/// The model and generation records beside a checkpoint file path.
fn model_record_for(checkpoint: &Path) -> Result<WhisperCheckpointConfig, String> {
    let directory = checkpoint.parent().ok_or_else(|| {
        format!(
            "checkpoint path {} has no parent directory",
            checkpoint.display()
        )
    })?;
    WhisperCheckpointConfig::from_checkpoint_dir(directory).map_err(|error| error.to_string())
}

fn checkpoint_path() -> Result<PathBuf, String> {
    Ok(checkpoint_directory()?.join(DEFAULT_CHECKPOINT))
}

fn golden_path() -> Result<PathBuf, String> {
    Ok(env::var_os(environment::GOLDEN_INPUT)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_GOLDEN)))
}

fn output_dir(run_id: &str) -> Result<PathBuf, String> {
    let base = env::var_os(environment::RTF_RESULTS_DIR)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_OUTPUT));
    let directory = base.join(run_id);
    fs::create_dir_all(&directory).map_err(|error| format!("create output directory: {error}"))?;
    Ok(directory)
}

fn run_id() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);
    format!("run-{seconds}-{}", std::process::id())
}

struct BatchResult {
    batch: usize,
    timings: Vec<f64>,
    breakdown: Breakdown,
}

/// One timed encoder forward's reply on the serve protocol.
struct EncoderSample {
    batch: usize,
    elapsed_seconds: f64,
    decline_count: u64,
    layernorm_decline_count: u64,
}

impl EncoderSample {
    fn json(&self) -> String {
        format!(
            "{{\"{EVENT}\":\"{SAMPLE}\",\"{BATCH}\":{},\"{ELAPSED_SECONDS}\":{},\"{DECLINE_COUNT}\":{},\"{LAYERNORM_DECLINE_COUNT}\":{}}}",
            self.batch, self.elapsed_seconds, self.decline_count, self.layernorm_decline_count,
            LAYERNORM_DECLINE_COUNT = result_keys::LAYERNORM_DECLINE_COUNT,
            ELAPSED_SECONDS = result_keys::ELAPSED_SECONDS,
            DECLINE_COUNT = result_keys::DECLINE_COUNT,
            SAMPLE = result_keys::SAMPLE,
            EVENT = result_keys::EVENT,
            BATCH = result_keys::BATCH,
        )
    }
}

/// The breakdown reply wraps the instrumented stage summary for one batch.
struct BreakdownReply {
    batch: usize,
    breakdown: Breakdown,
}

impl BreakdownReply {
    fn json(&self) -> String {
        format!(
            "{{\"{EVENT}\":\"{BREAKDOWN}\",\"{BATCH}\":{},\"{DATA}\":{}}}",
            self.batch,
            self.breakdown.json(),
            BREAKDOWN = result_keys::BREAKDOWN,
            EVENT = result_keys::EVENT,
            BATCH = result_keys::BATCH,
            DATA = result_keys::DATA,
        )
    }
}

struct Breakdown {
    instrumented: bool,
    instrumented_total: Statistic,
    stages: Vec<Statistic>,
    blocks: Vec<Statistic>,
    one_block: Vec<Statistic>,
    observed_block: usize,
}

struct Summary {
    run_id: String,
    device: String,
    candidate_build: String,
    attention_path: &'static str,
    decline_count: u64,
    layernorm_path: &'static str,
    layernorm_decline_count: u64,
    timings: Vec<BatchResult>,
}

struct Statistic {
    samples: Vec<f64>,
    min: f64,
    median: f64,
}

impl Statistic {
    fn from_values(mut samples: Vec<f64>) -> Self {
        samples.sort_by(f64::total_cmp);
        let min = samples[0];
        let middle = samples.len() / 2;
        let median = if samples.len().is_multiple_of(2) {
            (samples[middle - 1] + samples[middle]) / 2.0
        } else {
            samples[middle]
        };
        Self {
            samples,
            min,
            median,
        }
    }
}

impl Summary {
    fn json(&self) -> String {
        let batches = self
            .timings
            .iter()
            .map(|result| {
                let statistic = Statistic::from_values(result.timings.clone());
                format!(
                    "\"{}\":{{\"{ELAPSED_SECONDS}\":{{\"{MIN}\":{},\"{MEDIAN}\":{},\"{REPETITIONS}\":[{}]}},\"{RTF}\":{{\"{MIN}\":{},\"{MEDIAN}\":{}}},\"{BREAKDOWN}\":{}}}",
                    result.batch,
                    statistic.min,
                    statistic.median,
                    number_list(&statistic.samples),
                    statistic.min / 30.0,
                    statistic.median / 30.0,
                    result.breakdown.json(),
                    ELAPSED_SECONDS = result_keys::ELAPSED_SECONDS,
                    REPETITIONS = result_keys::REPETITIONS,
                    BREAKDOWN = result_keys::BREAKDOWN,
                    MEDIAN = result_keys::MEDIAN,
                    MIN = result_keys::MIN,
                    RTF = result_keys::RTF,
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"{RUN_ID}\":{},\"{DEVICE}\":{},\"{CANDIDATE_BUILD}\":{},\"{ATTENTION_PATH}\":{},\"{DECLINE_COUNT}\":{},\"{LAYERNORM_PATH}\":{},\"{LAYERNORM_DECLINE_COUNT}\":{},\"{WARMUP_CALLS}\":{},\"{TIMED_REPETITIONS}\":{},\"{INSTRUMENTED_BREAKDOWN}\":true,\"{BATCHES}\":{{{batches}}}}}",
            json_string(&self.run_id),
            json_string(&self.device),
            json_string(&self.candidate_build),
            json_string(self.attention_path),
            self.decline_count,
            json_string(self.layernorm_path),
            self.layernorm_decline_count,
            WARMUPS,
            REPETITIONS,
            LAYERNORM_DECLINE_COUNT = result_keys::LAYERNORM_DECLINE_COUNT,
            INSTRUMENTED_BREAKDOWN = result_keys::INSTRUMENTED_BREAKDOWN,
            TIMED_REPETITIONS = result_keys::TIMED_REPETITIONS,
            CANDIDATE_BUILD = result_keys::CANDIDATE_BUILD,
            ATTENTION_PATH = result_keys::ATTENTION_PATH,
            LAYERNORM_PATH = result_keys::LAYERNORM_PATH,
            DECLINE_COUNT = result_keys::DECLINE_COUNT,
            WARMUP_CALLS = result_keys::WARMUP_CALLS,
            BATCHES = result_keys::BATCHES,
            DEVICE = result_keys::DEVICE,
            RUN_ID = result_keys::RUN_ID,
        )
    }

    fn markdown(&self) -> String {
        let mut table = String::from(
            "| Batch | Min (s) | Median (s) | Min RTF | Median RTF |\n|---:|---:|---:|---:|---:|\n",
        );
        for result in &self.timings {
            let statistic = Statistic::from_values(result.timings.clone());
            table.push_str(&format!(
                "| {} | {:.6} | {:.6} | {:.6} | {:.6} |\n",
                result.batch,
                statistic.min,
                statistic.median,
                statistic.min / 30.0,
                statistic.median / 30.0,
            ));
            table.push_str(&format!(
                "\nInstrumented breakdown for batch {} (not mixed with the uninstrumented full-forward timings):\n\n{}\n",
                result.batch,
                result.breakdown.markdown(),
            ));
        }
        table
    }
}

impl Breakdown {
    fn json(&self) -> String {
        format!(
            "{{\"{INSTRUMENTED}\":{},\"{OBSERVED_BLOCK}\":{},\"{INSTRUMENTED_TOTAL}\":{},\"{STAGES}\":{{\"{STEM}\":{},\"{BLOCK_LOOP}\":{},\"{FINAL_LAYER_NORM}\":{}}},\"{BLOCKS}\":[{}],\"{ONE_BLOCK}\":{{\"{ATTENTION}\":{},\"{MLP}\":{}}}}}",
            self.instrumented,
            self.observed_block,
            self.instrumented_total.json(),
            self.stages[0].json(),
            self.stages[1].json(),
            self.stages[2].json(),
            self.blocks
                .iter()
                .map(Statistic::json)
                .collect::<Vec<_>>()
                .join(","),
            self.one_block[0].json(),
            self.one_block[1].json(),
            INSTRUMENTED_TOTAL = result_keys::INSTRUMENTED_TOTAL,
            FINAL_LAYER_NORM = result_keys::FINAL_LAYER_NORM,
            OBSERVED_BLOCK = result_keys::OBSERVED_BLOCK,
            INSTRUMENTED = result_keys::INSTRUMENTED,
            BLOCK_LOOP = result_keys::BLOCK_LOOP,
            ONE_BLOCK = result_keys::ONE_BLOCK,
            ATTENTION = result_keys::ATTENTION,
            STAGES = result_keys::STAGES,
            BLOCKS = result_keys::BLOCKS,
            STEM = result_keys::STEM,
            MLP = result_keys::MLP,
        )
    }

    fn markdown(&self) -> String {
        let mut output = String::from(
            "| Instrumented segment | Min (s) | Median (s) | Share of instrumented total |\n|---|---:|---:|---:|\n",
        );
        let total = self.instrumented_total.median;
        let block_loop = &self.stages[1];
        let block_share = self.blocks.iter().map(|block| block.median).sum::<f64>();
        let overhead = (block_loop.median - block_share).max(0.0);
        output.push_str(&format!(
            "| full forward (sync overhead included) | {:.6} | {:.6} | 100.00% |\n",
            self.instrumented_total.min, self.instrumented_total.median,
        ));
        for (name, stat) in [
            ("stem + positional embedding", &self.stages[0]),
            ("block loop", &self.stages[1]),
            ("final layer norm", &self.stages[2]),
        ] {
            output.push_str(&format!(
                "| {name} | {:.6} | {:.6} | {:.2}% |\n",
                stat.min,
                stat.median,
                stat.median / total * 100.0,
            ));
        }
        output.push_str(&format!(
            "| block-loop sync overhead | {:.6} | {:.6} | {:.2}% of instrumented total |\n",
            (block_loop.min - block_share).max(0.0),
            overhead,
            overhead / total * 100.0,
        ));
        if let Some((index, stat)) = self
            .blocks
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.median.total_cmp(&right.median))
        {
            output.push_str(&format!(
                "| slowest block {index} | {:.6} | {:.6} | {:.2}% of instrumented total |\n",
                stat.min,
                stat.median,
                stat.median / total * 100.0,
            ));
        }
        let block = &self.one_block[0];
        let mlp = &self.one_block[1];
        let block_total = block.median + mlp.median;
        output.push_str(&format!(
            "| block {} attention | {:.6} | {:.6} | {:.2}% of sampled block |\n| block {} MLP | {:.6} | {:.6} | {:.2}% of sampled block |\n",
            self.observed_block,
            block.min,
            block.median,
            block.median / block_total * 100.0,
            self.observed_block,
            mlp.min,
            mlp.median,
            mlp.median / block_total * 100.0,
        ));
        output
    }
}

impl Statistic {
    fn json(&self) -> String {
        format!(
            "{{\"{MIN}\":{},\"{MEDIAN}\":{},\"{REPETITIONS}\":[{}]}}",
            self.min,
            self.median,
            number_list(&self.samples),
            REPETITIONS = result_keys::REPETITIONS,
            MEDIAN = result_keys::MEDIAN,
            MIN = result_keys::MIN,
        )
    }

    /// This statistic with its median's share of `total` added: the fraction
    /// of the instrumented total's median the value is.
    fn json_with_share(&self, total: f64) -> String {
        let share = if total > 0.0 {
            self.median / total
        } else {
            0.0
        };
        format!(
            "{{\"{MIN}\":{},\"{MEDIAN}\":{},\"{SHARE}\":{},\"{REPETITIONS}\":[{}]}}",
            self.min,
            self.median,
            share,
            number_list(&self.samples),
            REPETITIONS = result_keys::REPETITIONS,
            MEDIAN = result_keys::MEDIAN,
            SHARE = result_keys::SHARE,
            MIN = result_keys::MIN,
        )
    }
}

fn number_list(values: &[f64]) -> String {
    values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn json_string(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"<invalid>\"".to_owned())
}

/// Minimal `.npy` reader for the committed little-endian F16 fixture.
struct Npy {
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Npy {
    /// Read the committed little-endian F16 fixture the encoder and decode
    /// lines consume.
    fn load(path: &Path) -> Result<Self, String> {
        Self::load_typed(path, "'<f2'", 2)
    }

    /// Read a `.npy` whose descriptor is `dtype` with `element_bytes` bytes an
    /// element, in C order.
    fn load_typed(path: &Path, dtype: &str, element_bytes: usize) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
        // The refusal names the dtype the way this reader's documentation
        // does, not the descriptor literal it matched.
        let dtype_label = match dtype {
            "'<f2'" => "little-endian f16 input",
            "'<f4'" => "little-endian f32 input",
            other => other,
        };
        if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
            return Err(format!("{} is not an npy file", path.display()));
        }
        let (header_offset, header_len) = match bytes[6] {
            1 => (10usize, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
            _ => (
                12,
                u32::from_le_bytes(bytes[8..12].try_into().map_err(|_| "invalid npy header")?)
                    as usize,
            ),
        };
        let header_end = header_offset
            .checked_add(header_len)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| "invalid npy header length".to_owned())?;
        let header = std::str::from_utf8(&bytes[header_offset..header_end])
            .map_err(|error| format!("invalid npy header text: {error}"))?;
        if !header.contains(dtype) || !header.contains("'fortran_order': False") {
            return Err(format!("expected C-order {dtype_label}, got {header}"));
        }
        let shape = parse_shape(header)?;
        let payload = bytes[header_end..].to_vec();
        let elements = shape
            .iter()
            .try_fold(1usize, |count, dim| count.checked_mul(*dim))
            .ok_or_else(|| "npy shape overflows usize".to_owned())?;
        if elements.checked_mul(element_bytes) != Some(payload.len()) {
            return Err("npy payload byte count does not match shape".to_owned());
        }
        Ok(Self {
            shape,
            bytes: payload,
        })
    }

    fn expect_shape(&self, expected: &[usize]) -> Result<(), String> {
        if self.shape == expected {
            Ok(())
        } else {
            Err(format!(
                "expected mel shape {expected:?}, got {:?}",
                self.shape
            ))
        }
    }

    /// The count along a `(1, N)` waveform's sample axis.
    fn expect_waveform_shape(&self) -> Result<usize, String> {
        match self.shape.as_slice() {
            [1, count] => Ok(*count),
            other => Err(format!("expected waveform shape [1, N], got {other:?}")),
        }
    }

    /// The payload as little-endian f32 values.
    fn f32_values(&self) -> Result<Vec<f32>, String> {
        let (words, remainder) = self.bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err("the npy payload is not whole f32 values".to_owned());
        }
        Ok(words.iter().map(|word| f32::from_le_bytes(*word)).collect())
    }
}

fn parse_shape(header: &str) -> Result<Vec<usize>, String> {
    let start = header
        .find("'shape'")
        .ok_or_else(|| "npy shape missing".to_owned())?;
    let after = &header[start..];
    let begin = after
        .find('(')
        .ok_or_else(|| "npy shape tuple missing".to_owned())?
        + 1;
    let end = after[begin..]
        .find(')')
        .map(|offset| begin + offset)
        .ok_or_else(|| "npy shape tuple unterminated".to_owned())?;
    after[begin..end]
        .split(',')
        .filter(|field| !field.trim().is_empty())
        .map(|field| {
            field
                .trim()
                .parse::<usize>()
                .map_err(|error| format!("invalid shape field: {error}"))
        })
        .collect()
}

// --- Decoder line (greedy) ------------------------------------------------

/// Where a decode sub-command takes its inputs: the flag and environment
/// overrides, resolved to files after parsing. The parser reads the
/// `MODEL` environment override itself.
#[derive(clap::Parser, Debug)]
struct DecodeConfig {
    /// The model input: a remote reference (`org/name`) or a local
    /// directory; a local directory needs `--engine`. Falls back to the
    /// `MODEL` environment variable.
    #[arg(
        long,
        value_name = "model",
        env = environment::MODEL,
        overrides_with = "model"
    )]
    model: Option<String>,
    /// The engine type: required with a local model directory. Falls back
    /// to the `ENGINE` environment variable.
    #[arg(
        long,
        value_name = "engine",
        env = environment::ENGINE,
        overrides_with = "engine"
    )]
    engine: Option<String>,
    /// The revision pin: a full commit sha or a tag name, taken exactly as
    /// given; a remote reference only. Falls back to the `REVISION`
    /// environment variable.
    #[arg(
        long,
        value_name = "revision",
        env = environment::REVISION,
        overrides_with = "revision"
    )]
    revision: Option<String>,
    /// The directory the committed mel input is read from.
    #[arg(long, value_name = "dir", overrides_with = "clips")]
    clips: Option<PathBuf>,
    /// Limit the decode to this many steps.
    #[arg(long, value_name = "n", overrides_with = "steps")]
    steps: Option<usize>,
    /// Count the first step's kernel launches.
    #[arg(long, overrides_with = "launch_count")]
    launch_count: bool,
    /// Run the decode at this beam width (a decimal integer of at least 1).
    #[arg(
        long,
        value_name = "width",
        value_parser = beam_width,
        overrides_with = "beams"
    )]
    beams: Option<usize>,
}

/// The beam width from a decimal integer of at least 1, with the refusal
/// wording the harness has always printed.
fn beam_width(argument: &str) -> Result<usize, String> {
    let width: usize = argument
        .parse()
        .map_err(|error| format!("invalid --beams: {error}"))?;
    if width == 0 {
        return Err("invalid --beams: width must be at least 1".to_owned());
    }
    Ok(width)
}

impl DecodeConfig {
    /// The checkpoint's weights file: the model input (flag or `MODEL`)
    /// settled through the executor's resolve before any load, with the
    /// weights file name joined under the settled directory.
    fn checkpoint_path(&self) -> Result<PathBuf, String> {
        let directory = checkpoint_directory_for(
            &self.model,
            self.engine.as_deref(),
            self.revision.as_deref(),
        )?;
        Ok(directory.join(fixtures::CHECKPOINT_WEIGHTS))
    }

    /// The committed mel input: the clips directory with the mel file name
    /// joined under it, or the default golden path.
    fn mel_path(&self) -> Result<PathBuf, String> {
        match &self.clips {
            Some(dir) => Ok(dir.join(fixtures::MEL_INPUT)),
            None => golden_path(),
        }
    }
}

/// The loaded encoder, decoder, fixture mel and client the decode line runs on.
struct DecodeRunner {
    encoder: WhisperEncoder,
    decoder: WhisperDecoder,
    mel: Tensor<3>,
    client: cubecl::client::Client,
    record: WhisperCheckpointConfig,
    beams: Option<usize>,
    #[allow(dead_code)]
    device: Device,
}

/// One end-to-end decode: the encoder forward and the decode loop, timed apart.
struct DecodeSample {
    encoder_seconds: f64,
    decoder_seconds: f64,
    generated: usize,
    token_ids: Vec<u32>,
    transcript: String,
    stop: &'static str,
    /// The process-wide decline count's difference across the repetition.
    decline_count: u64,
    /// The process-wide LayerNorm decline count's difference across the repetition.
    layernorm_decline_count: u64,
    /// The beam width when the sample decoded with `--beams`; absent for greedy.
    num_beams: Option<usize>,
}

impl DecodeRunner {
    fn load(config: &DecodeConfig) -> Result<Self, String> {
        let device = Device::rocm(0);
        let checkpoint = config.checkpoint_path()?;
        let record = model_record_for(&checkpoint)?;
        let model_config = &record.model;
        let features = model_config.num_mel_bins as usize;
        let frames = model_config.max_source_positions as usize * 2;
        // Report the record-derived mel shape the decode line checks. Written to
        // stderr so the serve protocol's stdout stays JSON-only.
        eprintln!(
            "decode mel shape [1, {features}, {frames}] from the record \
             (num_mel_bins {}, max_source_positions {})",
            model_config.num_mel_bins, model_config.max_source_positions
        );
        let encoder =
            load_encoder(&checkpoint, &device, model_config).map_err(|error| error.to_string())?;
        let decoder =
            load_decoder(&checkpoint, &device, model_config).map_err(|error| error.to_string())?;
        let cube_device = CubeDevice::rocm(0).map_err(|error| error.to_string())?;
        let client = cube_device.client();
        let input = Npy::load(&config.mel_path()?)?;
        input.expect_shape(&[1, features, frames])?;
        let mel = Tensor::from_data(
            TensorData::from_bytes_vec(input.bytes.clone(), [1, features, frames], DType::F16),
            (&device, DType::F16),
        );
        Ok(Self {
            encoder,
            decoder,
            mel,
            client,
            record,
            beams: config.beams,
            device,
        })
    }

    /// Run one encoder forward and one decode, timing each between sync brackets.
    fn decode_once(&self) -> Result<DecodeSample, String> {
        let max_length = self.record.generation.max_length as usize;
        let declines_before = decline_count();
        let layernorm_declines_before = layernorm_decline_count();
        sync(&self.client)?;
        let started = Instant::now();
        let hidden = self.encoder.forward(self.mel.clone());
        sync(&self.client)?;
        let encoder_seconds = started.elapsed().as_secs_f64();

        sync(&self.client)?;
        let started = Instant::now();
        let (token_ids, total_len) = self.run_decode(hidden, max_length)?;
        sync(&self.client)?;
        let decoder_seconds = started.elapsed().as_secs_f64();
        let declines = decline_count() - declines_before;
        let layernorm_declines = layernorm_decline_count() - layernorm_declines_before;

        let transcript = decode_transcript(&self.record.model, &token_ids)?;
        let stop = if token_ids.last() == Some(&self.record.generation.eos_token_id) {
            stop_reason::EOS
        } else if total_len == max_length {
            stop_reason::MAX_LENGTH
        } else {
            stop_reason::OTHER
        };
        Ok(DecodeSample {
            encoder_seconds,
            decoder_seconds,
            generated: token_ids.len(),
            token_ids,
            transcript,
            stop,
            decline_count: declines,
            layernorm_decline_count: layernorm_declines,
            num_beams: self.beams,
        })
    }

    /// Run the beam loop when `--beams` is set and the greedy loop otherwise,
    /// returning the post-prefix token ids and the total sequence length.
    fn run_decode(
        &self,
        hidden: Tensor<3>,
        max_length: usize,
    ) -> Result<(Vec<u32>, usize), String> {
        let prefix = self
            .record
            .generation
            .forced_prefix()
            .map_err(|error| error.to_string())?;
        match self.beams {
            Some(num_beams) => {
                let outcome = beam_decode(
                    &self.decoder,
                    hidden,
                    &self.record,
                    &prefix,
                    num_beams,
                    max_length,
                    REFERENCE_LENGTH_PENALTY,
                )?;
                let total_len = prefix.len() + outcome.hypothesis.tokens.len();
                Ok((outcome.hypothesis.tokens, total_len))
            }
            None => {
                let tokens =
                    greedy_decode_with_length(&self.decoder, hidden, &self.record, max_length)?;
                let total_len = tokens.len();
                Ok((tokens[prefix.len()..].to_vec(), total_len))
            }
        }
    }

    /// Encode once and run the greedy loop to `max_length` without timing.
    fn generate(&self, max_length: usize) -> Result<Vec<u32>, String> {
        let hidden = self.encoder.forward(self.mel.clone());
        let tokens = greedy_decode_with_length(&self.decoder, hidden, &self.record, max_length)?;
        sync(&self.client)?;
        Ok(tokens)
    }

    /// Count kernel dispatches issued by one production decode, by kernel name.
    ///
    /// The executions are observed through the runtime's execution observer
    /// (`burn::cubecl::logging`), not through `CUBECL_DEBUG_LOG`: the debug log
    /// sets the compilation and autotune levels only, and no compilation or tune
    /// runs in an autotune-off build, so it records no per-launch dispatch.
    fn launch_count(&self, steps: Option<usize>, warm: bool) -> Result<LaunchReport, String> {
        let prefix_len = self
            .record
            .generation
            .forced_prefix()
            .map_err(|error| error.to_string())?
            .len();
        if warm {
            // One untracked decode compiles every kernel the pass reaches.
            let _ = self.generate(self.record.generation.max_length as usize)?;
        }
        let max_length = match steps {
            Some(count) => prefix_len + count,
            None => self.record.generation.max_length as usize,
        };
        let counts = Arc::new(KernelCounts::default());
        let generated = {
            let hidden = self.encoder.forward(self.mel.clone());
            sync(&self.client)?;
            let _observation = ExecutionObservation::new(counts.clone());
            let (token_ids, _) = self.run_decode(hidden, max_length)?;
            sync(&self.client)?;
            token_ids.len()
        };
        let counts = counts.snapshot();
        Ok(LaunchReport {
            generated,
            prefix_forwards: prefix_len - 1,
            total: counts.values().sum(),
            counts,
            num_beams: self.beams,
        })
    }

    /// Run a distinct untimed decode and retain each step's leading candidates.
    fn diagnostic(&self) -> Result<DecodeDiagnostic, String> {
        let hidden = self.encoder.forward(self.mel.clone());
        let max_length = self.record.generation.max_length as usize;
        let mut leading = Vec::new();
        let tokens = greedy_decode_observed(
            &self.decoder,
            hidden,
            &self.record,
            max_length,
            |index, _logits, candidates| {
                let top_two_gap = candidates
                    .first()
                    .zip(candidates.get(1))
                    .map(|((_, top), (_, second))| top - second);
                leading.push(DiagnosticStep {
                    index,
                    candidates: candidates.to_vec(),
                    top_two_gap,
                });
            },
        )?;
        let prefix_length = self
            .record
            .generation
            .forced_prefix()
            .map_err(|error| error.to_string())?
            .len();
        let token_ids = tokens[prefix_length..].to_vec();
        sync(&self.client)?;
        Ok(DecodeDiagnostic { token_ids, leading })
    }
}

/// Kernel dispatch counts keyed by the runtime's kernel name.
#[derive(Default)]
struct KernelCounts {
    counts: Mutex<BTreeMap<String, u64>>,
}

impl KernelCounts {
    fn snapshot(&self) -> BTreeMap<String, u64> {
        self.counts
            .lock()
            .map(|counts| counts.clone())
            .unwrap_or_default()
    }
}

impl ExecutionObserver for KernelCounts {
    fn observe(&self, execution: &Execution) {
        if let ExecutionKind::Kernel { name, .. } = execution.kind {
            if let Ok(mut counts) = self.counts.lock() {
                *counts.entry(name.to_owned()).or_default() += 1;
            }
        }
    }
}

struct DecodeDiagnostic {
    token_ids: Vec<u32>,
    leading: Vec<DiagnosticStep>,
}

struct DiagnosticStep {
    index: usize,
    candidates: Vec<(u32, f32)>,
    top_two_gap: Option<f32>,
}

impl DecodeDiagnostic {
    fn json(&self) -> String {
        // serde_json serializes a non-finite float as null rather than
        // failing, so a gap or logit the observer never produces as NaN
        // would otherwise ride the line as a null and, the runner copying
        // each step into its record unread, into the record. Refuse the
        // line and emit the error event instead.
        let finite = self.leading.iter().all(|step| {
            step.candidates.iter().all(|(_, logit)| logit.is_finite())
                && step.top_two_gap.is_none_or(|gap| gap.is_finite())
        });
        if !finite {
            return format!(
                "{{\"{EVENT}\":\"{ERROR}\",\"{MESSAGE}\":\"diagnostic serialization failed\"}}",
                EVENT = result_keys::EVENT,
                ERROR = result_keys::ERROR,
                MESSAGE = result_keys::MESSAGE,
            );
        }
        let leading = self
            .leading
            .iter()
            .map(|step| {
                serde_json::json!({
                    (result_keys::INDEX): step.index,
                    (result_keys::LEADING): step.candidates.iter().map(|(token_id, logit)| {
                        serde_json::json!({(result_keys::TOKEN_ID): token_id, (result_keys::LOGIT): logit})
                    }).collect::<Vec<_>>(),
                    (result_keys::TOP_TWO_GAP): step.top_two_gap,
                })
            })
            .collect::<Vec<_>>();
        serde_json::to_string(&serde_json::json!({
            (result_keys::EVENT): result_keys::DIAGNOSTIC,
            (result_keys::TOKEN_IDS): self.token_ids,
            (result_keys::LEADING): leading,
        }))
        .unwrap_or_else(|_| {
            format!(
                "{{\"{EVENT}\":\"{ERROR}\",\"{MESSAGE}\":\"diagnostic serialization failed\"}}",
                EVENT = result_keys::EVENT,
                ERROR = result_keys::ERROR,
                MESSAGE = result_keys::MESSAGE,
            )
        })
    }
}

struct LaunchReport {
    generated: usize,
    prefix_forwards: usize,
    total: u64,
    counts: BTreeMap<String, u64>,
    num_beams: Option<usize>,
}

impl LaunchReport {
    fn json(&self) -> String {
        let counts = self
            .counts
            .iter()
            .map(|(name, count)| format!("{}:{}", json_string(name), count))
            .collect::<Vec<_>>()
            .join(",");
        let num_beams = self
            .num_beams
            .map(|width| {
                format!(
                    ",\"{NUM_BEAMS}\":{width}",
                    NUM_BEAMS = result_keys::NUM_BEAMS
                )
            })
            .unwrap_or_default();
        format!(
            "{{\"{EVENT}\":\"{LAUNCH_COUNT}\",\"{GENERATED}\":{},\"{PREFIX_FORWARDS}\":{},\"{FORWARDS}\":{},\"{TOTAL_LAUNCHES}\":{},\"{COUNTS}\":{{{counts}}}{num_beams}}}",
            self.generated,
            self.prefix_forwards,
            self.generated + self.prefix_forwards,
            self.total,
            PREFIX_FORWARDS = result_keys::PREFIX_FORWARDS,
            TOTAL_LAUNCHES = result_keys::TOTAL_LAUNCHES,
            LAUNCH_COUNT = result_keys::LAUNCH_COUNT,
            GENERATED = result_keys::GENERATED,
            FORWARDS = result_keys::FORWARDS,
            COUNTS = result_keys::COUNTS,
            EVENT = result_keys::EVENT,
        )
    }
}

impl DecodeSample {
    fn json(&self) -> String {
        let total = self.encoder_seconds + self.decoder_seconds;
        let per_step = self.decoder_seconds / self.generated.max(1) as f64;
        let tokens_per_second = self.generated as f64 / self.decoder_seconds.max(f64::MIN_POSITIVE);
        let num_beams = self
            .num_beams
            .map(|width| {
                format!(
                    ",\"{NUM_BEAMS}\":{width}",
                    NUM_BEAMS = result_keys::NUM_BEAMS
                )
            })
            .unwrap_or_default();
        format!(
            "{{\"{EVENT}\":\"{DECODE_SAMPLE}\",\"{ENCODER_SECONDS}\":{},\"{DECODER_SECONDS}\":{},\"{TOTAL_SECONDS}\":{},\"{GENERATED}\":{},\"{TOKEN_IDS}\":[{}],\"{PER_STEP_SECONDS}\":{},\"{TOKENS_PER_SECOND}\":{},\"{STOP}\":{},\"{TRANSCRIPT}\":{},\"{DECLINE_COUNT}\":{},\"{LAYERNORM_DECLINE_COUNT}\":{}{num_beams}}}",
            self.encoder_seconds,
            self.decoder_seconds,
            total,
            self.generated,
            self.token_ids.iter().map(ToString::to_string).collect::<Vec<_>>().join(","),
            per_step,
            tokens_per_second,
            json_string(self.stop),
            json_string(&self.transcript),
            self.decline_count,
            self.layernorm_decline_count,
            LAYERNORM_DECLINE_COUNT = result_keys::LAYERNORM_DECLINE_COUNT,
            TOKENS_PER_SECOND = result_keys::TOKENS_PER_SECOND,
            PER_STEP_SECONDS = result_keys::PER_STEP_SECONDS,
            ENCODER_SECONDS = result_keys::ENCODER_SECONDS,
            DECODER_SECONDS = result_keys::DECODER_SECONDS,
            DECODE_SAMPLE = result_keys::DECODE_SAMPLE,
            DECLINE_COUNT = result_keys::DECLINE_COUNT,
            TOTAL_SECONDS = result_keys::TOTAL_SECONDS,
            TRANSCRIPT = result_keys::TRANSCRIPT,
            TOKEN_IDS = result_keys::TOKEN_IDS,
            GENERATED = result_keys::GENERATED,
            EVENT = result_keys::EVENT,
            STOP = result_keys::STOP,
        )
    }
}

/// One-shot `whisper-rtf decode`: one timed decode, and optionally the launch count.
fn decode_once_shot(config: &DecodeConfig) -> Result<(), String> {
    let runner = DecodeRunner::load(config)?;
    // A warm-up decode so the timed one runs on compiled kernels.
    let _ = runner.decode_once()?;
    if config.launch_count {
        let report = runner.launch_count(config.steps, false)?;
        println!("{}", report.json());
    }
    let sample = runner.decode_once()?;
    println!("{}", sample.json());
    Ok(())
}

/// The stdin-driven decode line the guarded runner interleaves with the baseline.
fn decode_serve(config: &DecodeConfig) -> Result<(), String> {
    use std::io::{self, BufRead, Write};

    let runner = DecodeRunner::load(config)?;
    let mut commands = io::stdin().lock();
    let mut line = String::new();
    println!("{}", ready_line(runner.client.name()));
    io::stdout()
        .flush()
        .map_err(|error| format!("flush stdout: {error}"))?;
    loop {
        line.clear();
        if commands
            .read_line(&mut line)
            .map_err(|error| format!("read command: {error}"))?
            == 0
        {
            return Ok(());
        }
        let command: serde_json::Value =
            serde_json::from_str(&line).map_err(|error| format!("parse command: {error}"))?;
        let operation = command
            .get(result_keys::OPERATION)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "command missing operation".to_owned())?;
        let response = match operation {
            operations::STOP => {
                println!(
                    "{{\"{EVENT}\":\"{STOPPED}\"}}",
                    STOPPED = result_keys::STOPPED,
                    EVENT = result_keys::EVENT
                );
                io::stdout()
                    .flush()
                    .map_err(|error| format!("flush stdout: {error}"))?;
                return Ok(());
            }
            operations::WARMUP => {
                for _ in 0..WARMUPS {
                    let _ = runner.decode_once()?;
                }
                format!(
                    "{{\"{EVENT}\":\"{WARMED}\",\"{CALLS}\":{WARMUPS}}}",
                    WARMED = result_keys::WARMED,
                    EVENT = result_keys::EVENT,
                    CALLS = result_keys::CALLS
                )
            }
            subcommands::DECODE => runner.decode_once()?.json(),
            result_keys::LAUNCHCOUNT => {
                let steps = command
                    .get(result_keys::STEPS)
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok());
                // The runner sends a warm-up before any launch count, so the
                // kernels are already compiled here.
                runner.launch_count(steps, false)?.json()
            }
            result_keys::DIAGNOSTIC => runner.diagnostic()?.json(),
            other => return Err(format!("unsupported operation {other}")),
        };
        println!("{response}");
        io::stdout()
            .flush()
            .map_err(|error| format!("flush stdout: {error}"))?;
    }
}

// --- Slot line ------------------------------------------------------------

/// The flags the one-shot slot-decode line takes.
#[derive(clap::Args, Debug)]
struct SlotDecodeConfig {
    /// The model input: a remote reference (`org/name`) or a local
    /// directory; a local directory needs `--engine`. Falls back to the
    /// `MODEL` environment variable.
    #[arg(long, value_name = "model", env = environment::MODEL)]
    model: Option<String>,

    /// The engine type: required with a local model directory. Falls back
    /// to the `ENGINE` environment variable.
    #[arg(long, value_name = "engine", env = environment::ENGINE)]
    engine: Option<String>,

    /// The revision pin: a full commit sha or a tag name, taken exactly as
    /// given; a remote reference only. Falls back to the `REVISION`
    /// environment variable.
    #[arg(long, value_name = "revision", env = environment::REVISION)]
    revision: Option<String>,

    /// Read `mel_input_f16.npy` from this directory instead of the committed
    /// golden fixture.
    #[arg(long)]
    clips: Option<PathBuf>,

    /// Stop the decode after this many steps past the timestamped prefix
    /// instead of running to the record's max length.
    #[arg(long)]
    steps: Option<usize>,
}

/// One `slot-decode` reply: the `CacheStart` → `CacheReady` gap of a fresh
/// allocation against the same gap of a reset slot, each summarized over the
/// timed repetitions, and the reset decode's token ids as the line's sample.
struct SlotDecodeSample {
    token_ids: Vec<u32>,
    fresh: Statistic,
    reset: Statistic,
}

impl SlotDecodeSample {
    fn json(&self) -> String {
        format!(
            "{{\"event\":\"slot_decode\",\"token_ids\":[{}],\"fresh\":{},\"reset\":{}}}",
            self.token_ids
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
            self.fresh.json(),
            self.reset.json(),
        )
    }
}

/// One-shot `whisper-rtf slot-decode`: decode once on a fresh cache and then
/// again on the reset slot, timing the `CacheStart` → `CacheReady` span of
/// each preparation between `client.sync()` brackets. One warm-up pass runs
/// first so the timed decodes run on compiled kernels; the clock is the
/// harness's own, and no span is measured from the decode itself.
fn slot_decode(config: SlotDecodeConfig) -> Result<(), String> {
    let runner = DecodeRunner::load(&DecodeConfig {
        model: config.model,
        engine: config.engine,
        revision: config.revision,
        clips: config.clips,
        steps: config.steps,
        launch_count: false,
        beams: None,
    })?;
    let record = &runner.record;
    let prefix_len = record
        .generation
        .timestamped_prefix()
        .map_err(|error| error.to_string())?
        .len();
    let max_length = match config.steps {
        Some(count) => prefix_len + count,
        None => record.generation.max_length as usize,
    };

    // The encoder runs once: the line times the cache spans, not the decode.
    let hidden = runner.encoder.forward(runner.mel.clone());
    sync(&runner.client)?;

    // One warm-up pass over both arms so the timed decodes run on compiled
    // kernels.
    let margins = std::env::var_os(environment::COLCHEIA_LOGIT_MARGINS).map(PathBuf::from);
    let mut capture = LogitMarginCapture::from_flag(margins.is_some(), margins)
        .map_err(|error| error.to_string())?;
    let mut warm = new_cache(1, &runner.device, &record.model);
    runner
        .decoder
        .decode_timestamped_with_slot(
            hidden.clone(),
            record,
            max_length,
            &mut warm,
            capture.as_mut(),
            |_, _| {},
        )
        .map_err(|error| error.to_string())?;
    warm.reset().map_err(|error| error.to_string())?;
    runner
        .decoder
        .decode_timestamped_with_slot(
            hidden.clone(),
            record,
            max_length,
            &mut warm,
            capture.as_mut(),
            |_, _| {},
        )
        .map_err(|error| error.to_string())?;
    sync(&runner.client)?;

    let mut fresh_samples = Vec::with_capacity(REPETITIONS);
    let mut reset_samples = Vec::with_capacity(REPETITIONS);
    let mut slot = new_cache(1, &runner.device, &record.model);
    let mut token_ids = Vec::new();
    for _ in 0..REPETITIONS {
        let mut markers = Vec::new();
        sync(&runner.client)?;
        let started = Instant::now();
        markers.push((started, TimestampedDecodeEvent::CacheStart));
        let mut fresh = new_cache(1, &runner.device, &record.model);
        sync(&runner.client)?;
        let ready = Instant::now();
        markers.push((ready, TimestampedDecodeEvent::CacheReady));
        fresh_samples.push(slot_cache_span(&markers)?);
        let fresh_tokens = runner
            .decoder
            .decode_timestamped_with_slot(
                hidden.clone(),
                record,
                max_length,
                &mut fresh,
                capture.as_mut(),
                |_, _| {},
            )
            .map_err(|error| error.to_string())?;

        let mut markers = Vec::new();
        sync(&runner.client)?;
        let started = Instant::now();
        markers.push((started, TimestampedDecodeEvent::CacheStart));
        slot.reset().map_err(|error| error.to_string())?;
        sync(&runner.client)?;
        let ready = Instant::now();
        markers.push((ready, TimestampedDecodeEvent::CacheReady));
        reset_samples.push(slot_cache_span(&markers)?);
        token_ids = runner
            .decoder
            .decode_timestamped_with_slot(
                hidden.clone(),
                record,
                max_length,
                &mut slot,
                capture.as_mut(),
                |_, _| {},
            )
            .map_err(|error| error.to_string())?;
        if token_ids != fresh_tokens {
            return Err("the reset decode diverged from the fresh decode".to_owned());
        }
    }

    println!(
        "{}",
        SlotDecodeSample {
            token_ids,
            fresh: Statistic::from_values(fresh_samples),
            reset: Statistic::from_values(reset_samples),
        }
        .json()
    );
    Ok(())
}

/// The `CacheStart` → `CacheReady` gap one marker pair spans.
fn slot_cache_span(markers: &[(Instant, TimestampedDecodeEvent)]) -> Result<f64, String> {
    match markers {
        [(started, TimestampedDecodeEvent::CacheStart), (ready, TimestampedDecodeEvent::CacheReady)] => {
            Ok(ready.duration_since(*started).as_secs_f64())
        }
        _ => Err("the slot line must emit exactly one CacheStart → CacheReady pair".to_owned()),
    }
}

// --- Long-form line -------------------------------------------------------

/// The long-form line's command-line inputs: none.
#[derive(clap::Args, Debug)]
struct LongFormConfig;

/// One `measure` reply on the long-form line: the composition's wall clock,
/// its windows' generated ids and stop reasons, and the segments it produced.
#[derive(Clone)]
struct LongFormSample {
    elapsed_seconds: f64,
    windows: usize,
    generated: usize,
    stops: Vec<&'static str>,
    segments: Vec<TranscribedSegment>,
}

impl LongFormSample {
    /// Build the reply from the composition's windows: the generated count is
    /// every window's post-prefix ids summed, each stop reason is the window's
    /// own, and the segments are the windows' segments in recording order.
    fn from_windows(
        elapsed_seconds: f64,
        windows: &[TranscribedWindow],
        eos_token_id: u32,
        prefix_length: usize,
        max_length: usize,
    ) -> Self {
        let mut stops = Vec::with_capacity(windows.len());
        let mut generated = 0usize;
        let mut segments = Vec::new();
        for window in windows {
            generated += window.ids.len();
            stops.push(if window.ids.last() == Some(&eos_token_id) {
                stop_reason::EOS
            } else if prefix_length + window.ids.len() == max_length {
                stop_reason::MAX_LENGTH
            } else {
                stop_reason::OTHER
            });
            segments.extend(window.segments.iter().cloned());
        }
        Self {
            elapsed_seconds,
            windows: windows.len(),
            generated,
            stops,
            segments,
        }
    }

    fn json(&self) -> String {
        // serde_json serializes a non-finite float as null; a line the runner
        // reads as a number is refused instead of emitted truncated.
        let finite = self.elapsed_seconds.is_finite()
            && self
                .segments
                .iter()
                .all(|segment| segment.start.is_finite() && segment.end.is_finite());
        if !finite {
            return "{\"event\":\"error\",\"message\":\"sample serialization failed\"}".to_owned();
        }
        let stops = self
            .stops
            .iter()
            .map(|stop| json_string(stop))
            .collect::<Vec<_>>()
            .join(",");
        let segments = self
            .segments
            .iter()
            .map(|segment| {
                format!(
                    "{{\"{START}\":{:?},\"{END}\":{:?},\"{TEXT}\":{}}}",
                    segment.start,
                    segment.end,
                    json_string(&segment.text),
                    START = result_keys::START,
                    TEXT = result_keys::TEXT,
                    END = result_keys::END,
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"{EVENT}\":\"{SAMPLE}\",\"{ELAPSED_SECONDS}\":{:?},\"{WINDOWS}\":{},\"{GENERATED}\":{},\"{STOP}\":[{stops}],\"{SEGMENTS}\":[{segments}]}}",
            self.elapsed_seconds, self.windows, self.generated,
            ELAPSED_SECONDS = result_keys::ELAPSED_SECONDS,
            GENERATED = result_keys::GENERATED,
            SEGMENTS = result_keys::SEGMENTS,
            WINDOWS = result_keys::WINDOWS,
            SAMPLE = result_keys::SAMPLE,
            EVENT = result_keys::EVENT,
            STOP = result_keys::STOP,
        )
    }
}

/// One `breakdown` reply on the long-form line: the composition's stages, each
/// with its minimum, median and share of the instrumented total, and the
/// instrumented total itself.
///
/// A stage's span is summed over every occurrence in one pass — the per-window
/// stages over the windows, the decode's own boundaries over the windows and
/// steps they bracket — so `windows` names the count the sums cover. A share is
/// the stage's median over the instrumented total's median, as a fraction.
struct LongFormBreakdown {
    instrumented: bool,
    windows: usize,
    instrumented_total: Statistic,
    stages: Vec<Statistic>,
}

/// The breakdown's stages, in reply order: the per-call stages, each window's
/// stages summed over the pass, and the timestamped decode's own boundaries
/// after the decode span they sit in.
const LONG_FORM_STAGES: [&str; 13] = [
    "call_setup",
    "detector",
    "windowing",
    "window_audio",
    "frontend",
    "encoder",
    "decode",
    "decode_cache",
    "decode_prefix",
    "decode_step_device",
    "decode_step_host",
    "segments",
    "silence_map",
];

impl LongFormBreakdown {
    fn json(&self) -> String {
        let total = self.instrumented_total.median;
        let stages = LONG_FORM_STAGES
            .iter()
            .zip(&self.stages)
            .map(|(name, statistic)| {
                format!("{}:{}", json_string(name), statistic.json_with_share(total))
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"{EVENT}\":\"{BREAKDOWN}\",\"{DATA}\":{{\"{INSTRUMENTED}\":{},\"{WINDOWS}\":{},\"{INSTRUMENTED_TOTAL}\":{},\"{STAGES}\":{{{stages}}}}}}}",
            self.instrumented,
            self.windows,
            self.instrumented_total.json(),
            INSTRUMENTED_TOTAL = result_keys::INSTRUMENTED_TOTAL,
            INSTRUMENTED = result_keys::INSTRUMENTED,
            BREAKDOWN = result_keys::BREAKDOWN,
            WINDOWS = result_keys::WINDOWS,
            STAGES = result_keys::STAGES,
            EVENT = result_keys::EVENT,
            DATA = result_keys::DATA,
        )
    }
}

/// The long-form line's ready record: the engine's userspace, the two input
/// files' hashes and the options the run carries.
struct LongFormReady {
    device: String,
    userspace: String,
    detector_weights_sha256: String,
    waveform_sha256: String,
    options: LongFormOptions,
}

impl LongFormReady {
    fn json(&self) -> String {
        let neg_threshold = self
            .options
            .boundary
            .neg_threshold
            .map_or_else(|| "null".to_owned(), |value| value.to_string());
        let decode_length = self
            .options
            .decode_length
            .map_or_else(|| "null".to_owned(), |value| value.to_string());
        format!(
            "{{\"{EVENT}\":\"{READY}\",\"{DEVICE}\":{},\"{USERSPACE}\":{},\"{DETECTOR_WEIGHTS_SHA256}\":{},\"{WAVEFORM_SHA256}\":{},\"{OPTIONS}\":{{\"{MAX_WINDOW_SECONDS}\":{:?},\"{DECODE_LENGTH}\":{decode_length},\"{BOUNDARY}\":{{\"{THRESHOLD}\":{:?},\"{NEG_THRESHOLD}\":{neg_threshold},\"{MIN_SPEECH_DURATION_MS}\":{},\"{MAX_SPEECH_DURATION_S}\":{:?},\"{MIN_SILENCE_DURATION_MS}\":{},\"{SPEECH_PAD_MS}\":{}}}}}}}",
            json_string(&self.device),
            json_string(&self.userspace),
            json_string(&self.detector_weights_sha256),
            json_string(&self.waveform_sha256),
            self.options.max_window_seconds,
            self.options.boundary.threshold,
            self.options.boundary.min_speech_duration_ms,
            self.options.boundary.max_speech_duration_s,
            self.options.boundary.min_silence_duration_ms,
            self.options.boundary.speech_pad_ms,
            DETECTOR_WEIGHTS_SHA256 = result_keys::DETECTOR_WEIGHTS_SHA256,
            MIN_SILENCE_DURATION_MS = result_keys::MIN_SILENCE_DURATION_MS,
            MIN_SPEECH_DURATION_MS = result_keys::MIN_SPEECH_DURATION_MS,
            MAX_SPEECH_DURATION_S = result_keys::MAX_SPEECH_DURATION_S,
            MAX_WINDOW_SECONDS = result_keys::MAX_WINDOW_SECONDS,
            WAVEFORM_SHA256 = result_keys::WAVEFORM_SHA256,
            DECODE_LENGTH = result_keys::DECODE_LENGTH,
            NEG_THRESHOLD = result_keys::NEG_THRESHOLD,
            SPEECH_PAD_MS = result_keys::SPEECH_PAD_MS,
            USERSPACE = result_keys::USERSPACE,
            THRESHOLD = result_keys::THRESHOLD,
            BOUNDARY = result_keys::BOUNDARY,
            OPTIONS = result_keys::OPTIONS,
            DEVICE = result_keys::DEVICE,
            EVENT = result_keys::EVENT,
            READY = result_keys::READY,
        )
    }
}

/// One measured long-form composition, as the serve loop sees it.
trait LongFormComposition {
    fn measure(&mut self) -> Result<LongFormSample, String>;
    /// Run the breakdown's instrumented pass over the same composition.
    fn breakdown(&mut self) -> Result<LongFormBreakdown, String>;
}

/// The long-form line's command loop: the decode line's protocol with the
/// composition supplied as an argument, so the loop is host-testable with a
/// stand-in.
fn long_form_serve_loop<C, R, W>(
    ready: &str,
    composition: &mut C,
    commands: &mut R,
    out: &mut W,
) -> Result<(), String>
where
    C: LongFormComposition,
    R: BufRead,
    W: Write,
{
    writeln!(out, "{ready}").map_err(|error| format!("write ready: {error}"))?;
    out.flush()
        .map_err(|error| format!("flush stdout: {error}"))?;
    let mut line = String::new();
    loop {
        line.clear();
        if commands
            .read_line(&mut line)
            .map_err(|error| format!("read command: {error}"))?
            == 0
        {
            return Ok(());
        }
        let command: serde_json::Value =
            serde_json::from_str(&line).map_err(|error| format!("parse command: {error}"))?;
        let operation = command
            .get(result_keys::OPERATION)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "command missing operation".to_owned())?;
        match operation {
            operations::STOP => {
                writeln!(out, "{{\"event\":\"stopped\"}}")
                    .map_err(|error| format!("write reply: {error}"))?;
                out.flush()
                    .map_err(|error| format!("flush stdout: {error}"))?;
                return Ok(());
            }
            operations::WARMUP => {
                for _ in 0..WARMUPS {
                    let _ = composition.measure()?;
                }
                writeln!(out, "{{\"event\":\"warmed\",\"calls\":{WARMUPS}}}")
                    .map_err(|error| format!("write reply: {error}"))?;
            }
            operations::MEASURE => {
                writeln!(out, "{}", composition.measure()?.json())
                    .map_err(|error| format!("write reply: {error}"))?;
            }
            operations::BREAKDOWN => {
                writeln!(out, "{}", composition.breakdown()?.json())
                    .map_err(|error| format!("write reply: {error}"))?;
            }
            other => return Err(format!("unsupported operation {other}")),
        }
        out.flush()
            .map_err(|error| format!("flush stdout: {error}"))?;
    }
}

/// The real composition: the detector, the frontend, the encoder and the
/// timestamped greedy loop, loaded once and measured through the one public
/// long-form entry point.
struct LongFormRunner {
    detector: VoiceActivityDetector,
    encoder: WhisperEncoder,
    decoder: WhisperDecoder,
    frontend: WhisperFrontend,
    record: WhisperCheckpointConfig,
    samples: Vec<f32>,
    client: cubecl::client::Client,
    #[allow(dead_code)]
    device: Device,
}

impl LongFormRunner {
    /// Load the line's inputs and the engines, then the ready record.
    ///
    /// Every input is read and every file hashed before the device opens, so
    /// a missing variable or an unreadable file refuses by name first.
    fn load() -> Result<(Self, LongFormReady), String> {
        let checkpoint = checkpoint_directory()?;
        let waveform_path = env::var_os(environment::LONG_FORM_WAVEFORM)
            .map(PathBuf::from)
            .ok_or_else(|| {
                format!(
                    "set {} to the fixture's (1, N) little-endian f32 .npy waveform",
                    environment::LONG_FORM_WAVEFORM
                )
            })?;
        let weights_path = env::var_os(environment::VOICE_ACTIVITY_BASELINE_WEIGHTS)
            .map(PathBuf::from)
            .ok_or_else(|| {
                format!(
                    "set {} to the detector's weights file",
                    environment::VOICE_ACTIVITY_BASELINE_WEIGHTS
                )
            })?;
        let record = WhisperCheckpointConfig::from_checkpoint_dir(&checkpoint)
            .map_err(|error| error.to_string())?;
        let preprocessor = WhisperPreprocessorConfig::from_checkpoint_dir(&checkpoint)
            .map_err(|error| error.to_string())?;
        let waveform = Npy::load_typed(&waveform_path, "'<f4'", 4)?;
        let sample_count = waveform.expect_waveform_shape()?;
        let samples = waveform.f32_values()?;
        if samples.len() != sample_count {
            return Err("the waveform's sample count and payload disagree".to_owned());
        }
        let detector_weights_sha256 = sha256_file(&weights_path)?;
        let waveform_sha256 = sha256_hex(&waveform.bytes);
        let userspace = engine_userspace()?;

        let device = Device::rocm(0);
        let model_file = checkpoint.join(DEFAULT_CHECKPOINT);
        let pieces =
            LongFormPieces::load(&device, &weights_path, &model_file, &record, &preprocessor)
                .map_err(|error| error.to_string())?;
        let cube_device = CubeDevice::rocm(0).map_err(|error| error.to_string())?;
        let client = cube_device.client();
        let ready = LongFormReady {
            device: client.name().to_owned(),
            userspace,
            detector_weights_sha256,
            waveform_sha256,
            options: LongFormOptions::default(),
        };
        Ok((
            Self {
                detector: pieces.detector,
                encoder: pieces.encoder,
                decoder: pieces.decoder,
                frontend: pieces.frontend,
                record,
                samples,
                client,
                device,
            },
            ready,
        ))
    }
}

impl LongFormComposition for LongFormRunner {
    fn measure(&mut self) -> Result<LongFormSample, String> {
        let options = LongFormOptions::default();
        let max_length = options
            .decode_length
            .unwrap_or(self.record.generation.max_length as usize);
        let prefix_length = self
            .record
            .generation
            .timestamped_prefix()
            .map_err(|error| error.to_string())?
            .len();
        sync(&self.client)?;
        let started = Instant::now();
        let mut options = options;
        options.logit_margins =
            std::env::var_os(environment::COLCHEIA_LOGIT_MARGINS).map(PathBuf::from);
        let windows = transcribe_long_form_windows(
            &mut self.detector,
            &self.encoder,
            &self.decoder,
            &self.frontend,
            &self.record,
            &self.samples,
            options,
        )
        .map_err(|error| error.to_string())?;
        sync(&self.client)?;
        let elapsed_seconds = started.elapsed().as_secs_f64();
        Ok(LongFormSample::from_windows(
            elapsed_seconds,
            &windows,
            self.record.generation.eos_token_id,
            prefix_length,
            max_length,
        ))
    }

    fn breakdown(&mut self) -> Result<LongFormBreakdown, String> {
        time_long_form_breakdown(self)
    }
}

/// One repetition's observed long-form boundaries, walked in order.
struct LongFormEventCursor<'a> {
    events: &'a [(Instant, LongFormTimingEvent)],
    position: usize,
}

impl LongFormEventCursor<'_> {
    /// Consume the next event, requiring it to match `expected`.
    fn take(
        &mut self,
        name: &str,
        expected: impl Fn(&LongFormTimingEvent) -> bool,
    ) -> Result<Instant, String> {
        let Some((at, event)) = self.events.get(self.position) else {
            return Err(format!("the timing observer stopped before {name}"));
        };
        if !expected(event) {
            return Err(format!(
                "the timing observer reported {event:?} where {name} belongs"
            ));
        }
        self.position += 1;
        Ok(*at)
    }

    /// Consume a `…Start`/`…Complete` pair and return the span between them.
    fn span(
        &mut self,
        name: &str,
        start: impl Fn(&LongFormTimingEvent) -> bool,
        complete: impl Fn(&LongFormTimingEvent) -> bool,
    ) -> Result<f64, String> {
        let start_at = self.take(&format!("{name}'s start"), start)?;
        let complete_at = self.take(&format!("{name}'s complete"), complete)?;
        Ok(complete_at.duration_since(start_at).as_secs_f64())
    }

    /// Consume a window's start event and return its index.
    fn take_window_start(&mut self) -> Result<usize, String> {
        let Some((_, event)) = self.events.get(self.position) else {
            return Err("the timing observer stopped before a window's start".to_owned());
        };
        let LongFormTimingEvent::WindowStart { index } = *event else {
            return Err(format!(
                "the timing observer reported {event:?} where a window's start belongs"
            ));
        };
        self.position += 1;
        Ok(index)
    }
}

/// Whether `event` is a decode-loop boundary that `check` accepts.
fn is_decode_event(
    event: &LongFormTimingEvent,
    check: impl Fn(&TimestampedDecodeEvent) -> bool,
) -> bool {
    matches!(event, LongFormTimingEvent::Decode(inner) if check(inner))
}

/// Split one repetition's observed boundaries into [`LONG_FORM_STAGES`]' spans
/// and the number of windows they cover.
///
/// The sequence is the composition's contract: the per-call setup, the
/// detector, the windowing, then per window the audio cut and upload, the
/// frontend, the encoder, the decode — whose cache, prefix prefill and each
/// step's device and host spans sit inside it — the segment pairing and the
/// silence map. The composition nests the prefix prefill inside the first
/// step's device span: a step reads its device start, the prefill's start and
/// complete at the first step only, its device complete, then its host start
/// and complete. `decode_prefix` takes the prefill's own span and
/// `decode_step_device` takes each step's device span with the nested prefill
/// removed, so the prefill's seconds are counted once; every other stage reads
/// its own boundary pair, and no second of a window is counted twice. A
/// boundary out of place, missing or repeated is an error, so a short
/// observation is never summarized as a measurement.
fn long_form_stage_spans(
    events: &[(Instant, LongFormTimingEvent)],
) -> Result<(usize, Vec<f64>), String> {
    use LongFormTimingEvent::{
        CallSetupComplete, CallSetupStart, DecodeComplete, DecodeStart, DetectorComplete,
        DetectorStart, EncoderComplete, EncoderStart, FrontendComplete, FrontendStart,
        SegmentsComplete, SegmentsStart, SilenceMapComplete, SilenceMapStart, WindowAudioComplete,
        WindowAudioStart, WindowComplete, WindowingComplete, WindowingStart,
    };

    let mut cursor = LongFormEventCursor {
        events,
        position: 0,
    };
    let mut stages = vec![0.0; LONG_FORM_STAGES.len()];
    stages[0] = cursor.span(
        "the call setup",
        |event| matches!(event, CallSetupStart),
        |event| matches!(event, CallSetupComplete),
    )?;
    stages[1] = cursor.span(
        "the detector",
        |event| matches!(event, DetectorStart),
        |event| matches!(event, DetectorComplete),
    )?;
    stages[2] = cursor.span(
        "the windowing",
        |event| matches!(event, WindowingStart),
        |event| matches!(event, WindowingComplete),
    )?;

    let mut windows = 0usize;
    let mut last_index = None;
    while cursor.position < events.len() {
        let index = cursor.take_window_start()?;
        if let Some(previous) = last_index {
            if index <= previous {
                return Err(format!(
                    "the timing observer reported window {index} after window {previous}"
                ));
            }
        }
        last_index = Some(index);
        stages[3] += cursor.span(
            "the window audio",
            |event| matches!(event, WindowAudioStart),
            |event| matches!(event, WindowAudioComplete),
        )?;
        stages[4] += cursor.span(
            "the frontend",
            |event| matches!(event, FrontendStart),
            |event| matches!(event, FrontendComplete),
        )?;
        stages[5] += cursor.span(
            "the encoder",
            |event| matches!(event, EncoderStart),
            |event| matches!(event, EncoderComplete),
        )?;

        let decode_start =
            cursor.take("the decode's start", |event| matches!(event, DecodeStart))?;
        let cache_start = cursor.take("the cache's start", |event| {
            is_decode_event(event, |inner| {
                matches!(inner, TimestampedDecodeEvent::CacheStart)
            })
        })?;
        let cache_ready = cursor.take("the cache's ready boundary", |event| {
            is_decode_event(event, |inner| {
                matches!(inner, TimestampedDecodeEvent::CacheReady)
            })
        })?;
        stages[7] += cache_ready.duration_since(cache_start).as_secs_f64();
        cursor.take("the loop's start", |event| {
            is_decode_event(event, |inner| {
                matches!(inner, TimestampedDecodeEvent::LoopStart)
            })
        })?;

        let mut step = 0usize;
        while matches!(
            events.get(cursor.position),
            Some((
                _,
                LongFormTimingEvent::Decode(TimestampedDecodeEvent::StepDeviceStart { .. })
            ))
        ) {
            let device_start = cursor.take("a step's device start", |event| {
                is_decode_event(event, |inner| {
                    matches!(inner, TimestampedDecodeEvent::StepDeviceStart { step: started } if *started == step)
                })
            })?;
            // The composition nests the prefix prefill inside the first step's
            // device span; its own span is taken out of that step's span below.
            let mut prefill = 0.0;
            if step == 0 {
                let prefix_start = cursor.take("the prefix prefill's start", |event| {
                    is_decode_event(event, |inner| {
                        matches!(inner, TimestampedDecodeEvent::PrefixStart)
                    })
                })?;
                let prefix_complete = cursor.take("the prefix prefill's complete", |event| {
                    is_decode_event(event, |inner| {
                        matches!(inner, TimestampedDecodeEvent::PrefixComplete)
                    })
                })?;
                prefill = prefix_complete.duration_since(prefix_start).as_secs_f64();
                stages[8] += prefill;
            }
            let device_complete = cursor.take("a step's device complete", |event| {
                is_decode_event(event, |inner| {
                    matches!(inner, TimestampedDecodeEvent::StepDeviceComplete { step: completed } if *completed == step)
                })
            })?;
            stages[9] += device_complete.duration_since(device_start).as_secs_f64() - prefill;
            let host_start = cursor.take("a step's host start", |event| {
                is_decode_event(event, |inner| {
                    matches!(inner, TimestampedDecodeEvent::StepHostStart { step: started } if *started == step)
                })
            })?;
            let host_complete = cursor.take("a step's host complete", |event| {
                is_decode_event(event, |inner| {
                    matches!(inner, TimestampedDecodeEvent::StepHostComplete { step: completed } if *completed == step)
                })
            })?;
            stages[10] += host_complete.duration_since(host_start).as_secs_f64();
            step += 1;
        }
        if step == 0 {
            return Err("the decode emitted no step boundary".to_owned());
        }
        cursor.take("the loop's complete boundary", |event| {
            is_decode_event(event, |inner| {
                matches!(inner, TimestampedDecodeEvent::LoopComplete)
            })
        })?;
        let decode_complete = cursor.take("the decode's complete", |event| {
            matches!(event, DecodeComplete)
        })?;
        stages[6] += decode_complete.duration_since(decode_start).as_secs_f64();

        stages[11] += cursor.span(
            "the segment pairing",
            |event| matches!(event, SegmentsStart),
            |event| matches!(event, SegmentsComplete),
        )?;
        stages[12] += cursor.span(
            "the silence map",
            |event| matches!(event, SilenceMapStart),
            |event| matches!(event, SilenceMapComplete),
        )?;
        cursor.take(
            "the window's complete",
            |event| matches!(event, WindowComplete { index: completed } if *completed == index),
        )?;
        windows += 1;
    }
    Ok((windows, stages))
}

/// Time the long-form composition's stages in the instrumented pass.
///
/// Mirrors the encoder's breakdown: ten instrumented warm-ups, five
/// repetitions, a `client.sync()` before the timestamp of every boundary so
/// each stage's device work is attributed to its own stage, each stage's
/// minimum and median with its share of the instrumented total, and the total
/// marked `instrumented: true`.
fn time_long_form_breakdown(runner: &mut LongFormRunner) -> Result<LongFormBreakdown, String> {
    let options = LongFormOptions::default();
    let margins = std::env::var_os(environment::COLCHEIA_LOGIT_MARGINS).map(PathBuf::from);
    let client = &runner.client;
    for _ in 0..WARMUPS {
        let observer = std::cell::RefCell::new(|_: LongFormTimingEvent| {});
        let LongFormSetup { parts, decode } = long_form_setup(
            &mut runner.detector,
            &runner.encoder,
            &runner.decoder,
            &runner.frontend,
            &runner.record,
            margins.clone(),
            &observer,
        )
        .map_err(|error| error.to_string())?;
        let device = runner.frontend.mel_filters.device();
        let _ = transcribe_long_form_windows_observed(
            parts,
            &decode,
            &device,
            &runner.samples,
            options.clone(),
            &observer,
        )
        .map_err(|error| error.to_string())?;
        sync(client)?;
    }

    let mut total_samples = Vec::with_capacity(REPETITIONS);
    let mut stage_samples = Vec::with_capacity(REPETITIONS);
    let mut window_count = None;
    for _ in 0..REPETITIONS {
        sync(client)?;
        let mut events = Vec::new();
        let mut sync_error = None;
        let observer = std::cell::RefCell::new(|event| {
            if let Err(error) = sync(client) {
                sync_error = Some(error);
            }
            events.push((Instant::now(), event));
        });
        let LongFormSetup { parts, decode } = long_form_setup(
            &mut runner.detector,
            &runner.encoder,
            &runner.decoder,
            &runner.frontend,
            &runner.record,
            margins.clone(),
            &observer,
        )
        .map_err(|error| error.to_string())?;
        let device = runner.frontend.mel_filters.device();
        let transcribed = transcribe_long_form_windows_observed(
            parts,
            &decode,
            &device,
            &runner.samples,
            options.clone(),
            &observer,
        )
        .map_err(|error| error.to_string())?;
        sync(client)?;
        if let Some(error) = sync_error {
            return Err(error);
        }
        let instrumented_total = events
            .first()
            .zip(events.last())
            .map(|(start, end)| end.0.duration_since(start.0).as_secs_f64())
            .ok_or_else(|| "timing observer emitted no events".to_owned())?;
        let (windows, stages) = long_form_stage_spans(&events)?;
        if windows != transcribed.len() {
            return Err(format!(
                "the timing observer reported {windows} windows, the composition returned {}",
                transcribed.len()
            ));
        }
        match window_count {
            None => window_count = Some(windows),
            Some(expected) if expected == windows => {}
            Some(expected) => {
                return Err(format!(
                    "a repetition reported {windows} windows where the first reported {expected}"
                ));
            }
        }
        total_samples.push(instrumented_total);
        stage_samples.push(stages);
    }
    let stages = summarize_columns(&stage_samples)?;
    if stages.len() != LONG_FORM_STAGES.len() {
        return Err("the timing observer emitted an unexpected stage count".to_owned());
    }
    Ok(LongFormBreakdown {
        instrumented: true,
        windows: window_count.unwrap_or(0),
        instrumented_total: Statistic::from_values(total_samples),
        stages,
    })
}

/// The stdin-driven long-form line the guarded runner interleaves with the
/// baseline.
fn long_form_serve(_config: &LongFormConfig) -> Result<(), String> {
    use std::io;

    let (mut runner, ready) = LongFormRunner::load()?;
    let mut commands = io::stdin().lock();
    let mut out = io::stdout();
    long_form_serve_loop(&ready.json(), &mut runner, &mut commands, &mut out)
}

/// The file's sha256, read whole.
fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|error| format!("read {}: {error}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

/// The hipconfig probe's version-query argument.
const VERSION_QUERY: &str = "--version";

/// The HIP runtime the engine loads, read from the toolkit its loader path
/// points into — the first `LD_LIBRARY_PATH` entry whose toolkit carries
/// `bin/hipconfig`, the same read the runner makes inside the same container.
fn engine_userspace() -> Result<String, String> {
    let loader = env::var_os(environment::LIBRARY_PATH)
        .ok_or("set LD_LIBRARY_PATH to the engine's ROCm userspace library directory")?;
    let loader = loader.to_string_lossy();
    let hipconfig = loader
        .split(':')
        .filter(|entry| !entry.is_empty())
        .find_map(|entry| {
            let candidate = Path::new(entry).parent()?.join("bin").join("hipconfig");
            candidate.is_file().then_some(candidate)
        })
        .ok_or_else(|| {
            format!("no toolkit hipconfig is reachable through LD_LIBRARY_PATH {loader}")
        })?;
    let output = std::process::Command::new(&hipconfig)
        .arg(VERSION_QUERY)
        .output()
        .map_err(|error| format!("run {}: {error}", hipconfig.display()))?;
    if !output.status.success() {
        return Err(format!(
            "{} --version exited with {}",
            hipconfig.display(),
            output.status
        ));
    }
    let reported = String::from_utf8_lossy(&output.stdout);
    let reported = reported.trim();
    if reported.is_empty() {
        return Err(format!("{} --version printed nothing", hipconfig.display()));
    }
    Ok(reported.split('-').next().unwrap_or(reported).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_statistics_report_minimum_and_middle_sample() {
        let stats = Statistic::from_values(vec![5.0, 1.0, 3.0, 2.0, 4.0]);
        assert_eq!(stats.min, 1.0);
        assert_eq!(stats.median, 3.0);
    }

    #[test]
    fn even_sample_median_averages_the_two_middle_values() {
        let stats = Statistic::from_values(vec![4.0, 1.0, 3.0, 2.0]);
        assert_eq!(stats.median, 2.5);
    }

    #[test]
    fn stage_summary_uses_all_timed_repetitions() {
        let columns = summarize_columns(&[vec![1.0, 10.0], vec![3.0, 30.0], vec![2.0, 20.0]])
            .expect("consistent sample width");
        assert_eq!(columns[0].median, 2.0);
        assert_eq!(columns[1].median, 20.0);
    }

    #[test]
    fn breakdown_records_the_instrumented_full_forward_separately() {
        let stage_stat = Statistic::from_values(vec![0.1]);
        let breakdown = Breakdown {
            instrumented: true,
            instrumented_total: Statistic::from_values(vec![1.2, 1.0, 1.1]),
            stages: vec![
                stage_stat,
                Statistic::from_values(vec![0.2]),
                Statistic::from_values(vec![0.3]),
            ],
            blocks: vec![Statistic::from_values(vec![0.4])],
            one_block: vec![
                Statistic::from_values(vec![0.2]),
                Statistic::from_values(vec![0.3]),
            ],
            observed_block: 0,
        };

        let json: serde_json::Value =
            serde_json::from_str(&breakdown.json()).expect("breakdown serializes as JSON");
        let full_forward = &json["instrumented_total"];
        assert_eq!(full_forward["min"], 1.0);
        assert_eq!(full_forward["median"], 1.1);
        assert_eq!(json["stages"]["stem"]["median"], 0.1);
    }

    #[test]
    fn summary_names_the_build_attention_path_and_decline_count() {
        let summary = Summary {
            run_id: "run-test".to_owned(),
            device: "test-device".to_owned(),
            candidate_build: "Burn autotune-off".to_owned(),
            attention_path: ATTENTION_PATH,
            decline_count: 3,
            layernorm_path: LAYERNORM_PATH,
            layernorm_decline_count: 2,
            timings: vec![BatchResult {
                batch: 1,
                timings: vec![1.0, 2.0, 3.0, 4.0, 5.0],
                breakdown: Breakdown {
                    instrumented: true,
                    instrumented_total: Statistic::from_values(vec![1.0]),
                    stages: vec![
                        Statistic::from_values(vec![0.1]),
                        Statistic::from_values(vec![0.2]),
                        Statistic::from_values(vec![0.3]),
                    ],
                    blocks: vec![Statistic::from_values(vec![0.4])],
                    one_block: vec![
                        Statistic::from_values(vec![0.2]),
                        Statistic::from_values(vec![0.3]),
                    ],
                    observed_block: 0,
                },
            }],
        };
        let json: serde_json::Value =
            serde_json::from_str(&summary.json()).expect("summary serializes as JSON");
        assert_eq!(json["candidate_build"], "Burn autotune-off");
        assert_eq!(json["attention_path"], "direct-launch");
        assert_eq!(json["decline_count"], 3);
        assert_eq!(json["layernorm_path"], "fused-layernorm");
        assert_eq!(json["layernorm_decline_count"], 2);
    }

    #[test]
    fn decode_sample_carries_the_repetitions_decline_counts() {
        let sample = DecodeSample {
            encoder_seconds: 0.5,
            decoder_seconds: 1.5,
            generated: 4,
            token_ids: vec![5, 6, 7, 8],
            transcript: "transcript".to_owned(),
            stop: "eos",
            decline_count: 2,
            layernorm_decline_count: 1,
            num_beams: None,
        };
        let json: serde_json::Value =
            serde_json::from_str(&sample.json()).expect("decode sample serializes as JSON");
        assert_eq!(json["decline_count"], 2);
        assert_eq!(json["layernorm_decline_count"], 1);
        assert_eq!(json["generated"], 4);
        assert_eq!(json["token_ids"], serde_json::json!([5, 6, 7, 8]));
        assert!(json.get("num_beams").is_none());
        let serialized = format!("{}\n", sample.json());
        assert_eq!(
            serialized.as_bytes(),
            include_bytes!("../../scripts/tests/candidate_decode_sample.json")
        );
    }

    #[test]
    fn decode_config_parses_the_beam_width_and_refuses_zero() {
        let parse = |extra: &[&str]| {
            let argv: Vec<String> = [
                "whisper-rtf",
                "decode",
                "--model",
                "model",
                "--clips",
                "clips",
            ]
            .into_iter()
            .chain(extra.iter().copied())
            .map(str::to_owned)
            .collect();
            match Cli::try_parse_from(argv).expect("decode mode parses").mode {
                TimingMode::Decode(config) => config,
                other => panic!("expected the decode mode, got {other:?}"),
            }
        };

        let greedy = parse(&[]);
        assert_eq!(greedy.beams, None);

        for width in [1, 2, 5] {
            let config = parse(&["--beams", &width.to_string()]);
            assert_eq!(config.beams, Some(width));
        }

        assert!(
            Cli::try_parse_from(["whisper-rtf", "decode", "--model", "model", "--beams"]).is_err()
        );
        assert!(
            Cli::try_parse_from(["whisper-rtf", "decode", "--model", "model", "--beams", "0"])
                .is_err()
        );
        assert!(
            Cli::try_parse_from(["whisper-rtf", "decode", "--model", "model", "--beams", "x"])
                .is_err()
        );
    }

    #[test]
    fn diagnostic_serializes_the_leading_candidates_and_gap() {
        let diagnostic = DecodeDiagnostic {
            token_ids: vec![10, 11],
            leading: vec![DiagnosticStep {
                index: 0,
                candidates: vec![(12, 3.5), (13, 2.0)],
                top_two_gap: Some(1.5),
            }],
        };
        let json: serde_json::Value =
            serde_json::from_str(&diagnostic.json()).expect("diagnostic serializes as JSON");
        assert_eq!(json["event"], "diagnostic");
        assert_eq!(json["token_ids"], serde_json::json!([10, 11]));
        assert_eq!(json["leading"][0]["index"], 0);
        assert_eq!(json["leading"][0]["leading"][0]["token_id"], 12);
        assert_eq!(json["leading"][0]["top_two_gap"], 1.5);
        let serialized = format!("{}\n", diagnostic.json());
        assert_eq!(
            serialized.as_bytes(),
            include_bytes!("../../scripts/tests/candidate_diagnostic.json")
        );
        // A step whose gap is not a finite number is refused before
        // serialization — the serializer would write a null for it — and
        // the result is the error event, never a line carrying a null.
        let broken = DecodeDiagnostic {
            token_ids: vec![10, 11],
            leading: vec![DiagnosticStep {
                index: 0,
                candidates: vec![(12, 3.5), (13, 2.0)],
                top_two_gap: Some(f32::NAN),
            }],
        };
        assert_eq!(
            broken.json(),
            "{\"event\":\"error\",\"message\":\"diagnostic serialization failed\"}"
        );
    }

    #[test]
    fn ready_line_matches_the_committed_sample() {
        let serialized = format!("{}\n", ready_line("hip"));
        assert_eq!(
            serialized.as_bytes(),
            include_bytes!("../../scripts/tests/candidate_ready.json")
        );
    }

    #[test]
    fn encoder_sample_matches_the_committed_sample() {
        let sample = EncoderSample {
            batch: 1,
            elapsed_seconds: 0.19064441,
            decline_count: 0,
            layernorm_decline_count: 0,
        };
        let serialized = format!("{}\n", sample.json());
        assert_eq!(
            serialized.as_bytes(),
            include_bytes!("../../scripts/tests/candidate_encoder_sample.json")
        );
    }

    /// The batch-1 breakdown of the encoder line's archived run: the
    /// per-segment repetitions ride verbatim; the min and median recompute
    /// in `Statistic::from_values`, as the writer prints them.
    fn archived_batch1_breakdown() -> Breakdown {
        Breakdown {
            instrumented: true,
            observed_block: 0,
            instrumented_total: Statistic::from_values(vec![
                0.199562886,
                0.200423723,
                0.200651023,
                0.208761921,
                0.212959142,
            ]),
            stages: vec![
                Statistic::from_values(vec![
                    0.010428098,
                    0.011020146,
                    0.011312298,
                    0.012204925,
                    0.013867918,
                ]),
                Statistic::from_values(vec![
                    0.188210262,
                    0.188777103,
                    0.189896228,
                    0.196175114,
                    0.198730232,
                ]),
                Statistic::from_values(vec![
                    0.000304856,
                    0.000322279,
                    0.000323672,
                    0.000346735,
                    0.000350833,
                ]),
            ],
            blocks: vec![
                Statistic::from_values(vec![
                    0.005670786,
                    0.005769884,
                    0.005837041,
                    0.00584204,
                    0.005869222,
                    0.005890141,
                    0.005909017,
                    0.005927612,
                    0.005935747,
                    0.005939725,
                    0.005940817,
                    0.00595295,
                    0.00595302,
                    0.005988968,
                    0.005997615,
                    0.006016169,
                    0.006030086,
                    0.006040275,
                    0.00610629,
                    0.006109696,
                    0.006140565,
                    0.006141196,
                    0.006148049,
                    0.00632346,
                    0.006325704,
                    0.006358146,
                    0.006370569,
                    0.006414461,
                    0.006642504,
                    0.006653154,
                    0.006713497,
                    0.007205026,
                ]),
                Statistic::from_values(vec![
                    0.00581538,
                    0.005819047,
                    0.005846199,
                    0.005865304,
                    0.00587403,
                    0.005913004,
                    0.005924807,
                    0.005935798,
                    0.005944634,
                    0.005946157,
                    0.005951838,
                    0.005952169,
                    0.005953431,
                    0.005977456,
                    0.005977706,
                    0.005981484,
                    0.005983467,
                    0.005994098,
                    0.005994689,
                    0.005999578,
                    0.006043742,
                    0.006048541,
                    0.006110488,
                    0.006114034,
                    0.006166674,
                    0.006182663,
                    0.006210707,
                    0.00675194,
                    0.006810861,
                    0.007411477,
                    0.007648173,
                    0.008563594,
                ]),
                Statistic::from_values(vec![
                    0.005744245,
                    0.005754655,
                    0.005784091,
                    0.005785644,
                    0.005796014,
                    0.005837441,
                    0.005839275,
                    0.005839996,
                    0.005850716,
                    0.005866386,
                    0.005871917,
                    0.005873961,
                    0.005874402,
                    0.00588439,
                    0.005891243,
                    0.005899539,
                    0.005916591,
                    0.005927042,
                    0.005943112,
                    0.005946107,
                    0.005953701,
                    0.005953851,
                    0.005967698,
                    0.005973579,
                    0.006002293,
                    0.006007213,
                    0.006009927,
                    0.006022171,
                    0.006036618,
                    0.006087154,
                    0.006361462,
                    0.006383534,
                ]),
                Statistic::from_values(vec![
                    0.00575717,
                    0.005786355,
                    0.005795383,
                    0.005811733,
                    0.005820049,
                    0.005823876,
                    0.005826711,
                    0.005830859,
                    0.00583639,
                    0.005848001,
                    0.005848011,
                    0.005865455,
                    0.005866216,
                    0.005871025,
                    0.005871035,
                    0.005874953,
                    0.005875553,
                    0.005881926,
                    0.005893978,
                    0.005899689,
                    0.00589999,
                    0.005902435,
                    0.005905189,
                    0.005907845,
                    0.005913576,
                    0.005931981,
                    0.005935427,
                    0.00594227,
                    0.005962638,
                    0.005969641,
                    0.006009818,
                    0.006030867,
                ]),
                Statistic::from_values(vec![
                    0.005689743,
                    0.005737854,
                    0.005750557,
                    0.005771356,
                    0.00578338,
                    0.005792436,
                    0.005800973,
                    0.005817123,
                    0.005846469,
                    0.00585233,
                    0.00585762,
                    0.005867138,
                    0.005877397,
                    0.005885212,
                    0.005887486,
                    0.005888418,
                    0.005893858,
                    0.005897946,
                    0.005909818,
                    0.005923394,
                    0.005944454,
                    0.005958621,
                    0.005967348,
                    0.005980282,
                    0.005981073,
                    0.005984199,
                    0.00600569,
                    0.006012111,
                    0.00602722,
                    0.006042429,
                    0.006045565,
                    0.006083807,
                ]),
            ],
            one_block: vec![
                Statistic::from_values(vec![
                    0.003925128,
                    0.004086373,
                    0.004109857,
                    0.004272273,
                    0.004395517,
                ]),
                Statistic::from_values(vec![
                    0.001843975,
                    0.001864483,
                    0.001875454,
                    0.001929356,
                    0.002130246,
                ]),
            ],
        }
    }

    #[test]
    fn breakdown_reply_matches_the_committed_sample() {
        let reply = BreakdownReply {
            batch: 1,
            breakdown: archived_batch1_breakdown(),
        };
        let serialized = format!("{}\n", reply.json());
        assert_eq!(
            serialized.as_bytes(),
            include_bytes!("../../scripts/tests/candidate_breakdown_reply.json")
        );
    }

    // --- Long-form line ---------------------------------------------------

    /// A `.npy` v1 file with a `(1, N)` little-endian f32 array, as the
    /// fixture's waveform is written.
    fn waveform_npy(values: &[f32]) -> Vec<u8> {
        let mut header = format!(
            "{{'descr': '<f4', 'fortran_order': False, 'shape': (1, {}), }}",
            values.len()
        );
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"\x93NUMPY");
        bytes.push(1);
        bytes.push(0);
        bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn waveform_npy_reads_its_shape_values_and_data_bytes() {
        let directory = std::env::temp_dir().join(format!(
            "whisper-rtf-waveform-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test").len()
        ));
        fs::create_dir_all(&directory).expect("the scratch directory is created");
        let path = directory.join("waveform.npy");
        let values = [0.0_f32, 0.5, -1.25];
        let bytes = waveform_npy(&values);
        fs::write(&path, &bytes).expect("the waveform is written");
        let npy = Npy::load_typed(&path, "'<f4'", 4).expect("the waveform reads");
        assert_eq!(npy.expect_waveform_shape().expect("one row"), 3);
        assert_eq!(npy.f32_values().expect("f32 values"), values);
        assert_eq!(npy.bytes.len(), 12);
        fs::remove_dir_all(&directory).expect("the scratch directory is removed");
    }

    #[test]
    fn long_form_ready_names_the_userspace_hashes_and_every_option() {
        let ready = LongFormReady {
            device: "hip".to_owned(),
            userspace: "7.13.99004".to_owned(),
            detector_weights_sha256:
                "9f0c7a2d4b8e1f6a3c5d9e2b7a4f8c1d6e3b9a2f5c8d1e4b7a0f3c6d9e2b5a8f".to_owned(),
            waveform_sha256: "1a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f809"
                .to_owned(),
            options: LongFormOptions::default(),
        };
        let json: serde_json::Value =
            serde_json::from_str(&ready.json()).expect("the ready record is JSON");
        assert_eq!(json["event"], "ready");
        assert_eq!(json["device"], "hip");
        assert_eq!(json["userspace"], "7.13.99004");
        assert_eq!(
            json["detector_weights_sha256"],
            "9f0c7a2d4b8e1f6a3c5d9e2b7a4f8c1d6e3b9a2f5c8d1e4b7a0f3c6d9e2b5a8f"
        );
        assert_eq!(
            json["waveform_sha256"],
            "1a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f809"
        );
        assert_eq!(
            json["options"]["max_window_seconds"],
            serde_json::json!(30.0)
        );
        assert_eq!(json["options"]["decode_length"], serde_json::Value::Null);
        assert_eq!(
            json["options"]["boundary"]["threshold"],
            serde_json::json!(0.5)
        );
        assert_eq!(
            json["options"]["boundary"]["neg_threshold"],
            serde_json::Value::Null
        );
        assert_eq!(
            json["options"]["boundary"]["min_speech_duration_ms"],
            serde_json::json!(0)
        );
        assert_eq!(
            json["options"]["boundary"]["max_speech_duration_s"],
            serde_json::json!(30.0)
        );
        assert_eq!(
            json["options"]["boundary"]["min_silence_duration_ms"],
            serde_json::json!(2000)
        );
        assert_eq!(
            json["options"]["boundary"]["speech_pad_ms"],
            serde_json::json!(400)
        );
        let serialized = format!("{}\n", ready.json());
        assert_eq!(
            serialized.as_bytes(),
            include_bytes!("../../scripts/tests/candidate_long_form_ready.json")
        );
    }

    fn long_form_window(ids: Vec<u32>, segments: Vec<TranscribedSegment>) -> TranscribedWindow {
        TranscribedWindow {
            index: 0,
            chunks: Vec::new(),
            audio_samples: 0,
            ids,
            window_segments: segments.clone(),
            segments,
        }
    }

    #[test]
    fn long_form_sample_counts_windows_ids_and_stops() {
        let windows = vec![
            long_form_window(
                vec![1, 2, 50_257],
                vec![TranscribedSegment {
                    start: 0.0,
                    end: 1.0,
                    text: "a".to_owned(),
                }],
            ),
            long_form_window(vec![0; 445], Vec::new()),
            long_form_window(
                vec![7],
                vec![TranscribedSegment {
                    start: 1.0,
                    end: 1.5,
                    text: "b".to_owned(),
                }],
            ),
        ];
        let sample = LongFormSample::from_windows(0.5, &windows, 50_257, 3, 448);
        assert_eq!(sample.windows, 3);
        assert_eq!(sample.generated, 449);
        assert_eq!(sample.stops, vec!["eos", "max_length", "other"]);
        assert_eq!(sample.segments.len(), 2);
        let json: serde_json::Value =
            serde_json::from_str(&sample.json()).expect("the sample is JSON");
        assert_eq!(json["event"], "sample");
        assert_eq!(json["elapsed_seconds"], serde_json::json!(0.5));
        assert_eq!(json["windows"], serde_json::json!(3));
        assert_eq!(json["generated"], serde_json::json!(449));
        assert_eq!(
            json["stop"],
            serde_json::json!(["eos", "max_length", "other"])
        );
        assert_eq!(json["segments"][0]["text"], "a");
        assert_eq!(json["segments"][1]["start"], serde_json::json!(1.0));
    }

    #[test]
    fn long_form_sample_pins_its_committed_wire_line() {
        let sample = LongFormSample {
            elapsed_seconds: 0.75,
            windows: 2,
            generated: 6,
            stops: vec!["eos", "eos"],
            segments: vec![
                TranscribedSegment {
                    start: 0.0,
                    end: 1.25,
                    text: "Hello world".to_owned(),
                },
                TranscribedSegment {
                    start: 1.25,
                    end: 2.5,
                    text: " 't".to_owned(),
                },
            ],
        };
        let serialized = format!("{}\n", sample.json());
        assert_eq!(
            serialized.as_bytes(),
            include_bytes!("../../scripts/tests/candidate_long_form_sample.json")
        );
    }

    /// The long-form breakdown's wire line: a breakdown whose stage values all
    /// differ, so a field read from the wrong stage fails. It is a wire
    /// sample, not a measurement: the instrumented total carries five
    /// repetitions, and each stage's five coincide on its one value.
    fn committed_breakdown() -> LongFormBreakdown {
        let medians = [
            0.004, 0.512, 0.001, 0.002, 0.061, 0.398, 0.702, 0.001, 0.214, 0.403, 0.286, 0.002,
            0.001,
        ];
        LongFormBreakdown {
            instrumented: true,
            windows: 1,
            instrumented_total: Statistic::from_values(vec![1.7, 1.704, 1.709, 1.712, 1.716]),
            stages: medians
                .iter()
                .map(|median| Statistic::from_values(vec![*median; 5]))
                .collect(),
        }
    }

    #[test]
    fn long_form_breakdown_pins_its_committed_wire_line() {
        let breakdown = committed_breakdown();
        let serialized = format!("{}\n", breakdown.json());
        assert_eq!(
            serialized,
            std::str::from_utf8(include_bytes!(
                "../../scripts/tests/candidate_long_form_breakdown_sample.json"
            ))
            .expect("the committed sample is UTF-8")
        );
    }

    #[test]
    fn long_form_sample_refuses_a_non_finite_segment_time() {
        let sample = LongFormSample {
            elapsed_seconds: 0.5,
            windows: 1,
            generated: 1,
            stops: vec!["other"],
            segments: vec![TranscribedSegment {
                start: f64::NAN,
                end: 1.0,
                text: "x".to_owned(),
            }],
        };
        assert_eq!(
            sample.json(),
            "{\"event\":\"error\",\"message\":\"sample serialization failed\"}"
        );
    }

    struct StandInComposition {
        calls: usize,
        sample: LongFormSample,
    }

    impl LongFormComposition for StandInComposition {
        fn measure(&mut self) -> Result<LongFormSample, String> {
            self.calls += 1;
            Ok(self.sample.clone())
        }

        fn breakdown(&mut self) -> Result<LongFormBreakdown, String> {
            Ok(stand_in_breakdown())
        }
    }

    fn stand_in_composition() -> StandInComposition {
        StandInComposition {
            calls: 0,
            sample: LongFormSample {
                elapsed_seconds: 0.5,
                windows: 1,
                generated: 2,
                stops: vec!["eos"],
                segments: vec![TranscribedSegment {
                    start: 0.0,
                    end: 1.0,
                    text: "a".to_owned(),
                }],
            },
        }
    }

    /// A stand-in breakdown with distinct stage values, so a field read from
    /// the wrong stage cannot pass: stage `n`'s median is `0.5 + n`.
    fn stand_in_breakdown() -> LongFormBreakdown {
        let stages = LONG_FORM_STAGES
            .iter()
            .enumerate()
            .map(|(position, _)| Statistic::from_values(vec![0.5 + position as f64]))
            .collect();
        LongFormBreakdown {
            instrumented: true,
            windows: 1,
            instrumented_total: Statistic::from_values(vec![4.0]),
            stages,
        }
    }

    #[test]
    fn long_form_serve_loop_answers_warmup_measure_and_stop() {
        let mut composition = stand_in_composition();
        let mut commands = std::io::Cursor::new(
            "{\"operation\":\"warmup\"}\n{\"operation\":\"measure\"}\n{\"operation\":\"stop\"}\n",
        );
        let mut out = Vec::new();
        long_form_serve_loop(
            "{\"event\":\"ready\"}",
            &mut composition,
            &mut commands,
            &mut out,
        )
        .expect("the loop runs");
        let text = String::from_utf8(out).expect("the loop writes UTF-8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "{\"event\":\"ready\"}", "the ready line first");
        assert_eq!(lines[1], "{\"event\":\"warmed\",\"calls\":10}");
        assert_eq!(lines[2], composition.sample.json());
        assert_eq!(lines[3], "{\"event\":\"stopped\"}");
        assert_eq!(composition.calls, 11, "ten warm-ups and one measure");
    }

    #[test]
    fn long_form_serve_loop_refuses_an_unknown_operation() {
        let mut composition = stand_in_composition();
        let mut commands = std::io::Cursor::new("{\"operation\":\"diagnostic\"}\n");
        let mut out = Vec::new();
        let error = long_form_serve_loop(
            "{\"event\":\"ready\"}",
            &mut composition,
            &mut commands,
            &mut out,
        )
        .expect_err("an unknown operation is refused");
        assert!(error.contains("unsupported operation diagnostic"));
        assert_eq!(composition.calls, 0);
    }

    #[test]
    fn long_form_serve_loop_answers_breakdown() {
        let mut composition = stand_in_composition();
        let mut commands =
            std::io::Cursor::new("{\"operation\":\"breakdown\"}\n{\"operation\":\"stop\"}\n");
        let mut out = Vec::new();
        long_form_serve_loop(
            "{\"event\":\"ready\"}",
            &mut composition,
            &mut commands,
            &mut out,
        )
        .expect("the loop runs");
        let text = String::from_utf8(out).expect("the loop writes UTF-8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "{\"event\":\"ready\"}");
        assert_eq!(lines[1], stand_in_breakdown().json());
        assert_eq!(lines[2], "{\"event\":\"stopped\"}");
        assert_eq!(composition.calls, 0, "a breakdown is not a measure");
    }

    #[test]
    fn long_form_breakdown_reports_each_stage_with_min_median_and_share() {
        let breakdown = stand_in_breakdown();
        let json: serde_json::Value =
            serde_json::from_str(&breakdown.json()).expect("the breakdown is JSON");
        assert_eq!(json["event"], "breakdown");
        assert_eq!(json["data"]["instrumented"], serde_json::json!(true));
        assert_eq!(json["data"]["windows"], serde_json::json!(1));
        assert_eq!(
            json["data"]["instrumented_total"]["min"].as_f64(),
            Some(4.0)
        );
        assert_eq!(
            json["data"]["instrumented_total"]["median"].as_f64(),
            Some(4.0)
        );
        for (position, name) in LONG_FORM_STAGES.iter().enumerate() {
            let stage = &json["data"]["stages"][*name];
            let median = 0.5 + position as f64;
            assert_eq!(stage["min"].as_f64(), Some(median), "{name}'s minimum");
            assert_eq!(stage["median"].as_f64(), Some(median), "{name}'s median");
            assert_eq!(
                stage["share"].as_f64(),
                Some(median / 4.0),
                "{name}'s share"
            );
        }
    }

    /// One boundary sequence with known spans: a one-window composition whose
    /// decode emits two steps. The order is the composition's own description,
    /// so a boundary its entry points stop emitting fails this test too; the
    /// instants are the test's own, one gap per boundary.
    fn long_form_event_script() -> Vec<(Instant, LongFormTimingEvent)> {
        /// The time this test gives `event`, from the boundary before it.
        fn gap(event: &LongFormTimingEvent) -> u64 {
            use TimestampedDecodeEvent::{
                CacheReady, CacheStart, LoopComplete, LoopStart, PrefixComplete, PrefixStart,
                StepDeviceComplete, StepDeviceStart, StepHostComplete, StepHostStart,
            };
            match *event {
                LongFormTimingEvent::WindowStart { .. } => 0,
                LongFormTimingEvent::WindowAudioStart => 1,
                LongFormTimingEvent::WindowAudioComplete => 9,
                LongFormTimingEvent::FrontendStart => 0,
                LongFormTimingEvent::FrontendComplete => 20,
                LongFormTimingEvent::EncoderStart => 0,
                LongFormTimingEvent::EncoderComplete => 100,
                LongFormTimingEvent::DecodeStart => 0,
                LongFormTimingEvent::Decode(CacheStart) => 2,
                LongFormTimingEvent::Decode(CacheReady) => 2,
                LongFormTimingEvent::Decode(LoopStart) => 0,
                LongFormTimingEvent::Decode(StepDeviceStart { step: 0 }) => 1,
                LongFormTimingEvent::Decode(PrefixStart) => 0,
                LongFormTimingEvent::Decode(PrefixComplete) => 15,
                LongFormTimingEvent::Decode(StepDeviceComplete { step: 0 }) => 25,
                LongFormTimingEvent::Decode(StepHostStart { step: 0 }) => 2,
                LongFormTimingEvent::Decode(StepHostComplete { step: 0 }) => 3,
                LongFormTimingEvent::Decode(StepDeviceStart { step: 1 }) => 0,
                LongFormTimingEvent::Decode(StepDeviceComplete { step: 1 }) => 20,
                LongFormTimingEvent::Decode(StepHostStart { step: 1 }) => 1,
                LongFormTimingEvent::Decode(StepHostComplete { step: 1 }) => 2,
                LongFormTimingEvent::Decode(LoopComplete) => 0,
                LongFormTimingEvent::DecodeComplete => 2,
                LongFormTimingEvent::SegmentsStart => 0,
                LongFormTimingEvent::SegmentsComplete => 5,
                LongFormTimingEvent::SilenceMapStart => 0,
                LongFormTimingEvent::SilenceMapComplete => 5,
                LongFormTimingEvent::WindowComplete { .. } => 0,
                other => {
                    panic!("the description carries a boundary with no gap: {other:?}")
                }
            }
        }

        let base = Instant::now();
        let at = |millis: u64| base + std::time::Duration::from_millis(millis);
        let mut script = vec![
            (at(0), LongFormTimingEvent::CallSetupStart),
            (at(10), LongFormTimingEvent::CallSetupComplete),
            (at(10), LongFormTimingEvent::DetectorStart),
            (at(20), LongFormTimingEvent::DetectorComplete),
            (at(20), LongFormTimingEvent::WindowingStart),
            (at(30), LongFormTimingEvent::WindowingComplete),
        ];
        let mut millis = 30;
        for event in LongFormTimingEvent::window_boundaries(0, 2) {
            millis += gap(&event);
            script.push((at(millis), event));
        }
        script
    }

    #[test]
    fn long_form_breakdown_splits_the_composition_into_stage_spans() {
        let events = long_form_event_script();
        let (windows, stages) = long_form_stage_spans(&events).expect("the sequence parses");
        assert_eq!(windows, 1);
        let expected = [
            0.010, 0.010, 0.010, 0.009, 0.020, 0.100, 0.075, 0.002, 0.015, 0.045, 0.005, 0.005,
            0.005,
        ];
        assert_eq!(stages.len(), expected.len());
        for (stage, expected) in stages.iter().zip(expected) {
            assert!(
                (stage - expected).abs() < 1e-9,
                "expected {expected}, got {stage}"
            );
        }
    }

    #[test]
    fn long_form_stage_spans_refuse_a_dropped_boundary() {
        let mut events = long_form_event_script();
        let position = events
            .iter()
            .position(|(_, event)| *event == LongFormTimingEvent::FrontendComplete)
            .expect("the script carries the boundary");
        events.remove(position);
        let error = long_form_stage_spans(&events).expect_err("a dropped boundary is refused");
        assert!(error.contains("frontend"), "unexpected error: {error}");
    }

    /// The prefix prefill's seconds land in `decode_prefix` alone: the nested
    /// span is taken out of the first step's device span, and moving the
    /// prefill's start moves no other stage.
    #[test]
    fn long_form_stage_spans_count_the_nested_prefill_once() {
        let prefix_stage = LONG_FORM_STAGES
            .iter()
            .position(|name| *name == "decode_prefix")
            .expect("the stages name the prefix prefill");
        let device_stage = LONG_FORM_STAGES
            .iter()
            .position(|name| *name == "decode_step_device")
            .expect("the stages name the step's device span");

        let events = long_form_event_script();
        let (_, stages) = long_form_stage_spans(&events).expect("the composition's order parses");
        let at = |wanted: LongFormTimingEvent| {
            events
                .iter()
                .find(|(_, event)| *event == wanted)
                .map(|(at, _)| *at)
                .unwrap_or_else(|| panic!("the script carries {wanted:?}"))
        };
        let mut device_span = 0.0;
        for step in 0..2 {
            let start = at(LongFormTimingEvent::Decode(
                TimestampedDecodeEvent::StepDeviceStart { step },
            ));
            let complete = at(LongFormTimingEvent::Decode(
                TimestampedDecodeEvent::StepDeviceComplete { step },
            ));
            device_span += complete.duration_since(start).as_secs_f64();
        }
        assert!(
            (stages[prefix_stage] + stages[device_stage] - device_span).abs() < 1e-12,
            "the prefill and the step device spans sum to the two device spans: {} + {} against {device_span}",
            stages[prefix_stage],
            stages[device_stage],
        );

        // Collapse the prefill onto its complete boundary. The device spans
        // keep their instants, so every stage but the two measured above must
        // keep its value.
        let prefix_complete = at(LongFormTimingEvent::Decode(
            TimestampedDecodeEvent::PrefixComplete,
        ));
        let mut without_prefill = events.clone();
        for (instant, event) in &mut without_prefill {
            if *event == LongFormTimingEvent::Decode(TimestampedDecodeEvent::PrefixStart) {
                *instant = prefix_complete;
            }
        }
        let (_, collapsed) = long_form_stage_spans(&without_prefill)
            .expect("the composition's order parses with a zero-length prefill");
        for (position, (before, after)) in stages.iter().zip(&collapsed).enumerate() {
            if position == prefix_stage || position == device_stage {
                continue;
            }
            assert!(
                (*before - *after).abs() < 1e-12,
                "stage {} moved: {before} against {after}",
                LONG_FORM_STAGES[position],
            );
        }
        assert!(
            collapsed[prefix_stage].abs() < 1e-12,
            "a zero-length prefill spans nothing: {}",
            collapsed[prefix_stage],
        );
        assert!(
            (collapsed[device_stage] - (stages[prefix_stage] + stages[device_stage])).abs() < 1e-12,
            "the prefill's seconds return to the step's device span: {} against {}",
            collapsed[device_stage],
            stages[prefix_stage] + stages[device_stage],
        );
    }

    #[test]
    fn long_form_serve_mode_takes_no_arguments() {
        assert!(Cli::try_parse_from(["whisper-rtf", "long-form-serve"]).is_ok());
        let refused = Cli::try_parse_from(["whisper-rtf", "long-form-serve", "--model", "model"]);
        assert!(refused.is_err(), "extra arguments are refused");
    }

    #[test]
    fn slot_decode_sample_pins_its_committed_wire_line() {
        let sample = SlotDecodeSample {
            token_ids: vec![50_258, 50_259, 50_360, 50_365, 1_000],
            fresh: Statistic::from_values(vec![0.0005, 0.0006, 0.0004, 0.0007, 0.0005]),
            reset: Statistic::from_values(vec![0.0002, 0.0001, 0.0002, 0.0003, 0.0002]),
        };
        let serialized = format!("{}\n", sample.json());
        assert_eq!(
            serialized,
            std::str::from_utf8(include_bytes!(
                "../../scripts/tests/candidate_slot_decode.json"
            ))
            .expect("the committed sample is UTF-8")
        );
    }

    #[test]
    fn slot_cache_span_reads_one_cache_start_ready_pair() {
        let base = Instant::now();
        let markers = vec![
            (base, TimestampedDecodeEvent::CacheStart),
            (
                base + std::time::Duration::from_micros(250),
                TimestampedDecodeEvent::CacheReady,
            ),
        ];
        let span = slot_cache_span(&markers).expect("the pair parses");
        assert!((span - 0.00025).abs() < 1e-9);

        assert!(
            slot_cache_span(&markers[..1]).is_err(),
            "a lone marker is refused"
        );
        let wrong_order = vec![markers[1], markers[0]];
        assert!(
            slot_cache_span(&wrong_order).is_err(),
            "the pair must start with CacheStart"
        );
    }

    /// The userspace read addresses the toolkit the loader path points into;
    /// it needs the pinned image's ROCm install, so it runs only there.
    #[test]
    #[ignore = "reads the container's ROCm toolkit through LD_LIBRARY_PATH; run in the pinned build image"]
    fn engine_userspace_reads_the_loader_toolkits_hipconfig() {
        let version = engine_userspace().expect("the loader toolkit reports its version");
        assert!(
            version.chars().next().is_some_and(|c| c.is_ascii_digit()),
            "the reported version starts with a digit: {version}"
        );
        println!("engine userspace {version}");
    }
}
