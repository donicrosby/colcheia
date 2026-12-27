//! Names for the harness binaries' accepted surface.
//!
//! Every literal that names a thing the harness binaries spell — a flag, a
//! subcommand, a result key, a protocol operation, a fixture file or
//! directory, an environment variable — is defined exactly once in this
//! module and referenced everywhere else. The conformance suite's tests keep
//! their own literal copies as independent oracles of the emitted documents.

use std::path::PathBuf;

use colcheia_executor::test_support;

/// Subcommand names the harness binaries dispatch on.
pub mod subcommands {
    pub const GOLDEN: &str = "golden";
    pub const FRONTEND: &str = "frontend";
    pub const PROPERTY: &str = "property";
    pub const LOADER: &str = "loader";
    pub const DECODER_GOLDEN: &str = "decoder-golden";
    pub const DECODER_GOLDEN_INCREMENTAL: &str = "decoder-golden-incremental";
    pub const DECODER_CACHE_IDENTITY: &str = "decoder-cache-identity";
    pub const DECODER_GREEDY: &str = "decoder-greedy";
    pub const DECODER_BEAM: &str = "decoder-beam";
    pub const DECODER_BATCH_INVARIANCE: &str = "decoder-batch-invariance";
    pub const DECODER_TIMESTAMPED: &str = "decoder-timestamped";
    pub const FRONTEND_SHORT: &str = "frontend-short";
    pub const LONG_FORM: &str = "long-form";
    pub const DETECTOR: &str = "detector";
    pub const RUN: &str = "run";
    pub const SERVE: &str = "serve";
    pub const DECODE: &str = "decode";
    pub const DECODE_SERVE: &str = "decode-serve";
    pub const LONG_FORM_SERVE: &str = "long-form-serve";
}

/// Operations the serve protocol dispatches on.
pub mod operations {
    pub const MEASURE: &str = "measure";
    pub const WARMUP: &str = "warmup";
    pub const BREAKDOWN: &str = "breakdown";
    pub const STOP: &str = "stop";
}

/// Environment variables the harness binaries read.
pub mod environment {
    /// The variable carrying the model input: a remote reference
    /// (`org/name`) or a local directory — the serving binary's variable,
    /// which the binaries' `--model` flag also mirrors.
    pub const MODEL: &str = "MODEL";
    /// The variable carrying the engine type: required with a local model
    /// directory, which carries no statement of which engine reads it.
    pub const ENGINE: &str = "ENGINE";
    /// The variable carrying the optional revision pin: a full commit sha
    /// or a tag name, taken exactly as given; a remote reference only.
    pub const REVISION: &str = "REVISION";
    /// Golden fixture root for the conformance binary.
    pub const COLCHEIA_GOLDEN_ROOT: &str = "COLCHEIA_GOLDEN_ROOT";
    /// Golden directory for the conformance binary.
    pub const COLCHEIA_GOLDEN_DIR: &str = "COLCHEIA_GOLDEN_DIR";
    /// Result directory override for the conformance binary.
    pub const COLCHEIA_RESULTS_DIR: &str = "COLCHEIA_RESULTS_DIR";
    /// Waveform selection for the conformance binary.
    pub const COLCHEIA_WAVEFORM: &str = "COLCHEIA_WAVEFORM";
    /// Logit-margin capture file for the decode diagnostics.
    pub const COLCHEIA_LOGIT_MARGINS: &str = "COLCHEIA_LOGIT_MARGINS";
    /// Result directory override for the timing binary.
    pub const RTF_RESULTS_DIR: &str = "WHISPER_RTF_RESULTS_DIR";
    /// Input selection for the golden-timing mode.
    pub const GOLDEN_INPUT: &str = "WHISPER_GOLDEN_INPUT";
    /// Waveform selection for the long-form mode.
    pub const LONG_FORM_WAVEFORM: &str = "WHISPER_LONG_FORM_WAVEFORM";
    /// Baseline weights for the detector's baseline arm.
    pub const VOICE_ACTIVITY_BASELINE_WEIGHTS: &str = "VOICE_ACTIVITY_BASELINE_WEIGHTS";
    /// Golden directory for the detector's voice-activity stage.
    pub const VOICE_ACTIVITY_GOLDEN_DIR: &str = "VOICE_ACTIVITY_GOLDEN_DIR";
    /// Release weights for the detector's voice-activity stage.
    pub const VOICE_ACTIVITY_RELEASE_WEIGHTS: &str = "VOICE_ACTIVITY_RELEASE_WEIGHTS";
    /// Shared-library search path for the userspace probe.
    pub const LIBRARY_PATH: &str = "LD_LIBRARY_PATH";
}

/// Fixture files and directories the harness binaries spell.
pub mod fixtures {
    /// The checkpoint's weight file.
    pub const CHECKPOINT_WEIGHTS: &str = "model.safetensors";
    /// The checkpoint's configuration file.
    pub const CHECKPOINT_CONFIG: &str = "config.json";
    /// The golden tree's provenance record.
    pub const PROVENANCE: &str = "PROVENANCE.json";
    /// The committed frontend mel input.
    pub const MEL_INPUT: &str = "mel_input_f16.npy";
    /// The frontend's committed fp64 reference log-mel features.
    pub const FRONTEND_LOGMEL_FP64: &str = "frontend_logmel_fp64.npy";
    /// The frontend's committed fp32 baseline log-mel features.
    pub const FRONTEND_LOGMEL_FP32: &str = "frontend_logmel_fp32.npy";
    /// The decoder layer-dump vocabulary's fp32 logits.
    pub const DECODER_LOGITS_FP32: &str = "decoder_logits_fp32.npy";
    /// The decoder layer-dump vocabulary's f16 logits.
    pub const DECODER_LOGITS_F16: &str = "decoder_logits_f16.npy";
    /// The greedy decode's token ids in the decoder layer dump.
    pub const TOKENS: &str = "tokens.npy";
    /// The greedy decode's committed reference token ids.
    pub const DECODER_GREEDY_FP32: &str = "decoder_greedy_fp32.npy";
    /// The decode's committed reference transcript.
    pub const TRANSCRIPT: &str = "transcript.txt";
    /// The committed single-channel f32 waveform.
    pub const WAVEFORM_F32: &str = "waveform_f32.npy";
    /// The beam search's candidate file.
    pub const CANDIDATE: &str = "candidate.npy";
    /// The golden tree's root directory.
    pub const GOLDEN_DIR: &str = "golden";
    /// A timing run's JSON record.
    pub const SUMMARY: &str = "summary.json";
    /// A timing run's rendered record.
    pub const SUMMARY_MARKDOWN: &str = "summary.md";
    /// The device label recorded for goldens produced on the device under test
    /// when the local run is CPU-only.
    pub const GOLDEN_DEVICE: &str = "rocm:0";
}

/// Keys of the result documents the harness binaries emit.
pub mod result_keys {
    pub const APPLIED: &str = "applied";
    pub const ATTENTION: &str = "attention";
    pub const ATTENTION_PATH: &str = "attention_path";
    pub const AT_FRAME: &str = "at_frame";
    pub const AUDIO_LENGTH_EQUAL: &str = "audio_length_equal";
    pub const BASELINE: &str = "baseline";
    pub const BATCH: &str = "batch";
    pub const BATCHED_INCREMENTAL_BITWISE_EQUAL: &str = "batched_incremental_bitwise_equal";
    pub const BATCHES: &str = "batches";
    pub const BATCH_INF: &str = "batch_inf";
    pub const BATCH_MAX_RFE: &str = "batch_max_rfe";
    pub const BATCH_NAN: &str = "batch_nan";
    pub const BATCH_PER_WINDOW_RFE: &str = "batch_per_window_rfe";
    pub const BEAM_SCORE_DIFFERENCE: &str = "beam_score_difference";
    pub const BLOCKS: &str = "blocks";
    pub const BLOCK_LOOP: &str = "block_loop";
    pub const BOUNDARY: &str = "boundary";
    pub const BREAKDOWN: &str = "breakdown";
    pub const BUILD: &str = "build";
    pub const CALLS: &str = "calls";
    pub const CACHE_LENGTH_INVARIANT_BITWISE: &str = "cache_length_invariant_bitwise";
    pub const CANDIDATE: &str = "candidate";
    pub const CANDIDATE_BUILD: &str = "candidate_build";
    pub const CANDIDATE_CHUNKS: &str = "candidate_chunks";
    pub const CANDIDATE_P50_LIMIT: &str = "candidate_p50_limit";
    pub const CHECKPOINT: &str = "checkpoint";
    pub const CHECK_ALL_KEYS: &str = "check_all_keys";
    pub const CHUNKS_EQUAL: &str = "chunks_equal";
    pub const CHUNK_CUT: &str = "chunk_cut";
    pub const CHUNK_CUT_EQUAL: &str = "chunk_cut_equal";
    pub const CHUNK_LIST_EQUAL: &str = "chunk_list_equal";
    pub const CHUNK_LIST_PATH: &str = "chunk_list_path";
    pub const CHUNK_LIST_SHA256: &str = "chunk_list_sha256";
    pub const COUNT: &str = "count";
    pub const COUNTS: &str = "counts";
    pub const DATA: &str = "data";
    pub const DECLINE_COUNT: &str = "decline_count";
    pub const DECODER_SECONDS: &str = "decoder_seconds";
    pub const DECODE_LENGTH: &str = "decode_length";
    pub const DECODE_SAMPLE: &str = "decode_sample";
    pub const DECODE_WALL_SECONDS: &str = "decode_wall_seconds";
    pub const DETECTOR_WEIGHTS_SHA256: &str = "detector_weights_sha256";
    pub const DETERMINISM_BYTES_EQUAL: &str = "determinism_bytes_equal";
    pub const DEVICE: &str = "device";
    pub const DEVICE_DEFAULT_FLOAT_DTYPE: &str = "device_default_float_dtype";
    pub const DIAGNOSTIC: &str = "diagnostic";
    pub const ELAPSED_SECONDS: &str = "elapsed_seconds";
    pub const ENCODER_SECONDS: &str = "encoder_seconds";
    pub const END: &str = "end";
    pub const ERROR: &str = "error";
    pub const EVENT: &str = "event";
    pub const FAILURES: &str = "failures";
    pub const FIELD: &str = "field";
    pub const FINAL_LAYER_NORM: &str = "final_layer_norm";
    pub const FINISHED_SET_SIZE: &str = "finished_set_size";
    pub const FIRST_DIFFERENCE: &str = "first_difference";
    pub const FIRST_DIFFERENCE_CANDIDATE: &str = "first_difference_candidate";
    pub const FIRST_DIFFERENCE_REFERENCE: &str = "first_difference_reference";
    pub const FIRST_DIVERGING_LAYER: &str = "first_diverging_layer";
    pub const FIRST_DIVERGING_POSITION: &str = "first_diverging_position";
    pub const FIXTURE: &str = "fixture";
    pub const FORWARDS: &str = "forwards";
    pub const FRAMES: &str = "frames";
    pub const GENERATED: &str = "generated";
    pub const GENERATED_LEN: &str = "generated_len";
    pub const IDS_EQUAL: &str = "ids_equal";
    pub const INDEX: &str = "index";
    pub const INF: &str = "inf";
    pub const INPUT: &str = "input";
    pub const INPUT_PATH: &str = "input_path";
    pub const INPUT_SAMPLES: &str = "input_samples";
    pub const INSTRUMENTED: &str = "instrumented";
    pub const INSTRUMENTED_BREAKDOWN: &str = "instrumented_breakdown";
    pub const INSTRUMENTED_TOTAL: &str = "instrumented_total";
    pub const LAUNCHCOUNT: &str = "launchcount";
    pub const LAUNCH_COUNT: &str = "launch_count";
    pub const LAYER_BITWISE_EQUAL: &str = "layer_bitwise_equal";
    pub const LAYER_MAX_ULP_RATIO: &str = "layer_max_ulp_ratio";
    pub const LAYER_WITHIN_BOUND: &str = "layer_within_bound";
    pub const LAYERNORM_DECLINE_COUNT: &str = "layernorm_decline_count";
    pub const LAYERNORM_PATH: &str = "layernorm_path";
    pub const LEADING: &str = "leading";
    pub const LOGIT: &str = "logit";
    pub const MATCHES_GREEDY: &str = "matches_greedy";
    pub const MAX_ABS_DIFF: &str = "max_abs_diff";
    pub const MAX_ABS_DIFFERENCE: &str = "max_abs_difference";
    pub const MAX_ABS_DIFFERENCE_POISONED: &str = "max_abs_difference_poisoned";
    pub const MAX_BOUNDARY_DIFFERENCE_SECONDS: &str = "max_boundary_difference_seconds";
    pub const MAX_LAYER_ABS_DIFFERENCE: &str = "max_layer_abs_difference";
    pub const MAX_PER_ROW_RFE: &str = "max_per_row_rfe";
    pub const MAX_SPEECH_DURATION_S: &str = "max_speech_duration_s";
    pub const MAX_ULP_RATIO: &str = "max_ulp_ratio";
    pub const MAX_WINDOW_SECONDS: &str = "max_window_seconds";
    pub const MEDIAN: &str = "median";
    pub const MESSAGE: &str = "message";
    pub const MIN: &str = "min";
    pub const MIN_SILENCE_DURATION_MS: &str = "min_silence_duration_ms";
    pub const MIN_SPEECH_DURATION_MS: &str = "min_speech_duration_ms";
    pub const MISSING: &str = "missing";
    pub const MISSING_REFERENCE: &str = "missing_reference";
    pub const MLP: &str = "mlp";
    pub const NAN: &str = "nan";
    pub const NEG_THRESHOLD: &str = "neg_threshold";
    pub const NORMALIZED_SCORE: &str = "normalized_score";
    pub const NUM_BEAMS: &str = "num_beams";
    pub const OBSERVED_BLOCK: &str = "observed_block";
    pub const ONE_BLOCK: &str = "one_block";
    pub const ONE_POSITION_QUERY_BITWISE_EQUAL: &str = "one_position_query_bitwise_equal";
    pub const ONE_POSITION_QUERY_MAX_DIFFERENCE: &str = "one_position_query_max_difference";
    pub const OPERATION: &str = "operation";
    pub const OPTIONS: &str = "options";
    pub const ORACLE: &str = "oracle";
    pub const ORACLE_CHUNKS: &str = "oracle_chunks";
    pub const ORACLE_FILE: &str = "oracle_file";
    pub const ORACLE_FRAMES: &str = "oracle_frames";
    pub const P100: &str = "p100";
    pub const P50: &str = "p50";
    pub const P95: &str = "p95";
    pub const P99: &str = "p99";
    pub const PADDING_FIRST_FRAME: &str = "padding_first_frame";
    pub const PADDING_MAX_ABS_DIFF: &str = "padding_max_abs_diff";
    pub const PASS: &str = "pass";
    pub const POISONED_VS_BATCHED_BITWISE_EQUAL: &str = "poisoned_vs_batched_bitwise_equal";
    pub const PER_SEQUENCE_RFE: &str = "per_sequence_rfe";
    pub const PER_STEP_SECONDS: &str = "per_step_seconds";
    pub const POSITIONS: &str = "positions";
    pub const PREFIX_FORWARDS: &str = "prefix_forwards";
    pub const RATIO: &str = "ratio";
    pub const RATIO_LIMIT: &str = "ratio_limit";
    pub const READY: &str = "ready";
    pub const REFERENCE: &str = "reference";
    pub const REFERENCE_GENERATED_LENGTH_EQUAL: &str = "reference_generated_length_equal";
    pub const REFERENCE_INDEX: &str = "reference_index";
    pub const REFERENCE_INPUT_SHA256: &str = "reference_input_sha256";
    pub const REFERENCE_LEN: &str = "reference_len";
    pub const REFERENCE_NORMALIZED_SCORE: &str = "reference_normalized_score";
    pub const REFERENCE_STOP: &str = "reference_stop";
    pub const REFERENCE_WINDOWS: &str = "reference_windows";
    pub const REPETITIONS: &str = "repetitions";
    pub const RESTORED_DIFFERENCE: &str = "restored_difference";
    pub const RESTORED_LIBRARY: &str = "restored_library";
    pub const RESTORED_ROUNDING: &str = "restored_rounding";
    pub const RTF: &str = "rtf";
    pub const RULE: &str = "rule";
    pub const RUN_ID: &str = "run_id";
    pub const SAMPLE: &str = "sample";
    pub const SEGMENTS: &str = "segments";
    pub const SEGMENTS_GENERATED: &str = "segments_generated";
    pub const SEGMENTS_REFERENCE: &str = "segments_reference";
    pub const SEGMENT_COUNT_EQUAL: &str = "segment_count_equal";
    pub const SEGMENT_DIFFERENCE: &str = "segment_difference";
    pub const SHARE: &str = "share";
    pub const SPEECH_PAD_MS: &str = "speech_pad_ms";
    pub const STAGES: &str = "stages";
    pub const START: &str = "start";
    pub const STEM: &str = "stem";
    pub const STEPS: &str = "steps";
    pub const STOP: &str = "stop";
    pub const STOPPED: &str = "stopped";
    pub const SUBCOMMAND: &str = "subcommand";
    pub const TEXT: &str = "text";
    pub const TEXTS_EQUAL: &str = "texts_equal";
    pub const THRESHOLD: &str = "threshold";
    pub const TIMED_REPETITIONS: &str = "timed_repetitions";
    pub const TOKEN_ID: &str = "token_id";
    pub const TOKEN_IDS: &str = "token_ids";
    pub const TOKENS: &str = "tokens";
    pub const TOKENS_PER_SECOND: &str = "tokens_per_second";
    pub const TOP_TWO_GAP: &str = "top_two_gap";
    pub const TOTAL_LAUNCHES: &str = "total_launches";
    pub const TOTAL_SECONDS: &str = "total_seconds";
    pub const TRANSCRIPT: &str = "transcript";
    pub const UNUSED: &str = "unused";
    pub const USERSPACE: &str = "userspace";
    pub const WALL_SECONDS: &str = "wall_seconds";
    pub const WARMED: &str = "warmed";
    pub const WARMUP_CALLS: &str = "warmup_calls";
    pub const WAVEFORM_SHA256: &str = "waveform_sha256";
    pub const WEIGHTS_FILE: &str = "weights_file";
    pub const WEIGHTS_SHA256: &str = "weights_sha256";
    pub const WINDOW: &str = "window";
    pub const WINDOWS: &str = "windows";
    pub const WORDS_EQUAL: &str = "words_equal";
}

/// The `stop` key's labels: why a decode ended.
pub mod stop_reason {
    /// The decode emitted the end-of-sequence token.
    pub const EOS: &str = "eos";
    /// The decode reached the generation length cap.
    pub const MAX_LENGTH: &str = "max_length";
    /// The decode ended for any other reason.
    pub const OTHER: &str = "other";
}

/// The checkpoint directory every binary resolves before any load: the
/// model input — the serving binary's variables, or the same values by
/// flag — taken through the executor's resolve, so a remote reference
/// settles from the model home and a local directory names its engine.
pub fn checkpoint_directory() -> Result<PathBuf, String> {
    match test_support::checkpoint_directory_from_env() {
        Ok(Some(directory)) => Ok(directory),
        Ok(None) => Err(model_input_unset()),
        Err(error) => Err(error.to_string()),
    }
}

/// The checkpoint directory for a model input the parser already settled
/// from its flag or environment override.
pub fn checkpoint_directory_for(
    model: &Option<String>,
    engine: Option<&str>,
    revision: Option<&str>,
) -> Result<PathBuf, String> {
    let model = model.as_deref().ok_or_else(model_input_unset)?;
    test_support::checkpoint_directory_from(
        Some(model.to_string()),
        engine.map(str::to_owned),
        revision.map(str::to_owned),
    )
    .map_err(|error| error.to_string())
}

fn model_input_unset() -> String {
    format!(
        "set {} to a checkpoint directory or a remote reference",
        environment::MODEL
    )
}
