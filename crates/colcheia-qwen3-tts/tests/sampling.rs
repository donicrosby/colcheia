use burn::module::Param;
use burn::tensor::{Device, TensorData};
use colcheia_qwen3_tts::config::Qwen3TtsConfig;
use colcheia_qwen3_tts::error::Qwen3TtsError;
use colcheia_qwen3_tts::frame_loop::{generate, FrameLoopSettings, StopReason};
use colcheia_qwen3_tts::prompt::ComposedPrompt;
use colcheia_qwen3_tts::sampling::{process_logits, Sampler, SamplingSettings};
use colcheia_qwen3_tts::talker::{TalkerDecoder, TalkerShape};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b"
);

/// Sampling settings that leave the scores alone.
fn neutral_sampling() -> SamplingSettings {
    SamplingSettings {
        do_sample: true,
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        codec_eos_id: 999,
        min_new_tokens: 0,
        suppress_last_tokens: 0,
        allow_codec_eos: false,
    }
}

fn finite_scores(scores: &[f64]) -> Vec<usize> {
    scores
        .iter()
        .enumerate()
        .filter(|(_, score)| score.is_finite())
        .map(|(index, _)| index)
        .collect()
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e-9,
            "the score at {index} is {actual}, expected {expected}"
        );
    }
}

fn probability(scores: &[f64], index: usize) -> f64 {
    let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|score| (score - max).exp()).collect();
    weights[index] / weights.iter().sum::<f64>()
}

#[test]
fn sampling_temperature_scales_the_logits_and_sharpens_the_distribution() {
    let logits = [0.0_f32, 1.0];
    let mut low = neutral_sampling();
    low.temperature = 0.5;
    let mut high = neutral_sampling();
    high.temperature = 2.0;

    let low_scores = process_logits(&logits, &low, &[]);
    let high_scores = process_logits(&logits, &high, &[]);

    assert_close(&low_scores, &[0.0, 2.0]);
    assert_close(&high_scores, &[0.0, 0.5]);
    // The second id's probability is sharper at the lower temperature.
    assert!(probability(&low_scores, 1) > probability(&high_scores, 1) + 0.2);
}

#[test]
fn sampling_top_k_keeps_the_highest_k_scores() {
    let logits = [1.0_f32, 3.0, 2.0, 0.5];
    let mut settings = neutral_sampling();
    settings.top_k = 2;

    let scores = process_logits(&logits, &settings, &[]);

    assert_eq!(finite_scores(&scores), vec![1, 2]);
    assert_eq!(scores[1], 3.0);
    assert_eq!(scores[2], 2.0);
}

#[test]
fn sampling_top_p_keeps_the_smallest_high_score_set_reaching_the_mass() {
    // Scores whose softmax is [0.6, 0.3, 0.1].
    let logits = [0.6_f32.ln(), 0.3_f32.ln(), 0.1_f32.ln()];

    let mut narrow = neutral_sampling();
    narrow.top_p = 0.7;
    assert_eq!(
        finite_scores(&process_logits(&logits, &narrow, &[])),
        vec![0, 1]
    );

    // A probability of 1.0 leaves top-p off altogether.
    let open = neutral_sampling();
    assert_eq!(
        finite_scores(&process_logits(&logits, &open, &[])),
        vec![0, 1, 2]
    );

    // Even the smallest threshold always keeps one id.
    let mut tiny = neutral_sampling();
    tiny.top_p = 1.0e-9;
    assert_eq!(finite_scores(&process_logits(&logits, &tiny, &[])), vec![0]);
}

#[test]
fn sampling_repetition_penalty_rescales_generated_scores() {
    let logits = [4.0_f32, -4.0, 2.0, 9.0];
    let mut settings = neutral_sampling();
    settings.repetition_penalty = 2.0;

    // A positive score divides by the penalty, a negative score multiplies
    // by it, and an id generated more than once is penalized once.
    let scores = process_logits(&logits, &settings, &[0, 1, 0, 1, 1]);

    assert_close(&scores, &[2.0, -8.0, 2.0, 9.0]);
}

#[test]
fn sampling_minimum_frames_mask_the_end_id_until_the_count_is_reached() {
    let logits = [1.0_f32, 2.0, 3.0, 4.0];
    let mut settings = neutral_sampling();
    settings.codec_eos_id = 3;
    settings.min_new_tokens = 2;

    assert_eq!(
        process_logits(&logits, &settings, &[])[3],
        f64::NEG_INFINITY
    );
    assert_eq!(
        process_logits(&logits, &settings, &[1])[3],
        f64::NEG_INFINITY
    );
    assert_eq!(process_logits(&logits, &settings, &[1, 2])[3], 4.0);
}

#[test]
fn sampling_suppression_masks_the_trailing_ids_except_the_allowed_end_id() {
    let logits = [0.5_f32; 8];
    let mut settings = neutral_sampling();
    settings.codec_eos_id = 7;
    settings.suppress_last_tokens = 2;
    settings.allow_codec_eos = true;

    let allowed = process_logits(&logits, &settings, &[]);
    assert_eq!(finite_scores(&allowed), vec![0, 1, 2, 3, 4, 5, 7]);

    settings.allow_codec_eos = false;
    let withheld = process_logits(&logits, &settings, &[]);
    assert_eq!(finite_scores(&withheld), vec![0, 1, 2, 3, 4, 5]);
}

#[test]
fn sampling_pipeline_applies_temperature_then_top_k_then_top_p() {
    // Temperature runs before top-p: the scaled probabilities are 0.119 and
    // 0.881, so top-p 0.8 keeps only the second id; were top-p applied to the
    // unscaled probabilities, both ids would stay.
    let mut settings = neutral_sampling();
    settings.temperature = 0.5;
    settings.top_p = 0.8;
    assert_eq!(
        finite_scores(&process_logits(&[0.0_f32, 1.0], &settings, &[])),
        vec![1]
    );

    // Top-k runs before top-p: after the top-k cut the normalized
    // probabilities are 0.525 and 0.475, and top-p 0.5 keeps only the first
    // id; were top-p applied before top-k, both candidates would survive.
    let mut settings = neutral_sampling();
    settings.top_k = 2;
    settings.top_p = 0.5;
    assert_eq!(
        finite_scores(&process_logits(&[1.0_f32, 0.9, 0.8, 0.7], &settings, &[])),
        vec![0]
    );
}

#[test]
fn sampling_a_fixed_seed_repeats_the_drawn_ids() {
    let logits = [0.0_f32, 1.0, 2.0, 3.0];
    let mut first = Sampler::new(neutral_sampling(), 42);
    let mut second = Sampler::new(neutral_sampling(), 42);

    let first_ids: Vec<u32> = (0..16)
        .map(|_| first.sample(&logits).expect("a draw"))
        .collect();
    let second_ids: Vec<u32> = (0..16)
        .map(|_| second.sample(&logits).expect("a draw"))
        .collect();

    assert_eq!(first_ids, second_ids);
    assert_eq!(first.generated(), first_ids.as_slice());
}

#[test]
fn sampling_without_a_finite_score_is_a_typed_error() {
    let mut sampler = Sampler::new(neutral_sampling(), 0);
    let error = sampler
        .sample(&[f32::NEG_INFINITY, f32::NEG_INFINITY])
        .unwrap_err();
    assert!(matches!(error, Qwen3TtsError::NoSamplingCandidate));

    let mut greedy = neutral_sampling();
    greedy.do_sample = false;
    let mut sampler = Sampler::new(greedy, 0);
    let error = sampler
        .sample(&[f32::NEG_INFINITY, f32::NEG_INFINITY])
        .unwrap_err();
    assert!(matches!(error, Qwen3TtsError::NoSamplingCandidate));
}

#[test]
fn sampling_from_record_matches_the_checkpoint_record() {
    let config = Qwen3TtsConfig::from_checkpoint_dir(FIXTURE).expect("the fixture record loads");
    let settings = FrameLoopSettings::from_record(&config);
    let sampling = &settings.sampling;

    assert!(sampling.do_sample);
    assert_eq!(sampling.temperature, 0.9);
    assert_eq!(sampling.top_k, 50);
    assert_eq!(sampling.top_p, 1.0);
    assert_eq!(sampling.repetition_penalty, 1.05);
    assert_eq!(sampling.codec_eos_id, 2150);
    assert_eq!(sampling.min_new_tokens, 2);
    assert_eq!(sampling.suppress_last_tokens, 1024);
    assert!(sampling.allow_codec_eos);
    assert_eq!(settings.max_frames, 8192);
    assert_eq!(settings.text_pad_id, 151671);
}

/// A decoder whose logits are the same at every frame: each codec id embeds
/// to [1, 1, 1, 1], the text track embeds to zero, the single decoder layer
/// is zero-weighted so the residual passes through unchanged, and the codec
/// head's row `id` sums to `scores[id]`.
fn fixed_logit_decoder(scores: &[f32]) -> TalkerDecoder {
    let device = Device::flex();
    let shape = TalkerShape {
        hidden_size: 4,
        intermediate_size: 4,
        num_hidden_layers: 1,
        num_attention_heads: 1,
        num_key_value_heads: 1,
        head_dim: 4,
        codec_vocab_size: 8,
        text_vocab_size: 4,
        text_hidden_size: 2,
        max_position_embeddings: 64,
        rms_norm_eps: 1.0e-6,
        rope_theta: 1.0e4,
        mrope_section: [1, 1, 2],
        position_id_per_seconds: None,
    };
    let mut decoder = TalkerDecoder::new(&shape, &device);
    decoder.model.codec_embedding.weight =
        Param::from_data(TensorData::new(vec![1.0_f32; 8 * 4], [8, 4]), &device);
    // The head's weight is [hidden, vocab]; its first hidden row carries the
    // scores.
    let mut head = vec![0.0_f32; 4 * 8];
    for (id, score) in scores.iter().enumerate() {
        head[id] = *score;
    }
    decoder.codec_head.weight = Param::from_data(TensorData::new(head, [4, 8]), &device);
    decoder
}

/// A prompt for the synthetic decoder: a three-id assistant prefix, two
/// body positions, and one trailing text row.
fn synthetic_prompt() -> ComposedPrompt {
    ComposedPrompt {
        text_ids: vec![0, 0, 0, 0, 0],
        codec_ids: vec![0, 0],
        trailing_ids: vec![0],
    }
}

fn loop_settings(do_sample: bool, min_new_tokens: usize, max_frames: usize) -> FrameLoopSettings {
    FrameLoopSettings {
        sampling: SamplingSettings {
            do_sample,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            codec_eos_id: 7,
            min_new_tokens,
            suppress_last_tokens: 0,
            allow_codec_eos: true,
        },
        max_frames,
        text_pad_id: 0,
    }
}

#[test]
fn sampling_the_frame_loop_repeats_the_same_code_sequence_for_a_seed() {
    let device = Device::flex();
    let scores = [1.0_f32, 2.0, 3.0, 0.5, 2.5, 1.5, 2.2, 3.5];
    let decoder = fixed_logit_decoder(&scores);
    let prompt = synthetic_prompt();
    let mut settings = loop_settings(true, 2, 32);
    settings.sampling.temperature = 2.0;

    let first = generate(&decoder, &prompt, &settings, 1234, &device).expect("the first run");
    let second = generate(&decoder, &prompt, &settings, 1234, &device).expect("the second run");

    assert_eq!(first, second);
    assert_eq!(first.stop_reason, StopReason::EndOfSpeech);
    assert!(first.codes.len() >= 2);
    println!("first run: {first:?}");
    println!("second run: {second:?}");
}

#[test]
fn sampling_delays_the_stop_for_the_minimum_frames() {
    let device = Device::flex();
    // The end id 7 scores highest, id 3 next.
    let scores = [0.0_f32, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 10.0];
    let decoder = fixed_logit_decoder(&scores);
    let prompt = synthetic_prompt();

    let delayed = generate(&decoder, &prompt, &loop_settings(false, 2, 10), 0, &device)
        .expect("the delayed run");
    assert_eq!(delayed.codes, vec![3, 3]);
    assert_eq!(delayed.stop_reason, StopReason::EndOfSpeech);

    let immediate = generate(&decoder, &prompt, &loop_settings(false, 0, 10), 0, &device)
        .expect("the immediate run");
    assert!(immediate.codes.is_empty());
    assert_eq!(immediate.stop_reason, StopReason::EndOfSpeech);
}

#[test]
fn sampling_stops_at_the_frame_cap_with_its_own_reason() {
    let device = Device::flex();
    // Id 3 outscores the end id 7 at every frame.
    let scores = [0.0_f32, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0];
    let decoder = fixed_logit_decoder(&scores);
    let prompt = synthetic_prompt();

    let capped = generate(&decoder, &prompt, &loop_settings(false, 0, 3), 0, &device)
        .expect("the capped run");

    assert_eq!(capped.codes, vec![3, 3, 3]);
    assert_eq!(capped.stop_reason, StopReason::FrameCap);
}

#[test]
fn sampling_suppresses_the_top_range_and_stops_on_the_end_id() {
    let device = Device::flex();
    // Id 6 sits in the suppressed top range and scores highest; the end id 7
    // is exempt; id 3 is the best unsuppressed id.
    let scores = [0.0_f32, 0.0, 0.0, 5.0, 0.0, 0.0, 20.0, 10.0];
    let decoder = fixed_logit_decoder(&scores);
    let prompt = synthetic_prompt();
    let mut settings = loop_settings(false, 1, 8);
    settings.sampling.suppress_last_tokens = 2;

    let stopped = generate(&decoder, &prompt, &settings, 0, &device).expect("the suppressed run");

    // Frame 0 masks the end id for the minimum of one frame and id 6 for the
    // suppression, so id 3 is emitted; frame 1 draws the end id, whose frame
    // is not emitted.
    assert_eq!(stopped.codes, vec![3]);
    assert_eq!(stopped.stop_reason, StopReason::EndOfSpeech);
}
