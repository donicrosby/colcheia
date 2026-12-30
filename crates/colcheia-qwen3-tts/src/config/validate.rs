use super::{Qwen3TtsConfig, TalkerFields, VocoderFields};
use crate::error::ConfigError;

use super::files::{CONFIG_FILE as MODEL_FILE, GENERATION_FILE, TOKENIZER_FILE};

pub fn validate_config(config: &Qwen3TtsConfig) -> Result<(), ConfigError> {
    let talker = &config.checkpoint.talker;
    if config.checkpoint.source.tokenizer_type != "qwen3_tts_tokenizer_12hz" {
        unsupported(
            MODEL_FILE,
            "tokenizer_type",
            &config.checkpoint.source.tokenizer_type,
            "only the 12 Hz speech tokenizer is supported",
        )?;
    }
    validate_dimensions(
        MODEL_FILE,
        "talker_config",
        "vocab_size",
        "max_position_embeddings",
        "rms_norm_eps",
        talker.num_hidden_layers,
        talker.hidden_size,
        talker.intermediate_size,
        talker.num_attention_heads,
        talker.num_key_value_heads,
        talker.head_dim,
        talker.vocab_size,
        talker.max_position_embeddings,
        talker.rms_norm_eps,
        talker.rope_theta,
    )?;
    if talker.num_code_groups == 0 {
        unsupported(
            MODEL_FILE,
            "talker_config.num_code_groups",
            talker.num_code_groups,
            "must be positive",
        )?;
    }
    if talker.text_vocab_size == 0 {
        unsupported(
            MODEL_FILE,
            "talker_config.text_vocab_size",
            talker.text_vocab_size,
            "must be positive",
        )?;
    }
    if talker.text_hidden_size == 0 {
        unsupported(
            MODEL_FILE,
            "talker_config.text_hidden_size",
            talker.text_hidden_size,
            "must be positive",
        )?;
    }
    if talker.hidden_act != "silu" {
        unsupported(
            MODEL_FILE,
            "talker_config.hidden_act",
            &talker.hidden_act,
            "only silu is supported",
        )?;
    }
    match &talker.rope_scaling {
        Some(rope) => {
            if !rope.interleaved {
                unsupported(
                    MODEL_FILE,
                    "talker_config.rope_scaling.interleaved",
                    rope.interleaved,
                    "interleaved rotary sections are required",
                )?;
            }
            if rope.rope_type != "default" {
                unsupported(
                    MODEL_FILE,
                    "talker_config.rope_scaling.rope_type",
                    &rope.rope_type,
                    "only default rotary type is supported",
                )?;
            }
            if rope.mrope_section.len() != 3 {
                unsupported(
                    MODEL_FILE,
                    "talker_config.rope_scaling.mrope_section",
                    &rope.mrope_section,
                    "requires exactly three sections",
                )?;
            }
            if rope.mrope_section.contains(&0) {
                unsupported(
                    MODEL_FILE,
                    "talker_config.rope_scaling.mrope_section",
                    &rope.mrope_section,
                    "sections must be positive",
                )?;
            }
            if rope.mrope_section.iter().sum::<usize>() != talker.head_dim / 2 {
                unsupported(
                    MODEL_FILE,
                    "talker_config.rope_scaling.mrope_section",
                    &rope.mrope_section,
                    "sections must sum to head_dim / 2",
                )?;
            }
        }
        None => {
            return Err(ConfigError::missing(
                MODEL_FILE,
                "talker_config.rope_scaling",
            ))
        }
    }
    validate_generation(
        &config.checkpoint.generation.talker,
        GENERATION_FILE,
        "",
        talker.vocab_size,
    )?;
    validate_generation_predictor(
        &config.checkpoint.generation.predictor,
        GENERATION_FILE,
        talker.predictor.vocab_size,
    )?;
    validate_predictor(talker)?;
    validate_maps(talker)?;
    validate_token_ids(talker)?;
    validate_tokenizer(&config.checkpoint.speech_tokenizer, talker.num_code_groups)?;
    if let Some(speaker) = &config.checkpoint.speaker_encoder {
        if speaker.enc_dim == 0 {
            unsupported(
                MODEL_FILE,
                "speaker_encoder_config.enc_dim",
                speaker.enc_dim,
                "must be positive",
            )?;
        }
        if speaker.sample_rate != config.architecture.speaker_encoder.mel.sample_rate {
            unsupported(
                MODEL_FILE,
                "speaker_encoder_config.sample_rate",
                speaker.sample_rate,
                "speaker encoder sample rate must match architecture mel sample rate",
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_dimensions(
    file: &'static str,
    prefix: &str,
    vocab_key: &str,
    positions_key: &str,
    eps_key: &str,
    layers: usize,
    hidden: usize,
    intermediate: usize,
    q: usize,
    kv: usize,
    head: usize,
    vocab: usize,
    positions: usize,
    eps: f64,
    theta: f64,
) -> Result<(), ConfigError> {
    for (key, value) in [
        ("num_hidden_layers", layers),
        ("hidden_size", hidden),
        ("intermediate_size", intermediate),
        ("num_attention_heads", q),
        ("num_key_value_heads", kv),
        ("head_dim", head),
        (vocab_key, vocab),
        (positions_key, positions),
    ] {
        if value == 0 {
            unsupported(file, &format!("{prefix}.{key}"), value, "must be positive")?;
        }
    }
    if kv == 0 {
        unsupported(
            file,
            &format!("{prefix}.num_key_value_heads"),
            kv,
            "must be positive",
        )?;
    }
    if !q.is_multiple_of(kv) {
        unsupported(
            file,
            &format!("{prefix}.num_attention_heads"),
            q,
            "query heads must be divisible by key/value heads",
        )?;
    }
    if !head.is_multiple_of(2) {
        unsupported(
            file,
            &format!("{prefix}.head_dim"),
            head,
            "rotary head dimension must be even",
        )?;
    }
    if !eps.is_finite() || eps <= 0.0 {
        unsupported(
            file,
            &format!("{prefix}.{eps_key}"),
            eps,
            "must be finite and positive",
        )?;
    }
    if !theta.is_finite() || theta <= 0.0 {
        unsupported(
            file,
            &format!("{prefix}.rope_theta"),
            theta,
            "must be finite and positive",
        )?;
    }
    Ok(())
}

fn validate_generation(
    s: &super::SamplingConfig,
    file: &'static str,
    prefix: &str,
    vocab: usize,
) -> Result<(), ConfigError> {
    let key = |field: &str| {
        if prefix.is_empty() {
            field.to_owned()
        } else {
            format!("{prefix}.{field}")
        }
    };
    if !s.temperature.is_finite() || (s.do_sample && s.temperature <= 0.0) {
        unsupported(
            file,
            &key("temperature"),
            s.temperature,
            "must be finite and positive when sampling",
        )?;
    }
    if !s.top_p.is_finite() || s.top_p <= 0.0 || s.top_p > 1.0 {
        unsupported(file, &key("top_p"), s.top_p, "must be finite and in (0, 1]")?;
    }
    if s.top_k > vocab {
        unsupported(
            file,
            &key("top_k"),
            s.top_k,
            "must not exceed the sampling vocabulary",
        )?;
    }
    if !s.repetition_penalty.is_finite() || s.repetition_penalty <= 0.0 {
        unsupported(
            file,
            &key("repetition_penalty"),
            s.repetition_penalty,
            "must be finite and positive",
        )?;
    }
    if s.max_new_tokens == 0 {
        unsupported(
            file,
            &key("max_new_tokens"),
            s.max_new_tokens,
            "must be positive",
        )?;
    }
    Ok(())
}

fn validate_generation_predictor(
    s: &super::PredictorSamplingConfig,
    file: &'static str,
    vocab: usize,
) -> Result<(), ConfigError> {
    if !s.temperature.is_finite() || (s.do_sample && s.temperature <= 0.0) {
        unsupported(
            file,
            "subtalker_temperature",
            s.temperature,
            "must be finite and positive when sampling",
        )?;
    }
    if !s.top_p.is_finite() || s.top_p <= 0.0 || s.top_p > 1.0 {
        unsupported(
            file,
            "subtalker_top_p",
            s.top_p,
            "must be finite and in (0, 1]",
        )?;
    }
    if s.top_k > vocab {
        unsupported(
            file,
            "subtalker_top_k",
            s.top_k,
            "must not exceed predictor vocabulary",
        )?;
    }
    Ok(())
}

fn validate_predictor(t: &TalkerFields) -> Result<(), ConfigError> {
    let p = &t.predictor;
    validate_dimensions(
        MODEL_FILE,
        "talker_config.code_predictor_config",
        "vocab_size",
        "max_position_embeddings",
        "rms_norm_eps",
        p.num_hidden_layers,
        p.hidden_size,
        p.intermediate_size,
        p.num_attention_heads,
        p.num_key_value_heads,
        p.head_dim,
        p.vocab_size,
        p.max_position_embeddings,
        p.rms_norm_eps,
        p.rope_theta,
    )?;
    if p.num_code_groups != t.num_code_groups {
        unsupported(
            MODEL_FILE,
            "talker_config.code_predictor_config.num_code_groups",
            p.num_code_groups,
            "must match talker code groups",
        )?;
    }
    if p.hidden_act != "silu" {
        unsupported(
            MODEL_FILE,
            "talker_config.code_predictor_config.hidden_act",
            &p.hidden_act,
            "only silu is supported",
        )?;
    }
    if p.rope_scaling.is_some() {
        unsupported(
            MODEL_FILE,
            "talker_config.code_predictor_config.rope_scaling",
            &p.rope_scaling,
            "predictor rotary scaling must be null",
        )?;
    }
    if p.layer_types.len() != p.num_hidden_layers
        || p.layer_types.iter().any(|kind| kind != "full_attention")
    {
        unsupported(
            MODEL_FILE,
            "talker_config.code_predictor_config.layer_types",
            &p.layer_types,
            "all predictor layers must use full_attention",
        )?;
    }
    if !p.temperature.is_finite() || p.temperature <= 0.0 {
        unsupported(
            MODEL_FILE,
            "talker_config.code_predictor_config.temperature",
            p.temperature,
            "must be finite and positive",
        )?;
    }
    if !p.top_p.is_finite() || p.top_p <= 0.0 || p.top_p > 1.0 {
        unsupported(
            MODEL_FILE,
            "talker_config.code_predictor_config.top_p",
            p.top_p,
            "must be finite and in (0, 1]",
        )?;
    }
    if p.top_k > p.vocab_size {
        unsupported(
            MODEL_FILE,
            "talker_config.code_predictor_config.top_k",
            p.top_k,
            "must not exceed predictor vocabulary",
        )?;
    }
    if !p.repetition_penalty.is_finite() || p.repetition_penalty <= 0.0 {
        unsupported(
            MODEL_FILE,
            "talker_config.code_predictor_config.repetition_penalty",
            p.repetition_penalty,
            "must be finite and positive",
        )?;
    }
    Ok(())
}

fn validate_maps(t: &TalkerFields) -> Result<(), ConfigError> {
    for (name, id) in &t.speaker_ids {
        if *id >= t.vocab_size {
            unsupported(
                MODEL_FILE,
                &format!("talker_config.spk_id.{name}"),
                id,
                "speaker id must be inside talker vocabulary",
            )?;
        }
    }
    for (name, value) in &t.speaker_dialects {
        if let Some(dialect) = value.as_str() {
            if !t.language_ids.contains_key(dialect) {
                unsupported(
                    MODEL_FILE,
                    &format!("talker_config.spk_is_dialect.{name}"),
                    dialect,
                    "dialect must name a codec language",
                )?;
            }
        } else if !value.is_boolean() {
            unsupported(
                MODEL_FILE,
                &format!("talker_config.spk_is_dialect.{name}"),
                value,
                "must be a boolean or dialect string",
            )?;
        }
    }
    for (name, id) in &t.language_ids {
        if *id >= t.vocab_size {
            unsupported(
                MODEL_FILE,
                &format!("talker_config.codec_language_id.{name}"),
                id,
                "language id must be inside talker vocabulary",
            )?;
        }
    }
    Ok(())
}

fn validate_token_ids(t: &TalkerFields) -> Result<(), ConfigError> {
    let ids = &t.token_ids;
    for (path, id, vocab) in [
        ("assistant_token_id", ids.assistant, t.text_vocab_size),
        ("im_start_token_id", ids.im_start, t.text_vocab_size),
        ("im_end_token_id", ids.im_end, t.text_vocab_size),
        ("tts_bos_token_id", ids.tts_bos, t.text_vocab_size),
        ("tts_eos_token_id", ids.tts_eos, t.text_vocab_size),
        ("tts_pad_token_id", ids.tts_pad, t.text_vocab_size),
        ("talker_config.codec_bos_id", ids.codec_bos, t.vocab_size),
        (
            "talker_config.codec_eos_token_id",
            ids.codec_eos,
            t.vocab_size,
        ),
        ("talker_config.codec_pad_id", ids.codec_pad, t.vocab_size),
        (
            "talker_config.codec_think_id",
            ids.codec_think,
            t.vocab_size,
        ),
        (
            "talker_config.codec_nothink_id",
            ids.codec_nothink,
            t.vocab_size,
        ),
        (
            "talker_config.codec_think_bos_id",
            ids.codec_think_bos,
            t.vocab_size,
        ),
        (
            "talker_config.codec_think_eos_id",
            ids.codec_think_eos,
            t.vocab_size,
        ),
    ] {
        if id >= vocab {
            unsupported(
                MODEL_FILE,
                path,
                id,
                "token id must be inside its vocabulary",
            )?;
        }
    }
    Ok(())
}

fn validate_tokenizer(
    t: &super::SpeechTokenizerFields,
    talker_groups: usize,
) -> Result<(), ConfigError> {
    for (key, value) in [
        ("input_sample_rate", t.input_sample_rate),
        ("output_sample_rate", t.output_sample_rate),
        ("encode_downsample_rate", t.encode_downsample_rate),
        ("decode_upsample_rate", t.decode_upsample_rate),
        (
            "encoder_valid_num_quantizers",
            t.encoder_valid_num_quantizers,
        ),
    ] {
        if value == 0 {
            unsupported(TOKENIZER_FILE, key, value, "must be positive")?;
        }
    }
    let d = &t.decoder;
    validate_vocoder(d)?;
    if d.num_quantizers != talker_groups {
        unsupported(
            TOKENIZER_FILE,
            "decoder_config.num_quantizers",
            d.num_quantizers,
            "must match talker and predictor code groups",
        )?;
    }
    if t.encoder_valid_num_quantizers < d.num_quantizers {
        unsupported(
            TOKENIZER_FILE,
            "encoder_valid_num_quantizers",
            t.encoder_valid_num_quantizers,
            "must be at least decoder quantizer count",
        )?;
    }
    if d.num_semantic_quantizers != 1 {
        unsupported(
            TOKENIZER_FILE,
            "decoder_config.num_semantic_quantizers",
            d.num_semantic_quantizers,
            "exactly one semantic quantizer is supported",
        )?;
    }
    if d.hidden_act != "silu" {
        unsupported(
            TOKENIZER_FILE,
            "decoder_config.hidden_act",
            &d.hidden_act,
            "only silu is supported",
        )?;
    }
    let product = d
        .upsample_rates
        .iter()
        .chain(d.upsampling_ratios.iter())
        .try_fold(
            1usize,
            |a, b| if *b == 0 { None } else { a.checked_mul(*b) },
        );
    if product != Some(t.decode_upsample_rate) {
        unsupported(
            TOKENIZER_FILE,
            "decoder_config.upsample_rates",
            &d.upsample_rates,
            "rate and ratio product must equal decode_upsample_rate",
        )?;
    }
    let e = &t.encoder;
    validate_dimensions(
        TOKENIZER_FILE,
        "encoder_config",
        "codebook_size",
        "sliding_window",
        "norm_eps",
        e.num_hidden_layers,
        e.hidden_size,
        e.intermediate_size,
        e.num_attention_heads,
        e.num_key_value_heads,
        e.head_dim,
        e.codebook_size,
        e.sliding_window,
        e.norm_eps,
        1.0,
    )?;
    if e.hidden_act != "gelu" {
        unsupported(
            TOKENIZER_FILE,
            "encoder_config.hidden_act",
            &e.hidden_act,
            "only gelu is supported for the audio encoder",
        )?;
    }
    if e.num_semantic_quantizers != 1 {
        unsupported(
            TOKENIZER_FILE,
            "encoder_config.num_semantic_quantizers",
            e.num_semantic_quantizers,
            "exactly one semantic quantizer is supported",
        )?;
    }
    if e.num_quantizers < t.encoder_valid_num_quantizers {
        unsupported(
            TOKENIZER_FILE,
            "encoder_config.num_quantizers",
            e.num_quantizers,
            "must cover encoder_valid_num_quantizers",
        )?;
    }
    if e.upsampling_ratios.contains(&0) {
        unsupported(
            TOKENIZER_FILE,
            "encoder_config.upsampling_ratios",
            &e.upsampling_ratios,
            "upsampling ratios must be positive",
        )?;
    }
    Ok(())
}

fn validate_vocoder(d: &VocoderFields) -> Result<(), ConfigError> {
    validate_dimensions(
        TOKENIZER_FILE,
        "decoder_config",
        "codebook_size",
        "max_position_embeddings",
        "rms_norm_eps",
        d.num_hidden_layers,
        d.hidden_size,
        d.intermediate_size,
        d.num_attention_heads,
        d.num_key_value_heads,
        d.head_dim,
        d.codebook_size,
        d.max_position_embeddings,
        d.rms_norm_eps,
        d.rope_theta,
    )?;
    for (key, value) in [
        ("sliding_window", d.sliding_window),
        ("num_quantizers", d.num_quantizers),
        ("semantic_codebook_size", d.semantic_codebook_size),
        ("codebook_dim", d.codebook_dim),
        ("latent_dim", d.latent_dim),
        ("decoder_dim", d.decoder_dim),
        ("vector_quantization_hidden_dimension", d.vq_hidden_dim),
    ] {
        if value == 0 {
            unsupported(
                TOKENIZER_FILE,
                &format!("decoder_config.{key}"),
                value,
                "must be positive",
            )?;
        }
    }
    if !d.layer_scale_initial_scale.is_finite() || d.layer_scale_initial_scale <= 0.0 {
        unsupported(
            TOKENIZER_FILE,
            "decoder_config.layer_scale_initial_scale",
            d.layer_scale_initial_scale,
            "must be finite and positive",
        )?;
    }
    if d.upsample_rates.is_empty()
        || d.upsampling_ratios.is_empty()
        || d.upsample_rates
            .iter()
            .chain(d.upsampling_ratios.iter())
            .any(|x| *x == 0)
    {
        unsupported(
            TOKENIZER_FILE,
            "decoder_config.upsample_rates",
            &d.upsample_rates,
            "upsampling factors must be positive",
        )?;
    }
    Ok(())
}

fn unsupported(
    file: &'static str,
    key: &str,
    value: impl std::fmt::Debug,
    reason: &'static str,
) -> Result<(), ConfigError> {
    Err(ConfigError::unsupported(
        file,
        key,
        format!("{value:?}"),
        reason,
    ))
}
