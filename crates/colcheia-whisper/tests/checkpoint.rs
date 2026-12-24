use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::{Device, FloatDType, Tensor};
use burn_store::burn_pack::{Bytes, DType as PackDType, Tensor as PackTensor};
use burn_store::{KeyRemapper, StoreTensor};
use colcheia_whisper::{
    load_decoder, load_encoder, WhisperDecoder, WhisperEncoder, WhisperModelConfig,
};

use colcheia_executor::test_support;

/// The checkpoint directory through the serving binary's model-input
/// resolve; an absent model input reports the skip instead of failing.
fn resolve_checkpoint() -> Option<PathBuf> {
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

fn model_config() -> Option<WhisperModelConfig> {
    let directory = resolve_checkpoint()?;
    Some(WhisperModelConfig::from_checkpoint_dir(&directory).expect("the committed config parses"))
}

fn read_keys(helper: &str, checkpoint: &Path, prefix: Option<&str>) -> Vec<String> {
    let helper = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join(helper);
    let mut command = Command::new("python3");
    command.arg(helper).arg(checkpoint);
    if let Some(prefix) = prefix {
        command.arg(prefix);
    }
    let output = command.output().expect("run the safetensors header helper");
    assert!(
        output.status.success(),
        "header helper failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .expect("header helper output is UTF-8")
        .lines()
        .map(str::to_owned)
        .collect()
}

#[derive(Default)]
struct StateNames {
    path: Vec<String>,
    names: Vec<String>,
}

impl ModuleVisitor for StateNames {
    fn visit_float<const D: usize>(&mut self, _param: &Param<Tensor<D>>) {
        self.names.push(self.path.join("."));
    }

    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }
}

fn module_names(module: &impl Module) -> Vec<String> {
    let mut visitor = StateNames::default();
    module.visit(&mut visitor);
    visitor.names.sort();
    visitor.names
}

fn key_remapper(prefix: &'static str, encoder: bool) -> KeyRemapper {
    let prefix_pattern = if encoder {
        r"^model\.encoder\."
    } else {
        r"^model\.decoder\."
    };
    let mut patterns = vec![(prefix_pattern, "")];
    if encoder {
        patterns.push((r"^(conv1|conv2)\.", "stem.$1."));
    }
    if encoder {
        patterns.extend([
            (
                r"(^|\.)(layer_norm|self_attn_layer_norm|final_layer_norm)\.weight$",
                "$1$2.gamma",
            ),
            (
                r"(^|\.)(layer_norm|self_attn_layer_norm|final_layer_norm)\.bias$",
                "$1$2.beta",
            ),
        ]);
    } else {
        patterns.extend([
            (
                r"(^|\.)(layer_norm|self_attn_layer_norm|encoder_attn_layer_norm|final_layer_norm)\.weight$",
                "$1$2.gamma",
            ),
            (
                r"(^|\.)(layer_norm|self_attn_layer_norm|encoder_attn_layer_norm|final_layer_norm)\.bias$",
                "$1$2.beta",
            ),
        ]);
    }
    let _ = prefix;
    KeyRemapper::from_patterns(patterns).expect("static checkpoint key patterns compile")
}

fn remap_keys(keys: &[String], remapper: KeyRemapper) -> Vec<String> {
    let tensors: Vec<StoreTensor> = keys
        .iter()
        .map(|name| {
            StoreTensor::from(PackTensor::new(
                name.clone(),
                PackDType::F16,
                [0],
                None,
                Bytes::from_bytes_vec(Vec::new()),
            ))
        })
        .collect();
    remapper
        .remap(tensors)
        .0
        .into_iter()
        .map(|tensor| tensor.name().to_owned())
        .collect()
}

fn assert_bijection(source_keys: &[String], module_names: &[String], remapper: KeyRemapper) {
    let mapped = remap_keys(source_keys, remapper);
    let source_names: BTreeSet<&str> = module_names.iter().map(String::as_str).collect();
    let mapped_names: BTreeSet<&str> = mapped.iter().map(String::as_str).collect();
    assert_eq!(source_keys.len(), module_names.len());
    assert_eq!(
        source_names.len(),
        module_names.len(),
        "module paths are unique"
    );
    assert_eq!(
        mapped.len(),
        source_keys.len(),
        "every source key is remapped"
    );
    assert_eq!(
        mapped_names.len(),
        mapped.len(),
        "remapped paths are unique"
    );
    assert_eq!(mapped_names, source_names);
}

#[test]
#[ignore = "requires the MODEL variable; runs the full checkpoint loader on the host Flex backend"]
fn checkpoint_header_and_flex_load_cover_every_module_path() {
    let Some(directory) = resolve_checkpoint() else {
        return;
    };
    let checkpoint = directory.join("model.safetensors");
    let encoder_keys = read_keys("print_encoder_keys.py", &checkpoint, None);
    let decoder_keys = read_keys("print_decoder_keys.py", &checkpoint, Some("model.decoder."));
    assert_eq!(encoder_keys.len(), 487);
    assert_eq!(decoder_keys.len(), 100);

    let device = Device::flex();
    let config = model_config().expect("the checkpoint config resolves");
    let encoder =
        load_encoder(&checkpoint, &device, &config).expect("load encoder weights on Flex");
    let decoder =
        load_decoder(&checkpoint, &device, &config).expect("load decoder weights on Flex");
    let encoder_names = module_names(&encoder);
    let decoder_names = module_names(&decoder);

    assert_bijection(
        &encoder_keys,
        &encoder_names,
        key_remapper("model.encoder.", true),
    );
    assert_bijection(
        &decoder_keys,
        &decoder_names,
        key_remapper("model.decoder.", false),
    );
    assert!(!decoder_names
        .iter()
        .any(|name| name.ends_with("k_proj.bias")));
    assert_eq!(
        decoder_names
            .iter()
            .filter(|name| name.ends_with("embed_tokens.weight"))
            .count(),
        1,
        "the tied output projection has one parameter path"
    );

    let mut renamed_source = decoder_keys.clone();
    let source = renamed_source
        .iter_mut()
        .find(|name| name.ends_with("embed_positions.weight"))
        .expect("position embedding source key exists");
    *source = source.replace("embed_positions", "renamed_positions");
    assert!(std::panic::catch_unwind(|| {
        assert_bijection(
            &renamed_source,
            &decoder_names,
            key_remapper("model.decoder.", false),
        )
    })
    .is_err());

    let mut renamed_module = decoder_names.clone();
    let module_path = renamed_module
        .iter_mut()
        .find(|name| name.ends_with("embed_positions.weight"))
        .expect("position embedding module path exists");
    *module_path = module_path.replace("embed_positions", "renamed_positions");
    assert!(std::panic::catch_unwind(|| {
        assert_bijection(
            &decoder_keys,
            &renamed_module,
            key_remapper("model.decoder.", false),
        )
    })
    .is_err());

    // A synthetic `k_proj.bias` module path must break the proof: the checkpoint has no
    // such tensor (all eight attention key projections are bias-free).
    let mut biased_module = decoder_names.clone();
    let key_projection = biased_module
        .iter_mut()
        .find(|name| name.ends_with("self_attn.k_proj.weight"))
        .expect("self-attention key projection path exists");
    *key_projection = key_projection.replace("k_proj.weight", "k_proj.bias");
    assert!(std::panic::catch_unwind(|| {
        assert_bijection(
            &decoder_keys,
            &biased_module,
            key_remapper("model.decoder.", false),
        )
    })
    .is_err());

    println!(
        "checkpoint: encoder_source_keys={} encoder_module_paths={} decoder_source_keys={} decoder_module_paths={} applied={} unused=0 missing=0 backend=Flex",
        encoder_keys.len(),
        encoder_names.len(),
        decoder_keys.len(),
        decoder_names.len(),
        encoder_names.len() + decoder_names.len(),
    );
}

/// The first element of the symmetric difference between two name sets.
fn first_difference(left: &BTreeSet<String>, right: &BTreeSet<String>) -> Option<String> {
    if let Some(name) = left.difference(right).next() {
        return Some(format!("checkpoint-only {name}"));
    }
    right
        .difference(left)
        .next()
        .map(|name| format!("module-only {name}"))
}

/// Assert that `checkpoint_keys`, remapped by `remapper`, are exactly `module_names`.
fn assert_names_match(
    context: &str,
    checkpoint_keys: &[String],
    module_names: &[String],
    remapper: KeyRemapper,
) {
    let mapped = remap_keys(checkpoint_keys, remapper);
    let mapped_names: BTreeSet<String> = mapped.iter().cloned().collect();
    let module_set: BTreeSet<String> = module_names.iter().cloned().collect();
    if let Some(difference) = first_difference(&mapped_names, &module_set) {
        panic!(
            "{context}: first difference {difference} (checkpoint {} names, module {} names)",
            mapped_names.len(),
            module_set.len()
        );
    }
    assert_eq!(
        mapped.len(),
        checkpoint_keys.len(),
        "{context}: every checkpoint key is remapped"
    );
    assert_eq!(
        mapped_names.len(),
        mapped.len(),
        "{context}: remapped paths are unique"
    );
    assert_eq!(
        module_set.len(),
        module_names.len(),
        "{context}: module paths are unique"
    );
    assert_eq!(
        mapped_names.len(),
        module_set.len(),
        "{context}: equal counts"
    );
    assert_eq!(mapped_names, module_set, "{context}: equal sets");
}

/// The reference's own `state_dict()` keys for `openai/whisper-small`, compared
/// against the module tree the engine builds from the same configuration.
///
/// Nine fields differ from the committed checkpoint (layer counts, head counts,
/// vocabulary, `d_model`, both feed-forward widths and `num_mel_bins`); the
/// module tree is built through the record with all nine. The frontend is not
/// constructed — whisper-small's 80 mel bins are refused by the embedded
/// filterbank by design — so only the encoder and decoder module trees are
/// compared. `proj_out.weight` in the fixture is the tied output projection the
/// reference lists beside the embedding it is tied to; a saved checkpoint stores
/// the weight once and the engine has no separate output-projection module, so
/// the alias is dropped before the comparison (design, "No separate
/// output-projection module").
#[test]
#[ignore = "host Flex backend; reads the committed whisper-small state-name fixture"]
fn second_checkpoint_state_names_match_reference() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fixture = manifest.join("tests/fixtures/second_config/state_names.json");
    let text = std::fs::read_to_string(&fixture).expect("read the second-config fixture");
    let value: serde_json::Value = serde_json::from_str(&text).expect("the fixture parses");
    let keys: Vec<String> = value["state_dict_keys"]
        .as_array()
        .expect("state_dict_keys is an array")
        .iter()
        .map(|key| key.as_str().expect("a state name is a string").to_owned())
        .collect();

    let config = WhisperModelConfig::from_json_file(
        manifest.join("tests/fixtures/whisper-small/config.json"),
    )
    .expect("the whisper-small config parses through the record");
    assert_eq!(config.d_model, 768);
    assert_eq!(config.encoder_layers, 12);
    assert_eq!(config.decoder_layers, 12);
    assert_eq!(config.encoder_attention_heads, 12);
    assert_eq!(config.decoder_attention_heads, 12);
    assert_eq!(config.encoder_ffn_dim, 3072);
    assert_eq!(config.decoder_ffn_dim, 3072);
    assert_eq!(config.vocab_size, 51865);
    assert_eq!(config.num_mel_bins, 80);

    let mut device = Device::flex();
    device
        .configure(FloatDType::F16)
        .expect("configure the Flex device to F16 before building the modules");
    let encoder = WhisperEncoder::new(&device, &config);
    let decoder =
        WhisperDecoder::new(&device, &config).expect("the decoder builds from the record");
    let encoder_names = module_names(&encoder);
    let decoder_names = module_names(&decoder);

    let (encoder_keys, rest): (Vec<String>, Vec<String>) = keys
        .iter()
        .cloned()
        .partition(|key| key.starts_with("model.encoder."));
    let (decoder_keys, other): (Vec<String>, Vec<String>) = rest
        .iter()
        .cloned()
        .partition(|key| key.starts_with("model.decoder."));
    assert_eq!(
        other,
        vec!["proj_out.weight".to_owned()],
        "only the tied output projection is outside the module tree"
    );

    assert_names_match(
        "encoder",
        &encoder_keys,
        &encoder_names,
        key_remapper("model.encoder.", true),
    );
    assert_names_match(
        "decoder",
        &decoder_keys,
        &decoder_names,
        key_remapper("model.decoder.", false),
    );

    assert_eq!(
        encoder_names.len(),
        7 + config.encoder_layers as usize * 15,
        "the engine's encoder module paths are the encoder formula"
    );
    assert_eq!(
        decoder_names.len(),
        4 + config.decoder_layers as usize * 24,
        "the engine's decoder module paths are the decoder formula"
    );
}
