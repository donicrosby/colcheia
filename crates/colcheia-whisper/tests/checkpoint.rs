use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::{Device, Tensor};
use burn_store::burn_pack::{Bytes, DType as PackDType, Tensor as PackTensor};
use burn_store::{KeyRemapper, StoreTensor};
use colcheia_whisper::{load_decoder, load_encoder, WhisperModelConfig};

fn checkpoint_file() -> PathBuf {
    std::env::var_os("WHISPER_CHECKPOINT")
        .map(PathBuf::from)
        .expect("set WHISPER_CHECKPOINT to the checkpoint directory")
        .join("model.safetensors")
}

fn model_config() -> WhisperModelConfig {
    let directory = std::env::var_os("WHISPER_CHECKPOINT")
        .map(PathBuf::from)
        .expect("set WHISPER_CHECKPOINT to the checkpoint directory");
    WhisperModelConfig::from_checkpoint_dir(&directory).expect("the committed config parses")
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
#[ignore = "requires WHISPER_CHECKPOINT; runs the full checkpoint loader on the host Flex backend"]
fn checkpoint_header_and_flex_load_cover_every_module_path() {
    let checkpoint = checkpoint_file();
    let encoder_keys = read_keys("print_encoder_keys.py", &checkpoint, None);
    let decoder_keys = read_keys("print_decoder_keys.py", &checkpoint, Some("model.decoder."));
    assert_eq!(encoder_keys.len(), 487);
    assert_eq!(decoder_keys.len(), 100);

    let device = Device::flex();
    let encoder =
        load_encoder(&checkpoint, &device, &model_config()).expect("load encoder weights on Flex");
    let decoder =
        load_decoder(&checkpoint, &device, &model_config()).expect("load decoder weights on Flex");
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
