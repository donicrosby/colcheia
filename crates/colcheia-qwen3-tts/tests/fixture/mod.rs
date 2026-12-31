//! A synthetic checkpoint the checkpoint tests load.
//!
//! The record's CustomVoice 0.6B configuration files are copied from the
//! crate's fixtures, so the record the loader reads is the real one. The two
//! safetensors files are written here: each header carries one entry per
//! tensor of the record's own inventory, with the dtype and shape the
//! derivation gives it and a payload extent of the bytes that shape needs.
//!
//! The payload extent is left sparse — the header is written and the file is
//! extended to its full length, so no byte of payload is materialized on
//! disk. The loader reads headers and nothing else, which is what these tests
//! exercise, and the file stays a valid safetensors file for the format's own
//! reader.
#![allow(dead_code)] // the module is compiled into every checkpoint test

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use colcheia_qwen3_tts::checkpoint::{
    DerivedTensor, Qwen3TtsCheckpoint, TALKER_WEIGHTS_FILE, TOKENIZER_WEIGHTS_FILE,
};
use colcheia_qwen3_tts::config::Qwen3TtsConfig;
use safetensors::tensor::Dtype;

/// The crate's CustomVoice 0.6B configuration fixtures.
const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/custom-voice-0.6b"
);

/// One entry of a synthetic header: its name, its dtype and its shape.
pub type Entry = (String, Dtype, Vec<usize>);

static SEQUENCE: AtomicUsize = AtomicUsize::new(0);

/// A checkpoint directory under the system temp directory, removed on drop.
pub struct SyntheticCheckpoint {
    root: PathBuf,
}

impl SyntheticCheckpoint {
    /// A directory holding the record's configuration files and both weights
    /// files, each header carrying the record's inventory.
    pub fn complete() -> (Self, Qwen3TtsConfig) {
        let checkpoint = Self::empty();
        let config = checkpoint.config();
        let (talker, tokenizer) = derived(&config);
        write_header(&checkpoint.talker_weights(), &talker);
        write_header(&checkpoint.tokenizer_weights(), &tokenizer);
        (checkpoint, config)
    }

    /// A directory holding the record's configuration files and both weights
    /// files, each header carrying exactly the entries given.
    pub fn from_headers(talker: &[Entry], tokenizer: &[Entry]) -> (Self, Qwen3TtsConfig) {
        let checkpoint = Self::empty();
        let config = checkpoint.config();
        write_header(&checkpoint.talker_weights(), talker);
        write_header(&checkpoint.tokenizer_weights(), tokenizer);
        (checkpoint, config)
    }

    /// A directory holding the record's configuration files and no weights.
    pub fn empty() -> Self {
        let root = std::env::temp_dir().join(format!(
            "colcheia-qwen3-tts-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("speech_tokenizer")).expect("create the checkpoint directory");
        for file in ["config.json", "generation_config.json"] {
            fs::copy(Path::new(FIXTURES).join(file), root.join(file))
                .unwrap_or_else(|error| panic!("copy the fixture {file}: {error}"));
        }
        fs::copy(
            Path::new(FIXTURES).join("speech_tokenizer/config.json"),
            root.join("speech_tokenizer/config.json"),
        )
        .expect("copy the tokenizer configuration fixture");

        Self { root }
    }

    /// The directory the checkpoint's files live in.
    pub fn path(&self) -> &Path {
        &self.root
    }

    /// The record the directory's configuration files describe.
    pub fn config(&self) -> Qwen3TtsConfig {
        Qwen3TtsConfig::from_checkpoint_dir(&self.root).expect("read the fixture record")
    }

    /// The talker's weights file.
    pub fn talker_weights(&self) -> PathBuf {
        self.root.join(TALKER_WEIGHTS_FILE)
    }

    /// The tokenizer's weights file.
    pub fn tokenizer_weights(&self) -> PathBuf {
        self.root.join(TOKENIZER_WEIGHTS_FILE)
    }
}

impl Drop for SyntheticCheckpoint {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// The entries the loader derives for each weights file.
pub fn derived(config: &Qwen3TtsConfig) -> (Vec<Entry>, Vec<Entry>) {
    let convert = |tensors: Vec<DerivedTensor>| {
        tensors
            .into_iter()
            .map(|tensor| (tensor.name, tensor.dtype, tensor.shape))
            .collect()
    };
    let (talker, tokenizer) = Qwen3TtsCheckpoint::inventory(config);
    (convert(talker), convert(tokenizer))
}

/// Write a safetensors file holding exactly the entries given.
pub fn write_header(path: &Path, entries: &[Entry]) {
    write_header_with(path, entries, None);
}

/// Write a safetensors file holding the entries given and, where a caller
/// gives one, the header's metadata entry, which belongs to no tensor.
pub fn write_header_with(path: &Path, entries: &[Entry], metadata: Option<serde_json::Value>) {
    let mut object = serde_json::Map::new();
    if let Some(metadata) = metadata {
        object.insert("__metadata__".to_owned(), metadata);
    }
    let mut cursor = 0_usize;
    for (name, dtype, shape) in entries {
        let extent = payload_bytes(*dtype, shape);
        let mut entry = serde_json::Map::new();
        entry.insert(
            "dtype".to_owned(),
            serde_json::to_value(dtype).expect("serialize a dtype"),
        );
        entry.insert("shape".to_owned(), serde_json::json!(shape));
        entry.insert(
            "data_offsets".to_owned(),
            serde_json::json!([cursor, cursor + extent]),
        );
        cursor += extent;
        object.insert(name.clone(), serde_json::Value::Object(entry));
    }

    let header =
        serde_json::to_vec(&serde_json::Value::Object(object)).expect("serialize a header");
    let mut file =
        File::create(path).unwrap_or_else(|error| panic!("create {}: {error}", path.display()));
    file.write_all(&(header.len() as u64).to_le_bytes())
        .expect("write the header length");
    file.write_all(&header).expect("write the header");
    file.set_len((8 + header.len() + cursor) as u64)
        .expect("extend the file to its payload extent");
}

/// The bytes one tensor of `dtype` and `shape` occupies.
fn payload_bytes(dtype: Dtype, shape: &[usize]) -> usize {
    let elements: usize = shape.iter().product();
    match dtype {
        Dtype::BF16 => elements * 2,
        Dtype::F32 => elements * 4,
        other => panic!("the inventory holds no {other:?} tensor"),
    }
}

/// The entries in name order.
pub fn sorted(mut entries: Vec<Entry>) -> Vec<Entry> {
    entries.sort();
    entries
}

/// The entries a committed header snapshot names, in name order.
pub fn read_snapshot(path: &Path) -> Vec<Entry> {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let object: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()));

    let mut entries = Vec::new();
    for (name, value) in object {
        let dtype: Dtype = serde_json::from_value(
            value
                .get("dtype")
                .cloned()
                .unwrap_or_else(|| panic!("{name} names no dtype")),
        )
        .unwrap_or_else(|error| panic!("{name} names a dtype: {error}"));
        let shape: Vec<usize> = serde_json::from_value(
            value
                .get("shape")
                .cloned()
                .unwrap_or_else(|| panic!("{name} names no shape")),
        )
        .unwrap_or_else(|error| panic!("{name} names a shape: {error}"));
        entries.push((name, dtype, shape));
    }

    sorted(entries)
}

/// The snapshot text for a set of entries: the key names, dtypes and shapes
/// of a weights file, and no tensor byte.
pub fn snapshot(entries: &[Entry]) -> String {
    let mut object = serde_json::Map::new();
    for (name, dtype, shape) in sorted(entries.to_vec()) {
        object.insert(
            name,
            serde_json::json!({
                "dtype": serde_json::to_value(dtype).expect("serialize a dtype"),
                "shape": shape,
            }),
        );
    }

    let mut text = serde_json::to_string_pretty(&serde_json::Value::Object(object))
        .expect("serialize a snapshot");
    text.push('\n');
    text
}

/// The crate's text-tokenizer fixture: a synthetic vocabulary, its merge order,
/// its special tokens and the reference processor's ids.
const TOKENIZER_FIXTURES: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/text-tokenizer");

/// The checkpoint files a text tokenizer reads.
pub const TOKENIZER_FILES: [&str; 3] = ["vocab.json", "merges.txt", "tokenizer_config.json"];

static TOKENIZERS: AtomicUsize = AtomicUsize::new(0);

/// A checkpoint directory holding the fixture's record and text tokenizer.
pub struct SyntheticTokenizer {
    root: PathBuf,
}

impl SyntheticTokenizer {
    /// A directory holding the fixture's record and tokenizer files.
    pub fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "colcheia-qwen3-tts-tokenizer-{}-{}",
            std::process::id(),
            TOKENIZERS.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("speech_tokenizer")).expect("create the checkpoint directory");
        let files = [
            "config.json",
            "generation_config.json",
            "speech_tokenizer/config.json",
        ]
        .into_iter()
        .chain(TOKENIZER_FILES);
        for file in files {
            fs::copy(Path::new(TOKENIZER_FIXTURES).join(file), root.join(file))
                .unwrap_or_else(|error| panic!("copy the fixture {file}: {error}"));
        }
        Self { root }
    }

    /// Removes a tokenizer file, so the missing-file refusal can be proved.
    pub fn without(self, file: &str) -> Self {
        fs::remove_file(self.root.join(file)).expect("remove the tokenizer file");
        self
    }

    /// Rewrites the record's position limit, so the length refusal can be
    /// proved without a long input.
    pub fn with_position_limit(self, limit: usize) -> Self {
        self.rewrite_record(|record| {
            record["talker_config"]["max_position_embeddings"] = serde_json::json!(limit);
        })
    }

    /// Rewrites one of the record's text ids, so the disagreement refusal can be
    /// proved.
    pub fn with_record_id(self, field: &str, value: usize) -> Self {
        self.rewrite_record(|record| record[field] = serde_json::json!(value))
    }

    fn rewrite_record(self, rewrite: impl FnOnce(&mut serde_json::Value)) -> Self {
        let path = self.root.join("config.json");
        let mut record: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).expect("read the fixture record"))
                .expect("parse the fixture record");
        rewrite(&mut record);
        fs::write(
            &path,
            serde_json::to_string(&record).expect("serialize the fixture record"),
        )
        .expect("write the fixture record");
        self
    }

    /// The directory the checkpoint's files live in.
    pub fn path(&self) -> &Path {
        &self.root
    }

    /// The record the directory's configuration files describe.
    pub fn config(&self) -> Qwen3TtsConfig {
        Qwen3TtsConfig::from_checkpoint_dir(&self.root).expect("read the fixture record")
    }
}

impl Drop for SyntheticTokenizer {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// The reference processor's ids for one of the fixture's texts.
pub fn reference(text: &str) -> Vec<u32> {
    let prompts = reference_prompts();
    prompts
        .iter()
        .find(|prompt| prompt["text"] == text)
        .unwrap_or_else(|| panic!("no reference ids for {text:?}"))["ids"]
        .as_array()
        .expect("the reference ids")
        .iter()
        .map(|id| id.as_u64().expect("a token id") as u32)
        .collect()
}

/// Every text the fixture proves, in the order the fixture lists them.
pub fn reference_texts() -> Vec<String> {
    reference_prompts()
        .iter()
        .map(|prompt| {
            prompt["text"]
                .as_str()
                .expect("a reference text")
                .to_string()
        })
        .collect()
}

fn reference_prompts() -> Vec<serde_json::Value> {
    let document: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(Path::new(TOKENIZER_FIXTURES).join("reference.json"))
            .expect("read the reference ids"),
    )
    .expect("parse the reference ids");
    document["prompts"]
        .as_array()
        .expect("the reference prompts")
        .clone()
}
