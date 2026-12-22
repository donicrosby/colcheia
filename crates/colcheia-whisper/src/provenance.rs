//! The golden provenance guard against configuration drift.
//!
//! The conformance harness reads its expected shapes from the checkpoint's
//! configuration record, but the golden fixture it compares against was generated
//! from one specific checkpoint. If a checkpoint's `config.json` has a different
//! sha256 than the one the fixture records, the harness is comparing across
//! configurations. [`guard_config_provenance`] refuses that before any forward
//! runs, naming both hashes.
//!
//! The provenance file is `crates/colcheia-whisper-harness/golden/PROVENANCE.json`; the generator records
//! `config_sha256` there beside `model_revision`. Until that field is populated,
//! the guard compares against [`PINNED_CONFIG_SHA256`], the value the change's
//! design pins for the committed checkpoint, so the guard is live before the
//! fixture is regenerated.
//!
//! SHA-256 is implemented here rather than pulled in as a dependency: the crate's
//! dependency set stays minimal, and the digest of the checkpoint's `config.json`
//! is the only hash the engine needs.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

/// The `config.json` sha256 the change's design pins for the committed
/// checkpoint (`openspec/changes/config-driven-model/design.md`, "The golden
/// provenance guards config drift").
pub const PINNED_CONFIG_SHA256: &str =
    "c5b526b3e3cd64cd8940dabb45e8ba726629e22d8ed389c29b552f9140daf04a";

/// Reasons the configuration provenance guard cannot pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProvenanceError {
    /// A file could not be read.
    Io {
        /// The file that could not be read.
        path: PathBuf,
        /// The underlying error.
        message: String,
    },
    /// The provenance file is not valid JSON or a field has the wrong type.
    Json {
        /// The file that failed to parse.
        path: PathBuf,
        /// The underlying error.
        message: String,
    },
    /// The checkpoint's `config.json` sha256 differs from the provenance record.
    Mismatch {
        /// The sha256 the provenance records (or the pinned fallback).
        expected: String,
        /// The sha256 of the checkpoint's `config.json`.
        actual: String,
    },
}

impl fmt::Display for ProvenanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => write!(f, "read {}: {message}", path.display()),
            Self::Json { path, message } => write!(f, "parse {}: {message}", path.display()),
            Self::Mismatch { expected, actual } => write!(
                f,
                "config.json sha256 {actual} does not match the golden provenance's {expected}"
            ),
        }
    }
}

impl std::error::Error for ProvenanceError {}

/// Refuse when the checkpoint's `config.json` sha256 differs from the provenance.
///
/// The expected hash is `config_sha256` in `provenance_path`, falling back to
/// [`PINNED_CONFIG_SHA256`] while the field is absent.
///
/// # Errors
///
/// Returns [`ProvenanceError::Io`] or [`ProvenanceError::Json`] when a file cannot
/// be read or parsed, and [`ProvenanceError::Mismatch`] naming both hashes when the
/// checkpoint's configuration differs from the golden's.
pub fn guard_config_provenance(
    config_path: impl AsRef<Path>,
    provenance_path: impl AsRef<Path>,
) -> Result<(), ProvenanceError> {
    let expected = expected_config_sha256(provenance_path)?;
    let actual = file_sha256(config_path)?;
    if actual != expected {
        return Err(ProvenanceError::Mismatch { expected, actual });
    }
    Ok(())
}

/// The config sha256 the provenance records, or [`PINNED_CONFIG_SHA256`].
///
/// # Errors
///
/// Returns [`ProvenanceError::Io`] or [`ProvenanceError::Json`] when the file
/// cannot be read or parsed.
pub fn expected_config_sha256(
    provenance_path: impl AsRef<Path>,
) -> Result<String, ProvenanceError> {
    let path = provenance_path.as_ref();
    let text = fs::read_to_string(path).map_err(|error| ProvenanceError::Io {
        path: path.to_path_buf(),
        message: error.to_string(),
    })?;
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|error| ProvenanceError::Json {
            path: path.to_path_buf(),
            message: error.to_string(),
        })?;
    Ok(value
        .get("config_sha256")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| PINNED_CONFIG_SHA256.to_owned()))
}

/// The lowercase hex sha256 of a file's bytes.
///
/// # Errors
///
/// Returns [`ProvenanceError::Io`] when the file cannot be read.
pub fn file_sha256(path: impl AsRef<Path>) -> Result<String, ProvenanceError> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|error| ProvenanceError::Io {
        path: path.to_path_buf(),
        message: error.to_string(),
    })?;
    Ok(sha256_hex(&bytes))
}

/// The lowercase hex SHA-256 of `bytes` (FIPS 180-4).
pub fn sha256_hex(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let mut message = bytes.to_vec();
    let bit_length = (bytes.len() as u64).wrapping_mul(8);
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_length.to_be_bytes());

    for chunk in message.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (index, word) in w.iter_mut().take(16).enumerate() {
            *word = u32::from_be_bytes([
                chunk[index * 4],
                chunk[index * 4 + 1],
                chunk[index * 4 + 2],
                chunk[index * 4 + 3],
            ]);
        }
        for index in 16..64 {
            let s0 = w[index - 15].rotate_right(7)
                ^ w[index - 15].rotate_right(18)
                ^ (w[index - 15] >> 3);
            let s1 = w[index - 2].rotate_right(17)
                ^ w[index - 2].rotate_right(19)
                ^ (w[index - 2] >> 10);
            w[index] = w[index - 16]
                .wrapping_add(s0)
                .wrapping_add(w[index - 7])
                .wrapping_add(s1);
        }

        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut h = state[7];
        for index in 0..64 {
            let big_s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choose = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(big_s1)
                .wrapping_add(choose)
                .wrapping_add(K[index])
                .wrapping_add(w[index]);
            let big_s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = big_s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    state.iter().map(|word| format!("{word:08x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The committed checkpoint's `config.json`, verbatim.
    const COMMITTED_CONFIG_JSON: &str =
        include_str!("../tests/fixtures/whisper-large-v3-turbo/config.json");
    /// The committed golden provenance record.
    const COMMITTED_PROVENANCE_JSON: &str =
        include_str!("../../colcheia-whisper-harness/golden/PROVENANCE.json");

    #[test]
    fn sha256_matches_the_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn committed_config_sha256_matches_the_design_pin() {
        assert_eq!(
            sha256_hex(COMMITTED_CONFIG_JSON.as_bytes()),
            PINNED_CONFIG_SHA256
        );
    }

    /// The committed provenance with `config_sha256` removed, as JSON.
    fn provenance_without_config_sha256() -> String {
        let mut value: serde_json::Value = serde_json::from_str(COMMITTED_PROVENANCE_JSON)
            .expect("the committed provenance parses");
        value
            .as_object_mut()
            .expect("the provenance is an object")
            .remove("config_sha256");
        serde_json::to_string(&value).expect("re-serialize the provenance")
    }

    #[test]
    fn expected_sha256_falls_back_to_the_pinned_value_when_the_field_is_absent() {
        let path = temp_file(
            "provenance-without-config-sha256.json",
            &provenance_without_config_sha256(),
        );
        assert_eq!(
            expected_config_sha256(&path).expect("expected sha256"),
            PINNED_CONFIG_SHA256
        );
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn the_fallback_accepts_the_pinned_config_and_refuses_a_drifted_one() {
        let provenance_path = temp_file(
            "provenance-fallback.json",
            &provenance_without_config_sha256(),
        );

        // Acceptance: the committed config's sha256 is the pinned value.
        let committed_config = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/whisper-large-v3-turbo/config.json");
        guard_config_provenance(&committed_config, &provenance_path)
            .expect("the pinned config passes while the field is absent");

        // Refusal: a drifted config is refused naming the pinned hash and its own.
        let mut value: serde_json::Value =
            serde_json::from_str(COMMITTED_CONFIG_JSON).expect("the committed config parses");
        value["d_model"] = serde_json::Value::from(1024u32);
        let altered = serde_json::to_string(&value).expect("re-serialize");
        let config_path = temp_file("drifted-config-fallback.json", &altered);
        let error = guard_config_provenance(&config_path, &provenance_path)
            .expect_err("a drifted config is refused while the field is absent");
        let message = error.to_string();
        assert!(
            message.contains(PINNED_CONFIG_SHA256),
            "the refusal names the pinned hash: {message}"
        );
        assert!(
            message.contains(&sha256_hex(altered.as_bytes())),
            "the refusal names the drifted hash: {message}"
        );

        let _ = fs::remove_file(&provenance_path);
        let _ = fs::remove_file(&config_path);
    }

    #[test]
    fn expected_sha256_uses_the_recorded_field_when_present() {
        // A field value distinct from the pin proves the field, not the
        // fallback, answers.
        let sentinel = "0000000000000000000000000000000000000000000000000000000000000001";
        let mut value: serde_json::Value = serde_json::from_str(COMMITTED_PROVENANCE_JSON)
            .expect("the committed provenance parses");
        value["config_sha256"] = serde_json::Value::from(sentinel);
        let provenance_path = temp_file(
            "provenance-with-field.json",
            &serde_json::to_string(&value).expect("re-serialize"),
        );
        assert_eq!(
            expected_config_sha256(&provenance_path).expect("expected sha256"),
            sentinel
        );

        // The committed config no longer matches: the guard refuses, naming the
        // recorded field's value.
        let committed_config = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/whisper-large-v3-turbo/config.json");
        let error = guard_config_provenance(&committed_config, &provenance_path)
            .expect_err("the committed config differs from the recorded field");
        assert!(
            error.to_string().contains(sentinel),
            "the refusal names the recorded field: {error}"
        );
        let _ = fs::remove_file(&provenance_path);
    }

    #[test]
    fn a_synthetically_altered_config_is_refused_naming_both_hashes() {
        // Mutate the checkpoint's config the way a drift would: one field changed.
        let mut value: serde_json::Value =
            serde_json::from_str(COMMITTED_CONFIG_JSON).expect("the committed config parses");
        value["d_model"] = serde_json::Value::from(1024u32);
        let altered = serde_json::to_string(&value).expect("re-serialize");

        let config_path = temp_file("drifted-config.json", &altered);
        let provenance_path = temp_file("provenance.json", COMMITTED_PROVENANCE_JSON);
        let error = guard_config_provenance(&config_path, &provenance_path)
            .expect_err("a drifted config is refused");
        let _ = fs::remove_file(&config_path);
        let _ = fs::remove_file(&provenance_path);

        let message = error.to_string();
        assert!(
            message.contains(PINNED_CONFIG_SHA256),
            "the error names the expected hash: {message}"
        );
        assert!(
            message.contains(&sha256_hex(altered.as_bytes())),
            "the error names the actual hash: {message}"
        );
        assert_ne!(
            sha256_hex(altered.as_bytes()),
            PINNED_CONFIG_SHA256,
            "the mutation changed the sha256"
        );
    }

    #[test]
    fn the_committed_config_passes_the_guard() {
        let config_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/whisper-large-v3-turbo/config.json");
        let provenance_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../colcheia-whisper-harness/golden/PROVENANCE.json");
        guard_config_provenance(&config_path, &provenance_path)
            .expect("the committed config matches the provenance");
    }

    /// Write `contents` to a uniquely named file under the system temp directory.
    fn temp_file(name: &str, contents: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "colcheia-provenance-{}-{}",
            std::process::id(),
            name
        ));
        fs::write(&path, contents).expect("write the temporary file");
        path
    }
}
