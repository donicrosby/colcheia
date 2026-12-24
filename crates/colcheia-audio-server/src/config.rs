//! Settled startup configuration for the serving binary.
//!
//! Every input arrives by long flag or by its mirrored environment variable,
//! the flag winning over the variable over the default. The authentication
//! token stays environment-only — a flag's value is visible in the process
//! list — and the model home is not an input of this crate at all: the
//! executor resolves it from the hub's cache variables when it settles a
//! remote source.

use std::fmt;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use clap::Parser;
use colcheia_executor::{CheckpointSource, Revision};

/// The variable carrying the model input: a remote reference (`org/name`) or
/// a local directory.
pub const MODEL_VAR: &str = "MODEL";
/// The variable carrying the engine type, required with a local directory.
pub const ENGINE_VAR: &str = "ENGINE";
/// The variable carrying the optional revision pin.
pub const REVISION_VAR: &str = "REVISION";
/// The variable carrying the bind address.
pub const BIND_VAR: &str = "COLCHEIA_BIND";
/// The variable carrying the bearer token; environment-only, never a flag.
pub const TOKEN_VAR: &str = "COLCHEIA_API_TOKEN";
/// The variable carrying the voice-activity detector's weights.
pub const DETECTOR_WEIGHTS_VAR: &str = "VOICE_ACTIVITY_BASELINE_WEIGHTS";

/// The default bind address: loopback on an unprivileged port.
pub const DEFAULT_BIND: SocketAddr = SocketAddr::V4(std::net::SocketAddrV4::new(
    std::net::Ipv4Addr::LOCALHOST,
    8000,
));

/// The serving binary's configuration: one field per input, each settable by
/// long flag or by its mirrored environment variable.
#[derive(Parser, Debug, Clone)]
#[command(
    name = "colcheia-audio-server",
    about = "The OpenAI-compatible audio transcription server."
)]
pub struct Config {
    /// The model input: a remote reference (`org/name`) or a local directory.
    #[arg(long, env = MODEL_VAR)]
    pub model: String,

    /// The engine type: required with a local directory, which carries no
    /// statement of which engine reads it; with a remote reference the
    /// architecture resolves from the checkpoint's own configuration, unless
    /// an engine is named explicitly.
    #[arg(long, env = ENGINE_VAR)]
    pub engine: Option<String>,

    /// The revision pin: a full commit sha or a tag name, taken exactly as
    /// given; the latest revision when unset. A pin takes a remote reference
    /// only — a local directory names its revision no further.
    #[arg(long, env = REVISION_VAR)]
    pub revision: Option<String>,

    /// The voice-activity detector's weights, resolved beside a local
    /// checkpoint directory or fetched with a remote reference.
    #[arg(long, env = DETECTOR_WEIGHTS_VAR)]
    pub detector_weights: PathBuf,

    /// The address the server binds; a bind beyond loopback requires a token.
    #[arg(long, env = BIND_VAR, default_value_t = DEFAULT_BIND)]
    pub bind: SocketAddr,

    /// The authentication token; environment-only, never a flag.
    #[arg(skip)]
    pub api_token: Option<String>,
}

impl Config {
    /// Parse `argv`, then settle the environment-only inputs.
    pub fn parse_args(argv: Vec<String>) -> Result<Self, clap::Error> {
        let mut config = Self::try_parse_from(argv)?;
        config.api_token = std::env::var(TOKEN_VAR)
            .ok()
            .filter(|token| !token.is_empty());
        Ok(config)
    }

    /// Map the model inputs to the executor's typed checkpoint source: a
    /// local directory to `Local { path }`, a remote reference to
    /// `Remote { reference, revision }` with the pin carried exactly as
    /// given.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::MissingEngine`] when the model input is a local
    /// directory and no engine names the engine that reads it;
    /// [`ConfigError::UnparseableReference`] when it is neither an existing
    /// directory nor a plain `org/name` reference;
    /// [`ConfigError::InvalidRevision`] when a pin is neither a full commit
    /// sha nor a tag name; [`ConfigError::RevisionWithLocalDirectory`] when a
    /// pin is carried against a local directory. Every refusal names the
    /// failing input only and is raised before any device opens.
    pub fn model_inputs(&self) -> Result<ModelInputs, ConfigError> {
        if Path::new(&self.model).is_dir() {
            let engine = self.engine.clone().ok_or(ConfigError::MissingEngine)?;
            if self.revision.is_some() {
                return Err(ConfigError::RevisionWithLocalDirectory);
            }
            return Ok(ModelInputs {
                source: CheckpointSource::Local {
                    path: PathBuf::from(&self.model),
                },
                engine: Some(engine),
            });
        }
        let reference = remote_reference(&self.model)?;
        let revision = match self.revision.as_deref() {
            None => Revision::Latest,
            Some(pin) => Revision::Pinned(valid_pin(pin)?),
        };
        Ok(ModelInputs {
            source: CheckpointSource::Remote {
                reference,
                revision,
            },
            engine: self.engine.clone(),
        })
    }

    /// The settled exposure rule: a bind beyond loopback requires the token.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::ExposureWithoutAuthentication`] when the bind
    /// is not loopback and no token is configured. The rule applies to the
    /// resolved value whatever its source.
    pub fn ensure_authenticated_if_exposed(&self) -> Result<(), ConfigError> {
        if self.bind.ip().is_loopback() || self.api_token.is_some() {
            return Ok(());
        }
        Err(ConfigError::ExposureWithoutAuthentication { bind: self.bind })
    }
}

/// The settled model inputs: the typed checkpoint source the executor
/// resolves, and the engine pick when one was named.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInputs {
    pub source: CheckpointSource,
    pub engine: Option<String>,
}

/// Why the configuration was refused.
#[derive(Debug)]
pub enum ConfigError {
    /// A local directory carries no statement of which engine reads it.
    MissingEngine,
    /// The model input is neither an existing directory nor a plain
    /// `org/name` reference.
    UnparseableReference { value: String },
    /// A pin is neither a full commit sha nor a tag name.
    InvalidRevision { value: String },
    /// A pin names a revision of a remote reference; a local directory needs
    /// no pin.
    RevisionWithLocalDirectory,
    /// A bind beyond loopback requires the token, from the environment.
    ExposureWithoutAuthentication { bind: SocketAddr },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEngine => write!(
                f,
                "the engine input is required with a local model directory: pass --engine or set {ENGINE_VAR}"
            ),
            Self::UnparseableReference { value } => write!(
                f,
                "the model input {value:?} is neither an existing local directory nor a remote reference (org/name)"
            ),
            Self::InvalidRevision { value } => write!(
                f,
                "the revision input {value:?} is neither a full commit sha nor a tag name"
            ),
            Self::RevisionWithLocalDirectory => write!(
                f,
                "the revision input takes a remote reference only: a local directory names no pin"
            ),
            Self::ExposureWithoutAuthentication { bind } => write!(
                f,
                "refusing to bind {bind} without {TOKEN_VAR}: a non-loopback bind requires a bearer token"
            ),
        }
    }
}

impl std::error::Error for ConfigError {}

/// The serving-side mirror of the hub loader's reference rule: a plain
/// `org/name` pair whose components carry nothing the loader must refuse
/// later. Anything else is refused here — before any device opens — never
/// sanitized into a guess.
fn remote_reference(input: &str) -> Result<String, ConfigError> {
    let mut segments = input.split('/');
    match (segments.next(), segments.next(), segments.next()) {
        (Some(owner), Some(name), None)
            if is_plain_component(owner) && is_plain_component(name) =>
        {
            Ok(input.to_string())
        }
        _ => Err(ConfigError::UnparseableReference {
            value: input.to_string(),
        }),
    }
}

/// The hub loader's plain-component rule, mirrored so the configuration
/// refuses an unsafe reference at startup instead of at the first fetch.
fn is_plain_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && !component.starts_with('-')
        && !component.contains('\\')
        && !component.bytes().any(|byte| byte.is_ascii_control())
}

/// Validate a pinned revision: a full commit sha or a tag name — the git
/// tag-format subset below — taken exactly as given. A branch name cannot be
/// told from a tag locally, and the pin contract names tags and shas only,
/// so anything else is refused before any device opens, never sanitized.
fn valid_pin(pin: &str) -> Result<String, ConfigError> {
    let full_sha = pin.len() == 64 && pin.bytes().all(|byte| byte.is_ascii_hexdigit());
    if full_sha || is_tag_name(pin) {
        return Ok(pin.to_string());
    }
    Err(ConfigError::InvalidRevision {
        value: pin.to_string(),
    })
}

/// The git tag-format subset a pin's tag form must satisfy: git
/// check-ref-format's rules for a name under `refs/tags/`, slashes allowed
/// for hierarchical grouping.
fn is_tag_name(pin: &str) -> bool {
    !pin.is_empty()
        && pin != "@"
        && !pin.contains("..")
        && !pin.contains("@{")
        && !pin.contains('\\')
        && !pin.starts_with('-')
        && !pin.starts_with('/')
        && !pin.ends_with('/')
        && !pin.ends_with('.')
        && !pin.ends_with(".lock")
        && !pin
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
        && !pin
            .chars()
            .any(|character| matches!(character, '~' | '^' | ':' | '?' | '*' | '['))
        && pin.split('/').all(|component| {
            !component.is_empty() && !component.starts_with('.') && !component.ends_with(".lock")
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROGRAM: &str = "colcheia-audio-server";

    fn argv(arguments: &[&str]) -> Vec<String> {
        std::iter::once(PROGRAM.to_string())
            .chain(arguments.iter().map(|argument| argument.to_string()))
            .collect()
    }

    fn config_with(arguments: &[&str]) -> Config {
        let mut all = vec![
            "--model",
            "org/model",
            "--detector-weights",
            "weights.safetensors",
        ];
        all.extend_from_slice(arguments);
        Config::parse_args(argv(&all)).expect("the arguments parse")
    }

    #[test]
    fn a_local_directory_without_an_engine_is_refused() {
        let config = Config::parse_args(argv(&[
            "--model",
            env!("CARGO_MANIFEST_DIR"),
            "--detector-weights",
            "weights.safetensors",
        ]))
        .expect("the arguments parse");
        assert!(matches!(
            config.model_inputs(),
            Err(ConfigError::MissingEngine)
        ));
    }

    #[test]
    fn a_plain_reference_passes_the_component_rule() {
        assert_eq!(
            remote_reference("openai/whisper-large-v3-turbo").expect("a plain reference"),
            "openai/whisper-large-v3-turbo"
        );
    }

    #[test]
    fn a_reference_that_is_not_a_plain_pair_is_refused() {
        for input in [
            "", "no-slash", "a/b/c", "/name", "owner/", "../up", "a\\b/c",
        ] {
            assert!(
                matches!(
                    remote_reference(input),
                    Err(ConfigError::UnparseableReference { .. })
                ),
                "{input:?} is refused: not a plain org/name pair"
            );
        }
    }

    #[test]
    fn a_full_sha_maps_to_the_pin_as_given() {
        let sha = "a".repeat(64);
        assert_eq!(valid_pin(&sha).expect("a full sha"), sha);
    }

    #[test]
    fn a_tag_maps_to_the_pin_as_given() {
        for tag in ["v1.0.0", "release/1.0", "2026-12-23"] {
            assert_eq!(valid_pin(tag).expect("a tag name"), tag);
        }
    }

    #[test]
    fn a_pin_that_is_neither_a_sha_nor_a_tag_is_refused() {
        for pin in [
            "",
            "-x",
            "../evil",
            "a@{b}",
            "with space",
            "til~de",
            "car^et",
            "a:b",
            "star*y",
            "bra[cket",
            ".dot",
            "ends.",
            "main~2",
        ] {
            assert!(
                matches!(valid_pin(pin), Err(ConfigError::InvalidRevision { .. })),
                "{pin:?} is refused: neither a full sha nor a tag name"
            );
        }
    }
}
