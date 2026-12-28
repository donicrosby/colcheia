//! Settled startup configuration for the serving binary.
//!
//! Every input arrives by long flag or by its mirrored environment variable,
//! the flag winning over the variable over the default. The authentication
//! token stays environment-only — a flag's value is visible in the process
//! list — and the model home is not an input of this crate at all: the
//! executor resolves it from the hub's cache variables when it settles a
//! remote source.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use clap::Parser;
use colcheia_executor::{
    parse_detector_weights_source, CheckpointSource, DetectorWeightsError, DetectorWeightsSource,
    Revision,
};
use tokio::sync::Semaphore;

use crate::admit::AdmissionLimits;
use crate::intake::IntakeLimits;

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
/// The variable carrying the bounded queue's capacity, in waiting requests.
pub const QUEUE_CAPACITY_VAR: &str = "COLCHEIA_QUEUE_CAPACITY";
/// The variable carrying the queue-wait deadline, in seconds.
pub const QUEUE_WAIT_VAR: &str = "COLCHEIA_QUEUE_WAIT_SECS";
/// The variable carrying the inference deadline, in seconds.
pub const INFERENCE_DEADLINE_VAR: &str = "COLCHEIA_INFERENCE_DEADLINE_SECS";
/// The variable carrying one response write's deadline, in seconds.
pub const WRITE_DEADLINE_VAR: &str = "COLCHEIA_WRITE_DEADLINE_SECS";
/// The variable carrying one upload's deadline, in seconds.
pub const UPLOAD_DEADLINE_VAR: &str = "COLCHEIA_UPLOAD_DEADLINE_SECS";
/// The variable carrying the voice-activity detector's weights.
pub const DETECTOR_WEIGHTS_VAR: &str = "VOICE_ACTIVITY_BASELINE_WEIGHTS";
/// The variable carrying the revision pin for the detector weights' hub and
/// git forms.
pub const DETECTOR_REVISION_VAR: &str = "VOICE_ACTIVITY_BASELINE_REVISION";
/// The variable carrying the logit-margins capture record's path.
pub const LOGIT_MARGINS_VAR: &str = "COLCHEIA_LOGIT_MARGINS";

/// The default bind address: loopback on an unprivileged port.
pub const DEFAULT_BIND: SocketAddr = SocketAddr::V4(std::net::SocketAddrV4::new(
    std::net::Ipv4Addr::LOCALHOST,
    8000,
));

/// The measured detector weights file's upstream repository.
pub const DEFAULT_DETECTOR_WEIGHTS_URL: &str = "https://github.com/SYSTRAN/faster-whisper";
/// The commit the measured detector weights file is pinned to: a commit names
/// its tree, and the tree names the file.
pub const DEFAULT_DETECTOR_WEIGHTS_COMMIT: &str = "65882eee9f5cdbeeb2d877f1131d48cf241b327d";
/// The measured detector weights file's path in its upstream repository.
pub const DEFAULT_DETECTOR_WEIGHTS_PATH: &str = "faster_whisper/assets/silero_vad_v6.onnx";

/// The default detector-weights reference: the measured file as a git
/// reference at its pinned commit.
fn default_detector_weights() -> String {
    format!(
        "git+{}#{}:{}",
        DEFAULT_DETECTOR_WEIGHTS_URL,
        DEFAULT_DETECTOR_WEIGHTS_COMMIT,
        DEFAULT_DETECTOR_WEIGHTS_PATH
    )
}

/// The serving binary's configuration: one field per input, each settable by
/// long flag or by its mirrored environment variable.
#[derive(Parser, Clone)]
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

    /// The revision pin, taken exactly as given; the latest revision when
    /// unset. The executor's resolve refuses a pin the pin contract does not
    /// name — a full commit sha or a tag name — before any device opens. A
    /// pin takes a remote reference only — a local directory names its
    /// revision no further.
    #[arg(long, env = REVISION_VAR)]
    pub revision: Option<String>,

    /// The voice-activity detector's weights: a local file path, a hub
    /// reference (`org/name:file`), a git reference
    /// (`git+<url>#<revision>:<path>`), or a release asset
    /// (`release:<owner>/<repository>#<tag>:<asset>`). Unset settles the
    /// measured file as a git reference at its pinned commit: the repository
    /// [`DEFAULT_DETECTOR_WEIGHTS_URL`], commit [`DEFAULT_DETECTOR_WEIGHTS_COMMIT`],
    /// path [`DEFAULT_DETECTOR_WEIGHTS_PATH`].
    #[arg(long, env = DETECTOR_WEIGHTS_VAR, default_value_t = default_detector_weights())]
    pub detector_weights: String,

    /// The revision pin for the detector weights' hub and git forms, taken
    /// exactly as given; the release form ignores it. Unset leaves an
    /// operator-supplied hub reference at the latest revision, and a git
    /// reference at the revision its URL fragment names.
    #[arg(long, env = DETECTOR_REVISION_VAR)]
    pub detector_revision: Option<String>,

    /// The address the server binds; a bind beyond loopback requires a token.
    #[arg(long, env = BIND_VAR, default_value_t = DEFAULT_BIND)]
    pub bind: SocketAddr,

    /// The authentication token; environment-only, never a flag.
    #[arg(skip)]
    pub api_token: Option<String>,

    /// Path of the logit-margins capture record the decode writes per window.
    #[arg(long, env = LOGIT_MARGINS_VAR, value_name = "PATH")]
    pub logit_margins: Option<PathBuf>,

    /// The bounded queue's capacity, in waiting requests; unset settles
    /// [`AdmissionLimits::QUEUE_CAPACITY`]. Environment-only, never a flag.
    #[arg(skip)]
    pub queue_capacity: Option<String>,

    /// The queue-wait deadline, in seconds; unset settles
    /// [`AdmissionLimits::MAX_QUEUE_WAIT`]. Environment-only, never a flag.
    #[arg(skip)]
    pub queue_wait: Option<String>,

    /// The inference deadline, in seconds; unset settles
    /// [`AdmissionLimits::MAX_INFERENCE`]. Environment-only, never a flag.
    #[arg(skip)]
    pub inference_deadline: Option<String>,

    /// One response write's deadline, in seconds; unset settles
    /// [`AdmissionLimits::MAX_WRITE`]. Environment-only, never a flag.
    #[arg(skip)]
    pub write_deadline: Option<String>,

    /// One upload's deadline, in seconds; unset settles
    /// [`IntakeLimits::DEFAULT_MAX_INTAKE_SECONDS`]. Environment-only, never
    /// a flag.
    #[arg(skip)]
    pub upload_deadline: Option<String>,
}

impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Config")
            .field("model", &self.model)
            .field("engine", &self.engine)
            .field("revision", &self.revision)
            .field("detector_weights", &self.detector_weights)
            .field("detector_revision", &self.detector_revision)
            .field("bind", &self.bind)
            .field("api_token", &self.api_token.as_ref().map(|_| "[redacted]"))
            .field("logit_margins", &self.logit_margins)
            .field("queue_capacity", &self.queue_capacity)
            .field("queue_wait", &self.queue_wait)
            .field("inference_deadline", &self.inference_deadline)
            .field("write_deadline", &self.write_deadline)
            .field("upload_deadline", &self.upload_deadline)
            .finish()
    }
}

impl Config {
    /// Parse `argv`, then settle the environment-only inputs.
    pub fn parse_args(argv: Vec<String>) -> Result<Self, clap::Error> {
        let mut config = Self::try_parse_from(argv)?;
        config.api_token = read_variable(TOKEN_VAR);
        config.queue_capacity = read_limit(QUEUE_CAPACITY_VAR);
        config.queue_wait = read_limit(QUEUE_WAIT_VAR);
        config.inference_deadline = read_limit(INFERENCE_DEADLINE_VAR);
        config.write_deadline = read_limit(WRITE_DEADLINE_VAR);
        config.upload_deadline = read_limit(UPLOAD_DEADLINE_VAR);
        Ok(config)
    }

    /// Map the model inputs to the executor's typed checkpoint source: a
    /// local directory to `Local { path }`, a remote reference to
    /// `Remote { reference, revision }` with the pin carried exactly as
    /// given. The pin contract itself — a full commit sha or a tag name —
    /// is the executor's resolve's rule, refused there before any device
    /// opens.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::MissingEngine`] when the model input is a local
    /// directory and no engine names the engine that reads it;
    /// [`ConfigError::UnparseableReference`] when it is neither an existing
    /// directory nor a plain `org/name` reference;
    /// [`ConfigError::RevisionWithLocalDirectory`] when a pin is carried
    /// against a local directory. Every refusal names the failing input only
    /// and is raised before any device opens.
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
            Some(pin) => Revision::Pinned(pin.to_string()),
        };
        Ok(ModelInputs {
            source: CheckpointSource::Remote {
                reference,
                revision,
            },
            engine: self.engine.clone(),
        })
    }

    /// The detector weights' settled source, parsed through the executor's
    /// grammar: a local file, a hub reference, a git reference, or a release
    /// asset.
    ///
    /// The revision pin applies to the hub and git forms: it pins a hub
    /// reference and supplies a git reference's revision when the fragment
    /// leaves it empty. The release form ignores the revision, and a local
    /// path carries none.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::EmptyDetectorRevision`] when the revision
    /// variable is set to an empty value, and
    /// [`ConfigError::InvalidDetectorWeightsReference`] when the reference
    /// matches no source form or its parts do not parse.
    pub fn detector_weights_source(&self) -> Result<DetectorWeightsSource, ConfigError> {
        if self.detector_revision.as_deref() == Some("") {
            return Err(ConfigError::EmptyDetectorRevision);
        }
        parse_detector_weights_source(&self.detector_weights, self.detector_revision.as_deref())
            .map_err(|source| ConfigError::InvalidDetectorWeightsReference { source })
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

    /// The settled admission limits: the queue's capacity and the queue-wait,
    /// inference and per-write deadlines, each read from its variable; an
    /// unset variable settles the production constant.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidLimit`] when a variable carries a value
    /// that is not a positive whole number of seconds — a positive count for
    /// the queue's capacity — or a whole number the limit's consumer cannot
    /// represent: a capacity past the sync semaphore's permit ceiling, a
    /// deadline past the instant arithmetic.
    pub fn admission_limits(&self) -> Result<AdmissionLimits, ConfigError> {
        Ok(AdmissionLimits {
            queue_capacity: bounded_capacity(
                self.queue_capacity.as_deref(),
                QUEUE_CAPACITY_VAR,
                AdmissionLimits::QUEUE_CAPACITY as u64,
            )?,
            max_queue_wait: bounded_deadline(
                self.queue_wait.as_deref(),
                QUEUE_WAIT_VAR,
                AdmissionLimits::MAX_QUEUE_WAIT.as_secs(),
            )?,
            max_inference: bounded_deadline(
                self.inference_deadline.as_deref(),
                INFERENCE_DEADLINE_VAR,
                AdmissionLimits::MAX_INFERENCE.as_secs(),
            )?,
            max_write: bounded_deadline(
                self.write_deadline.as_deref(),
                WRITE_DEADLINE_VAR,
                AdmissionLimits::MAX_WRITE.as_secs(),
            )?,
        })
    }

    /// The settled intake limits: the request-shape caps are not inputs and
    /// keep their production values; the upload deadline reads its variable,
    /// an unset variable settling the production default.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidLimit`] when the upload-deadline
    /// variable carries a value that is not a positive whole number of
    /// seconds, or one past the instant arithmetic the deadline adds to.
    pub fn intake_limits(&self) -> Result<IntakeLimits, ConfigError> {
        let upload_deadline = bounded_deadline(
            self.upload_deadline.as_deref(),
            UPLOAD_DEADLINE_VAR,
            IntakeLimits::DEFAULT_MAX_INTAKE_SECONDS as u64,
        )?;
        Ok(IntakeLimits {
            max_intake_seconds: upload_deadline.as_secs() as f64,
            ..IntakeLimits::default()
        })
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
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// A local directory carries no statement of which engine reads it.
    #[error("the engine input is required with a local model directory: pass --engine or set {ENGINE_VAR}")]
    MissingEngine,
    /// The model input is neither an existing directory nor a plain
    /// `org/name` reference.
    #[error("the model input {value:?} is neither an existing local directory nor a remote reference (org/name)")]
    UnparseableReference {
        /// The value the model input carried.
        value: String,
    },
    /// A pin names a revision of a remote reference; a local directory needs
    /// no pin.
    #[error("the revision input takes a remote reference only: a local directory names no pin")]
    RevisionWithLocalDirectory,
    /// A bind beyond loopback requires the token, from the environment.
    #[error(
        "refusing to bind {bind} without {TOKEN_VAR}: a non-loopback bind requires a bearer token"
    )]
    ExposureWithoutAuthentication {
        /// The bind address the configuration settled.
        bind: SocketAddr,
    },
    /// A serving-limit variable carried a value that is not a positive whole
    /// number — a positive count for the queue's capacity.
    #[error("the {variable} value {value:?} is not a positive whole number")]
    InvalidLimit {
        /// The variable that carried the value.
        variable: &'static str,
        /// The value the variable carried.
        value: String,
    },
    /// The detector-weights revision variable was set to an empty value.
    #[error("the {DETECTOR_REVISION_VAR} variable is set but empty")]
    EmptyDetectorRevision,
    /// The voice-activity detector's weights reference matched no source
    /// grammar, named no existing local file, or its parts did not parse.
    #[error(
        "the {DETECTOR_WEIGHTS_VAR} value is not a valid detector weights reference: {source}"
    )]
    InvalidDetectorWeightsReference {
        /// The refusal the executor's parser raised; it names the value for
        /// the forms that may be named, and the host only for a git
        /// reference, whose URL may carry credentials.
        #[source]
        source: DetectorWeightsError,
    },
}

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

fn is_plain_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && !component.starts_with('-')
        && !component.contains('\\')
        && !component.chars().any(char::is_control)
}

/// The environment-only inputs' read: an unset or empty variable settles
/// `None`, exactly as the token reads.
fn read_variable(variable: &str) -> Option<String> {
    std::env::var(variable)
        .ok()
        .filter(|value| !value.is_empty())
}

/// The serving limits' read: an unset variable settles `None`; a set value
/// reads whatever its bytes — an empty or non-UTF-8 value is a set value that
/// is not a positive whole number and refuses below, naming the variable and
/// the value, rather than silently settling the default.
fn read_limit(variable: &str) -> Option<String> {
    std::env::var_os(variable).map(|value| value.to_string_lossy().into_owned())
}

/// Settle a variable carrying a positive whole number of seconds (a positive
/// count for the queue's capacity): an unset variable settles `default`;
/// anything else — not a whole number, zero, negative — refuses with
/// [`ConfigError::InvalidLimit`] naming the variable and the value.
fn whole_number(
    value: Option<&str>,
    variable: &'static str,
    default: u64,
) -> Result<u64, ConfigError> {
    let Some(value) = value else {
        return Ok(default);
    };
    match value.parse::<u64>() {
        Ok(number) if number > 0 => Ok(number),
        _ => Err(ConfigError::InvalidLimit {
            variable,
            value: value.to_string(),
        }),
    }
}

/// The queue capacity's range: the value must convert to `usize` and stay
/// within the semaphore's permit ceiling, or the bounded queue the admission
/// builds panics at startup.
fn bounded_capacity(
    value: Option<&str>,
    variable: &'static str,
    default: u64,
) -> Result<usize, ConfigError> {
    let capacity = whole_number(value, variable, default)?;
    match usize::try_from(capacity) {
        Ok(count) if count <= Semaphore::MAX_PERMITS => Ok(count),
        _ => Err(ConfigError::InvalidLimit {
            variable,
            value: value.map_or_else(|| capacity.to_string(), str::to_string),
        }),
    }
}

/// The deadline variables' range, one rule for all four: the duration a value
/// settles must add to a live instant — a std instant for the admission's
/// deadlines, a tokio instant for the intake's — or the addition panics at
/// request time.
fn bounded_deadline(
    value: Option<&str>,
    variable: &'static str,
    default: u64,
) -> Result<Duration, ConfigError> {
    let seconds = whole_number(value, variable, default)?;
    let duration = Duration::from_secs(seconds);
    let fits_std_instant = Instant::now().checked_add(duration).is_some();
    let fits_tokio_instant = tokio::time::Instant::now().checked_add(duration).is_some();
    if fits_std_instant && fits_tokio_instant {
        return Ok(duration);
    }
    Err(ConfigError::InvalidLimit {
        variable,
        value: value.map_or_else(|| seconds.to_string(), str::to_string),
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
    fn a_pin_is_carried_as_given() {
        for pin in ["a".repeat(40), "v1.0.0".to_string(), "main~2".to_string()] {
            let config = Config::parse_args(argv(&[
                "--model",
                "openai/whisper-large-v3-turbo",
                "--revision",
                &pin,
                "--detector-weights",
                "weights.safetensors",
            ]))
            .expect("the arguments parse");
            assert!(
                matches!(
                    config.model_inputs(),
                    Ok(ModelInputs {
                        source: CheckpointSource::Remote {
                            revision: Revision::Pinned(mapped),
                            ..
                        },
                        ..
                    }) if mapped == pin
                ),
                "the pin {pin:?} is carried exactly as given: the resolve refuses what the contract does not name"
            );
        }
    }

    #[test]
    fn the_token_never_appears_in_the_configuration_debug_output() {
        let sentinel = "colcheia-test-token-sentinel";
        let config = Config {
            model: "openai/whisper-large-v3-turbo".to_string(),
            engine: None,
            revision: Some("v1.0.0".to_string()),
            detector_weights: "weights.safetensors".to_string(),
            detector_revision: None,
            bind: DEFAULT_BIND,
            api_token: Some(sentinel.to_string()),
            logit_margins: None,
            queue_capacity: None,
            queue_wait: None,
            inference_deadline: None,
            write_deadline: None,
            upload_deadline: None,
        };

        let debug = format!("{config:?}");
        assert!(
            !debug.contains(sentinel),
            "the derived debug output carried the token: {debug}"
        );
    }
}
