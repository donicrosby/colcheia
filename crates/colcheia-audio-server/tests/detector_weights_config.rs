//! Host tests for the detector-weights reference grammar in the server
//! configuration: the variables' default, each source form, and the
//! refusals.

use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use colcheia_audio_server::config::{Config, ConfigError};
use colcheia_executor::{DetectorWeightsError, DetectorWeightsSource, Revision};

/// The program name `clap` expects at `argv[0]`.
const PROGRAM: &str = "colcheia-audio-server";

/// The commit the default reference is pinned to.
const PINNED_COMMIT: &str = "65882eee9f5cdbeeb2d877f1131d48cf241b327d";

/// A 40-hex commit an operator pins a reference to.
const OPERATOR_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

/// The variables the configuration reads from the environment: cleared before
/// each test so the ambient environment cannot decide its case.
const TOUCHED: &[&str] = &[
    "MODEL",
    "ENGINE",
    "REVISION",
    "COLCHEIA_BIND",
    "COLCHEIA_API_TOKEN",
    "VOICE_ACTIVITY_BASELINE_WEIGHTS",
    "VOICE_ACTIVITY_BASELINE_REVISION",
];

/// The environment-mutating tests hold this lock so they do not race.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Holds the environment lock and restores every touched variable on drop.
struct EnvGuard {
    _lock: MutexGuard<'static, ()>,
    saved: Vec<(&'static str, Option<OsString>)>,
}

impl EnvGuard {
    fn new() -> Self {
        let lock = ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut saved = Vec::new();
        for key in TOUCHED {
            saved.push((*key, std::env::var_os(key)));
            std::env::remove_var(key);
        }
        Self { _lock: lock, saved }
    }

    fn set(&mut self, key: &'static str, value: &str) {
        debug_assert!(TOUCHED.contains(&key));
        std::env::set_var(key, value);
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }
}

fn argv(arguments: &[&str]) -> Vec<String> {
    std::iter::once(PROGRAM.to_string())
        .chain(arguments.iter().map(|argument| argument.to_string()))
        .collect()
}

/// Parse a configuration whose model input names `org/model`, so a case
/// exercises only the detector-weights variables and arguments.
fn parse(arguments: &[&str]) -> Config {
    let mut argv = argv(&["--model", "org/model"]);
    argv.extend(arguments.iter().map(|argument| argument.to_string()));
    Config::parse_args(argv).expect("the configuration parses")
}

#[test]
fn the_unset_variables_settle_the_measured_file_as_a_git_reference_at_its_pinned_commit() {
    let _env = EnvGuard::new();
    let config = parse(&[]);

    assert_eq!(
        config.detector_weights,
        "git+https://github.com/SYSTRAN/faster-whisper#65882eee9f5cdbeeb2d877f1131d48cf241b327d:faster_whisper/assets/silero_vad_v6.onnx"
    );
    assert_eq!(config.detector_revision, None);
    assert_eq!(
        config
            .detector_weights_source()
            .expect("the default reference parses"),
        DetectorWeightsSource::Git {
            url: "https://github.com/SYSTRAN/faster-whisper".to_string(),
            revision: PINNED_COMMIT.to_string(),
            path: "faster_whisper/assets/silero_vad_v6.onnx".to_string(),
        }
    );
}

#[test]
fn a_local_file_path_settles_as_the_local_source() {
    let mut env = EnvGuard::new();
    let weights = format!("{}/Cargo.toml", env!("CARGO_MANIFEST_DIR"));
    env.set("VOICE_ACTIVITY_BASELINE_WEIGHTS", &weights);

    let config = parse(&[]);

    assert_eq!(
        config
            .detector_weights_source()
            .expect("an existing local file parses"),
        DetectorWeightsSource::Local(PathBuf::from(&weights))
    );
}

#[test]
fn a_hub_reference_takes_the_revision_variable_as_its_pin() {
    let mut env = EnvGuard::new();
    env.set("VOICE_ACTIVITY_BASELINE_WEIGHTS", "org/model:vad.onnx");
    env.set("VOICE_ACTIVITY_BASELINE_REVISION", OPERATOR_COMMIT);

    let config = parse(&[]);

    assert_eq!(
        config
            .detector_weights_source()
            .expect("the hub reference parses"),
        DetectorWeightsSource::Hub {
            reference: "org/model".to_string(),
            file: "vad.onnx".to_string(),
            revision: Revision::Pinned(OPERATOR_COMMIT.to_string()),
        }
    );
}

#[test]
fn an_operator_hub_reference_without_a_pin_resolves_the_latest_revision() {
    let mut env = EnvGuard::new();
    env.set("VOICE_ACTIVITY_BASELINE_WEIGHTS", "org/model:vad.onnx");

    let config = parse(&[]);

    assert_eq!(
        config
            .detector_weights_source()
            .expect("the hub reference parses"),
        DetectorWeightsSource::Hub {
            reference: "org/model".to_string(),
            file: "vad.onnx".to_string(),
            revision: Revision::Latest,
        }
    );
}

#[test]
fn a_git_reference_carries_its_fragment_revision_and_path() {
    let mut env = EnvGuard::new();
    env.set(
        "VOICE_ACTIVITY_BASELINE_WEIGHTS",
        "git+https://example.com/org/repo#0123456789abcdef0123456789abcdef01234567:models/vad.onnx",
    );

    let config = parse(&[]);

    assert_eq!(
        config
            .detector_weights_source()
            .expect("the git reference parses"),
        DetectorWeightsSource::Git {
            url: "https://example.com/org/repo".to_string(),
            revision: OPERATOR_COMMIT.to_string(),
            path: "models/vad.onnx".to_string(),
        }
    );
}

#[test]
fn a_credentialed_git_url_is_accepted_as_written() {
    let mut env = EnvGuard::new();
    env.set(
        "VOICE_ACTIVITY_BASELINE_WEIGHTS",
        "git+https://operator:secret@git.example.com/org/repo#0123456789abcdef0123456789abcdef01234567:models/vad.onnx",
    );

    let config = parse(&[]);

    assert_eq!(
        config
            .detector_weights_source()
            .expect("a credentialed git reference parses"),
        DetectorWeightsSource::Git {
            url: "https://operator:secret@git.example.com/org/repo".to_string(),
            revision: OPERATOR_COMMIT.to_string(),
            path: "models/vad.onnx".to_string(),
        }
    );
}

#[test]
fn a_git_reference_with_an_empty_fragment_takes_the_revision_variable() {
    let mut env = EnvGuard::new();
    env.set(
        "VOICE_ACTIVITY_BASELINE_WEIGHTS",
        "git+https://example.com/org/repo#:models/vad.onnx",
    );
    env.set("VOICE_ACTIVITY_BASELINE_REVISION", OPERATOR_COMMIT);

    let config = parse(&[]);

    assert_eq!(
        config
            .detector_weights_source()
            .expect("the git reference parses"),
        DetectorWeightsSource::Git {
            url: "https://example.com/org/repo".to_string(),
            revision: OPERATOR_COMMIT.to_string(),
            path: "models/vad.onnx".to_string(),
        }
    );
}

#[test]
fn a_git_reference_fragment_revision_wins_over_the_revision_variable() {
    let mut env = EnvGuard::new();
    env.set(
        "VOICE_ACTIVITY_BASELINE_WEIGHTS",
        "git+https://example.com/org/repo#65882eee9f5cdbeeb2d877f1131d48cf241b327d:models/vad.onnx",
    );
    env.set("VOICE_ACTIVITY_BASELINE_REVISION", OPERATOR_COMMIT);

    let config = parse(&[]);

    assert_eq!(
        config
            .detector_weights_source()
            .expect("the git reference parses"),
        DetectorWeightsSource::Git {
            url: "https://example.com/org/repo".to_string(),
            revision: PINNED_COMMIT.to_string(),
            path: "models/vad.onnx".to_string(),
        }
    );
}

#[test]
fn a_release_reference_parses_to_its_owner_repository_tag_and_asset() {
    let mut env = EnvGuard::new();
    env.set(
        "VOICE_ACTIVITY_BASELINE_WEIGHTS",
        "release:owner/repo#v1.2.3:vad.onnx",
    );

    let config = parse(&[]);

    assert_eq!(
        config
            .detector_weights_source()
            .expect("the release reference parses"),
        DetectorWeightsSource::Release {
            owner: "owner".to_string(),
            repo: "repo".to_string(),
            tag: "v1.2.3".to_string(),
            asset: "vad.onnx".to_string(),
        }
    );
}

#[test]
fn a_release_reference_ignores_the_revision_variable() {
    let mut env = EnvGuard::new();
    env.set(
        "VOICE_ACTIVITY_BASELINE_WEIGHTS",
        "release:owner/repo#v1.2.3:vad.onnx",
    );
    env.set("VOICE_ACTIVITY_BASELINE_REVISION", OPERATOR_COMMIT);

    let config = parse(&[]);

    assert_eq!(
        config
            .detector_weights_source()
            .expect("the release reference parses"),
        DetectorWeightsSource::Release {
            owner: "owner".to_string(),
            repo: "repo".to_string(),
            tag: "v1.2.3".to_string(),
            asset: "vad.onnx".to_string(),
        }
    );
}

#[test]
fn the_flags_override_the_environment() {
    let mut env = EnvGuard::new();
    env.set("VOICE_ACTIVITY_BASELINE_WEIGHTS", "org/model:vad.onnx");
    env.set("VOICE_ACTIVITY_BASELINE_REVISION", OPERATOR_COMMIT);

    let config = parse(&[
        "--detector-weights",
        "git+https://example.com/org/repo#:models/vad.onnx",
        "--detector-revision",
        PINNED_COMMIT,
    ]);

    assert_eq!(
        config
            .detector_weights_source()
            .expect("the flags' reference parses"),
        DetectorWeightsSource::Git {
            url: "https://example.com/org/repo".to_string(),
            revision: PINNED_COMMIT.to_string(),
            path: "models/vad.onnx".to_string(),
        }
    );
}

#[test]
fn a_revision_set_to_an_empty_value_is_refused_naming_the_variable() {
    let mut env = EnvGuard::new();
    env.set("VOICE_ACTIVITY_BASELINE_WEIGHTS", "org/model:vad.onnx");
    env.set("VOICE_ACTIVITY_BASELINE_REVISION", "");

    let config = parse(&[]);
    let error = config
        .detector_weights_source()
        .expect_err("an empty revision is refused");

    assert!(matches!(error, ConfigError::EmptyDetectorRevision));
    assert!(error
        .to_string()
        .contains("VOICE_ACTIVITY_BASELINE_REVISION"));
}

#[test]
fn a_revision_flag_set_to_an_empty_value_is_refused_naming_the_variable() {
    let _env = EnvGuard::new();
    let config = parse(&["--detector-revision", ""]);
    let error = config
        .detector_weights_source()
        .expect_err("an empty revision flag is refused");

    assert!(matches!(error, ConfigError::EmptyDetectorRevision));
    assert!(error
        .to_string()
        .contains("VOICE_ACTIVITY_BASELINE_REVISION"));
}

#[test]
fn an_unparseable_reference_is_refused_naming_the_variable_and_value() {
    let mut env = EnvGuard::new();
    env.set("VOICE_ACTIVITY_BASELINE_WEIGHTS", "weights.safetensors");

    let config = parse(&[]);
    let error = config
        .detector_weights_source()
        .expect_err("a value that matches no form is refused");

    let text = error.to_string();
    assert!(matches!(
        &error,
        ConfigError::InvalidDetectorWeightsReference {
            source: DetectorWeightsError::UnrecognizedReference { .. }
        }
    ));
    assert!(text.contains("VOICE_ACTIVITY_BASELINE_WEIGHTS"));
    assert!(text.contains("weights.safetensors"));
}

#[test]
fn a_local_path_that_is_not_an_existing_file_is_not_read_as_a_remote_reference() {
    let mut env = EnvGuard::new();
    env.set("VOICE_ACTIVITY_BASELINE_WEIGHTS", "./missing/detector.onnx");

    let config = parse(&[]);
    let error = config
        .detector_weights_source()
        .expect_err("a missing local path is refused");

    let text = error.to_string();
    assert!(matches!(
        &error,
        ConfigError::InvalidDetectorWeightsReference {
            source: DetectorWeightsError::UnrecognizedReference { reference }
        } if reference == "./missing/detector.onnx"
    ));
    assert!(text.contains("VOICE_ACTIVITY_BASELINE_WEIGHTS"));
    assert!(text.contains("./missing/detector.onnx"));
}

#[test]
fn an_invalid_release_reference_is_refused_naming_the_variable_and_value() {
    let mut env = EnvGuard::new();
    env.set("VOICE_ACTIVITY_BASELINE_WEIGHTS", "release:owner/repo");

    let config = parse(&[]);
    let error = config
        .detector_weights_source()
        .expect_err("a release reference without a tag is refused");

    let text = error.to_string();
    assert!(matches!(
        &error,
        ConfigError::InvalidDetectorWeightsReference {
            source: DetectorWeightsError::InvalidReleaseReference { .. }
        }
    ));
    assert!(text.contains("VOICE_ACTIVITY_BASELINE_WEIGHTS"));
    assert!(text.contains("release:owner/repo"));
}

#[test]
fn a_git_reference_without_a_revision_is_refused_when_the_variable_is_unset() {
    let mut env = EnvGuard::new();
    env.set(
        "VOICE_ACTIVITY_BASELINE_WEIGHTS",
        "git+https://example.com/org/repo#:models/vad.onnx",
    );

    let config = parse(&[]);
    let error = config
        .detector_weights_source()
        .expect_err("a git reference without a revision is refused");

    let text = error.to_string();
    assert!(matches!(
        &error,
        ConfigError::InvalidDetectorWeightsReference {
            source: DetectorWeightsError::MissingGitRevision { .. }
        }
    ));
    assert!(text.contains("VOICE_ACTIVITY_BASELINE_WEIGHTS"));
    assert!(text.contains("names no revision"));
}

#[test]
fn an_unparseable_credentialed_git_reference_never_names_the_url() {
    let mut env = EnvGuard::new();
    env.set(
        "VOICE_ACTIVITY_BASELINE_WEIGHTS",
        "git+https://operator:secret@git.example.com/org/repo#no-path",
    );

    let config = parse(&[]);
    let error = config
        .detector_weights_source()
        .expect_err("a git reference without a revision and path is refused");

    let text = error.to_string();
    assert!(matches!(
        &error,
        ConfigError::InvalidDetectorWeightsReference {
            source: DetectorWeightsError::InvalidGitReference { .. }
        }
    ));
    assert!(text.contains("VOICE_ACTIVITY_BASELINE_WEIGHTS"));
    assert!(text.contains("git.example.com"));
    assert!(!text.contains("operator"));
    assert!(!text.contains("secret"));
    assert!(!text.contains("https://"));
}
