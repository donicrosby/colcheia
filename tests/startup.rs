#![cfg(not(feature = "fake-engine"))]

//! The startup host tests: the configuration inputs, their mapping to the
//! executor's typed checkpoint source, and the registry seam the served
//! architecture resolves through — the engine faked, the resolution proven
//! at the seam.
//!
//! The `fake-engine` build replaces the model-loading construction with the
//! fake transcription engine; these tests drive the replaced construction and
//! do not apply there — `tests/fake_engine.rs` covers that build.
//!
//! One test binary: the configuration reads the process environment, so the
//! tests serialize their environment mutations under one guard.

use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use burn::tensor::Device;
use colcheia::server::config::{Config, ConfigError, ModelInputs};
use colcheia::server::startup::{
    start, EngineRegistry, FacadeRegistry, RegistryError, StartupError,
};
use colcheia::{DetectorWeights, ServeArguments, WhisperArchitecture, WhisperLoadError};
use colcheia_executor::{
    Architecture, ArchitectureId, CheckpointResolveError, CheckpointSource, DeviceAbsence,
    EngineStartup, ExecutorError, Revision, WarmupShape,
};
use colcheia_layers::cache::KVCache;
use colcheia_whisper::config::WhisperCheckpointConfig;

static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Serializes the environment-mutating tests and restores every variable
/// they touched.
struct EnvGuard {
    _lock: MutexGuard<'static, ()>,
    saved: Vec<(&'static str, Option<OsString>)>,
}

/// Every variable a test can observe: the configuration's inputs and the
/// model-home variables the executor resolves.
const TOUCHED: &[&str] = &[
    "MODEL",
    "ENGINE",
    "REVISION",
    "COLCHEIA_BIND",
    "COLCHEIA_API_TOKEN",
    "VOICE_ACTIVITY_BASELINE_WEIGHTS",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_HOME",
];

impl EnvGuard {
    fn new() -> Self {
        let mut guard = Self {
            _lock: ENV_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
            saved: Vec::new(),
        };
        for key in TOUCHED {
            guard.unset(key);
        }
        // The detector weights are a required input: the crate's manifest is
        // an existing local file, so a start that reaches the detector-weights
        // fetch finds a local source, and the cache lands in a directory the
        // test process owns.
        guard.set("VOICE_ACTIVITY_BASELINE_WEIGHTS", &base_detector_weights());
        guard.set("HF_HUB_CACHE", &test_cache_dir());
        guard
    }

    fn set(&mut self, key: &'static str, value: &str) {
        self.saved.push((key, std::env::var_os(key)));
        std::env::set_var(key, value);
    }

    fn unset(&mut self, key: &'static str) {
        self.saved.push((key, std::env::var_os(key)));
        std::env::remove_var(key);
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, saved) in self.saved.iter().rev() {
            match saved {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }
}

/// The base detector-weights reference: an existing local file, so a start
/// that reaches the detector-weights fetch finds a local source.
fn base_detector_weights() -> String {
    format!("{}/Cargo.toml", env!("CARGO_MANIFEST_DIR"))
}

/// The cache directory the detector-weights fetch stores under, owned by the
/// test process so nothing lands in the user's home.
fn test_cache_dir() -> String {
    let path = std::env::temp_dir().join(format!("colcheia-startup-{}", std::process::id()));
    std::fs::create_dir_all(&path).expect("the test cache directory is created");
    path.to_string_lossy().into_owned()
}

const PROGRAM: &str = "colcheia";

fn argv(arguments: &[&str]) -> Vec<String> {
    std::iter::once(PROGRAM.to_string())
        .chain(arguments.iter().map(|argument| argument.to_string()))
        .collect()
}

/// A device opener that counts its calls: the ordering proofs read the
/// counter after a refused startup.
struct CountingDeviceOpener {
    calls: usize,
}

impl CountingDeviceOpener {
    fn new() -> Self {
        Self { calls: 0 }
    }

    fn open(&mut self) -> Result<Device, DeviceAbsence> {
        self.calls += 1;
        Ok(Device::flex())
    }
}

/// A registry holding two architectures, recording the engine pick it
/// resolved — the seam the served-architecture proofs read.
#[derive(Default)]
struct FakeRegistry {
    engine_seen: std::sync::Mutex<Option<String>>,
}

impl FakeRegistry {
    const FIRST: &'static str = "engine-a";
    const SECOND: &'static str = "engine-b";

    fn engine_seen(&self) -> Option<String> {
        self.engine_seen
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

impl EngineRegistry for FakeRegistry {
    fn start(
        &self,
        _startup: &mut EngineStartup,
        _arguments: &ServeArguments,
        inputs: &ModelInputs,
    ) -> Result<ArchitectureId, StartupError> {
        let resolved = match inputs.engine.as_deref() {
            Some(Self::SECOND) => Self::SECOND,
            Some(name) => {
                return Err(RegistryError::UnknownEngine {
                    name: name.to_string(),
                    registered: format!("{}, {}", Self::FIRST, Self::SECOND),
                }
                .into())
            }
            None => Self::FIRST,
        };
        *self
            .engine_seen
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = inputs.engine.clone();
        Ok(ArchitectureId::new(resolved))
    }
}

/// The crate's own directory stands in for an existing local model
/// directory.
fn local_directory() -> String {
    env!("CARGO_MANIFEST_DIR").to_string()
}

fn full_sha() -> String {
    "a".repeat(40)
}

// --- The flags mirror the environment variables. ---

#[test]
fn the_environment_alone_configures_as_before() {
    let mut env = EnvGuard::new();
    env.set("MODEL", "org/model");
    let config = Config::parse_args(argv(&[])).expect("the environment configures");
    assert_eq!(
        config.bind,
        "127.0.0.1:8000".parse().expect("the default bind")
    );
    assert_eq!(config.model, "org/model");
    assert_eq!(config.engine, None);
    assert_eq!(config.revision, None);
    assert_eq!(config.api_token, None);
    assert_eq!(config.detector_weights, base_detector_weights());
}

#[test]
fn a_flag_overrides_a_set_environment_variable() {
    let mut env = EnvGuard::new();
    env.set("MODEL", "org/from-env");
    env.set("ENGINE", "from-env");
    let config = Config::parse_args(argv(&["--model", "org/from-flag", "--engine", "from-flag"]))
        .expect("the flag wins");
    assert_eq!(config.model, "org/from-flag");
    assert_eq!(config.engine.as_deref(), Some("from-flag"));
}

#[test]
fn every_variable_resolves_through_its_flag() {
    let _env = EnvGuard::new();
    let config = Config::parse_args(argv(&[
        "--model",
        "org/model",
        "--bind",
        "127.0.0.1:9000",
        "--revision",
        "v1.0.0",
        "--detector-weights",
        "weights.safetensors",
    ]))
    .expect("the flags parse");
    assert_eq!(config.bind, "127.0.0.1:9000".parse().expect("a bind"));
    assert_eq!(config.revision.as_deref(), Some("v1.0.0"));
    assert_eq!(config.detector_weights, "weights.safetensors");
}

#[test]
fn the_token_arrives_from_the_environment_only() {
    let mut env = EnvGuard::new();
    env.set("COLCHEIA_API_TOKEN", "env-token");
    env.set("MODEL", "org/model");
    let config = Config::parse_args(argv(&[])).expect("the environment configures");
    assert_eq!(config.api_token.as_deref(), Some("env-token"));
}

#[test]
fn an_unknown_flag_exits_before_any_device_is_opened() {
    let _env = EnvGuard::new();
    let mut opener = CountingDeviceOpener::new();
    let error = start(
        argv(&["--model", "org/model", "--unknown-flag", "flag-value"]),
        &FakeRegistry::default(),
        &mut || opener.open(),
    )
    .expect_err("the unknown flag refuses startup");
    assert_eq!(opener.calls, 0, "no device opened before the refusal");
    let text = error.to_string();
    assert!(
        text.contains("--unknown-flag"),
        "the failure text names the failing argument: {text}"
    );
    assert!(
        !text.contains("org/model"),
        "the failure text echoes no other argument's value: {text}"
    );
    assert!(
        !text.contains("flag-value"),
        "the failure text echoes not even the failing flag's value: {text}"
    );
}

#[test]
fn the_token_is_refused_as_a_flag() {
    let _env = EnvGuard::new();
    let mut opener = CountingDeviceOpener::new();
    let error = start(
        argv(&["--model", "org/model", "--token", "secret-token-value"]),
        &FakeRegistry::default(),
        &mut || opener.open(),
    )
    .expect_err("the token stays environment-only");
    assert_eq!(opener.calls, 0, "no device opened before the refusal");
    let text = error.to_string();
    assert!(
        text.contains("--token"),
        "the failure text names the refused flag: {text}"
    );
    assert!(
        !text.contains("secret-token-value"),
        "the failure text never carries the token's value: {text}"
    );
}

#[test]
fn a_repeated_flag_is_refused() {
    let _env = EnvGuard::new();
    let mut opener = CountingDeviceOpener::new();
    let error = start(
        argv(&["--model", "org/one", "--model", "org/two"]),
        &FakeRegistry::default(),
        &mut || opener.open(),
    )
    .expect_err("a repeated flag refuses startup");
    assert_eq!(opener.calls, 0, "no device opened before the refusal");
    let text = error.to_string();
    assert!(
        text.contains("--model"),
        "the failure text names the repeated flag: {text}"
    );
}

#[test]
fn exposure_without_authentication_is_refused_from_a_flag_value() {
    let _env = EnvGuard::new();
    let mut opener = CountingDeviceOpener::new();
    let error = start(
        argv(&["--model", "org/model", "--bind", "0.0.0.0:9000"]),
        &FakeRegistry::default(),
        &mut || opener.open(),
    )
    .expect_err("a broader bind without a token refuses startup");
    assert_eq!(opener.calls, 0, "no device opened before the refusal");
    assert!(
        matches!(
            error,
            StartupError::Config(ConfigError::ExposureWithoutAuthentication { .. })
        ),
        "the exposure rule applies to the resolved flag value: {error}"
    );
}

// --- The model input maps to the executor's typed checkpoint source. ---

#[test]
fn a_local_directory_maps_to_the_local_source_with_its_engine() {
    let _env = EnvGuard::new();
    let config = Config::parse_args(argv(&[
        "--model",
        &local_directory(),
        "--engine",
        "engine-a",
    ]))
    .expect("a local directory with its engine parses");
    let inputs = config.model_inputs().expect("the local source settles");
    assert_eq!(
        inputs,
        ModelInputs {
            source: CheckpointSource::Local {
                path: PathBuf::from(local_directory()),
            },
            engine: Some("engine-a".to_string()),
        }
    );
}

#[test]
fn a_local_directory_without_an_engine_is_refused_naming_the_engine() {
    let _env = EnvGuard::new();
    let config =
        Config::parse_args(argv(&["--model", &local_directory()])).expect("the directory parses");
    let error = config
        .model_inputs()
        .expect_err("a local directory needs its engine");
    assert!(
        matches!(error, ConfigError::MissingEngine),
        "the refusal names the engine input: {error}"
    );
}

#[test]
fn a_pin_with_a_local_directory_is_refused_naming_the_revision() {
    let _env = EnvGuard::new();
    let config = Config::parse_args(argv(&[
        "--model",
        &local_directory(),
        "--engine",
        "engine-a",
        "--revision",
        "v1.0.0",
    ]))
    .expect("the inputs parse");
    let error = config
        .model_inputs()
        .expect_err("a local directory names no pin");
    assert!(
        matches!(error, ConfigError::RevisionWithLocalDirectory),
        "the refusal names the revision input: {error}"
    );
}

#[test]
fn a_remote_reference_with_a_tag_pin_maps_the_pin_as_given() {
    let _env = EnvGuard::new();
    let config = Config::parse_args(argv(&["--model", "org/model", "--revision", "v1.2.3"]))
        .expect("a remote reference with a tag parses");
    let inputs = config.model_inputs().expect("the remote source settles");
    assert_eq!(
        inputs,
        ModelInputs {
            source: CheckpointSource::Remote {
                reference: "org/model".to_string(),
                revision: Revision::Pinned("v1.2.3".to_string()),
            },
            engine: None,
        }
    );
}

#[test]
fn a_remote_reference_with_a_full_sha_pin_passes_the_configuration_and_resolves() {
    let _env = EnvGuard::new();
    let sha = full_sha();
    let config = Config::parse_args(argv(&["--model", "org/model", "--revision", &sha]))
        .expect("a remote reference with a sha parses");
    let inputs = config.model_inputs().expect("the remote source settles");
    assert_eq!(
        inputs.source,
        CheckpointSource::Remote {
            reference: "org/model".to_string(),
            revision: Revision::Pinned(sha),
        }
    );

    let mut opener = CountingDeviceOpener::new();
    start(
        argv(&["--model", "org/model", "--revision", &full_sha()]),
        &FakeRegistry::default(),
        &mut || opener.open(),
    )
    .expect("the forty-hex pin passes the executor's resolve");
    assert_eq!(
        opener.calls, 1,
        "the resolve passed and the device opened for the start"
    );
}

#[test]
fn a_remote_reference_without_a_pin_resolves_latest() {
    let _env = EnvGuard::new();
    let config = Config::parse_args(argv(&["--model", "org/model"]))
        .expect("a remote reference without a pin parses");
    let inputs = config.model_inputs().expect("the remote source settles");
    assert_eq!(
        inputs,
        ModelInputs {
            source: CheckpointSource::Remote {
                reference: "org/model".to_string(),
                revision: Revision::Latest,
            },
            engine: None,
        }
    );
}

#[test]
fn an_unparseable_model_reference_is_refused_naming_the_model_input() {
    let _env = EnvGuard::new();
    let mut opener = CountingDeviceOpener::new();
    let error = start(
        argv(&["--model", "not-a-reference"]),
        &FakeRegistry::default(),
        &mut || opener.open(),
    )
    .expect_err("an unparseable reference refuses startup");
    assert_eq!(opener.calls, 0, "no device opened before the refusal");
    assert!(
        matches!(
            error,
            StartupError::Config(ConfigError::UnparseableReference { .. })
        ),
        "the refusal names the model input: {error}"
    );
}

#[test]
fn a_pin_that_is_neither_a_sha_nor_a_tag_is_refused_naming_the_revision() {
    let _env = EnvGuard::new();
    for pin in ["main~2".to_string(), "a".repeat(64)] {
        let mut opener = CountingDeviceOpener::new();
        let error = start(
            argv(&["--model", "org/model", "--revision", &pin]),
            &FakeRegistry::default(),
            &mut || opener.open(),
        )
        .expect_err("a pin the contract does not name refuses startup");
        assert_eq!(opener.calls, 0, "no device opened before the refusal");
        assert!(
            matches!(
                error,
                StartupError::Engine(ExecutorError::CheckpointResolve {
                    source: CheckpointResolveError::InvalidRevision { .. }
                })
            ),
            "the executor's resolve refuses, typed: {error}"
        );
        let engine = std::error::Error::source(&error).expect("the executor error is the source");
        let engine = engine
            .downcast_ref::<ExecutorError>()
            .expect("the executor error");
        let resolve = std::error::Error::source(engine).expect("the resolve refusal is the source");
        let resolve = resolve
            .downcast_ref::<CheckpointResolveError>()
            .expect("the resolve refusal is typed");
        let text = resolve.to_string();
        assert!(
            text.contains(&pin),
            "the refusal names the revision input: {text}"
        );
    }
}

#[test]
fn a_missing_model_is_refused_before_any_device_is_opened() {
    let _env = EnvGuard::new();
    let mut opener = CountingDeviceOpener::new();
    let error = start(argv(&[]), &FakeRegistry::default(), &mut || opener.open())
        .expect_err("a missing model input refuses startup");
    assert_eq!(opener.calls, 0, "no device opened before the refusal");
    let text = error.to_string();
    assert!(
        text.contains("--model") || text.contains("MODEL"),
        "the failure text names the model input: {text}"
    );
}

// --- The served architecture comes from the registry. ---

#[test]
fn the_registry_resolves_the_engine_the_input_names() {
    let _env = EnvGuard::new();
    let registry = FakeRegistry::default();
    let mut opener = CountingDeviceOpener::new();
    let started = start(
        argv(&["--model", "org/model", "--engine", FakeRegistry::SECOND]),
        &registry,
        &mut || opener.open(),
    )
    .expect("the second registered architecture starts");
    assert_eq!(
        started.id,
        ArchitectureId::new(FakeRegistry::SECOND),
        "the config picks the architecture by its engine input"
    );
    assert_eq!(
        registry.engine_seen().as_deref(),
        Some(FakeRegistry::SECOND),
        "the registry saw the engine input"
    );
}

#[test]
fn a_remote_reference_without_an_engine_resolves_the_registry_default() {
    let _env = EnvGuard::new();
    let registry = FakeRegistry::default();
    let mut opener = CountingDeviceOpener::new();
    let started = start(argv(&["--model", "org/model"]), &registry, &mut || {
        opener.open()
    })
    .expect("the registry's own resolution starts");
    assert_eq!(
        started.id,
        ArchitectureId::new(FakeRegistry::FIRST),
        "with no engine input the registry resolves the architecture"
    );
    assert_eq!(registry.engine_seen(), None, "no engine input was named");
}

#[test]
fn the_facade_registry_refuses_an_unknown_engine_naming_the_registered_set() {
    let _env = EnvGuard::new();
    let inputs = ModelInputs {
        source: CheckpointSource::Remote {
            reference: "org/model".to_string(),
            revision: Revision::Latest,
        },
        engine: Some("not-an-engine".to_string()),
    };
    let mut startup = EngineStartup::new().expect("the environment resolves a model home");
    let mut opener = CountingDeviceOpener::new();
    let device = opener.open().expect("a device");
    let arguments = ServeArguments {
        device,
        detector_weights: DetectorWeights::from(Vec::new()),
    };
    let error = FacadeRegistry
        .start(&mut startup, &arguments, &inputs)
        .expect_err("an unknown engine name refuses before any load");
    assert!(
        matches!(
            error,
            StartupError::Registry(RegistryError::UnknownEngine { .. })
        ),
        "the refusal comes from the registry: {error}"
    );
    let text = error.to_string();
    assert!(
        text.contains("not-an-engine"),
        "the refusal names the unknown name: {text}"
    );
}

#[test]
fn an_unknown_engine_name_is_refused_naming_the_registered_set() {
    let _env = EnvGuard::new();
    let registry = FakeRegistry::default();
    let mut opener = CountingDeviceOpener::new();
    let error = start(
        argv(&["--model", "org/model", "--engine", "not-an-engine"]),
        &registry,
        &mut || opener.open(),
    )
    .expect_err("an unknown engine name refuses startup");
    assert!(
        matches!(
            error,
            StartupError::Registry(RegistryError::UnknownEngine { .. })
        ),
        "the refusal comes from the registry: {error}"
    );
    let text = error.to_string();
    assert!(
        text.contains("not-an-engine"),
        "the refusal names the unknown name: {text}"
    );
    assert!(
        text.contains(FakeRegistry::FIRST) && text.contains(FakeRegistry::SECOND),
        "the refusal names the registered set: {text}"
    );
}

// --- The configuration refuses its own inputs before the resolve. ---

#[test]
fn a_missing_model_and_a_malformed_one_are_refused_by_the_configuration_before_any_device() {
    let _env = EnvGuard::new();

    let mut opener = CountingDeviceOpener::new();
    let error = start(argv(&[]), &FakeRegistry::default(), &mut || opener.open())
        .expect_err("a missing model input refuses startup");
    assert_eq!(opener.calls, 0, "no device opened before the refusal");
    assert!(
        matches!(error, StartupError::Arguments(_)),
        "the parser refuses the missing model input: {error}"
    );

    let mut opener = CountingDeviceOpener::new();
    let error = start(
        argv(&["--model", "not-a-reference"]),
        &FakeRegistry::default(),
        &mut || opener.open(),
    )
    .expect_err("a malformed model input refuses startup");
    assert_eq!(opener.calls, 0, "no device opened before the refusal");
    assert!(
        matches!(
            error,
            StartupError::Config(ConfigError::UnparseableReference { .. })
        ),
        "the configuration refuses the malformed model input: {error}"
    );
}

// --- The startup allocates the cache slot from the checkpoint's configuration. ---

/// A stand-in architecture whose load reads the fixture checkpoint's
/// configuration records and whose cache allocation is the production
/// decoder slot allocation — so the test reads the slot the startup
/// allocated from the checkpoint's configuration.
struct SlotArchitecture {
    id: ArchitectureId,
    whisper: WhisperArchitecture,
}

impl Architecture for SlotArchitecture {
    type Engine = WhisperCheckpointConfig;
    type Cache = KVCache;
    type Error = WhisperLoadError;

    fn id(&self) -> ArchitectureId {
        self.id.clone()
    }

    fn checkpoint_files(&self) -> &'static [&'static str] {
        // The files `load` reads: the two configuration records the
        // checkpoint directory's loader parses.
        &["config.json", "generation_config.json"]
    }

    fn load(&self, source: &CheckpointSource) -> Result<Self::Engine, Self::Error> {
        match source {
            CheckpointSource::Local { path } => WhisperCheckpointConfig::from_checkpoint_dir(path)
                .map_err(|source| WhisperLoadError::CheckpointConfig { source }),
            CheckpointSource::Remote { .. } => Err(WhisperLoadError::RemoteUnresolved),
        }
    }

    fn allocate_cache(&self, engine: &Self::Engine) -> Result<Self::Cache, Self::Error> {
        self.whisper.allocate_slot(engine)
    }

    fn reset_cache(&self, cache: &mut Self::Cache) -> Result<(), Self::Error> {
        cache
            .reset()
            .map_err(|source| WhisperLoadError::Cache { source })
    }

    fn warmup_shapes(&self, _engine: &Self::Engine) -> Result<Vec<WarmupShape>, Self::Error> {
        Ok(Vec::new())
    }

    fn warmup(
        &self,
        _engine: &mut Self::Engine,
        _cache: &mut Self::Cache,
        _shape: &WarmupShape,
    ) -> Result<Duration, Self::Error> {
        Ok(Duration::ZERO)
    }
}

/// The registry the slot test starts through: one `SlotArchitecture` over
/// the opened device, started on the configuration's typed source.
struct SlotRegistry;

impl EngineRegistry for SlotRegistry {
    fn start(
        &self,
        startup: &mut EngineStartup,
        arguments: &ServeArguments,
        inputs: &ModelInputs,
    ) -> Result<ArchitectureId, StartupError> {
        let architecture = SlotArchitecture {
            id: ArchitectureId::new("whisper"),
            whisper: WhisperArchitecture::new(
                arguments.device.clone(),
                arguments.detector_weights.clone(),
            ),
        };
        let id = architecture.id();
        startup
            .register(architecture)
            .map_err(StartupError::Engine)?;
        startup
            .start::<SlotArchitecture>(&id, &inputs.source)
            .map_err(StartupError::Engine)?;
        Ok(id)
    }
}

#[test]
fn startup_allocates_the_slot_from_the_checkpoint_config() {
    let _env = EnvGuard::new();
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("crates/colcheia-whisper/tests/fixtures/whisper-large-v3-turbo");
    let checkpoint = WhisperCheckpointConfig::from_checkpoint_dir(&fixture)
        .expect("the fixture checkpoint's configuration records parse");

    let mut opener = CountingDeviceOpener::new();
    let mut started = start(
        argv(&[
            "--model",
            fixture.to_str().expect("the fixture path is utf-8"),
            "--engine",
            "whisper",
        ]),
        &SlotRegistry,
        &mut || opener.open(),
    )
    .expect("the fixture checkpoint starts through the slot registry");
    assert_eq!(opener.calls, 1, "one device opened for the started engine");

    let id = started.id.clone();
    let slot = started
        .startup
        .cache::<SlotArchitecture>(&id)
        .expect("the start allocated the architecture's cache slot");
    assert_eq!(
        slot.capacity(),
        checkpoint.model.max_target_positions as usize,
        "the slot holds the checkpoint configuration's maximum decode positions"
    );
    assert_eq!(slot.batch(), 1, "the slot holds one window");
    assert_eq!(slot.len(), 0, "no positions are committed at startup");
}

// --- A detector-weights fetch failure refuses startup. ---

#[test]
fn a_fetch_failure_refuses_startup_naming_the_source_and_revision() {
    let mut env = EnvGuard::new();
    env.set("MODEL", "org/model");
    env.set(
        "VOICE_ACTIVITY_BASELINE_WEIGHTS",
        "git+https://127.0.0.1:1/SYSTRAN/faster-whisper#65882eee9f5cdbeeb2d877f1131d48cf241b327d:faster_whisper/assets/silero_vad_v6.onnx",
    );
    let registry = FakeRegistry::default();
    let mut opener = CountingDeviceOpener::new();
    let error = start(argv(&[]), &registry, &mut || opener.open())
        .expect_err("an unreachable git source refuses startup");
    assert!(
        matches!(error, StartupError::DetectorWeights { .. }),
        "the refusal is the detector-weights fetch: {error}"
    );
    let text = error.to_string();
    assert!(
        text.contains("the git source"),
        "the refusal names the source kind: {text}"
    );
    assert!(
        text.contains("127.0.0.1"),
        "the refusal names the host: {text}"
    );
    assert!(
        text.contains("65882eee9f5cdbeeb2d877f1131d48cf241b327d"),
        "the refusal names the revision: {text}"
    );
    assert_eq!(registry.engine_seen(), None, "the registry never started");
}
