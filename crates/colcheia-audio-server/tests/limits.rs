//! The serving limits read from the environment: the queue's capacity and
//! the queue-wait, inference, per-write and upload deadlines.
//!
//! The configuration reads the process environment, so these tests
//! serialize their environment mutations under one guard, like the startup
//! tests.

use std::ffi::{OsStr, OsString};
use std::os::unix::ffi::OsStrExt;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use burn::tensor::Device;
use colcheia::ServeArguments;
use colcheia_audio_server::admit::AdmissionLimits;
use colcheia_audio_server::config::{Config, ModelInputs};
use colcheia_audio_server::intake::IntakeLimits;
use colcheia_audio_server::startup::{start, EngineRegistry, StartupError};
use colcheia_executor::{ArchitectureId, DeviceAbsence, EngineStartup};
use tokio::sync::Semaphore;

static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Every limit variable the configuration reads, so each test starts from
/// an unset environment no matter what the parent process exported.
const TOUCHED: [&str; 5] = [
    "COLCHEIA_QUEUE_CAPACITY",
    "COLCHEIA_QUEUE_WAIT_SECS",
    "COLCHEIA_INFERENCE_DEADLINE_SECS",
    "COLCHEIA_WRITE_DEADLINE_SECS",
    "COLCHEIA_UPLOAD_DEADLINE_SECS",
];

/// Serializes the environment-mutating tests and restores every variable
/// they touched.
struct EnvGuard {
    _lock: MutexGuard<'static, ()>,
    saved: Vec<(String, Option<OsString>)>,
}

impl EnvGuard {
    fn new() -> Self {
        let mut guard = Self {
            _lock: ENV_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
            saved: Vec::new(),
        };
        for key in TOUCHED {
            guard.saved.push((key.to_string(), std::env::var_os(key)));
            std::env::remove_var(key);
        }
        guard
    }

    fn set(&mut self, key: &str, value: &str) {
        self.saved.push((key.to_string(), std::env::var_os(key)));
        std::env::set_var(key, value);
    }

    fn set_os(&mut self, key: &str, value: &OsStr) {
        self.saved.push((key.to_string(), std::env::var_os(key)));
        std::env::set_var(key, value);
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            match value {
                Some(value) => std::env::set_var(&key, value),
                None => std::env::remove_var(&key),
            }
        }
    }
}

fn argv() -> Vec<String> {
    vec![
        "colcheia-audio-server".to_string(),
        "--model".to_string(),
        "openai/whisper-large-v3-turbo".to_string(),
        "--detector-weights".to_string(),
        "weights.safetensors".to_string(),
    ]
}

/// Parse the configuration with the limit variables unset.
fn configure() -> Config {
    Config::parse_args(argv()).expect("the arguments parse")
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

/// A registry the refusal proofs never reach: a limit's refusal settles
/// before the engine input is resolved.
struct NeverRegistry;

impl EngineRegistry for NeverRegistry {
    fn start(
        &self,
        _: &mut EngineStartup,
        _: &ServeArguments,
        _: &ModelInputs,
    ) -> Result<ArchitectureId, StartupError> {
        panic!("a refused limit must settle before the registry is asked");
    }
}

/// Start with one limit variable set to `value` and return the refusal's
/// text; the proof reads the device-opener counter before returning.
fn refused_startup(variable: &str, value: &str) -> String {
    let mut env = EnvGuard::new();
    env.set(variable, value);
    let mut opener = CountingDeviceOpener::new();
    let error = start(argv(), &NeverRegistry, &mut || opener.open())
        .expect_err("a bad limit refuses startup");
    assert_eq!(
        opener.calls, 0,
        "no device opens before the limit's refusal"
    );
    error.to_string()
}

#[test]
fn the_queue_capacity_variable_sets_the_queue_capacity() {
    let mut env = EnvGuard::new();
    env.set("COLCHEIA_QUEUE_CAPACITY", "16");
    let limits = configure().admission_limits().expect("the limits settle");
    assert_eq!(limits.queue_capacity, 16);
}

#[test]
fn the_queue_wait_variable_sets_the_queue_wait_deadline() {
    let mut env = EnvGuard::new();
    env.set("COLCHEIA_QUEUE_WAIT_SECS", "45");
    let limits = configure().admission_limits().expect("the limits settle");
    assert_eq!(limits.max_queue_wait, Duration::from_secs(45));
}

#[test]
fn the_inference_deadline_variable_sets_the_inference_deadline() {
    let mut env = EnvGuard::new();
    env.set("COLCHEIA_INFERENCE_DEADLINE_SECS", "900");
    let limits = configure().admission_limits().expect("the limits settle");
    assert_eq!(limits.max_inference, Duration::from_secs(900));
}

#[test]
fn the_write_deadline_variable_sets_the_write_deadline() {
    let mut env = EnvGuard::new();
    env.set("COLCHEIA_WRITE_DEADLINE_SECS", "20");
    let limits = configure().admission_limits().expect("the limits settle");
    assert_eq!(limits.max_write, Duration::from_secs(20));
}

#[test]
fn the_upload_deadline_variable_sets_the_upload_deadline() {
    let mut env = EnvGuard::new();
    env.set("COLCHEIA_UPLOAD_DEADLINE_SECS", "90");
    let limits = configure()
        .intake_limits()
        .expect("the intake limits settle");
    assert_eq!(limits.max_intake_seconds, 90.0);
}

#[test]
fn unset_limit_variables_settle_the_production_defaults() {
    let _env = EnvGuard::new();
    let config = configure();
    let admission = config.admission_limits().expect("the limits settle");
    assert_eq!(admission.queue_capacity, AdmissionLimits::QUEUE_CAPACITY);
    assert_eq!(admission.max_queue_wait, AdmissionLimits::MAX_QUEUE_WAIT);
    assert_eq!(admission.max_inference, AdmissionLimits::MAX_INFERENCE);
    assert_eq!(admission.max_write, AdmissionLimits::MAX_WRITE);
    let intake = config.intake_limits().expect("the intake limits settle");
    assert_eq!(
        intake.max_intake_seconds,
        IntakeLimits::DEFAULT_MAX_INTAKE_SECONDS
    );
}

#[test]
fn a_non_number_limit_refuses_startup() {
    let text = refused_startup("COLCHEIA_QUEUE_WAIT_SECS", "not-a-number");
    assert!(
        text.contains("COLCHEIA_QUEUE_WAIT_SECS"),
        "the refusal names the variable: {text}"
    );
    assert!(
        text.contains("not-a-number"),
        "the refusal names the value: {text}"
    );
}

#[test]
fn a_zero_limit_refuses_startup() {
    let text = refused_startup("COLCHEIA_QUEUE_WAIT_SECS", "0");
    assert!(
        text.contains("COLCHEIA_QUEUE_WAIT_SECS"),
        "the refusal names the variable: {text}"
    );
    assert!(
        text.contains("\"0\""),
        "the refusal names the value: {text}"
    );
}

#[test]
fn a_negative_limit_refuses_startup() {
    let text = refused_startup("COLCHEIA_QUEUE_WAIT_SECS", "-1");
    assert!(
        text.contains("COLCHEIA_QUEUE_WAIT_SECS"),
        "the refusal names the variable: {text}"
    );
    assert!(
        text.contains("\"-1\""),
        "the refusal names the value: {text}"
    );
}

#[test]
fn every_limit_variable_refuses_a_value_that_is_not_a_positive_whole_number() {
    for variable in TOUCHED {
        for value in ["not-a-number", "0", "-1"] {
            let text = refused_startup(variable, value);
            assert!(
                text.contains(variable),
                "{variable}={value} refuses naming the variable: {text}"
            );
            assert!(
                text.contains(&format!("{value:?}")),
                "{variable}={value} refuses naming the value: {text}"
            );
        }
    }
}

#[test]
fn a_capacity_past_the_permit_ceiling_refuses_startup() {
    let capacity = (Semaphore::MAX_PERMITS as u64 + 1).to_string();
    let text = refused_startup("COLCHEIA_QUEUE_CAPACITY", &capacity);
    assert!(
        text.contains("COLCHEIA_QUEUE_CAPACITY"),
        "the refusal names the variable: {text}"
    );
    assert!(
        text.contains(&capacity),
        "the refusal names the value: {text}"
    );
}

#[test]
fn a_deadline_past_the_instant_range_refuses_startup() {
    let value = u64::MAX.to_string();
    for variable in [
        "COLCHEIA_QUEUE_WAIT_SECS",
        "COLCHEIA_INFERENCE_DEADLINE_SECS",
        "COLCHEIA_WRITE_DEADLINE_SECS",
        "COLCHEIA_UPLOAD_DEADLINE_SECS",
    ] {
        let text = refused_startup(variable, &value);
        assert!(
            text.contains(variable),
            "{variable}={value} refuses naming the variable: {text}"
        );
        assert!(
            text.contains(&value),
            "{variable}={value} refuses naming the value: {text}"
        );
    }
}

#[test]
fn an_empty_limit_value_refuses_startup() {
    let text = refused_startup("COLCHEIA_QUEUE_CAPACITY", "");
    assert!(
        text.contains("COLCHEIA_QUEUE_CAPACITY"),
        "the refusal names the variable: {text}"
    );
    assert!(text.contains("\"\""), "the refusal names the value: {text}");
}

#[test]
fn a_non_utf8_limit_value_refuses_startup() {
    let mut env = EnvGuard::new();
    env.set_os("COLCHEIA_QUEUE_CAPACITY", OsStr::from_bytes(&[0xff]));
    let mut opener = CountingDeviceOpener::new();
    let error = start(argv(), &NeverRegistry, &mut || opener.open())
        .expect_err("a non-UTF-8 limit value refuses startup");
    assert_eq!(
        opener.calls, 0,
        "no device opens before the limit's refusal"
    );
    let text = error.to_string();
    assert!(
        text.contains("COLCHEIA_QUEUE_CAPACITY"),
        "the refusal names the variable: {text}"
    );
}
