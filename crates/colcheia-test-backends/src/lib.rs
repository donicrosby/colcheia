//! Run-time backend selection for the integration tests and the benchmark
//! harness.
//!
//! One environment variable, `COLCHEIA_BACKEND`, names the runtime the tests
//! run on: `cpu`, `hip` or `cuda`. Unset or empty selects the CPU runtime. The
//! build compiles all three runtimes in unconditionally — each resolves its
//! driver library at run time — so one run-time value selects the backend with
//! no feature flags and no rebuild.
//!
//! A named runtime is required, never assumed. The driver library is probed
//! first, the device count second, and only then is the framework device
//! constructed. An unknown name, a driver library that cannot be loaded and a
//! runtime with zero devices each fail every test with one message naming the
//! runtime and what to fix; nothing falls back to the CPU and nothing is
//! skipped, because a run that quietly used another runtime would report a
//! result it did not produce.
//!
//! The probe boundary, each step a typed outcome:
//!
//! 1. Driver library load. HIP: `cubecl_hip_sys::is_available()` (cubecl-hip-sys
//!    7.14.6085002, `src/dynamic.rs:12`), which loads the HIP runtime libraries
//!    and searches `ROCM_PATH` and `HIP_PATH`. CUDA:
//!    `cudarc::driver::sys::is_culib_present()` (cudarc 0.19.10,
//!    `src/driver/sys/mod.rs:16868`), which loads `libcuda`.
//! 2. Device count. HIP: `hipGetDeviceCount` (cubecl-hip-sys 7.14.6085002,
//!    bound at `src/bindings/bindings_60850.rs:5273`; the same call cubecl-hip
//!    makes in `crates/cubecl-hip/src/runtime.rs:279-302` at cubecl
//!    1f933c32852973c052e2eac3ae08eb62235aa725, where an error answers zero
//!    devices). CUDA: `cudarc::driver::result::device::get_count()` (cudarc
//!    0.19.10, `src/driver/result.rs:119`), after `cudarc::driver::result::init()`
//!    (same file, line 88) initializes the driver.
//! 3. The framework device, by index: `Device::rocm(0)` or `Device::cuda(0)`
//!    (burn b4c723732f2819c5952df1a54b9f587b6a3e477a,
//!    `crates/burn-tensor/src/device.rs:367-381`).
//!
//! Constructing the device is the last step and never the probe: once the
//! driver library has loaded and a device has answered, an error from the
//! constructor is a defect, and it surfaces as one.

use std::fmt;
use std::sync::OnceLock;

use burn::tensor::Device;

mod fault;

pub use fault::{FaultOnMarker, FAULT_MARKER};

/// The environment variable that names the runtime.
pub const BACKEND_VAR: &str = "COLCHEIA_BACKEND";

/// A runtime this build compiles in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// The CPU runtime, the default on every machine.
    Cpu,
    /// The ROCm/HIP runtime, `hip` in `COLCHEIA_BACKEND`.
    Hip,
    /// The CUDA runtime.
    Cuda,
}

impl Backend {
    /// The runtime names `COLCHEIA_BACKEND` accepts, in the order the failure
    /// message lists them: exactly the runtimes this build compiles in.
    pub const KNOWN_NAMES: [&'static str; 3] = ["cpu", "hip", "cuda"];

    /// The runtime's name as `COLCHEIA_BACKEND` spells it.
    pub fn name(self) -> &'static str {
        match self {
            Backend::Cpu => "cpu",
            Backend::Hip => "hip",
            Backend::Cuda => "cuda",
        }
    }

    /// Resolve a value of `COLCHEIA_BACKEND`, or its absence.
    ///
    /// An unset or empty value is the CPU runtime; any other value must name a
    /// compiled-in runtime.
    ///
    /// # Errors
    ///
    /// [`BackendError::UnknownValue`] when the value names no runtime this build
    /// compiles, with one message listing the known names.
    pub fn resolve(value: Option<&str>) -> Result<Self, BackendError> {
        match value {
            None | Some("") => Ok(Backend::Cpu),
            Some(name) => Backend::KNOWN_NAMES
                .iter()
                .position(|known| *known == name)
                .map(|index| [Backend::Cpu, Backend::Hip, Backend::Cuda][index])
                .ok_or_else(|| BackendError::UnknownValue {
                    value: name.to_owned(),
                }),
        }
    }

    /// The runtime this process selected, read from the environment once.
    ///
    /// The value is read on the first call and reused for the life of the
    /// process, so every test in a run selects the same runtime.
    ///
    /// # Panics
    ///
    /// Panics with the error's message when [`Backend::resolve`] rejects the
    /// value, so a run with an unusable selection fails every test with that one
    /// message instead of reporting a result from a fallback.
    pub fn selected() -> Self {
        *SELECTED.get_or_init(|| {
            Backend::resolve(env_value().as_deref()).unwrap_or_else(|error| panic!("{error}"))
        })
    }

    /// The framework device for this runtime, after probing it.
    ///
    /// # Panics
    ///
    /// Panics with the error's message when the runtime's driver library cannot
    /// be loaded or its device enumeration answers zero devices.
    pub fn device(self) -> Device {
        self.try_device().unwrap_or_else(|error| panic!("{error}"))
    }

    /// The framework device for this runtime.
    ///
    /// # Errors
    ///
    /// [`BackendError::DriverUnavailable`] when the named runtime's driver
    /// library cannot be loaded on this machine;
    /// [`BackendError::NoDevice`] when the driver loads but enumeration answers
    /// zero devices.
    pub fn try_device(self) -> Result<Device, BackendError> {
        match self {
            Backend::Cpu => Ok(Device::cpu()),
            Backend::Hip => {
                // Step 1: the driver library. `is_available` loads the HIP
                // runtime libraries; it is false when neither ROCM_PATH nor
                // HIP_PATH holds them and the loader finds none.
                if !cubecl_hip_sys::is_available() {
                    return Err(BackendError::DriverUnavailable {
                        runtime: Backend::Hip,
                        detail: None,
                    });
                }
                // Step 2: the device count.
                if hip_device_count() == 0 {
                    return Err(BackendError::NoDevice {
                        runtime: Backend::Hip,
                    });
                }
                // Step 3: the framework device, by index.
                Ok(Device::rocm(0usize))
            }
            Backend::Cuda => {
                // Step 1: the driver library. `is_culib_present` loads libcuda
                // and reports whether it loaded, without touching driver state.
                let present = unsafe { cudarc::driver::sys::is_culib_present() };
                if !present {
                    return Err(BackendError::DriverUnavailable {
                        runtime: Backend::Cuda,
                        detail: None,
                    });
                }
                cudarc::driver::result::init().map_err(|error| {
                    BackendError::DriverUnavailable {
                        runtime: Backend::Cuda,
                        detail: Some(error.to_string()),
                    }
                })?;
                // Step 2: the device count.
                let count = cudarc::driver::result::device::get_count().map_err(|error| {
                    BackendError::DriverUnavailable {
                        runtime: Backend::Cuda,
                        detail: Some(error.to_string()),
                    }
                })?;
                if count <= 0 {
                    return Err(BackendError::NoDevice {
                        runtime: Backend::Cuda,
                    });
                }
                // Step 3: the framework device, by index.
                Ok(Device::cuda(0usize))
            }
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Why a runtime could not be selected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackendError {
    /// The value of `COLCHEIA_BACKEND` names no runtime this build compiles.
    UnknownValue {
        /// The rejected value.
        value: String,
    },
    /// The named runtime's driver library could not be loaded.
    DriverUnavailable {
        /// The runtime whose driver library could not be loaded.
        runtime: Backend,
        /// The driver's own error, when it reported one.
        detail: Option<String>,
    },
    /// The named runtime's driver loads, but its device enumeration answers zero
    /// devices.
    NoDevice {
        /// The runtime with no device.
        runtime: Backend,
    },
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendError::UnknownValue { value } => write!(
                f,
                "{BACKEND_VAR} value {value:?} names no compiled-in runtime; known runtime names are {}",
                Backend::KNOWN_NAMES.join(", ")
            ),
            BackendError::DriverUnavailable { runtime, detail } => {
                write!(
                    f,
                    "{} driver library could not be loaded: {}",
                    runtime.name(),
                    remedy(*runtime)
                )?;
                match detail {
                    Some(detail) => write!(f, " ({detail})"),
                    None => Ok(()),
                }
            }
            BackendError::NoDevice { runtime } => {
                write!(f, "{} device absent: 0 devices", runtime.name())
            }
        }
    }
}

impl std::error::Error for BackendError {}

/// Report a test's identity with the selected runtime, and return the runtime.
///
/// Prints `<test name> [<runtime>]` as the test's first output line, so a run's
/// output says which runtime produced each result. The default harness captures
/// this output; run `cargo test -- --nocapture` to read it.
///
/// # Panics
///
/// Panics with the error's message when [`Backend::selected`] rejects the value
/// of `COLCHEIA_BACKEND`.
pub fn report(test_name: &str) -> Backend {
    let backend = Backend::selected();
    println!("{test_name} [{}]", backend.name());
    backend
}

/// The selected runtime, read from the environment on first use.
static SELECTED: OnceLock<Backend> = OnceLock::new();

/// The value of `COLCHEIA_BACKEND`, absent when unset.
fn env_value() -> Option<String> {
    std::env::var_os(BACKEND_VAR).map(|value| value.to_string_lossy().into_owned())
}

/// The device count the HIP runtime answers, zero when the call fails.
///
/// This is the call cubecl-hip's own device enumeration makes: an error answers
/// no devices rather than an error, because a machine without the runtime is
/// answering the question, not failing at it.
fn hip_device_count() -> usize {
    let mut count: std::os::raw::c_int = 0;
    // SAFETY: `is_available` proved the HIP libraries loaded, and `count` is a
    // live `c_int` the call writes.
    let status = unsafe { cubecl_hip_sys::hipGetDeviceCount(&mut count) };
    if status == cubecl_hip_sys::HIP_SUCCESS {
        usize::try_from(count).unwrap_or(0)
    } else {
        0
    }
}

/// What to install or set for a runtime whose driver library did not load.
fn remedy(runtime: Backend) -> &'static str {
    match runtime {
        Backend::Cpu => "the CPU runtime needs no driver",
        Backend::Hip => "install ROCm or set ROCM_PATH/HIP_PATH",
        Backend::Cuda => {
            "install the CUDA driver (libcuda) or set LD_LIBRARY_PATH to the directory that holds it"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_value_selects_the_cpu_runtime() {
        // Arrange
        let value = None;

        // Act
        let backend = Backend::resolve(value).expect("unset is the CPU runtime");

        // Assert
        assert_eq!(backend, Backend::Cpu);
    }

    #[test]
    fn empty_value_selects_the_cpu_runtime() {
        // Arrange
        let value = Some("");

        // Act
        let backend = Backend::resolve(value).expect("empty is the CPU runtime");

        // Assert
        assert_eq!(backend, Backend::Cpu);
    }

    #[test]
    fn every_known_name_resolves_to_its_runtime() {
        // Arrange
        let values = ["cpu", "hip", "cuda"];

        // Act
        let resolved: Vec<Backend> = values
            .iter()
            .map(|value| Backend::resolve(Some(value)).expect("a known name resolves"))
            .collect();

        // Assert
        assert_eq!(resolved, vec![Backend::Cpu, Backend::Hip, Backend::Cuda]);
    }

    #[test]
    fn unknown_value_names_the_known_runtimes() {
        // Arrange
        let value = Some("rocm");

        // Act
        let error = Backend::resolve(value).expect_err("an unknown name is rejected");

        // Assert
        assert_eq!(
            error.to_string(),
            "COLCHEIA_BACKEND value \"rocm\" names no compiled-in runtime; known runtime names are cpu, hip, cuda"
        );
    }

    #[test]
    fn a_missing_hip_driver_names_the_path_variables() {
        // Arrange
        let error = BackendError::DriverUnavailable {
            runtime: Backend::Hip,
            detail: None,
        };

        // Act
        let message = error.to_string();

        // Assert
        assert_eq!(
            message,
            "hip driver library could not be loaded: install ROCm or set ROCM_PATH/HIP_PATH"
        );
    }

    #[test]
    fn a_missing_cuda_driver_names_the_driver() {
        // Arrange
        let error = BackendError::DriverUnavailable {
            runtime: Backend::Cuda,
            detail: None,
        };

        // Act
        let message = error.to_string();

        // Assert
        assert!(
            message.starts_with("cuda driver library could not be loaded: install the CUDA driver")
        );
        assert!(message.contains("libcuda"));
    }

    #[test]
    fn a_runtime_with_no_device_names_the_absence() {
        // Arrange
        let error = BackendError::NoDevice {
            runtime: Backend::Hip,
        };

        // Act
        let message = error.to_string();

        // Assert
        assert_eq!(message, "hip device absent: 0 devices");
    }

    #[test]
    fn the_cpu_runtime_needs_no_probe() {
        // Arrange
        let backend = Backend::Cpu;

        // Act
        let device = backend
            .try_device()
            .expect("the CPU runtime is probing-free");

        // Assert
        assert_eq!(device, Device::cpu());
    }
}
