//! The startup device factory.
//!
//! The device is built once, before the listener binds, and it is the device
//! the engine runs on: the factory never falls back to the portable CPU
//! runtime, because CPU inference is not the served line.
//!
//! The probe is the framework's own, read at cubecl
//! `1f933c32852973c052e2eac3ae08eb62235aa725`, `crates/cubecl/src/device.rs`:
//! the indexed constructors answer a value for every case — a runtime the
//! build does not compile in is `DeviceUnavailable::NotLinked`, a runtime this
//! machine has no device of is `DeviceUnavailable::NoSuchDevice`, and both are
//! errors rather than a device that would fail only at the first call. So a
//! probe here never panics.
//!
//! The runtimes are probed in the order the framework declares them, most
//! capable first (`LINKED` in that file), with the portable runtime left out.
//! A build that compiles in a single accelerator probes nothing else, and a
//! machine with no accelerator of the compiled-in runtimes answers a typed
//! absence the caller exits on.

use std::fmt;

use burn::cubecl::device::DeviceUnavailable;
use burn::cubecl::{Device as CubeDevice, RuntimeId};
use burn::tensor::Device;

/// One accelerator runtime the factory can run on: the runtime the framework
/// names it by, and the framework's constructor for its device at index 0.
struct Accelerator {
    runtime: RuntimeId,
    device_at_zero: fn() -> Result<CubeDevice, DeviceUnavailable>,
}

/// The accelerator runtimes this factory probes, in the framework's declared
/// order: most capable first. The portable CPU runtime is absent on purpose —
/// it is the silent fallback this factory exists to refuse.
const ACCELERATORS: [Accelerator; 2] = [
    Accelerator {
        runtime: RuntimeId::Cuda,
        device_at_zero: || CubeDevice::cuda(0),
    },
    Accelerator {
        runtime: RuntimeId::Hip,
        device_at_zero: || CubeDevice::rocm(0),
    },
];

/// The first present accelerator device at index 0.
///
/// # Errors
///
/// [`DeviceAbsence`] when no runtime in [`ACCELERATORS`] offers a device at
/// index 0. Its message names every probed runtime and what it answered.
pub fn first_present_device() -> Result<Device, DeviceAbsence> {
    probe(&ACCELERATORS)
}

/// Probe `accelerators` in order and return the first device found.
fn probe(accelerators: &[Accelerator]) -> Result<Device, DeviceAbsence> {
    let mut probed = Vec::with_capacity(accelerators.len());
    for accelerator in accelerators {
        match (accelerator.device_at_zero)() {
            Ok(device) => return Ok(Device::new(device)),
            Err(DeviceUnavailable::NotLinked(_)) => probed.push(RuntimeProbe::NotLinked {
                runtime: accelerator.runtime,
            }),
            Err(DeviceUnavailable::NoSuchDevice { available, .. }) => {
                probed.push(RuntimeProbe::NoDevice {
                    runtime: accelerator.runtime,
                    available,
                });
            }
        }
    }
    Err(DeviceAbsence { probed })
}

/// What one probed runtime answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeProbe {
    /// The build does not compile this runtime in.
    NotLinked {
        /// The runtime that was probed.
        runtime: RuntimeId,
    },
    /// The runtime is compiled in and this machine has no device of it.
    NoDevice {
        /// The runtime that was probed.
        runtime: RuntimeId,
        /// How many devices of that kind the runtime reports it has.
        available: usize,
    },
}

/// Why no accelerator device was found at startup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceAbsence {
    probed: Vec<RuntimeProbe>,
}

impl DeviceAbsence {
    /// What each probed runtime answered, in probe order.
    pub fn probed(&self) -> &[RuntimeProbe] {
        &self.probed
    }
}

impl fmt::Display for DeviceAbsence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.probed.is_empty() {
            return f
                .write_str("no accelerator device present: no accelerator runtime is compiled in");
        }
        let probed: Vec<String> = self
            .probed()
            .iter()
            .map(|probe| match probe {
                RuntimeProbe::NotLinked { runtime } => {
                    format!("the {runtime:?} runtime is not linked in this build")
                }
                RuntimeProbe::NoDevice { runtime, available } => {
                    format!("the {runtime:?} runtime has no device ({available} present)")
                }
            })
            .collect();
        write!(f, "no accelerator device present: {}", probed.join("; "))
    }
}

impl std::error::Error for DeviceAbsence {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_list_holds_only_accelerator_runtimes() {
        // The real probe list, not a fabricated one: no entry may name the
        // portable CPU runtime, the silent fallback this factory refuses.
        for accelerator in &ACCELERATORS {
            assert!(
                matches!(
                    accelerator.runtime,
                    RuntimeId::Cuda | RuntimeId::Hip | RuntimeId::Metal | RuntimeId::Wgpu
                ),
                "probe list entry names the portable runtime: {:?}",
                accelerator.runtime
            );
        }
    }

    #[test]
    fn device_absence_is_a_typed_error() {
        // Arrange: a build that links neither accelerator runtime.
        let absent: [Accelerator; 2] = [
            Accelerator {
                runtime: RuntimeId::Cuda,
                device_at_zero: || Err(DeviceUnavailable::NotLinked(RuntimeId::Cuda)),
            },
            Accelerator {
                runtime: RuntimeId::Hip,
                device_at_zero: || Err(DeviceUnavailable::NotLinked(RuntimeId::Hip)),
            },
        ];

        // Act
        let absence = probe(&absent).expect_err("no accelerator offers a device");

        // Assert
        assert_eq!(
            absence.probed().to_vec(),
            vec![
                RuntimeProbe::NotLinked {
                    runtime: RuntimeId::Cuda
                },
                RuntimeProbe::NotLinked {
                    runtime: RuntimeId::Hip
                },
            ]
        );
        assert_eq!(
            absence.to_string(),
            "no accelerator device present: the Cuda runtime is not linked in this build; the Hip runtime is not linked in this build"
        );
    }
}
