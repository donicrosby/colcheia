use burn::cubecl::RuntimeId;
use thiserror::Error;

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
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[allow(clippy::needless_pass_by_value)]
#[error("{}", format_probed(.probed))]
pub struct DeviceAbsence {
    pub(super) probed: Vec<RuntimeProbe>,
}

fn format_probed(probed: &[RuntimeProbe]) -> String {
    if probed.is_empty() {
        return "no accelerator device present: no accelerator runtime is compiled in".into();
    }
    let descriptions: Vec<String> = probed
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
    format!("no accelerator device present: {}", descriptions.join("; "))
}

impl DeviceAbsence {
    /// What each probed runtime answered, in probe order.
    pub fn probed(&self) -> &[RuntimeProbe] {
        &self.probed
    }
}
