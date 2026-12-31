pub use colcheia_executor::DeviceAbsence;

/// Select the first present accelerator device for server startup.
pub fn first_present_device() -> Result<burn::tensor::Device, DeviceAbsence> {
    colcheia_executor::first_present_device()
}
