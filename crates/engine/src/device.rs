//! Choosing the compute device and the matching dtype.

use std::fmt;

use candle_core::{DType, Device};

use crate::EngineError;

/// Compute device requested by the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    /// The CPU; always available.
    Cpu,
    /// An NVIDIA GPU via CUDA (cargo feature `cuda`).
    Cuda,
    /// An Apple GPU via Metal (cargo feature `metal`).
    Metal,
}

impl fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Metal => "metal",
        })
    }
}

/// Opens the requested device and picks the dtype the model runs in on it:
/// F32 on CPU and Metal (fast and exact there), BF16 on CUDA.
pub fn select_device(kind: DeviceKind) -> Result<(Device, DType), EngineError> {
    match kind {
        DeviceKind::Cpu => Ok((Device::Cpu, DType::F32)),
        DeviceKind::Cuda => open_cuda(),
        DeviceKind::Metal => open_metal(),
    }
}

#[cfg(feature = "cuda")]
fn open_cuda() -> Result<(Device, DType), EngineError> {
    Device::new_cuda(0)
        .map(|device| (device, DType::BF16))
        .map_err(|err| EngineError::DeviceUnavailable {
            device: DeviceKind::Cuda,
            reason: err.to_string(),
        })
}

#[cfg(not(feature = "cuda"))]
fn open_cuda() -> Result<(Device, DType), EngineError> {
    Err(not_compiled(DeviceKind::Cuda))
}

#[cfg(feature = "metal")]
fn open_metal() -> Result<(Device, DType), EngineError> {
    Device::new_metal(0)
        .map(|device| (device, DType::F32))
        .map_err(|err| EngineError::DeviceUnavailable {
            device: DeviceKind::Metal,
            reason: err.to_string(),
        })
}

#[cfg(not(feature = "metal"))]
fn open_metal() -> Result<(Device, DType), EngineError> {
    Err(not_compiled(DeviceKind::Metal))
}

#[cfg(any(not(feature = "cuda"), not(feature = "metal")))]
fn not_compiled(device: DeviceKind) -> EngineError {
    EngineError::DeviceUnavailable {
        device,
        reason: format!(
            "neurotop was built without the `{device}` feature; reinstall with `--features {device}`"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_device_is_always_available() {
        let (device, dtype) = select_device(DeviceKind::Cpu).unwrap();
        assert!(device.is_cpu());
        assert_eq!(dtype, DType::F32);
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_without_feature_explains_rebuild() {
        let err = select_device(DeviceKind::Cuda).unwrap_err();
        assert!(
            matches!(err, EngineError::DeviceUnavailable { .. }),
            "{err:?}"
        );
        assert!(err.to_string().contains("--features cuda"), "{err}");
    }

    #[cfg(not(feature = "metal"))]
    #[test]
    fn metal_without_feature_explains_rebuild() {
        let err = select_device(DeviceKind::Metal).unwrap_err();
        assert!(err.to_string().contains("--features metal"), "{err}");
    }
}
