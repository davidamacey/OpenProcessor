//! Launcher of the `gelu` area: exact-erf GELU through libdevice's `erff`, an area of its own
//! because a libdevice call changes how the area links (`engine/kernels/op-nn-kernels/src/gelu.rs`).
//! Host references: [`crate::reference::elementwise::gelu_erf`] and
//! [`crate::reference::emulate::gelu_erf`].

use cudakit::Error;
use cudakit::cudarc::driver::{CudaStream, CudaViewMut};

use super::elementwise::launch_unary;
use super::launch::{ByPrecision, Element};
use super::{NnKernels, NnRuntime};

/// The entry points the host looks up in this area.
pub const ENTRIES: &[&str] = &["gelu_erf_f16", "gelu_erf_f32"];

/// Each kernel's parameter list in the device source, with `{T}` for the element type
/// (`tests/kernel_abi.rs` compares it with the source).
pub const ABI: &[(&str, &str)] = &[("gelu_erf", "x: DisjointSlice<{T}>")];

/// The `gelu` kernels, loaded for one device.
#[derive(Debug)]
pub struct Gelu {
    erf: ByPrecision,
}

impl Gelu {
    /// Loads the `gelu` area.
    ///
    /// # Errors
    ///
    /// cudakit's error when the area is not compiled in or not built for this device.
    pub fn load(runtime: &NnRuntime) -> Result<Self, Error> {
        let kernels = runtime.load_embedded(NnKernels::Gelu)?;
        Ok(Self {
            erf: ByPrecision::load(&kernels, ["gelu_erf_f16", "gelu_erf_f32"])?,
        })
    }

    /// `x = x * 0.5 * (1 + erf(x / sqrt 2))` in place.
    ///
    /// # Errors
    ///
    /// [`Error::DimensionOverflow`] for a tensor past 2^32 elements; a launch error.
    pub fn erf<T: Element>(
        &self,
        stream: &CudaStream,
        x: &mut CudaViewMut<'_, T>,
    ) -> Result<(), Error> {
        launch_unary(stream, self.erf.of::<T>(), "gelu_erf", x)
    }
}
