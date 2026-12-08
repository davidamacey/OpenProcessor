//! Launch shapes and argument helpers shared by the area launchers.
//!
//! Source: `engine/crates/ot-whisper/src/kernels/launch.rs` of the sibling transcription project
//! (`release/v0.8.0`, commit `748d2d78e`), without its packed-pair helper (the kernels here walk
//! elements) and with the two storage precisions.

use cudakit::cudarc::driver::{CudaFunction, DeviceRepr, LaunchConfig};
use cudakit::{Error, LoadedKernels};

use super::NnKernels;

/// Threads per block of the one-thread-per-element kernels.
pub const ELEMENT_THREADS: u32 = 256;

/// The storage precision of a kernel's tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// IEEE binary16, travelling as `u16` bits; entry points end `_f16`.
    F16,
    /// IEEE binary32; entry points end `_f32`.
    F32,
}

/// An element type a kernel takes: `u16` (FP16 bits) or `f32`.
pub trait Element: DeviceRepr + Copy + sealed::Sealed {
    /// Which of a kernel's two entry points serves this type.
    const PRECISION: Precision;
}

impl Element for u16 {
    const PRECISION: Precision = Precision::F16;
}

impl Element for f32 {
    const PRECISION: Precision = Precision::F32;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for u16 {}
    impl Sealed for f32 {}
}

/// One kernel's two entry points, FP16 first.
#[derive(Debug)]
pub struct ByPrecision {
    f16: CudaFunction,
    f32: CudaFunction,
}

impl ByPrecision {
    /// Looks up `names` (`[FP16 entry, FP32 entry]`) in a loaded area.
    ///
    /// # Errors
    ///
    /// cudakit's `KernelMissing` for a name the module lacks.
    pub fn load(kernels: &LoadedKernels<NnKernels>, names: [&str; 2]) -> Result<Self, Error> {
        Ok(Self {
            f16: kernels.function(names[0])?,
            f32: kernels.function(names[1])?,
        })
    }

    /// The entry point for `T`.
    pub fn of<T: Element>(&self) -> &CudaFunction {
        match T::PRECISION {
            Precision::F16 => &self.f16,
            Precision::F32 => &self.f32,
        }
    }
}

/// `value` as a 32-bit launch argument or grid dimension.
///
/// # Errors
///
/// [`Error::DimensionOverflow`] when it does not fit.
pub fn u32_of(context: &'static str, value: usize) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::DimensionOverflow { context, value })
}

/// A 1-D grid of [`ELEMENT_THREADS`]-thread blocks covering `count` threads.
///
/// # Errors
///
/// [`Error::DimensionOverflow`] when the grid does not fit.
pub fn elements(context: &'static str, count: usize) -> Result<LaunchConfig, Error> {
    let count = u32_of(context, count)?;
    Ok(LaunchConfig {
        grid_dim: (count.div_ceil(ELEMENT_THREADS).max(1), 1, 1),
        block_dim: (ELEMENT_THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// A shape or option a kernel does not support, with the reason.
pub fn unsupported(context: &'static str, reason: impl ToString) -> Error {
    Error::Unsupported {
        context,
        reason: reason.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::{ELEMENT_THREADS, elements, u32_of};

    #[test]
    fn element_grids_cover_every_thread() {
        let grid = elements("t", 513).unwrap_or_else(|e| panic!("{e}"));
        assert!(grid.grid_dim.0 * grid.block_dim.0 >= 513);
        assert_eq!(grid.grid_dim.0, 3);
        assert_eq!(grid.block_dim.0, ELEMENT_THREADS);
        let empty = elements("t", 0).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(empty.grid_dim.0, 1);
        assert!(u32_of("t", usize::MAX).is_err());
    }
}
