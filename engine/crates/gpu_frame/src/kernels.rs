//! The kernel loader: modules of embedded cubins, loaded into the current device's context by
//! exact architecture and cached by name (plan v0.8.0 section 8: "a missing tier is a typed load
//! error, never a silent JIT").
//!
//! Nothing is compiled here. The CUDA C kernels of the frame engine are compiled offline by NVRTC
//! (`cargo xtask kernels frame-cubins`, one exact cubin per architecture) and embedded by the
//! `frame_engine_cubins` crate; the caller passes one program's table of
//! `(architecture, cubin)` pairs and the loader picks the device's. The architecture is
//! `10 * major + minor` of the device's compute capability, so a card the table has no entry for
//! gets [`KernelError::Architecture`] naming the architectures the build has, instead of a
//! module the driver would refuse or JIT-compile.
//!
//! Driver module management: <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html>
//! (`cuModuleLoadData` takes a cubin image).

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use crate::cuda::{Context, CudaError, LoadedFunction, LoadedModule, Stream};

/// The cubins of one program: `(architecture, cubin bytes)` pairs, the architecture being
/// `10 * major + minor` of a compute capability.
pub type ArchImages<'a> = &'a [(u32, &'a [u8])];

/// The architecture number of compute capability `cc`.
pub fn arch_of(cc: (i32, i32)) -> u32 {
    (cc.0.max(0) as u32) * 10 + cc.1.max(0) as u32
}

/// The cubin of `images` built for exactly `device`. A cubin of another architecture is never
/// taken, even a lower one the driver might run: the build ships every card it supports.
///
/// # Errors
///
/// [`KernelError::Architecture`] when `images` has no entry for `device`.
fn select<'a>(name: &str, device: u32, images: ArchImages<'a>) -> Result<&'a [u8], KernelError> {
    images
        .iter()
        .find(|(arch, _)| *arch == device)
        .map(|(_, cubin)| *cubin)
        .ok_or_else(|| KernelError::Architecture {
            name: name.to_string(),
            device,
            available: images.iter().map(|(arch, _)| *arch).collect(),
        })
}

/// Why a kernel did not load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelError {
    /// The program has no cubin for the device's architecture (an empty list means the kernels
    /// were never built).
    Architecture {
        /// The program name given to [`Kernels::load`].
        name: String,
        /// The device's architecture, `10 * major + minor`.
        device: u32,
        /// The architectures the program has cubins for.
        available: Vec<u32>,
    },
    /// A driver call failed (module load, missing kernel name).
    Cuda(CudaError),
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Architecture {
                name,
                device,
                available,
            } if available.is_empty() => write!(
                f,
                "{name} has no cubin for sm_{device}: no cubins are embedded (the frame kernels \
                 are source-only until `cargo xtask kernels frame-cubins` has run)"
            ),
            Self::Architecture {
                name,
                device,
                available,
            } => write!(
                f,
                "{name} has no cubin for sm_{device}; this build has sm_{}",
                available
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(", sm_")
            ),
            Self::Cuda(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for KernelError {}

impl From<CudaError> for KernelError {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}

/// Loads and caches the modules of one device.
pub struct Kernels {
    ctx: Arc<Context>,
    arch: u32,
    cache: Mutex<HashMap<String, Module>>,
}

impl fmt::Debug for Kernels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Kernels")
            .field("arch", &self.arch)
            .finish_non_exhaustive()
    }
}

impl Kernels {
    /// A loader for the context's device; reads its compute capability.
    ///
    /// # Errors
    ///
    /// [`KernelError::Cuda`] when the compute capability cannot be read (no driver).
    pub fn new(ctx: &Arc<Context>) -> Result<Self, KernelError> {
        Ok(Self {
            ctx: ctx.clone(),
            arch: arch_of(ctx.compute_capability()?),
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// The device's architecture, `10 * major + minor`.
    pub fn arch(&self) -> u32 {
        self.arch
    }

    /// The module of the program `name`, loaded from its cubin for this device (loaded once per
    /// name; later calls return the cached module). `name` identifies the program: two tables
    /// under one name would share a module.
    ///
    /// # Errors
    ///
    /// [`KernelError::Architecture`] when `images` has no cubin for the device;
    /// [`KernelError::Cuda`] when the driver refuses the cubin.
    pub fn load(&self, name: &str, images: ArchImages<'_>) -> Result<Module, KernelError> {
        // Loads happen at start; the lock is never taken on a photo's path.
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(m) = cache.get(name) {
            return Ok(m.clone());
        }
        let cubin = select(name, self.arch, images)?;
        let module = Module {
            inner: Arc::new(LoadedModule::load(&self.ctx, cubin)?),
        };
        cache.insert(name.to_string(), module.clone());
        Ok(module)
    }
}

/// A loaded module; cheap to clone.
#[derive(Clone)]
pub struct Module {
    inner: Arc<LoadedModule>,
}

impl fmt::Debug for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Module").finish_non_exhaustive()
    }
}

impl Module {
    /// The kernel `name`; resolve once and keep it.
    ///
    /// # Errors
    ///
    /// [`KernelError::Cuda`] when the module has no kernel `name`.
    pub fn function(&self, name: &str) -> Result<Kernel, KernelError> {
        Ok(Kernel {
            inner: self.inner.function(name)?,
        })
    }

    /// Launch the kernel `name` on `stream` with `args` (resolves the name on each call; a hot
    /// path keeps a [`Kernel`] instead).
    ///
    /// The crate cannot check a kernel's parameter list: `args` must match it in number, order
    /// and type, and every address in it must name memory the kernel may touch. A kernel that
    /// writes outside its arguments corrupts device memory, which the driver reports as a sticky
    /// error that marks the context lost.
    ///
    /// # Errors
    ///
    /// [`KernelError::Cuda`] when `name` is not in the module or the driver refuses the launch.
    pub fn launch(
        &self,
        name: &str,
        cfg: &LaunchConfig,
        stream: &Stream,
        args: &[KernelArg],
    ) -> Result<(), KernelError> {
        self.function(name)?.launch(cfg, stream, args)
    }
}

/// One kernel of a loaded module (keeps the module loaded).
pub struct Kernel {
    inner: LoadedFunction,
}

impl fmt::Debug for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Kernel").finish_non_exhaustive()
    }
}

impl Kernel {
    /// Launch on `stream` (see [`Module::launch`] for what `args` must satisfy).
    ///
    /// # Errors
    ///
    /// [`KernelError::Cuda`] when the driver refuses the launch.
    pub fn launch(
        &self,
        cfg: &LaunchConfig,
        stream: &Stream,
        args: &[KernelArg],
    ) -> Result<(), KernelError> {
        Ok(self.inner.launch(cfg, stream, args)?)
    }
}

/// Grid and block dimensions and dynamic shared memory of one launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchConfig {
    /// Blocks per grid in x, y and z.
    pub grid: (u32, u32, u32),
    /// Threads per block in x, y and z.
    pub block: (u32, u32, u32),
    /// Dynamic shared memory per block, in bytes.
    pub shared_bytes: u32,
}

/// One kernel parameter, passed by value. Device pointers are passed as `U64` addresses
/// ([`crate::cuda::DeviceRange::checked_addr`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KernelArg {
    /// An unsigned 8-bit value (an `unsigned char` parameter).
    U8(u8),
    /// A signed 32-bit value.
    I32(i32),
    /// An unsigned 32-bit value.
    U32(u32),
    /// A signed 64-bit value.
    I64(i64),
    /// An unsigned 64-bit value; a device pointer is passed this way.
    U64(u64),
    /// A 32-bit float.
    F32(f32),
    /// A 64-bit float.
    F64(f64),
}

impl KernelArg {
    pub(crate) fn as_param(&mut self) -> *mut c_void {
        match self {
            Self::U8(v) => std::ptr::from_mut::<u8>(v).cast(),
            Self::I32(v) => std::ptr::from_mut::<i32>(v).cast(),
            Self::U32(v) => std::ptr::from_mut::<u32>(v).cast(),
            Self::I64(v) => std::ptr::from_mut::<i64>(v).cast(),
            Self::U64(v) => std::ptr::from_mut::<u64>(v).cast(),
            Self::F32(v) => std::ptr::from_mut::<f32>(v).cast(),
            Self::F64(v) => std::ptr::from_mut::<f64>(v).cast(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &[u8] = b"cubin 75";
    const B: &[u8] = b"cubin 86";

    #[test]
    fn the_architecture_is_ten_times_major_plus_minor() {
        assert_eq!(arch_of((8, 6)), 86);
        assert_eq!(arch_of((7, 5)), 75);
        assert_eq!(arch_of((12, 0)), 120);
    }

    #[test]
    fn the_exact_architecture_is_chosen() {
        let images: ArchImages<'_> = &[(75, A), (86, B)];
        assert_eq!(select("prep.cu", 86, images).unwrap(), B);
        assert_eq!(select("prep.cu", 75, images).unwrap(), A);
    }

    #[test]
    fn a_missing_architecture_is_a_typed_error_never_the_nearest_cubin() {
        let images: ArchImages<'_> = &[(75, A), (86, B)];
        // sm_80 and sm_89 are not sm_75 or sm_86, and no lower or higher cubin stands in.
        for device in [80, 89, 120] {
            assert_eq!(
                select("prep.cu", device, images).unwrap_err(),
                KernelError::Architecture {
                    name: "prep.cu".into(),
                    device,
                    available: vec![75, 86],
                }
            );
        }
    }

    #[test]
    fn an_unbuilt_table_names_the_build_step() {
        let e = select("prep.cu", 86, &[]).unwrap_err();
        assert_eq!(
            e,
            KernelError::Architecture {
                name: "prep.cu".into(),
                device: 86,
                available: vec![],
            }
        );
        let text = e.to_string();
        assert!(text.contains("prep.cu") && text.contains("sm_86"), "{text}");
        assert!(text.contains("frame-cubins"), "{text}");
    }

    #[test]
    fn the_message_lists_the_architectures_the_build_has() {
        let e = select("orient.cu", 89, &[(75, A), (86, B)]).unwrap_err();
        assert_eq!(
            e.to_string(),
            "orient.cu has no cubin for sm_89; this build has sm_75, sm_86"
        );
    }

    #[test]
    fn a_driver_failure_stays_a_cuda_error() {
        let e = CudaError::LibraryMissing { library: "CUDA" };
        assert!(matches!(KernelError::from(e), KernelError::Cuda(_)));
    }
}
