//! `libnvinfer.so.11`, opened at run time and refused at any version other than the vendored headers'
//! major and minor (plan 09 section 3.6).
//!
//! The file is opened by absolute path from the directory given (`OP_FRAME_ENGINE_TRT_LIB_DIR`,
//! default `/opt/nvidia/lib`), never searched for, with `RTLD_NOW | RTLD_LOCAL`: every symbol the
//! library needs is resolved at open, so a broken install fails there, and nothing it exports leaks
//! into the process's namespace (libloading 0.9.1, `os::unix::Library::open`,
//! <https://docs.rs/libloading/0.9.1/libloading/os/unix/struct.Library.html>; dlopen(3)).
//!
//! Three entry points are resolved: `getInferLibVersion` ("(MAJOR * 100 + MINOR) * 100 + PATCH",
//! `NvInferRuntimeBase.h`), `getInferLibBuildVersion` and `createInferRuntime_INTERNAL`
//! (`NvInferRuntime.h`; what the header's own `createInferRuntime` calls). The handle is leaked, as
//! for nvJPEG (`gpu_frame/src/nvjpeg/ffi.rs`): the runtime's function pointers must stay valid for the
//! life of the process, and unloading a library that ran CUDA initialisers is worse than a leaked
//! handle.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::os::unix::{Library as Dl, RTLD_LOCAL, RTLD_NOW};

use crate::TrtApi;
use crate::errors::TrtError;
use crate::ffi::{CShim, CreateRuntimeFn, Shim, ShimSource, header_version};
use crate::runtime::Logger;

/// The file opened from the library directory.
pub const LIBRARY_FILE: &str = "libnvinfer.so.11";

/// A TensorRT version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrtVersion {
    /// Major.
    pub major: u32,
    /// Minor.
    pub minor: u32,
    /// Patch.
    pub patch: u32,
    /// Build number.
    pub build: u32,
}

impl TrtVersion {
    /// The version of TensorRT's packed integer ((major * 100 + minor) * 100 + patch) and a build
    /// number; `None` for a negative value.
    #[must_use]
    pub fn from_packed(packed: i32, build: i32) -> Option<Self> {
        let packed = u32::try_from(packed).ok()?;
        Some(Self {
            major: packed / 10_000,
            minor: packed / 100 % 100,
            patch: packed % 100,
            build: u32::try_from(build).ok()?,
        })
    }

    /// The version the shim was compiled against: the vendored `NvInferVersion.h` (11.5.0.63).
    #[must_use]
    pub fn vendored() -> Self {
        let (packed, build) = header_version();
        // The header's values are non-negative constants; a negative one would be a broken header,
        // which `Library::open` then refuses as a mismatch.
        Self::from_packed(packed, build).unwrap_or(Self {
            major: 0,
            minor: 0,
            patch: 0,
            build: 0,
        })
    }

    /// Same major and minor.
    #[must_use]
    pub fn same_release(&self, other: &Self) -> bool {
        self.major == other.major && self.minor == other.minor
    }
}

impl fmt::Display for TrtVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}.{}.{}.{}",
            self.major, self.minor, self.patch, self.build
        )
    }
}

/// The opened TensorRT library.
#[derive(Clone)]
pub struct Library {
    path: PathBuf,
    version: TrtVersion,
    shim: Arc<CShim>,
}

impl fmt::Debug for Library {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Library")
            .field("path", &self.path)
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

type VersionFn = unsafe extern "C" fn() -> i32;

fn symbol<T: Copy>(lib: &Dl, path: &Path, name: &'static str) -> Result<T, TrtError> {
    // SAFETY: each caller names the C signature `NvInferRuntime.h` / `NvInferRuntimeBase.h` declares
    // for `name`; the library is leaked, so the pointer never dangles.
    unsafe { lib.get::<T>(name) }
        .map(|s| *s)
        .map_err(|e| TrtError::MissingSymbol {
            path: path.to_owned(),
            symbol: name,
            reason: e.to_string(),
        })
}

impl Library {
    /// Opens `dir/libnvinfer.so.11` and checks its version against the vendored headers.
    ///
    /// # Errors
    ///
    /// [`TrtError::LibraryMissing`] when the file cannot be loaded, [`TrtError::MissingSymbol`] naming
    /// the entry point it lacks, [`TrtError::VersionMismatch`] naming both versions when its major or
    /// minor is not the vendored one.
    pub fn open(dir: &Path) -> Result<Self, TrtError> {
        let path = dir.join(LIBRARY_FILE);
        // SAFETY: loading runs the library's initialisers; this is NVIDIA's TensorRT runtime, opened by
        // absolute path from the directory the deployment names (module docs).
        let lib = unsafe { Dl::open(Some(&path), RTLD_NOW | RTLD_LOCAL) }.map_err(|e| {
            TrtError::LibraryMissing {
                path: path.clone(),
                reason: e.to_string(),
            }
        })?;
        let lib: &'static Dl = Box::leak(Box::new(lib));
        let version_fn: VersionFn = symbol(lib, &path, "getInferLibVersion")?;
        let build_fn: VersionFn = symbol(lib, &path, "getInferLibBuildVersion")?;
        let create: CreateRuntimeFn = symbol(lib, &path, "createInferRuntime_INTERNAL")?;
        // SAFETY: both take no argument and return an `int32_t` (the headers' declarations).
        let (packed, build) = unsafe { (version_fn(), build_fn()) };
        let vendored = TrtVersion::vendored();
        let library =
            TrtVersion::from_packed(packed, build).ok_or_else(|| TrtError::MissingSymbol {
                path: path.clone(),
                symbol: "getInferLibVersion",
                reason: format!("a negative version ({packed}, build {build})"),
            })?;
        if !library.same_release(&vendored) {
            return Err(TrtError::VersionMismatch {
                path,
                library,
                vendored,
            });
        }
        // SAFETY: `create` is this library's `createInferRuntime_INTERNAL`; its version matches the
        // headers the shim is compiled against, and the library is leaked above.
        let shim = Arc::new(unsafe { CShim::new(create, Logger::tracing()) });
        Ok(Self {
            path,
            version: library,
            shim,
        })
    }

    /// The file opened.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl ShimSource for Library {
    fn shim(&self) -> Arc<dyn Shim> {
        Arc::clone(&self.shim) as Arc<dyn Shim>
    }
}

impl TrtApi for Library {
    fn version(&self) -> TrtVersion {
        self.version
    }
}
