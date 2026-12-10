//! The loader on real shared libraries: stand-ins for `libnvinfer.so.11` compiled from
//! `tests/fixtures/stub_nvinfer.c` (plan 09 section 9.1, row T1: "the library loader refuses a
//! library of another major or minor version, and a missing symbol, naming both").

#![expect(
    clippy::unwrap_used,
    reason = "the helpers outside #[test] functions are test code too"
)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use gpu_runtime::fake::{FakeDevice, FakeProbe};
use gpu_runtime::{EvictingGovernor, ModelId, VramBudget};
use gpu_trt::fake::FakeTrt;
use gpu_trt::{
    Allocator, DeviceBlock, DeviceMemory, Library, Logger, Runtime, TrtApi, TrtError, TrtVersion,
};

/// Compiles the stand-in into `dir/libnvinfer.so.11` with `defines`.
fn stub(dir: &Path, defines: &[&str]) -> PathBuf {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/stub_nvinfer.c");
    let out = dir.join(gpu_trt::LIBRARY_FILE);
    let status = Command::new(env!("GPU_TRT_TEST_CC"))
        .args(["-shared", "-fPIC", "-o"])
        .arg(&out)
        .args(defines.iter().map(|d| format!("-D{d}")))
        .arg(&source)
        .status()
        .unwrap();
    assert!(status.success(), "compiling the stand-in library failed");
    out
}

fn open_stub(defines: &[&str]) -> (tempfile::TempDir, Result<Library, TrtError>) {
    let dir = tempfile::tempdir().unwrap();
    stub(dir.path(), defines);
    let result = Library::open(dir.path());
    (dir, result)
}

#[test]
fn the_vendored_headers_are_tensorrt_11_5_0_63() {
    assert_eq!(
        TrtVersion::vendored(),
        TrtVersion {
            major: 11,
            minor: 5,
            patch: 0,
            build: 63
        }
    );
}

#[test]
fn a_directory_without_the_library_is_refused_naming_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let err = Library::open(dir.path()).unwrap_err();
    assert!(matches!(err, TrtError::LibraryMissing { .. }), "{err:?}");
    assert!(err.to_string().contains("libnvinfer.so.11"), "{err}");
}

#[test]
fn the_vendored_release_opens_and_reports_its_version() {
    let (_dir, result) = open_stub(&["STUB_VERSION=110501", "STUB_BUILD=7"]);
    let lib = result.unwrap();
    assert_eq!(lib.version().to_string(), "11.5.1.7");
    assert!(lib.path().ends_with("libnvinfer.so.11"));
}

#[test]
fn another_minor_is_refused_naming_both_versions() {
    let (_dir, result) = open_stub(&["STUB_VERSION=110401", "STUB_BUILD=12"]);
    let err = result.unwrap_err();
    assert!(matches!(err, TrtError::VersionMismatch { .. }), "{err:?}");
    let text = err.to_string();
    assert!(text.contains("11.4.1.12"), "{text}");
    assert!(text.contains("11.5.0.63"), "{text}");
}

#[test]
fn another_major_is_refused_naming_both_versions() {
    let (_dir, result) = open_stub(&["STUB_VERSION=100500", "STUB_BUILD=3"]);
    let text = result.unwrap_err().to_string();
    assert!(
        text.contains("10.5.0.3") && text.contains("11.5.0.63"),
        "{text}"
    );
}

#[test]
fn a_missing_create_entry_point_is_refused_naming_it() {
    let (_dir, result) = open_stub(&["STUB_VERSION=110500", "STUB_BUILD=63", "STUB_NO_CREATE"]);
    let err = result.unwrap_err();
    assert!(
        matches!(
            err,
            TrtError::MissingSymbol {
                symbol: "createInferRuntime_INTERNAL",
                ..
            }
        ),
        "{err:?}"
    );
    assert!(err.to_string().contains("libnvinfer.so.11"), "{err}");
}

#[test]
fn a_missing_build_version_is_refused_naming_it() {
    let (_dir, result) = open_stub(&["STUB_VERSION=110500", "STUB_BUILD=63", "STUB_NO_BUILD"]);
    let err = result.unwrap_err();
    assert!(
        matches!(
            err,
            TrtError::MissingSymbol {
                symbol: "getInferLibBuildVersion",
                ..
            }
        ),
        "{err:?}"
    );
}

struct Memory(FakeDevice);

impl DeviceMemory for Memory {
    fn allocate(&self, bytes: u64) -> Result<DeviceBlock, gpu_runtime::GpuError> {
        use gpu_runtime::DeviceBackend;
        let buffer = self.0.alloc(bytes as usize)?;
        Ok(DeviceBlock::new(0x1000, buffer))
    }
}

fn allocator() -> Allocator {
    let governor = EvictingGovernor::new(
        VramBudget {
            budget_bytes: 1 << 30,
            headroom_bytes: 0,
            reserved_external_bytes: 0,
        },
        Arc::new(FakeProbe::new(1 << 30, 1 << 30)),
    )
    .unwrap();
    Allocator::new(
        Arc::new(governor),
        ModelId::new("tiny"),
        Arc::new(Memory(FakeDevice::default())),
    )
}

/// The real shim's create path: the stand-in's `createInferRuntime_INTERNAL` answers null, and the
/// runtime is refused, not crashed.
#[test]
fn a_library_that_creates_no_runtime_fails_the_runtime_through_the_shim() {
    let (_dir, result) = open_stub(&["STUB_VERSION=110500", "STUB_BUILD=63"]);
    let lib = result.unwrap();
    let err = Runtime::new(&lib, allocator(), Logger::new(|_, _| {})).unwrap_err();
    assert!(
        matches!(
            err,
            TrtError::Call {
                call: "createInferRuntime_INTERNAL",
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn the_fake_reports_the_vendored_version() {
    assert_eq!(FakeTrt::new().version(), TrtVersion::vendored());
}
