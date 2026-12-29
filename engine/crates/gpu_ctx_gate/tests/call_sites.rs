//! Product source reaches the driver paths that synchronize the whole context, or capture, only
//! through the gate.
//!
//! A raw `Runtime::open`, a context's `new_stream`, `result::ctx::synchronize`, the creation or
//! destruction of an NVDEC decoder, or a capture call
//! beside a capture on another thread is refused by the driver and invalidates the capture
//! (`lib.rs`). The calls are legal where the file also names the gate, so the check is on text: a
//! product source file (not a test, not a test module file) that holds one of these calls must be on
//! the list below, and a file on the list must name `gpu_ctx_gate` or `gated`.

use std::fs;
use std::path::{Path, PathBuf};

/// The calls that synchronize the context or capture.
const RAW_CALLS: &[&str] = &[
    "Runtime::open(",
    "Gpu::open(",
    ".new_stream(",
    ".new_stream_with_priority(",
    "ctx::synchronize",
    ".capture_nonempty(",
    ".capture_nonempty::<",
    ".begin_capture(",
    ".prepare(Library::",
    "shim.runtime_create(",
    "shim.runtime_destroy(",
    "shim.engine_deserialize(",
    "shim.engine_destroy(",
    "shim.context_create(",
    "shim.context_destroy(",
    "fns.cuvidCreateDecoder)(",
    "fns.cuvidDestroyDecoder)(",
];

/// Files that make such a call, each inside the gate, and why.
const GATED_FILES: &[(&str, &str)] = &[
    (
        "gpu_runtime/src/gated.rs",
        "the gated open, stream and capture the rest of the engine calls",
    ),
    (
        "gpu_frame/src/cuda.rs",
        "`Ctx::synchronize`, which nvJPEG's free callbacks call on every decode",
    ),
    (
        "gpu_video/src/session.rs",
        "the first stream of the decoder's context (gpu_video names no other engine crate)",
    ),
    (
        "gpu_video/src/ffi.rs",
        "NVDEC's decoder, made and destroyed",
    ),
    (
        "gpu_trt/src/runtime.rs",
        "TensorRT's runtime, made and destroyed",
    ),
    (
        "gpu_trt/src/engine.rs",
        "TensorRT's engine, deserialized and destroyed",
    ),
    (
        "gpu_trt/src/context.rs",
        "TensorRT's execution context, made and destroyed",
    ),
];

fn rust_files(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("a readable source directory") {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            rust_files(&path, found);
        } else if path.extension().is_some_and(|e| e == "rs") {
            found.push(path);
        }
    }
}

/// A file that is test code: under a `tests` directory or named `tests.rs` or `*_tests.rs`.
fn is_test_file(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    name == "tests.rs"
        || name.ends_with("_tests.rs")
        || path.components().any(|c| c.as_os_str() == "tests")
}

#[test]
fn product_source_calls_the_gated_paths_only_inside_the_gate() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for entry in fs::read_dir(&crates).expect("the crates directory") {
        let src = entry.expect("a crate").path().join("src");
        if src.is_dir() {
            rust_files(&src, &mut files);
        }
    }
    let mut ungated = Vec::new();
    let mut listed_seen = Vec::new();
    for path in files.iter().filter(|p| !is_test_file(p)) {
        let text = fs::read_to_string(path).expect("a UTF-8 source file");
        let rel = path
            .strip_prefix(&crates)
            .expect("under the crates directory")
            .to_string_lossy()
            .replace('\\', "/");
        for call in RAW_CALLS.iter().filter(|call| text.contains(**call)) {
            match GATED_FILES.iter().find(|(file, _)| *file == rel) {
                Some(_) => {
                    listed_seen.push(rel.clone());
                    assert!(
                        text.contains("gpu_ctx_gate") || text.contains("gated"),
                        "{rel} makes the raw call `{call}` and does not name the gate"
                    );
                }
                None => ungated.push(format!("{rel}: {call}")),
            }
        }
    }
    assert!(
        ungated.is_empty(),
        "driver calls that must take turns with a stream capture, made outside the gate (use \
         gpu_nn::kernels::open_runtime, gpu_runtime::gated, or gpu_ctx_gate directly):\n{}",
        ungated.join("\n")
    );
    for (file, why) in GATED_FILES {
        assert!(
            listed_seen.iter().any(|seen| seen == file),
            "{file} ({why}) no longer makes a raw call: delete it from GATED_FILES"
        );
    }
}
