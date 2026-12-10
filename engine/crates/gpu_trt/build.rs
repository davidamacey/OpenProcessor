//! Compiles the TensorRT shim (`shim/op_trt_shim.cpp`) into a static library with the `cc` crate
//! (<https://docs.rs/cc/1.13.0>: `Build::cpp`, `Build::std`, `Build::compile`, which also prints the
//! `rustc-link-lib` lines for the library and the C++ standard library).
//!
//! The vendored TensorRT 11.5 headers (`include/`) are system includes, so warnings inside NVIDIA's
//! headers do not fail the build while every warning in the shim itself does. `shim/` comes first and
//! holds the `cuda_runtime_api.h` stand-in: no CUDA toolkit and no TensorRT install are needed, and
//! nothing links `libnvinfer` (the library is opened at run time, `src/library.rs`).
//!
//! The loader tests compile stand-in libraries (`tests/fixtures/stub_nvinfer.c`) with the C compiler
//! `cc` finds here, passed to them as `GPU_TRT_TEST_CC`.

use std::path::Path;

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let shim = root.join("shim");
    let include = root.join("include");
    for path in ["shim", "include", "tests/fixtures/stub_nvinfer.c"] {
        println!("cargo:rerun-if-changed={}", root.join(path).display());
    }

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(&shim)
        .flag("-isystem")
        .flag(include.as_os_str())
        .flag("-fvisibility=hidden")
        .warnings(true)
        .extra_warnings(true)
        .warnings_into_errors(true)
        .file(shim.join("op_trt_shim.cpp"))
        .compile("op_trt_shim");

    let c = cc::Build::new().get_compiler();
    println!("cargo:rustc-env=GPU_TRT_TEST_CC={}", c.path().display());
}
