# gpu_trt

TensorRT 11.5 engines inside the native frame engine
(plan [`09_tensorrt_executor_plan.md`](../../../docs/design/v080_rust/09_tensorrt_executor_plan.md), section 3.6).
The engine runs on the caller's CUDA stream and reads and writes the caller's device memory, so no data is copied.

## Layout

| Path | What it holds |
|---|---|
| `include/` | TensorRT's runtime headers, tag `v11.5`, vendored unchanged below one header line (Apache-2.0, `ATTRIBUTION.md`) |
| `shim/op_trt_shim.{h,cpp}` | 24 C functions over opaque handles, wrapping `IRuntime`, `ICudaEngine` and `IExecutionContext`. The C++ side holds one logger for the whole process (TensorRT keeps the first logger it is given, and warns of every other) and, per runtime, the error recorder and GPU allocator, which call back into Rust |
| `shim/cuda_runtime_api.h` | The two CUDA types the headers name (`cudaStream_t`, `cudaEvent_t`), so the shim builds with no CUDA toolkit |
| `build.rs` | Compiles the shim with `cc` (C++17, all warnings errors; the vendored headers are system includes) |
| `src/ffi.rs` | The C declarations, the `Shim` trait over them, and the callback trampolines (`catch_unwind` at the boundary) |
| `src/library.rs` | `Library::open(dir)` loads `libnvinfer.so.11` with `RTLD_NOW` and refuses another major or minor version, naming both |
| `src/{runtime,engine,context}.rs` | The owning `Runtime`, `Engine` and `Context` types. A child holds its parent, so TensorRT's destroy order always holds. A call fails when TensorRT fails it or records an error |
| `src/allocator.rs` | The weights allocator: a VRAM governor lease and caller device memory per allocation. A refused lease fails the load as `LoadError::Vram`. Any power-of-two alignment up to 2 MiB is served (TensorRT 11.5 asked for 512 bytes on the card) |
| `src/fake.rs` | `FakeTrt`, which stands in for TensorRT at the shim's level, so the tests need no card and no TensorRT |

`unsafe` code appears only in `ffi.rs` and `library.rs`. The crate depends on `gpu_runtime`, `gpu_ctx_gate` (making or destroying a runtime, engine or context takes turns with a stream capture), `libloading`, `thiserror` and `tracing`. It does not depend on cudakit: streams and device addresses are raw `u64` values.

## Deviations from plan 09 section 3.6

Both were approved by the coordinator on 10 Dec 2026:

- `NvInfer.h`, the builder API, is not vendored, because no runtime header includes it.
- `shim/cuda_runtime_api.h` stands in for the CUDA toolkit header that `NvInferRuntimeBase.h` includes.

## Tests

`scripts/dev/native_cargo.sh cargo test -p gpu_trt --locked` runs with no card and no TensorRT:

- `tests/library.rs` compiles stand-in libraries from `tests/fixtures/stub_nvinfer.c` to test the loader's refusals.
- `tests/fake.rs` and `tests/allocator.rs` test every rule above the FFI on `FakeTrt`.

The device legs of plan 09 section 9.2 run in a coordinator wave. A tiny public ONNX model, `tests/fixtures/tiny.onnx`, is built into an engine and checked against ONNX Runtime. The `.onnx` is not committed, because `.gitignore` ignores `*.onnx`. Generate it first with the project venv, from the repository root. The output is the same byte for byte every time (sha256 `7d0f282d0025bc826b5621994d213c40865260e465796914d084616ecf1ace9e`):

```bash
.venv/bin/python engine/crates/gpu_trt/tests/fixtures/make_tiny_onnx.py
```

A device test that finds the fixture missing must fail, not skip, and print that command.
