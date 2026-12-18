// The C ABI of the TensorRT shim (plan docs/design/v080_rust/09_tensorrt_executor_plan.md section 3.6).
//
// TensorRT exports no C ABI: its runtime is C++ classes (`IRuntime`, `ICudaEngine`, `IExecutionContext`)
// whose methods forward to the library through virtual `mImpl` tables. `op_trt_shim.cpp` calls them through
// the vendored TensorRT 11.5 headers and offers these plain C functions over opaque handles, so Rust
// declares them by hand (`src/ffi.rs`). The shim never links TensorRT: the caller resolves
// `createInferRuntime_INTERNAL` from the library it opened and passes it to `op_trt_runtime_create`.
//
// Every function is `noexcept` on the C++ side and catches every exception: a failure is a null handle,
// `false`, a negative number or `nb_dims == -1`, never an exception across the boundary. Errors TensorRT
// reports go to the `report_error` callback (its `IErrorRecorder`), messages to `log` (its `ILogger`).
//
// Lifetimes are TensorRT's ("How TensorRT Works", Object Lifetimes, and `IRuntime::deserializeCudaEngine`):
// every context is destroyed before its engine and every engine before its runtime. The callbacks'
// `user` pointer must stay valid until `op_trt_runtime_destroy` returns.
#ifndef OP_TRT_SHIM_H
#define OP_TRT_SHIM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OpTrtRuntime OpTrtRuntime;
typedef struct OpTrtEngine OpTrtEngine;
typedef struct OpTrtContext OpTrtContext;

// `nvinfer1::Dims64::MAX_DIMS`.
#define OP_TRT_MAX_DIMS 8

// `nvinfer1::Dims64`; `nb_dims == -1` is TensorRT's "no such tensor or profile".
typedef struct OpTrtDims {
    int32_t nb_dims;
    int64_t d[OP_TRT_MAX_DIMS];
} OpTrtDims;

// `createInferRuntime_INTERNAL(void* logger, int32_t version)` of the opened library.
typedef void* (*OpTrtCreateRuntime)(void* logger, int32_t version);

// The application's side of `ILogger`: one sink for the whole process. TensorRT keeps the first logger it is
// given and the logger must stay valid until every object made through it is released (the `ILogger` comment
// of `NvInferRuntime.h`), so `user` must live as long as the process. Called from TensorRT's worker threads:
// thread safe, never unwinding. Severity is `ILogger::Severity` (0 internal error .. 4 verbose).
typedef struct OpTrtLogSink {
    void* user;
    void (*log)(void* user, int32_t severity, const char* message);
} OpTrtLogSink;

// The application's side of `IErrorRecorder` and `IGpuAsyncAllocator`, one table per runtime. Every callback
// may be called from TensorRT's worker threads and must be thread safe; none may unwind.
typedef struct OpTrtCallbacks {
    void* user;
    // `IErrorRecorder::reportError`: code is `ErrorCode`; returns true when the error is fatal.
    bool (*report_error)(void* user, int32_t code, const char* description);
    // `IGpuAllocator::allocateAsync`: device memory of `size` bytes aligned to `alignment`, or null.
    void* (*allocate)(void* user, uint64_t size, uint64_t alignment, uint32_t flags);
    // `IGpuAllocator::deallocateAsync`: true when `memory` came from `allocate` and is released.
    bool (*deallocate)(void* user, void* memory);
} OpTrtCallbacks;

// The version the shim was compiled against: `NV_TENSORRT_VERSION` ((major * 100 + minor) * 100 + patch),
// and `NV_TENSORRT_BUILD`, of the vendored `NvInferVersion.h`.
int32_t op_trt_header_version(void);
int32_t op_trt_header_build(void);

// A runtime with the process's one logger (the first `logger` ever passed; later ones are ignored), and the
// callbacks as its error recorder and GPU allocator; null on failure.
OpTrtRuntime* op_trt_runtime_create(
    OpTrtCreateRuntime create, const OpTrtLogSink* logger, const OpTrtCallbacks* callbacks);
void op_trt_runtime_destroy(OpTrtRuntime* runtime);

// `IRuntime::deserializeCudaEngine`; null on failure (the reason went to `report_error`).
OpTrtEngine* op_trt_engine_deserialize(OpTrtRuntime* runtime, const void* plan, size_t size);
void op_trt_engine_destroy(OpTrtEngine* engine);
int32_t op_trt_engine_nb_io_tensors(const OpTrtEngine* engine);
// Null when `index` is out of range; the text lives as long as the engine.
const char* op_trt_engine_io_tensor_name(const OpTrtEngine* engine, int32_t index);
// `TensorIOMode`, `DataType` and `TensorFormat` as their integer values.
int32_t op_trt_engine_tensor_io_mode(const OpTrtEngine* engine, const char* name);
int32_t op_trt_engine_tensor_data_type(const OpTrtEngine* engine, const char* name);
int32_t op_trt_engine_tensor_format(const OpTrtEngine* engine, const char* name, int32_t profile);
OpTrtDims op_trt_engine_tensor_shape(const OpTrtEngine* engine, const char* name);
int32_t op_trt_engine_nb_profiles(const OpTrtEngine* engine);
// `selector` is `OptProfileSelector` (0 min, 1 opt, 2 max).
OpTrtDims op_trt_engine_profile_shape(
    const OpTrtEngine* engine, const char* name, int32_t profile, int32_t selector);
// `getDeviceMemorySizeForProfileV2`; negative on failure.
int64_t op_trt_engine_device_memory_for_profile(const OpTrtEngine* engine, int32_t profile);
// `getEngineStat` (`EngineStat`); -1 on failure.
int64_t op_trt_engine_stat(const OpTrtEngine* engine, int32_t stat);

// `createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED)`; null on failure.
OpTrtContext* op_trt_context_create_user_managed(OpTrtEngine* engine);
void op_trt_context_destroy(OpTrtContext* context);
// `setOptimizationProfileAsync`; `stream` is a `cudaStream_t` (a `CUstream`) as an integer.
bool op_trt_context_set_profile(OpTrtContext* context, int32_t profile, uint64_t stream);
bool op_trt_context_set_input_shape(OpTrtContext* context, const char* name, const OpTrtDims* dims);
// `IExecutionContext::getTensorShape`; `nb_dims == -1` on failure.
OpTrtDims op_trt_context_tensor_shape(const OpTrtContext* context, const char* name);
// `setTensorAddress`; `address` is a device pointer as an integer.
bool op_trt_context_set_tensor_address(OpTrtContext* context, const char* name, uint64_t address);
// `setDeviceMemoryV2`; TensorRT returns nothing, a refusal goes to `report_error`.
void op_trt_context_set_device_memory(OpTrtContext* context, uint64_t address, int64_t size);
// `allInputDimensionsSpecified`.
bool op_trt_context_all_input_shapes_set(const OpTrtContext* context);
// `enqueueV3`.
bool op_trt_context_enqueue(OpTrtContext* context, uint64_t stream);

#ifdef __cplusplus
}
#endif

#endif // OP_TRT_SHIM_H
