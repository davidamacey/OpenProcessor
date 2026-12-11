// The two CUDA runtime types the vendored TensorRT 11.5 runtime headers name outside their comments
// (`cudaStream_t`, `cudaEvent_t`), declared as the CUDA 13 toolkit's `driver_types.h` declares them, so
// the shim compiles on a machine with no CUDA toolkit (CI included). `NvInferRuntimeBase.h` includes
// `<cuda_runtime_api.h>`; build.rs puts this directory, never a toolkit's, on the include path. Nothing
// else is declared: the shim passes streams through as opaque handles and calls no CUDA function.
#ifndef OP_TRT_CUDA_RUNTIME_API_STUB_H
#define OP_TRT_CUDA_RUNTIME_API_STUB_H

typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;

#endif // OP_TRT_CUDA_RUNTIME_API_STUB_H
