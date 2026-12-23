# gpu_ctx_gate

CUDA-free. A stream capture and a whole-context synchronize (`cuCtxSynchronize`) cannot overlap in one
process: the synchronize waits for the capturing stream, which the driver refuses
(`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`), and the refusal also invalidates the capture
(`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`). Thread-local capture mode does not help: it only limits what
the capturing thread itself may call.

Every site that captures calls [`capture`]; every site that synchronizes the whole context, or does a
call that does (the first stream of a new cudarc context object, which `cudakit::Gpu::open` makes), calls
[`context_wide`]. TensorRT's library is closed and its documentation does not say which of its calls
synchronize, so every call that makes or destroys a runtime, an engine or an execution context
(`gpu_trt`) counts as one, and so does the end of a model's runner thread, which frees the sessions of
an unloaded model: the unload of a TensorRT model beside the load of a captured one invalidated the
load's capture. Captures run together, context-wide calls run together, the two kinds never overlap.
`tests/call_sites.rs` fails when product source calls one of those driver paths outside the wrappers.

## What was measured (GPU 1, a capture of 300 memsets on a non-blocking stream, another thread in a loop)

Breaks the capture, in thread-local and in relaxed mode: `cuCtxSynchronize`, and so the first
`CudaContext::new_stream` of a context object with event tracking on (cudarc 0.19.10), and so
`cudakit::Runtime::open`; and `Gpu::prepare` of cuBLAS or cuBLASLt (the handle and workspace), which
invalidated the capture while it succeeded itself.

Does not: a synchronous `cuMemcpy` or `cuMemset` on the legacy stream, a pageable copy, `cuMemAlloc` and
`cuMemFree`, a pinned allocation, an event, a second stream, a module load, the first launch of a kernel,
a runtime drop (module unload, stream destroy). (A stream made without `CU_STREAM_NON_BLOCKING` would be broken by legacy-stream
work, which is why every stream of the engine is non-blocking.)
