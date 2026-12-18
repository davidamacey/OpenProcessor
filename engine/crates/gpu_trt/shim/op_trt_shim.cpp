// The TensorRT shim: the C functions of op_trt_shim.h over the C++ classes of the vendored TensorRT 11.5
// headers (tag v11.5). Each function names the TensorRT call it wraps; the semantics are those of the
// TensorRT 11.5 C++ API reference (NvInferRuntime.h) and of "How TensorRT Works" (Object Lifetimes, Error
// Handling and Logging, Memory, Threading), https://docs.nvidia.com/deeplearning/tensorrt/latest/.
//
// Nothing here links TensorRT: every method called is an inline header method that forwards through the
// object's `mImpl` table, the objects come from the library the caller opened, and `delete` reaches the
// library's destructor through the virtual destructor of `INoCopy`.

#include "op_trt_shim.h"

#include <NvInferRuntime.h>

#include <atomic>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

using nvinfer1::AllocatorFlags;
using nvinfer1::Dims;
using nvinfer1::ErrorCode;
using nvinfer1::ICudaEngine;
using nvinfer1::IExecutionContext;
using nvinfer1::IRuntime;

static_assert(Dims::MAX_DIMS == OP_TRT_MAX_DIMS, "OpTrtDims must mirror nvinfer1::Dims64");

OpTrtDims to_c(Dims const& dims) noexcept
{
    OpTrtDims out{};
    out.nb_dims = dims.nbDims;
    if (dims.nbDims > 0 && dims.nbDims <= OP_TRT_MAX_DIMS)
    {
        for (int32_t i = 0; i < dims.nbDims; ++i)
        {
            out.d[i] = dims.d[i];
        }
    }
    return out;
}

OpTrtDims no_dims() noexcept
{
    OpTrtDims out{};
    out.nb_dims = -1;
    return out;
}

// `ILogger`: forwards every message; TensorRT may call it from worker threads, the sink is thread safe.
class Logger final : public nvinfer1::ILogger
{
public:
    explicit Logger(OpTrtLogSink const& sink) noexcept
        : mSink(sink)
    {
    }

    void log(Severity severity, nvinfer1::AsciiChar const* msg) noexcept override
    {
        mSink.log(mSink.user, static_cast<int32_t>(severity), msg != nullptr ? msg : "");
    }

private:
    OpTrtLogSink mSink;
};

// The one logger of the process, made by the first runtime. TensorRT registers the first logger it is given and
// warns "The logger passed into createInferRuntime differs from one already registered" for every other (and
// keeps using the first), and a logger must stay valid until every object made through it is released
// (`ILogger`, NvInferRuntime.h). A function-local static is made once, thread safely, and never freed.
Logger& process_logger(OpTrtLogSink const& sink) noexcept
{
    static Logger logger(sink);
    return logger;
}

// `IErrorRecorder`: keeps the last kCAPACITY errors for TensorRT's queries (the interface requires them) and
// forwards each to the callback, which owns the record Rust reads. Thread safe, as the interface requires.
class Recorder final : public nvinfer1::IErrorRecorder
{
public:
    explicit Recorder(OpTrtCallbacks const& callbacks) noexcept
        : mCallbacks(callbacks)
    {
    }

    int32_t getNbErrors() const noexcept override
    {
        std::lock_guard<std::mutex> lock(mMutex);
        return static_cast<int32_t>(mErrors.size());
    }

    ErrorCode getErrorCode(int32_t errorIdx) const noexcept override
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (errorIdx < 0 || static_cast<size_t>(errorIdx) >= mErrors.size())
        {
            return ErrorCode::kUNSPECIFIED_ERROR;
        }
        return mErrors[static_cast<size_t>(errorIdx)].first;
    }

    ErrorDesc getErrorDesc(int32_t errorIdx) const noexcept override
    {
        std::lock_guard<std::mutex> lock(mMutex);
        if (errorIdx < 0 || static_cast<size_t>(errorIdx) >= mErrors.size())
        {
            return "";
        }
        return mErrors[static_cast<size_t>(errorIdx)].second.c_str();
    }

    bool hasOverflowed() const noexcept override
    {
        std::lock_guard<std::mutex> lock(mMutex);
        return mOverflowed;
    }

    void clear() noexcept override
    {
        std::lock_guard<std::mutex> lock(mMutex);
        mErrors.clear();
        mOverflowed = false;
    }

    bool reportError(ErrorCode val, ErrorDesc desc) noexcept override
    {
        char const* text = desc != nullptr ? desc : "";
        try
        {
            std::lock_guard<std::mutex> lock(mMutex);
            if (mErrors.size() < kCAPACITY)
            {
                mErrors.emplace_back(val, std::string(text));
            }
            else
            {
                mOverflowed = true;
            }
        }
        catch (...)
        {
            // Out of host memory while keeping the copy: the callback below still gets the error.
        }
        return mCallbacks.report_error(mCallbacks.user, static_cast<int32_t>(val), text);
    }

    RefCount incRefCount() noexcept override
    {
        return ++mRefCount;
    }

    RefCount decRefCount() noexcept override
    {
        return --mRefCount;
    }

private:
    static constexpr size_t kCAPACITY{64};
    OpTrtCallbacks mCallbacks;
    mutable std::mutex mMutex;
    std::vector<std::pair<ErrorCode, std::string>> mErrors;
    bool mOverflowed{false};
    std::atomic<RefCount> mRefCount{0};
};

// `IGpuAsyncAllocator`: every device byte TensorRT allocates through the runtime comes from the callback
// (`IRuntime::setGpuAllocator`: "All GPU memory acquired will use this allocator"). The stream is ignored:
// the Rust side allocates on its own stream-ordered allocator and frees after the engine is destroyed.
class Allocator final : public nvinfer1::IGpuAsyncAllocator
{
public:
    explicit Allocator(OpTrtCallbacks const& callbacks) noexcept
        : mCallbacks(callbacks)
    {
    }

    void* allocateAsync(
        uint64_t const size, uint64_t const alignment, AllocatorFlags const flags, cudaStream_t) noexcept override
    {
        return mCallbacks.allocate(mCallbacks.user, size, alignment, flags);
    }

    bool deallocateAsync(void* const memory, cudaStream_t) noexcept override
    {
        return mCallbacks.deallocate(mCallbacks.user, memory);
    }

private:
    OpTrtCallbacks mCallbacks;
};

} // namespace

// The runtime and the two callback objects it refers to, which must outlive it and every engine (its logger is
// the process's, `process_logger`).
struct OpTrtRuntime
{
    explicit OpTrtRuntime(OpTrtCallbacks const& callbacks) noexcept
        : recorder(callbacks)
        , allocator(callbacks)
    {
    }

    Recorder recorder;
    Allocator allocator;
    IRuntime* runtime{nullptr};
};

namespace {

ICudaEngine* engine_of(OpTrtEngine* engine) noexcept
{
    return reinterpret_cast<ICudaEngine*>(engine);
}

ICudaEngine const* engine_of(OpTrtEngine const* engine) noexcept
{
    return reinterpret_cast<ICudaEngine const*>(engine);
}

IExecutionContext* context_of(OpTrtContext* context) noexcept
{
    return reinterpret_cast<IExecutionContext*>(context);
}

IExecutionContext const* context_of(OpTrtContext const* context) noexcept
{
    return reinterpret_cast<IExecutionContext const*>(context);
}

cudaStream_t stream_of(uint64_t stream) noexcept
{
    return reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
}

bool callbacks_complete(OpTrtCallbacks const* callbacks) noexcept
{
    return callbacks != nullptr && callbacks->report_error != nullptr
        && callbacks->allocate != nullptr && callbacks->deallocate != nullptr;
}

} // namespace

extern "C" {

int32_t op_trt_header_version(void)
{
    return static_cast<int32_t>(NV_TENSORRT_VERSION);
}

int32_t op_trt_header_build(void)
{
    return NV_TENSORRT_BUILD;
}

// `createInferRuntime_INTERNAL(&logger, NV_TENSORRT_VERSION)` (what the header's `createInferRuntime` does),
// then `IRuntime::setErrorRecorder` and `IRuntime::setGpuAllocator`. The recorder is passed on to every
// engine the runtime deserializes and to every context those engines create.
OpTrtRuntime* op_trt_runtime_create(
    OpTrtCreateRuntime create, OpTrtLogSink const* logger, OpTrtCallbacks const* callbacks)
{
    if (create == nullptr || logger == nullptr || logger->log == nullptr || !callbacks_complete(callbacks))
    {
        return nullptr;
    }
    auto* holder = new (std::nothrow) OpTrtRuntime(*callbacks);
    if (holder == nullptr)
    {
        return nullptr;
    }
    holder->runtime = static_cast<IRuntime*>(create(&process_logger(*logger), static_cast<int32_t>(NV_TENSORRT_VERSION)));
    if (holder->runtime == nullptr)
    {
        delete holder;
        return nullptr;
    }
    holder->runtime->setErrorRecorder(&holder->recorder);
    holder->runtime->setGpuAllocator(&holder->allocator);
    return holder;
}

void op_trt_runtime_destroy(OpTrtRuntime* runtime)
{
    if (runtime == nullptr)
    {
        return;
    }
    delete runtime->runtime;
    delete runtime;
}

// `IRuntime::deserializeCudaEngine(void const* blob, std::size_t size)`.
OpTrtEngine* op_trt_engine_deserialize(OpTrtRuntime* runtime, void const* plan, size_t size)
{
    if (runtime == nullptr || plan == nullptr || size == 0)
    {
        return nullptr;
    }
    return reinterpret_cast<OpTrtEngine*>(runtime->runtime->deserializeCudaEngine(plan, size));
}

void op_trt_engine_destroy(OpTrtEngine* engine)
{
    delete engine_of(engine);
}

// `ICudaEngine::getNbIOTensors`.
int32_t op_trt_engine_nb_io_tensors(OpTrtEngine const* engine)
{
    return engine == nullptr ? -1 : engine_of(engine)->getNbIOTensors();
}

// `ICudaEngine::getIOTensorName`.
char const* op_trt_engine_io_tensor_name(OpTrtEngine const* engine, int32_t index)
{
    return engine == nullptr ? nullptr : engine_of(engine)->getIOTensorName(index);
}

// `ICudaEngine::getTensorIOMode`.
int32_t op_trt_engine_tensor_io_mode(OpTrtEngine const* engine, char const* name)
{
    if (engine == nullptr || name == nullptr)
    {
        return -1;
    }
    return static_cast<int32_t>(engine_of(engine)->getTensorIOMode(name));
}

// `ICudaEngine::getTensorDataType`.
int32_t op_trt_engine_tensor_data_type(OpTrtEngine const* engine, char const* name)
{
    if (engine == nullptr || name == nullptr)
    {
        return -1;
    }
    return static_cast<int32_t>(engine_of(engine)->getTensorDataType(name));
}

// `ICudaEngine::getTensorFormat(name, profileIndex)`.
int32_t op_trt_engine_tensor_format(OpTrtEngine const* engine, char const* name, int32_t profile)
{
    if (engine == nullptr || name == nullptr)
    {
        return -1;
    }
    return static_cast<int32_t>(engine_of(engine)->getTensorFormat(name, profile));
}

// `ICudaEngine::getTensorShape`.
OpTrtDims op_trt_engine_tensor_shape(OpTrtEngine const* engine, char const* name)
{
    if (engine == nullptr || name == nullptr)
    {
        return no_dims();
    }
    return to_c(engine_of(engine)->getTensorShape(name));
}

// `ICudaEngine::getNbOptimizationProfiles`.
int32_t op_trt_engine_nb_profiles(OpTrtEngine const* engine)
{
    return engine == nullptr ? -1 : engine_of(engine)->getNbOptimizationProfiles();
}

// `ICudaEngine::getProfileShape(name, profileIndex, OptProfileSelector)`.
OpTrtDims op_trt_engine_profile_shape(OpTrtEngine const* engine, char const* name, int32_t profile, int32_t selector)
{
    if (engine == nullptr || name == nullptr || selector < 0 || selector > 2)
    {
        return no_dims();
    }
    return to_c(engine_of(engine)->getProfileShape(name, profile, static_cast<nvinfer1::OptProfileSelector>(selector)));
}

// `ICudaEngine::getDeviceMemorySizeForProfileV2`.
int64_t op_trt_engine_device_memory_for_profile(OpTrtEngine const* engine, int32_t profile)
{
    return engine == nullptr ? -1 : engine_of(engine)->getDeviceMemorySizeForProfileV2(profile);
}

// `ICudaEngine::getEngineStat`.
int64_t op_trt_engine_stat(OpTrtEngine const* engine, int32_t stat)
{
    if (engine == nullptr || stat < 0 || stat > 1)
    {
        return -1;
    }
    return engine_of(engine)->getEngineStat(static_cast<nvinfer1::EngineStat>(stat));
}

// `ICudaEngine::createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED)`: no scratch is
// allocated; the caller gives it with `setDeviceMemoryV2`.
OpTrtContext* op_trt_context_create_user_managed(OpTrtEngine* engine)
{
    if (engine == nullptr)
    {
        return nullptr;
    }
    return reinterpret_cast<OpTrtContext*>(
        engine_of(engine)->createExecutionContext(nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
}

void op_trt_context_destroy(OpTrtContext* context)
{
    delete context_of(context);
}

// `IExecutionContext::setOptimizationProfileAsync`.
bool op_trt_context_set_profile(OpTrtContext* context, int32_t profile, uint64_t stream)
{
    return context != nullptr && context_of(context)->setOptimizationProfileAsync(profile, stream_of(stream));
}

// `IExecutionContext::setInputShape`.
bool op_trt_context_set_input_shape(OpTrtContext* context, char const* name, OpTrtDims const* dims)
{
    if (context == nullptr || name == nullptr || dims == nullptr || dims->nb_dims < 0
        || dims->nb_dims > OP_TRT_MAX_DIMS)
    {
        return false;
    }
    Dims shape{};
    shape.nbDims = dims->nb_dims;
    for (int32_t i = 0; i < dims->nb_dims; ++i)
    {
        shape.d[i] = dims->d[i];
    }
    return context_of(context)->setInputShape(name, shape);
}

// `IExecutionContext::getTensorShape`: the shape under the context's input shapes; an extent not yet known
// is -1.
OpTrtDims op_trt_context_tensor_shape(OpTrtContext const* context, char const* name)
{
    if (context == nullptr || name == nullptr)
    {
        return no_dims();
    }
    return to_c(context_of(context)->getTensorShape(name));
}

// `IExecutionContext::setTensorAddress`.
bool op_trt_context_set_tensor_address(OpTrtContext* context, char const* name, uint64_t address)
{
    if (context == nullptr || name == nullptr)
    {
        return false;
    }
    return context_of(context)->setTensorAddress(name, reinterpret_cast<void*>(static_cast<uintptr_t>(address)));
}

// `IExecutionContext::setDeviceMemoryV2`.
void op_trt_context_set_device_memory(OpTrtContext* context, uint64_t address, int64_t size)
{
    if (context == nullptr)
    {
        return;
    }
    context_of(context)->setDeviceMemoryV2(reinterpret_cast<void*>(static_cast<uintptr_t>(address)), size);
}

// `IExecutionContext::allInputDimensionsSpecified`.
bool op_trt_context_all_input_shapes_set(OpTrtContext const* context)
{
    return context != nullptr && context_of(context)->allInputDimensionsSpecified();
}

// `IExecutionContext::enqueueV3`.
bool op_trt_context_enqueue(OpTrtContext* context, uint64_t stream)
{
    return context != nullptr && context_of(context)->enqueueV3(stream_of(stream));
}

} // extern "C"
