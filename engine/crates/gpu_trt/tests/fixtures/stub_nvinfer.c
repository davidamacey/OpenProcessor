/* A stand-in for libnvinfer.so.11 in the loader tests (tests/library.rs): the three entry points
 * `gpu_trt::Library::open` resolves, with the version chosen at compile time. It creates no runtime:
 * `createInferRuntime_INTERNAL` answers null, as TensorRT does when it cannot create one.
 *
 *   STUB_VERSION   (major * 100 + minor) * 100 + patch, as getInferLibVersion reports it
 *   STUB_BUILD     the build number getInferLibBuildVersion reports
 *   STUB_NO_CREATE leaves createInferRuntime_INTERNAL out
 *   STUB_NO_BUILD  leaves getInferLibBuildVersion out
 */
#include <stddef.h>
#include <stdint.h>

int32_t getInferLibVersion(void) { return STUB_VERSION; }

#ifndef STUB_NO_BUILD
int32_t getInferLibBuildVersion(void) { return STUB_BUILD; }
#endif

#ifndef STUB_NO_CREATE
void* createInferRuntime_INTERNAL(void* logger, int32_t version)
{
    (void)logger;
    (void)version;
    return NULL;
}
#endif
