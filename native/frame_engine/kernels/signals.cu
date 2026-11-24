// Rust engine only, not read by the Python engine: the exposure counts of the `signals` branch,
// the grey values at or below `low` and at or above `high` of an interleaved RGB picture. The grey
// is prep.cu's (`grey`, BT.601 in integers); the Laplacian sums of the same picture are prep.cu's
// `lap_sums`. out[0] counts the dark values, out[1] the bright ones; the caller zeroes `out`.
__device__ __forceinline__ int grey_of(const unsigned char* p) {
    return (p[0] * 9798 + p[1] * 19235 + p[2] * 3735 + 16384) >> 15;
}

extern "C" __global__ void exposure_counts(
    const unsigned char* src, long long pixels, int low, int high, long long* out)
{
    long long dark = 0, bright = 0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < pixels;
         i += (long long)gridDim.x * blockDim.x) {
        int g = grey_of(src + i * 3);
        dark += g <= low;
        bright += g >= high;
    }
    __shared__ long long sd[256];
    __shared__ long long sb[256];
    sd[threadIdx.x] = dark; sb[threadIdx.x] = bright;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) { sd[threadIdx.x] += sd[threadIdx.x + k]; sb[threadIdx.x] += sb[threadIdx.x + k]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd((unsigned long long*)&out[0], (unsigned long long)sd[0]);
        atomicAdd((unsigned long long*)&out[1], (unsigned long long)sb[0]);
    }
}
