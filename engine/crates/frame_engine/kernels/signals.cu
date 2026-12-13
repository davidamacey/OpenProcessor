// Rust engine only, not read by the Python engine: the exposure and colour counts of the `signals` branch,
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

// The same counts per rectangle of a frame `W` pixels wide (the rectangles of `lap_sums`: int32
// x1, y1, x2, y2, end exclusive, inside the frame and not empty; blockIdx.y picks one). Writes
// out[2 * rect] (dark) and out[2 * rect + 1] (bright), integers only, so the sum is exact whatever
// the order of the adds; the caller zeroes `out`. The bounds are EXPOSURE_LOW and EXPOSURE_HIGH of
// `branches/signals.rs` (a unit test keeps them equal).
#define EXPOSURE_LOW 5
#define EXPOSURE_HIGH 250

extern "C" __global__ void exposure_rects(
    const unsigned char* src, int H, int W,
    const int* rects, int nrects, long long* out)
{
    int rid = blockIdx.y;
    if (rid >= nrects) return;
    int x1 = rects[rid * 4], y1 = rects[rid * 4 + 1], x2 = rects[rid * 4 + 2], y2 = rects[rid * 4 + 3];
    int w = x2 - x1, h = y2 - y1;
    long long n = (long long)w * h;
    long long dark = 0, bright = 0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        int x = (int)(i % w), y = (int)(i / w);
        int g = grey_of(src + ((long long)(y1 + y) * W + (x1 + x)) * 3);
        dark += g <= EXPOSURE_LOW;
        bright += g >= EXPOSURE_HIGH;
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
        atomicAdd((unsigned long long*)&out[rid * 2], (unsigned long long)sd[0]);
        atomicAdd((unsigned long long*)&out[rid * 2 + 1], (unsigned long long)sb[0]);
    }
}

// The colour counts of the same picture: each pixel is one table read (`branches/colour_names.rs`
// builds the table; cell = r6 << 12 | g6 << 6 | b6, the top six bits of each channel). The table's
// class (0..10 a colour, 11 unnamed) is counted into out[0..12] for the whole picture and, when the
// pixel is inside the centre box [x0, x1) x [y0, y1) of a picture `width` pixels wide, again into
// out[12..24]; the caller zeroes `out`. Integers only, so the card and the host reference agree.
#define CLASSES 12
#define ROWS 2

extern "C" __global__ void colour_counts(
    const unsigned char* src, long long pixels, const unsigned char* __restrict__ table,
    long long* out, int width, int x0, int x1, int y0, int y1)
{
    int n[ROWS * CLASSES];
    #pragma unroll
    for (int k = 0; k < ROWS * CLASSES; ++k) n[k] = 0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < pixels;
         i += (long long)gridDim.x * blockDim.x) {
        const unsigned char* p = src + i * 3;
        int cls = table[((p[0] >> 2) << 12) | ((p[1] >> 2) << 6) | (p[2] >> 2)];
        int y = (int)(i / width), x = (int)(i - (long long)y * width);
        int inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1);
        #pragma unroll
        for (int k = 0; k < CLASSES; ++k) {
            int hit = (cls == k);
            n[k] += hit;
            n[CLASSES + k] += hit & inside;
        }
    }
    // per warp by shuffle, then the (at most 8) warps of the block through shared memory
    __shared__ int warp_sum[8][ROWS * CLASSES];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int k = 0; k < ROWS * CLASSES; ++k) {
        int v = n[k];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) warp_sum[warp][k] = v;
    }
    __syncthreads();
    if (threadIdx.x < ROWS * CLASSES) {
        long long total = 0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) total += warp_sum[w][threadIdx.x];
        atomicAdd((unsigned long long*)&out[threadIdx.x], (unsigned long long)total);
    }
}
