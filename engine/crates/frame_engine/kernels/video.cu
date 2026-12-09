// Rust engine only: a decoded video frame (NV12, or P016 for 10-bit streams: two planes, luma then
// interleaved Cb Cr, 4:2:0) to interleaved RGB u8 [out_h, out_w, 3], cutting the crop out of the
// coded picture and turning it clockwise by `turns` quarter turns on the way. One thread per
// output pixel.
//
// Colour: studio or full swing as the host's coefficients say (`frame_engine::video::convert`,
// which holds the same arithmetic as a host reference and the table of matrices). Chroma is
// interpolated bilinearly at the sample positions of the unrotated picture (centred siting), then
// the pixel is converted in f32 and rounded to nearest. P016 keeps its sample in the high bits, so
// dividing the value by 256 puts it on the 8-bit scale with the low bits as a fraction; the same
// coefficients then serve both formats.
//
// The destination must not overlap the planes.

__device__ inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// The source pixel, in the cut-out, of output pixel (ox, oy): the cut rotated clockwise by `turns`.
__device__ inline void source_of(int ox, int oy, int turns, int cut_w, int cut_h, int* sx, int* sy)
{
    if (turns == 1) { *sx = oy; *sy = cut_h - 1 - ox; }
    else if (turns == 2) { *sx = cut_w - 1 - ox; *sy = cut_h - 1 - oy; }
    else if (turns == 3) { *sx = cut_w - 1 - oy; *sy = ox; }
    else { *sx = ox; *sy = oy; }
}

template <typename T>
__device__ inline void planes_to_rgb(
    const unsigned char* planes, int pitch, long long chroma_offset, int coded_w, int coded_h,
    int left, int top, int cut_w, int cut_h, int turns, int out_w, int out_h,
    float sample_scale, float y_off, float y_mul, float c_mul,
    float rv, float gu, float gv, float bu, unsigned char* dst)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y;
    if (ox >= out_w || oy >= out_h) return;
    int sx, sy;
    source_of(ox, oy, turns, cut_w, cut_h, &sx, &sy);
    int ax = left + sx, ay = top + sy;

    const T* yrow = (const T*)(planes + (size_t)ay * pitch);
    float y = ((float)yrow[ax] * sample_scale - y_off) * y_mul;

    int cw = (coded_w + 1) / 2, ch = (coded_h + 1) / 2;
    float fx = ((float)ax + 0.5f) * 0.5f - 0.5f;
    float fy = ((float)ay + 0.5f) * 0.5f - 0.5f;
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    float wx = fx - (float)x0, wy = fy - (float)y0;
    int x1 = clampi(x0 + 1, 0, cw - 1), y1 = clampi(y0 + 1, 0, ch - 1);
    x0 = clampi(x0, 0, cw - 1);
    y0 = clampi(y0, 0, ch - 1);
    const unsigned char* cbase = planes + chroma_offset;
    const T* c0 = (const T*)(cbase + (size_t)y0 * pitch);
    const T* c1 = (const T*)(cbase + (size_t)y1 * pitch);
    float cb = 0.0f, cr = 0.0f;
    {
        float t0 = (float)c0[2 * x0] * (1.0f - wx) + (float)c0[2 * x1] * wx;
        float t1 = (float)c1[2 * x0] * (1.0f - wx) + (float)c1[2 * x1] * wx;
        cb = t0 * (1.0f - wy) + t1 * wy;
        t0 = (float)c0[2 * x0 + 1] * (1.0f - wx) + (float)c0[2 * x1 + 1] * wx;
        t1 = (float)c1[2 * x0 + 1] * (1.0f - wx) + (float)c1[2 * x1 + 1] * wx;
        cr = t0 * (1.0f - wy) + t1 * wy;
    }
    cb = (cb * sample_scale - 128.0f) * c_mul;
    cr = (cr * sample_scale - 128.0f) * c_mul;

    float r = y + rv * cr;
    float g = y - gu * cb - gv * cr;
    float b = y + bu * cb;
    unsigned char* q = dst + ((size_t)oy * out_w + ox) * 3;
    q[0] = (unsigned char)clampi(__float2int_rn(r), 0, 255);
    q[1] = (unsigned char)clampi(__float2int_rn(g), 0, 255);
    q[2] = (unsigned char)clampi(__float2int_rn(b), 0, 255);
}

extern "C" __global__ void nv12_to_rgb(
    const unsigned char* planes, int pitch, long long chroma_offset, int coded_w, int coded_h,
    int left, int top, int cut_w, int cut_h, int turns, int out_w, int out_h,
    float y_off, float y_mul, float c_mul, float rv, float gu, float gv, float bu,
    unsigned char* dst)
{
    planes_to_rgb<unsigned char>(planes, pitch, chroma_offset, coded_w, coded_h, left, top, cut_w,
        cut_h, turns, out_w, out_h, 1.0f, y_off, y_mul, c_mul, rv, gu, gv, bu, dst);
}

extern "C" __global__ void p016_to_rgb(
    const unsigned char* planes, int pitch, long long chroma_offset, int coded_w, int coded_h,
    int left, int top, int cut_w, int cut_h, int turns, int out_w, int out_h,
    float y_off, float y_mul, float c_mul, float rv, float gu, float gv, float bu,
    unsigned char* dst)
{
    planes_to_rgb<unsigned short>(planes, pitch, chroma_offset, coded_w, coded_h, left, top, cut_w,
        cut_h, turns, out_w, out_h, 1.0f / 256.0f, y_off, y_mul, c_mul, rv, gu, gv, bu, dst);
}
