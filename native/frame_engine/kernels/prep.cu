
// Resampling in linear light, the renditions only (the stored thumbnails; the model inputs and the
// `signals` picture keep the encoded values, so blur, exposure and colours stay on one scale).
// SRGB_TO_LINEAR is the decoding of the 8-bit sRGB codes (IEC 61966-2-1, W3C CSS Color 4) made in
// float64 and rounded once to float32; `curves::srgb_decode_table` makes the same numbers and a
// test holds the two to the bit. The encoding at the end of `resample_v` clamps the sum to 0..1
// (Lanczos has negative lobes) and uses the exact `powf`, no table.
__constant__ float SRGB_TO_LINEAR[256] = {
    0.0f, 0.000303526991f, 0.000607053982f, 0.000910580973f,
    0.00121410796f, 0.00151763496f, 0.00182116195f, 0.00212468882f,
    0.00242821593f, 0.0027317428f, 0.00303526991f, 0.00334653584f,
    0.00367650739f, 0.00402471703f, 0.00439144205f, 0.00477695325f,
    0.00518151652f, 0.00560539169f, 0.00604883302f, 0.00651209056f,
    0.00699541019f, 0.00749903219f, 0.00802319311f, 0.00856812578f,
    0.00913405884f, 0.00972121768f, 0.010329823f, 0.0109600937f,
    0.0116122449f, 0.012286488f, 0.0129830325f, 0.0137020834f,
    0.0144438436f, 0.0152085144f, 0.0159962941f, 0.0168073755f,
    0.0176419541f, 0.01850022f, 0.0193823613f, 0.0202885624f,
    0.0212190095f, 0.0221738853f, 0.0231533665f, 0.0241576321f,
    0.0251868591f, 0.0262412224f, 0.0273208916f, 0.02842604f,
    0.0295568351f, 0.0307134446f, 0.0318960324f, 0.0331047662f,
    0.0343398079f, 0.0356013142f, 0.0368894488f, 0.0382043719f,
    0.0395462364f, 0.0409151986f, 0.0423114114f, 0.043735031f,
    0.045186203f, 0.0466650873f, 0.0481718257f, 0.0497065671f,
    0.0512694567f, 0.0528606474f, 0.054480277f, 0.0561284907f,
    0.0578054301f, 0.0595112368f, 0.0612460524f, 0.0630100146f,
    0.064803265f, 0.0666259378f, 0.0684781671f, 0.0703600943f,
    0.0722718537f, 0.0742135718f, 0.0761853829f, 0.078187421f,
    0.0802198201f, 0.0822827071f, 0.0843762085f, 0.0865004584f,
    0.0886555836f, 0.0908417106f, 0.0930589661f, 0.0953074694f,
    0.097587347f, 0.0998987257f, 0.102241732f, 0.104616486f,
    0.107023105f, 0.10946171f, 0.111932427f, 0.114435375f,
    0.116970666f, 0.119538426f, 0.122138776f, 0.124771819f,
    0.127437681f, 0.130136475f, 0.13286832f, 0.135633335f,
    0.138431609f, 0.141263291f, 0.144128472f, 0.147027269f,
    0.149959788f, 0.152926147f, 0.155926466f, 0.158960834f,
    0.162029371f, 0.165132195f, 0.168269396f, 0.171441108f,
    0.174647406f, 0.177888423f, 0.18116425f, 0.18447499f,
    0.187820777f, 0.191201687f, 0.194617838f, 0.198069319f,
    0.20155625f, 0.205078736f, 0.208636865f, 0.212230757f,
    0.215860501f, 0.219526201f, 0.223227963f, 0.226965874f,
    0.230740055f, 0.23455058f, 0.238397568f, 0.242281124f,
    0.246201321f, 0.25015828f, 0.254152089f, 0.258182853f,
    0.262250662f, 0.266355604f, 0.270497799f, 0.274677306f,
    0.278894275f, 0.283148736f, 0.287440836f, 0.291770637f,
    0.296138257f, 0.300543785f, 0.304987311f, 0.309468925f,
    0.313988715f, 0.318546772f, 0.323143214f, 0.327778101f,
    0.332451522f, 0.337163627f, 0.341914415f, 0.346704066f,
    0.351532608f, 0.356400132f, 0.361306787f, 0.366252601f,
    0.371237695f, 0.376262128f, 0.38132602f, 0.386429429f,
    0.391572475f, 0.396755219f, 0.401977777f, 0.407240212f,
    0.412542611f, 0.417885065f, 0.423267663f, 0.428690493f,
    0.434153646f, 0.439657182f, 0.445201188f, 0.450785786f,
    0.456411034f, 0.462076992f, 0.467783809f, 0.473531485f,
    0.479320168f, 0.48514995f, 0.491020858f, 0.496932983f,
    0.502886474f, 0.50888133f, 0.514917672f, 0.520995557f,
    0.527115107f, 0.533276379f, 0.539479494f, 0.545724452f,
    0.55201143f, 0.558340371f, 0.564711511f, 0.571124852f,
    0.577580452f, 0.584078431f, 0.590618849f, 0.597201765f,
    0.603827357f, 0.610495567f, 0.617206573f, 0.623960376f,
    0.630757153f, 0.637596846f, 0.644479692f, 0.651405632f,
    0.658374846f, 0.665387273f, 0.672443151f, 0.679542482f,
    0.686685324f, 0.693871737f, 0.701101899f, 0.708375752f,
    0.715693474f, 0.723055124f, 0.730460763f, 0.73791039f,
    0.745404184f, 0.752942204f, 0.760524511f, 0.768151164f,
    0.775822222f, 0.783537805f, 0.791297913f, 0.799102724f,
    0.806952238f, 0.814846575f, 0.822785735f, 0.830769897f,
    0.838799f, 0.846873224f, 0.854992628f, 0.863157213f,
    0.871367097f, 0.8796224f, 0.887923121f, 0.896269381f,
    0.904661179f, 0.913098633f, 0.921581864f, 0.930110872f,
    0.938685715f, 0.947306514f, 0.955973327f, 0.964686275f,
    0.973445296f, 0.982250571f, 0.991102099f, 1.0f
};

template <bool LINEAR>
__device__ __forceinline__ float sample_value(unsigned char v) {
    return LINEAR ? SRGB_TO_LINEAR[v] : (float)v;
}

template <bool LINEAR>
__device__ __forceinline__ unsigned char out_level(float a) {
    if (LINEAR) {
        float v = fminf(fmaxf(a, 0.f), 1.f);
        float e = v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1.f / 2.4f) - 0.055f;
        a = e * 255.f;
    }
    return (unsigned char)fminf(fmaxf(rintf(a), 0.f), 255.f);
}

template <bool LINEAR>
__device__ __forceinline__ void resample_h_body(
    const unsigned char* src, int H, int W,
    int x0, int y0, int rows,
    const int* xmin, const int* xcnt, const float* wx, int kmax, int out_w,
    float* tmp)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (ox >= out_w || r >= rows) return;
    int sy = y0 + r;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    if (sy >= 0 && sy < H) {
        const unsigned char* row = src + (size_t)sy * W * 3;
        int b = xmin[ox], n = xcnt[ox];
        const float* w = wx + (size_t)ox * kmax;
        for (int k = 0; k < n; ++k) {
            int sx = x0 + b + k;
            if (sx < 0 || sx >= W) continue;
            float wk = w[k];
            const unsigned char* p = row + sx * 3;
            a0 += wk * sample_value<LINEAR>(p[0]);
            a1 += wk * sample_value<LINEAR>(p[1]);
            a2 += wk * sample_value<LINEAR>(p[2]);
        }
    }
    float* t = tmp + ((size_t)r * out_w + ox) * 3;
    t[0] = a0; t[1] = a1; t[2] = a2;
}

template <bool LINEAR>
__device__ __forceinline__ void resample_v_body(
    const float* tmp, int out_w,
    const int* ymin, const int* ycnt, const float* wy, int kmax, int out_h, int ybase,
    unsigned char* dst, long long plane, int row_stride)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y;
    if (ox >= out_w || oy >= out_h) return;
    int b = ymin[oy] - ybase, n = ycnt[oy];
    const float* w = wy + (size_t)oy * kmax;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    for (int k = 0; k < n; ++k) {
        const float* t = tmp + ((size_t)(b + k) * out_w + ox) * 3;
        float wk = w[k];
        a0 += wk * t[0]; a1 += wk * t[1]; a2 += wk * t[2];
    }
    size_t o = (size_t)oy * row_stride + ox;
    dst[o] = out_level<LINEAR>(a0);
    dst[o + plane] = out_level<LINEAR>(a1);
    dst[o + 2 * plane] = out_level<LINEAR>(a2);
}

#define RESAMPLE_H_PARAMS \
    const unsigned char* src, int H, int W, int x0, int y0, int rows, \
    const int* xmin, const int* xcnt, const float* wx, int kmax, int out_w, float* tmp
#define RESAMPLE_H_ARGS src, H, W, x0, y0, rows, xmin, xcnt, wx, kmax, out_w, tmp
#define RESAMPLE_V_PARAMS \
    const float* tmp, int out_w, const int* ymin, const int* ycnt, const float* wy, \
    int kmax, int out_h, int ybase, unsigned char* dst, long long plane, int row_stride
#define RESAMPLE_V_ARGS tmp, out_w, ymin, ycnt, wy, kmax, out_h, ybase, dst, plane, row_stride

extern "C" __global__ void resample_h(RESAMPLE_H_PARAMS) { resample_h_body<false>(RESAMPLE_H_ARGS); }
extern "C" __global__ void resample_v(RESAMPLE_V_PARAMS) { resample_v_body<false>(RESAMPLE_V_ARGS); }
extern "C" __global__ void resample_h_linear(RESAMPLE_H_PARAMS) { resample_h_body<true>(RESAMPLE_H_ARGS); }
extern "C" __global__ void resample_v_linear(RESAMPLE_V_PARAMS) { resample_v_body<true>(RESAMPLE_V_ARGS); }

__device__ __forceinline__ int refl(int i, int n) {
    if (n == 1) return 0;
    if (i < 0) return -i;
    if (i >= n) return 2 * n - 2 - i;
    return i;
}

__device__ __forceinline__ int grey(const unsigned char* src, int W, int x, int y) {
    const unsigned char* p = src + ((size_t)y * W + x) * 3;
    return (p[0] * 9798 + p[1] * 19235 + p[2] * 3735 + 16384) >> 15;
}

extern "C" __global__ void lap_sums(
    const unsigned char* src, int H, int W,
    const int* rects, int nrects, long long* out)
{
    int rid = blockIdx.y;
    if (rid >= nrects) return;
    int x1 = rects[rid * 4], y1 = rects[rid * 4 + 1], x2 = rects[rid * 4 + 2], y2 = rects[rid * 4 + 3];
    int w = x2 - x1, h = y2 - y1;
    long long n = (long long)w * h;
    long long s = 0, q = 0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        int x = (int)(i % w), y = (int)(i / w);
        int c = grey(src, W, x1 + x, y1 + y);
        int l = grey(src, W, x1 + refl(x - 1, w), y1 + y) + grey(src, W, x1 + refl(x + 1, w), y1 + y)
              + grey(src, W, x1 + x, y1 + refl(y - 1, h)) + grey(src, W, x1 + x, y1 + refl(y + 1, h))
              - 4 * c;
        s += l; q += (long long)l * l;
    }
    __shared__ long long ss[256];
    __shared__ long long sq[256];
    ss[threadIdx.x] = s; sq[threadIdx.x] = q;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) { ss[threadIdx.x] += ss[threadIdx.x + k]; sq[threadIdx.x] += sq[threadIdx.x + k]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd((unsigned long long*)&out[rid * 2], (unsigned long long)ss[0]);
        atomicAdd((unsigned long long*)&out[rid * 2 + 1], (unsigned long long)sq[0]);
    }
}
