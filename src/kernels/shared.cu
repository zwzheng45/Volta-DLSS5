// Full-resolution stages of the in-process path, where the game's back buffer is copied into a buffer that
// D3D12 shares with CUDA (one thread per output pixel):
//   shared_down    back buffer copy -> BGRA8 colour at the processing resolution (exact area average)
//   shared_apply   back buffer copy + bilinearly upsampled delta -> result in the back buffer's own format,
//                  with an optional on-screen text bitmap on top
//
// Pixel formats (one 32-bit word per pixel, rows `pitch` bytes apart):
//   0  B8G8R8A8   1  R8G8B8A8   2  R10G10B10A2
// The delta is the R10G10B10A2 word that `compose` writes: result - colour, 512 = 0, 511 per unit.
#include "common.cuh"

__device__ __forceinline__ float3 decode(unsigned p, int format)
{
    if (format == 2)
        return make_float3((float)(p & 1023u) * (1.0f / 1023.0f), (float)((p >> 10) & 1023u) * (1.0f / 1023.0f),
                           (float)((p >> 20) & 1023u) * (1.0f / 1023.0f));
    const unsigned first = p & 255u, second = (p >> 8) & 255u, third = (p >> 16) & 255u;
    const float k = 1.0f / 255.0f;
    return format == 0 ? make_float3((float)third * k, (float)second * k, (float)first * k)
                       : make_float3((float)first * k, (float)second * k, (float)third * k);
}

__device__ __forceinline__ float clamp01(float v) { return fminf(fmaxf(v, 0.0f), 1.0f); }

// keeps the alpha bits of the source pixel
__device__ __forceinline__ unsigned encode(float3 c, unsigned source, int format)
{
    if (format == 2) {
        const unsigned r = (unsigned)(clamp01(c.x) * 1023.0f + 0.5f), g = (unsigned)(clamp01(c.y) * 1023.0f + 0.5f),
                       b = (unsigned)(clamp01(c.z) * 1023.0f + 0.5f);
        return r | (g << 10) | (b << 20) | (source & 0xC0000000u);
    }
    const unsigned r = (unsigned)(clamp01(c.x) * 255.0f + 0.5f), g = (unsigned)(clamp01(c.y) * 255.0f + 0.5f),
                   b = (unsigned)(clamp01(c.z) * 255.0f + 0.5f);
    return (format == 0 ? (b | (g << 8) | (r << 16)) : (r | (g << 8) | (b << 16))) | (source & 0xFF000000u);
}

__device__ __forceinline__ const unsigned* row(const unsigned* base, int y, int pitch)
{
    return reinterpret_cast<const unsigned*>(reinterpret_cast<const char*>(base) + (size_t)y * (size_t)pitch);
}

extern "C" __global__ void shared_down(
    const unsigned* __restrict__ source,    // [H] rows of W pixels, `pitch` bytes apart
    unsigned* __restrict__ color,           // [Hp][Wp] BGRA8
    int W, int H, int pitch, int format, int Hp, int Wp)
{
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)Hp * Wp) return;
    const int y = (int)(id / Wp), x = (int)(id % Wp);
    const float rx = (float)W / (float)Wp, ry = (float)H / (float)Hp;
    const float x_begin = (float)x * rx, x_end = (float)(x + 1) * rx;
    const float y_begin = (float)y * ry, y_end = (float)(y + 1) * ry;
    const int ix_first = min((int)floorf(x_begin), W - 1), ix_last = min(max((int)ceilf(x_end) - 1, ix_first), W - 1);
    const int iy_first = min((int)floorf(y_begin), H - 1), iy_last = min(max((int)ceilf(y_end) - 1, iy_first), H - 1);
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    float total = 0.0f;
    for (int iy = iy_first; iy <= iy_last; iy++) {
        const float wy = fminf((float)(iy + 1), y_end) - fmaxf((float)iy, y_begin);
        const unsigned* line = row(source, iy, pitch);
        for (int ix = ix_first; ix <= ix_last; ix++) {
            const float w = wy * (fminf((float)(ix + 1), x_end) - fmaxf((float)ix, x_begin));
            const float3 c = decode(line[ix], format);
            sum.x += w * c.x; sum.y += w * c.y; sum.z += w * c.z;
            total += w;
        }
    }
    const float scale = total > 0.0f ? 1.0f / total : 0.0f;
    const unsigned r = (unsigned)(clamp01(sum.x * scale) * 255.0f + 0.5f), g = (unsigned)(clamp01(sum.y * scale) * 255.0f + 0.5f),
                   b = (unsigned)(clamp01(sum.z * scale) * 255.0f + 0.5f);
    color[id] = b | (g << 8) | (r << 16) | 0xFF000000u;
}

__device__ __forceinline__ float3 delta_at(const unsigned* delta, int Wp, int y, int x)
{
    const unsigned p = delta[(size_t)y * Wp + x];
    const float k = 1.0f / 511.0f;
    return make_float3(((float)(p & 1023u) - 512.0f) * k, ((float)((p >> 10) & 1023u) - 512.0f) * k, ((float)((p >> 20) & 1023u) - 512.0f) * k);
}

extern "C" __global__ void shared_apply(
    const unsigned* __restrict__ source,    // [H] rows of W pixels
    const unsigned* __restrict__ delta,     // [Hp][Wp] R10G10B10A2 delta
    unsigned* __restrict__ result,          // [H] rows of W pixels
    int W, int H, int pitch, int format, int Hp, int Wp,
    int split_x,                            // > 0: columns left of it stay unprocessed (compare), with a marker line
    const unsigned* __restrict__ osd,       // [osd_h][osd_w] premultiplied BGRA8, drawn 1:1 at (osd_x, osd_y); osd_w = 0: none
    int osd_w, int osd_h, int osd_x, int osd_y,
    int flags)                              // 1: the delta is not applied (the frame passes through)
{
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)H * W) return;
    const int y = (int)(id / W), x = (int)(id % W);
    const unsigned p = row(source, y, pitch)[x];
    unsigned* out = const_cast<unsigned*>(row(result, y, pitch)) + x;
    float3 color = decode(p, format);
    bool changed = false;
    if (split_x > 0 && x < split_x) {
        if (split_x - x <= 2) {
            color = make_float3(1.0f, 1.0f, 1.0f);
            changed = true;
        }
    } else if (!(flags & 1)) {
        const float u = ((float)x + 0.5f) * (float)Wp / (float)W - 0.5f, v = ((float)y + 0.5f) * (float)Hp / (float)H - 0.5f;
        const float fu = floorf(u), fv = floorf(v);
        const float tx = u - fu, ty = v - fv;
        const int x0 = min(max((int)fu, 0), Wp - 1), x1 = min(max((int)fu + 1, 0), Wp - 1);
        const int y0 = min(max((int)fv, 0), Hp - 1), y1 = min(max((int)fv + 1, 0), Hp - 1);
        const float3 a = delta_at(delta, Wp, y0, x0), b = delta_at(delta, Wp, y0, x1);
        const float3 c = delta_at(delta, Wp, y1, x0), d = delta_at(delta, Wp, y1, x1);
        const float w00 = (1.0f - tx) * (1.0f - ty), w01 = tx * (1.0f - ty), w10 = (1.0f - tx) * ty, w11 = tx * ty;
        color.x += w00 * a.x + w01 * b.x + w10 * c.x + w11 * d.x;
        color.y += w00 * a.y + w01 * b.y + w10 * c.y + w11 * d.y;
        color.z += w00 * a.z + w01 * b.z + w10 * c.z + w11 * d.z;
        changed = true;
    }
    const int ox = x - osd_x, oy = y - osd_y;
    if (osd_w > 0 && ox >= 0 && ox < osd_w && oy >= 0 && oy < osd_h) {
        const unsigned o = osd[(size_t)oy * osd_w + ox];
        if (o >> 24) {
            const float k = 1.0f / 255.0f, keep = 1.0f - (float)(o >> 24) * k;
            color.x = clamp01(color.x) * keep + (float)((o >> 16) & 255u) * k;
            color.y = clamp01(color.y) * keep + (float)((o >> 8) & 255u) * k;
            color.z = clamp01(color.z) * keep + (float)(o & 255u) * k;
            changed = true;
        }
    }
    *out = changed ? encode(color, p, format) : p;
}
