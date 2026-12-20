// Full-resolution stages of the in-process path, where the game's back buffer is copied into a buffer that
// D3D12 shares with CUDA (one thread per output pixel):
//   shared_down    back buffer copy -> BGRA8 colour at the processing resolution (exact area average)
//   shared_motion  current motion vectors -> offsets to the last network pass, composed across reuse frames
//   shared_history_fix  give pixels without a history sample their current colour as on the first frame
//   shared_apply   back buffer copy + bilinearly upsampled delta -> result in the back buffer's own format,
//                  with an optional on-screen text bitmap on top
// The names carry the version of their argument lists: a runtime only finds the kernels it knows how to call.
//
// Pixel formats (rows `pitch` bytes apart):
//   0  B8G8R8A8   1  R8G8B8A8   2  R10G10B10A2      one 32-bit word per pixel
//   3  R16G16B16A16_FLOAT                           four halves per pixel
//   4  R11G11B10_FLOAT                              packed linear scene colour
// Transfers, what the values mean:
//   0  display-referred SDR (sRGB): the domain the network works in, used as it is
//   1  HDR10: ST.2084 (PQ) code values, BT.2020 primaries (format 2)
//   2  scRGB: linear light, BT.709 primaries, 1.0 = 80 nits (format 3)
//   3  pre-exposed linear scene, white = 80 * preExposure (format 3 or 4)
// The delta is the R10G10B10A2 word that `compose` writes: result - colour, 512 = 0, 511 per unit.
//
// HDR. The network takes and returns a display-referred picture in 0..1, so HDR light is brought there and back:
//   proxy    linear BT.709 light with `white` nits at 1.0; what lies above 0.75 is rolled off towards 1.0 on the
//            largest channel (all three scaled alike, which keeps the hue); sRGB encoding
//   result   the network's delta is added to the proxy of the full-resolution pixel, the sum decoded and the
//            roll-off of that pixel undone:   light' = expand * srgb_decode(proxy + delta) + min(light, 0)
// Below the knee this is exactly what the SDR path does. Above it a change of the proxy scales the light in
// proportion instead of being pushed through the inverse of the roll-off, whose slope there would blow up the
// network's small frame-to-frame differences. Light outside BT.709 (negative components) is kept as it is, and
// a pixel whose delta is zero is written back bit for bit.
#include "common.cuh"

struct Pixel { unsigned lo, hi; };  // format 3: lo = R | G << 16, hi = B | A << 16. Others use lo.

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

__device__ __forceinline__ Pixel load(const unsigned* line, int x, int format)
{
    Pixel p;
    if (format == 3) {
        p.lo = line[2 * x];
        p.hi = line[2 * x + 1];
    } else {
        p.lo = line[x];
        p.hi = 0u;
    }
    return p;
}

__device__ __forceinline__ void store(unsigned* line, int x, int format, Pixel p)
{
    if (format == 3) {
        line[2 * x] = p.lo;
        line[2 * x + 1] = p.hi;
    } else {
        line[x] = p.lo;
    }
}

// ---- HDR -------------------------------------------------------------------------------------------------

__device__ __forceinline__ float srgb_encode(float x) { return x <= 0.0031308f ? x * 12.92f : 1.055f * powf(x, 1.0f / 2.4f) - 0.055f; }
__device__ __forceinline__ float srgb_decode(float x) { return x <= 0.04045f ? x * (1.0f / 12.92f) : powf((x + 0.055f) * (1.0f / 1.055f), 2.4f); }

// ST.2084: code value 0..1 <-> light, 1.0 = 10000 nits.
// The decoding is written with t = 1 - e^(1/m2): c2 - c3 e^(1/m2), as the standard has it, is the small difference
// of two large numbers at the bright end and would cost two digits there (c1 = c3 - c2 + 1 makes the two forms equal).
__device__ __forceinline__ float pq_decode(float e)
{
    const float t = -expm1f(logf(e) * (1.0f / 78.84375f));     // e = 0: t = 1
    return powf(fmaxf(0.1640625f - t, 0.0f) / (0.1640625f + 18.6875f * t), 1.0f / 0.1593017578125f);
}

__device__ __forceinline__ float pq_encode(float l)
{
    const float y = powf(clamp01(l), 0.1593017578125f);
    return powf((0.8359375f + 18.8515625f * y) / (1.0f + 18.6875f * y), 78.84375f);
}

__device__ __forceinline__ float half_bits(unsigned bits) { return __half2float(__ushort_as_half((unsigned short)(bits & 0xFFFFu))); }

// A NaN or an infinity in a float back buffer must not spread: fmaxf/fminf return the operand that is a number.
__device__ __forceinline__ float keep_finite(float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); }

// The three unsigned channels share binary16's exponent bias. Pad their fractions
// on the right for an exact conversion, including subnormal values.
__device__ __forceinline__ Pixel expand_r11(unsigned word)
{
    return {((word & 2047u) << 4) | (((word >> 11) & 2047u) << 20), (word >> 22) << 5};
}

// Match scene_apply_shader.h, including round-to-nearest-even at the subnormal boundary.
__device__ __forceinline__ unsigned pack_ufloat(float v, unsigned fraction)
{
    if (!(v > 0)) return 0;
    unsigned bits = __float_as_uint(v);
    if (bits < 0x38800000u) return __float2uint_rn(v * float(1u << (14 + fraction)));
    bits -= 0x38000000u;
    const unsigned shift = 23 - fraction;
    const unsigned increment = (1u << (shift - 1)) - 1u + ((bits >> shift) & 1u);
    return min((bits + increment) >> shift, (31u << fraction) - 1u);
}

// Linear BT.709 light of an HDR pixel with `white` nits at 1.0. Components may be negative (outside BT.709).
__device__ __forceinline__ float3 hdr_light(Pixel p, int transfer, float white)
{
    if (transfer == 1) {
        const float k = 1.0f / 1023.0f, scale = 10000.0f / white;
        const float r = pq_decode((float)(p.lo & 1023u) * k) * scale, g = pq_decode((float)((p.lo >> 10) & 1023u) * k) * scale,
                    b = pq_decode((float)((p.lo >> 20) & 1023u) * k) * scale;
        return make_float3(1.6604910f * r - 0.5876411f * g - 0.0728499f * b, -0.1245505f * r + 1.1328999f * g - 0.0083494f * b,
                           -0.0181508f * r - 0.1005789f * g + 1.1187297f * b);
    }
    const float scale = 80.0f / white;
    return make_float3(keep_finite(half_bits(p.lo) * scale), keep_finite(half_bits(p.lo >> 16) * scale), keep_finite(half_bits(p.hi) * scale));
}

// The network's view of that light (sRGB-encoded, 0..1) and the factor that undoes the roll-off (>= 1).
__device__ __forceinline__ float3 hdr_proxy(float3 light, float* expand)
{
    float3 c = make_float3(fmaxf(light.x, 0.0f), fmaxf(light.y, 0.0f), fmaxf(light.z, 0.0f));
    const float m = fmaxf(c.x, fmaxf(c.y, c.z));
    float e = 1.0f;
    if (m > 0.75f) {
        const float rolled = 0.75f + 0.25f * (1.0f - expf(-4.0f * (m - 0.75f)));
        const float s = rolled / m;
        e = m / rolled;
        c.x *= s; c.y *= s; c.z *= s;
    }
    *expand = e;
    return make_float3(srgb_encode(fminf(c.x, 1.0f)), srgb_encode(fminf(c.y, 1.0f)), srgb_encode(fminf(c.z, 1.0f)));
}

// keeps the alpha of the source pixel
__device__ __forceinline__ Pixel hdr_encode(float3 light, Pixel source, int transfer, float white)
{
    Pixel out = source;
    if (transfer == 1) {
        const float scale = white / 10000.0f;
        const float r = (0.6274040f * light.x + 0.3292820f * light.y + 0.0433136f * light.z) * scale,
                    g = (0.0690970f * light.x + 0.9195400f * light.y + 0.0113612f * light.z) * scale,
                    b = (0.0163916f * light.x + 0.0880132f * light.y + 0.8955950f * light.z) * scale;
        const unsigned cr = (unsigned)(pq_encode(r) * 1023.0f + 0.5f), cg = (unsigned)(pq_encode(g) * 1023.0f + 0.5f),
                       cb = (unsigned)(pq_encode(b) * 1023.0f + 0.5f);
        out.lo = cr | (cg << 10) | (cb << 20) | (source.lo & 0xC0000000u);
    } else {
        const float scale = white / 80.0f;
        const unsigned hr = __half_as_ushort(__float2half_rn(keep_finite(light.x * scale))), hg = __half_as_ushort(__float2half_rn(keep_finite(light.y * scale))),
                       hb = __half_as_ushort(__float2half_rn(keep_finite(light.z * scale)));
        out.lo = hr | (hg << 16);
        out.hi = hb | (source.hi & 0xFFFF0000u);
    }
    return out;
}

// ---- kernels ---------------------------------------------------------------------------------------------

template<bool Packed>
__device__ __forceinline__ void downsample(
    const unsigned* __restrict__ source,    // [H] rows of W pixels, `pitch` bytes apart
    unsigned* __restrict__ color,           // [Hp][Wp] BGRA8
    int W, int H, int pitch, int format, int Hp, int Wp,
    int transfer, float white)              // white: nits at 1.0 of the proxy (HDR transfers)
{
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)Hp * Wp) return;
    const int y = (int)(id / Wp), x = (int)(id % Wp);
    // The footprint of the output pixel in the source: columns [x W, (x + 1) W) in units of 1/Wp of a source
    // pixel, rows alike. In these units the weights of the taps are whole numbers (below 2^24: exact as floats),
    // and they add up to W H.
    const int x_begin = x * W, x_end = x_begin + W, y_begin = y * H, y_end = y_begin + H;
    const int ix_first = x_begin / Wp, ix_last = (x_end - 1) / Wp;
    const int iy_first = y_begin / Hp, iy_last = (y_end - 1) / Hp;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for (int iy = iy_first; iy <= iy_last; iy++) {
        const int wy = min((iy + 1) * Hp, y_end) - max(iy * Hp, y_begin);
        const unsigned* line = row(source, iy, pitch);
        for (int ix = ix_first; ix <= ix_last; ix++) {
            const float w = (float)(wy * (min((ix + 1) * Wp, x_end) - max(ix * Wp, x_begin)));
            float3 c;
            if (transfer == 0) {
                c = decode(line[ix], format);
            } else {
                float expand;
                const Pixel p = Packed ? expand_r11(line[ix]) : load(line, ix, format);
                c = hdr_proxy(hdr_light(p, transfer, white), &expand);
            }
            sum.x += w * c.x; sum.y += w * c.y; sum.z += w * c.z;
        }
    }
    const float scale = 1.0f / ((float)W * (float)H);
    const unsigned r = (unsigned)(clamp01(sum.x * scale) * 255.0f + 0.5f), g = (unsigned)(clamp01(sum.y * scale) * 255.0f + 0.5f),
                   b = (unsigned)(clamp01(sum.z * scale) * 255.0f + 0.5f);
    color[id] = b | (g << 8) | (r << 16) | 0xFF000000u;
}

extern "C" __global__ void shared_down_v2(const unsigned* source, unsigned* color, int W, int H, int pitch,
                                         int format, int Hp, int Wp, int transfer, float white)
{
    downsample<false>(source, color, W, H, pitch, format, Hp, Wp, transfer, white);
}

// A separate entry point also lets the scheduler detect old packs before replacing a game texture.
extern "C" __global__ void shared_down_r11_v1(const unsigned* source, unsigned* color, int W, int H, int pitch,
                                             int format, int Hp, int Wp, int transfer, float white)
{
    downsample<true>(source, color, W, H, pitch, 4, Hp, Wp, 3, white);
}

// ---- motion ----------------------------------------------------------------------------------------------

// A valid offset between two points in the image is always within [-1,1]. Use a finite marker since
// frame.cu's prep2 runs before shared_history_fix and clamps its sample coordinates at the edges.
__device__ __forceinline__ float2 invalid_motion() { return make_float2(2.0f, 2.0f); }

__device__ __forceinline__ bool inside(float x, float y, int width, int height)
{
    // Pixel indices have their centres on integers. This also rejects NaN and infinities before indexing.
    return x >= -0.5f && x < (float)width - 0.5f && y >= -0.5f && y < (float)height - 0.5f;
}

// A footprint that includes a missing vector cannot be traced to the last network pass. A neighbour
// with zero weight does not contribute, notably for exact integer translations.
__device__ __forceinline__ float2 sample_motion(const float2* field, int width, int height, float x, float y)
{
    x = fminf(fmaxf(x, 0.0f), (float)(width - 1));
    y = fminf(fmaxf(y, 0.0f), (float)(height - 1));
    const int x0 = (int)x, y0 = (int)y, x1 = min(x0 + 1, width - 1), y1 = min(y0 + 1, height - 1);
    const float tx = x - (float)x0, ty = y - (float)y0;
    const float2 a = field[(size_t)y0 * width + x0], b = field[(size_t)y0 * width + x1];
    const float2 c = field[(size_t)y1 * width + x0], d = field[(size_t)y1 * width + x1];
    if (a.x > 1.0f || (tx > 0 && b.x > 1.0f) || (ty > 0 && c.x > 1.0f) || (tx > 0 && ty > 0 && d.x > 1.0f))
        return invalid_motion();
    const float ax = a.x + tx * (b.x - a.x), ay = a.y + tx * (b.y - a.y);
    const float cx = c.x + tx * (d.x - c.x), cy = c.y + tx * (d.y - c.y);
    return make_float2(ax + ty * (cx - ax), ay + ty * (cy - ay));
}

// A depth sample is stored at processing resolution on every frame, including reuse frames.
// Compare adjacent frames before chaining their motion: a surface hidden in any intermediate
// frame has no continuous path back to the last full network pass.
__device__ __forceinline__ void trace_motion(
    const unsigned* __restrict__ raw, int width, int height, int pitch, int format,
    float scale_x, float scale_y, float bias_x, float bias_y,
    const float2* __restrict__ previous, float2* __restrict__ offsets, int Hp, int Wp,
    const unsigned* __restrict__ depth, int dw, int dh, int depth_pitch, int inverted, float depth_bias,
    const float* __restrict__ old_z, float* __restrict__ new_z)
{
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)Hp * Wp) return;
    const int x = (int)(id % Wp), y = (int)(id / Wp);
    float z = 0.0f;
    if (depth) {
        const int dx = min((int)(((float)x + 0.5f) * (float)dw / (float)Wp), dw - 1);
        const int dy = min((int)(((float)y + 0.5f) * (float)dh / (float)Hp), dh - 1);
        const float d = __uint_as_float(row(depth, dy, depth_pitch)[dx]);
        // Perspective depth is affine in 1/Z. Remove its offset, retaining zero at infinity.
        z = d >= 0.0f && d <= 1.0f ? (inverted ? d : 1.0f - d) + depth_bias : -1.0f;
        new_z[id] = z;
        if (!offsets) return;   // seed depth on the first frame and camera cuts
    }
    // Point-sample the game's field at each processing pixel centre without mixing surface velocities.
    const int mx = min((int)(((float)x + 0.5f) * (float)width / (float)Wp), width - 1);
    const int my = min((int)(((float)y + 0.5f) * (float)height / (float)Hp), height - 1);
    const unsigned* line = row(raw, my, pitch);
    float2 m;
    if (format == 1) {
        const unsigned p = line[mx];
        m = make_float2(h2f(__ushort_as_half((unsigned short)p)), h2f(__ushort_as_half((unsigned short)(p >> 16))));
    } else {
        m = make_float2(__uint_as_float(line[2 * mx]), __uint_as_float(line[2 * mx + 1]));
    }
    m.x = m.x * scale_x + bias_x;
    m.y = m.y * scale_y + bias_y;
    const float px = (float)x + m.x * (float)Wp, py = (float)y + m.y * (float)Hp;
    if (!inside(px, py, Wp, Hp)) {
        offsets[id] = invalid_motion();
        return;
    }
    if (depth) {
        // Do not blend depths across silhouettes. A 10% relative discontinuity is a
        // conservative heuristic: FFX motion has no component along the viewing axis.
        const int ox = min((int)(px + 0.5f), Wp - 1), oy = min((int)(py + 0.5f), Hp - 1);
        const float old = old_z[(size_t)oy * Wp + ox];
        if (z < 0.0f || old < 0.0f || fabsf(z - old) > fmaxf(1.0e-6f, 0.1f * fmaxf(z, old))) {
            offsets[id] = invalid_motion();
            return;
        }
    }
    if (previous) {
        // The preceding frame reused a delta. Follow its field at the *warped* position, so both
        // reuse and the next full inference read the frame that actually produced delta and history.
        const float2 p = sample_motion(previous, Wp, Hp, px, py);
        m.x += p.x;
        m.y += p.y;
        if (p.x > 1.0f || !inside((float)x + m.x * (float)Wp, (float)y + m.y * (float)Hp, Wp, Hp))
            m = invalid_motion();
    }
    offsets[id] = m;
}

extern "C" __global__ void shared_motion_v2(
    const unsigned* raw, int width, int height, int pitch, int format, float sx, float sy, float bx, float by,
    const float2* previous, float2* offsets, int Hp, int Wp)
{
    trace_motion(raw, width, height, pitch, format, sx, sy, bx, by, previous, offsets, Hp, Wp,
                 nullptr, 0, 0, 0, 0, 0.0f, nullptr, nullptr);
}

extern "C" __global__ void shared_motion_depth_v1(
    const unsigned* raw, int width, int height, int pitch, int format, float sx, float sy, float bx, float by,
    const float2* previous, float2* offsets, int Hp, int Wp,
    const unsigned* depth, int dw, int dh, int depth_pitch, int inverted, float depth_bias,
    const float* old_z, float* new_z)
{
    trace_motion(raw, width, height, pitch, format, sx, sy, bx, by, previous, offsets, Hp, Wp,
                 depth, dw, dh, depth_pitch, inverted, depth_bias, old_z, new_z);
}

extern "C" __global__ void shared_history_fix_v1(
    const float2* __restrict__ offsets, half* __restrict__ features, int Hp, int Wp, int Hn, int Wn)
{
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)Hn * Wn) return;
    // Match frame.cu's mirror padding. The feature map can extend beyond both sides of the motion field.
    const int x = (int)(id % Wn), y = (int)(id / Wn);
    const int sx = x < Wp ? x : max(0, 2 * Wp - 2 - x), sy = y < Hp ? y : max(0, 2 * Hp - 2 - y);
    if (offsets[(size_t)sy * Wp + sx].x > 1.0f) {
        half* f = features + id * 16;
        f[7] = f[4]; f[8] = f[5]; f[9] = f[6];
    }
}

__device__ __forceinline__ float3 delta_at(const unsigned* delta, int Wp, int y, int x)
{
    const unsigned p = delta[(size_t)y * Wp + x];
    const float k = 1.0f / 511.0f;
    return make_float3(((float)(p & 1023u) - 512.0f) * k, ((float)((p >> 10) & 1023u) - 512.0f) * k, ((float)((p >> 20) & 1023u) - 512.0f) * k);
}

__device__ __forceinline__ void apply_delta(
    const float2* __restrict__ offsets,     // optional [Hp][Wp], only for reuse frames with motion
    const unsigned* __restrict__ source,    // [H] rows of W pixels
    const unsigned* __restrict__ delta,     // [Hp][Wp] R10G10B10A2 delta
    unsigned* __restrict__ result,          // [H] rows of W pixels
    int W, int H, int pitch, int format, int Hp, int Wp,
    int split_x,                            // > 0: columns left of it stay unprocessed (compare), with a marker line
    const unsigned* __restrict__ osd,       // [osd_h][osd_w] premultiplied BGRA8, drawn 1:1 at (osd_x, osd_y); osd_w = 0: none
    int osd_w, int osd_h, int osd_x, int osd_y,
    int flags,                              // 1: the delta is not applied (the frame passes through)
    int transfer, float white)
{
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)H * W) return;
    const int y = (int)(id / W), x = (int)(id % W);
    const bool hdr = transfer != 0;
    const Pixel p = load(row(source, y, pitch), x, format);
    unsigned* out = const_cast<unsigned*>(row(result, y, pitch));
    const Pixel linear = format == 4 ? expand_r11(p.lo) : p;
    if (format == 4 && ((linear.lo & 0x7c00u) == 0x7c00u || (linear.lo & 0x7c000000u) == 0x7c000000u ||
                        linear.hi >= 0x7c00u)) {
        out[x] = p.lo;
        return;
    }
    const float3 light = hdr ? hdr_light(linear, transfer, white) : make_float3(0.0f, 0.0f, 0.0f);
    float3 color = hdr ? light : decode(p.lo, format);     // SDR: the encoded colour; HDR: light, `white` nits at 1.0
    bool changed = false;
    float u = ((float)x + 0.5f) * (float)Wp / (float)W - 0.5f, v = ((float)y + 0.5f) * (float)Hp / (float)H - 0.5f;
    if (offsets) {
        const float2 m = sample_motion(offsets, Wp, Hp, u, v);
        u += m.x * (float)Wp;
        v += m.y * (float)Hp;
        if (m.x > 1.0f || !inside(u, v, Wp, Hp)) flags |= 1;
    }
    if (split_x > 0 && x < split_x) {
        if (split_x - x <= 2) {
            color = make_float3(1.0f, 1.0f, 1.0f);
            changed = true;
        }
    } else if (!(flags & 1)) {
        const float fu = floorf(u), fv = floorf(v);
        const float tx = u - fu, ty = v - fv;
        const int x0 = min(max((int)fu, 0), Wp - 1), x1 = min(max((int)fu + 1, 0), Wp - 1);
        const int y0 = min(max((int)fv, 0), Hp - 1), y1 = min(max((int)fv + 1, 0), Hp - 1);
        const float3 a = delta_at(delta, Wp, y0, x0), b = delta_at(delta, Wp, y0, x1);
        const float3 c = delta_at(delta, Wp, y1, x0), d = delta_at(delta, Wp, y1, x1);
        const float w00 = (1.0f - tx) * (1.0f - ty), w01 = tx * (1.0f - ty), w10 = (1.0f - tx) * ty, w11 = tx * ty;
        const float dx = w00 * a.x + w01 * b.x + w10 * c.x + w11 * d.x;
        const float dy = w00 * a.y + w01 * b.y + w10 * c.y + w11 * d.y;
        const float dz = w00 * a.z + w01 * b.z + w10 * c.z + w11 * d.z;
        if (!hdr) {
            color.x += dx;
            color.y += dy;
            color.z += dz;
            changed = true;
        } else if (dx != 0.0f || dy != 0.0f || dz != 0.0f) {
            float expand;
            const float3 proxy = hdr_proxy(light, &expand);
            color.x = expand * srgb_decode(clamp01(proxy.x + dx)) + fminf(light.x, 0.0f);
            color.y = expand * srgb_decode(clamp01(proxy.y + dy)) + fminf(light.y, 0.0f);
            color.z = expand * srgb_decode(clamp01(proxy.z + dz)) + fminf(light.z, 0.0f);
            changed = true;
        }
    }
    const int ox = x - osd_x, oy = y - osd_y;
    if (osd_w > 0 && ox >= 0 && ox < osd_w && oy >= 0 && oy < osd_h) {
        const unsigned o = osd[(size_t)oy * osd_w + ox];
        if (o >> 24) {
            const float k = 1.0f / 255.0f, alpha = (float)(o >> 24) * k, keep = 1.0f - alpha;
            if (!hdr) {
                color.x = clamp01(color.x) * keep + (float)((o >> 16) & 255u) * k;
                color.y = clamp01(color.y) * keep + (float)((o >> 8) & 255u) * k;
                color.z = clamp01(color.z) * keep + (float)(o & 255u) * k;
            } else {
                // The bitmap's own colour as light: its white is `white` nits. A highlight behind it would outshine
                // the text, so what is brighter than white fades out under the bitmap (gone at a quarter opacity).
                const float straight = k / alpha, fade = fmaxf(1.0f - 4.0f * alpha, 0.0f);
                const float bx = fmaxf(color.x, 0.0f), by = fmaxf(color.y, 0.0f), bz = fmaxf(color.z, 0.0f);
                const float lx = fminf(bx, 1.0f), ly = fminf(by, 1.0f), lz = fminf(bz, 1.0f);
                color.x = (lx + (bx - lx) * fade) * keep + alpha * srgb_decode(fminf((float)((o >> 16) & 255u) * straight, 1.0f));
                color.y = (ly + (by - ly) * fade) * keep + alpha * srgb_decode(fminf((float)((o >> 8) & 255u) * straight, 1.0f));
                color.z = (lz + (bz - lz) * fade) * keep + alpha * srgb_decode(fminf((float)(o & 255u) * straight, 1.0f));
            }
            changed = true;
        }
    }
    Pixel written = p;
    if (changed) {
        if (format == 4) {
            const float scale = white / 80.0f;
            written.lo = pack_ufloat(color.x * scale, 6) | (pack_ufloat(color.y * scale, 6) << 11)
                       | (pack_ufloat(color.z * scale, 5) << 22);
        } else if (hdr) written = hdr_encode(color, p, transfer, white);
        else written.lo = encode(color, p.lo, format);
    }
    store(out, x, format, written);
}

// Keep the v2 ABI for the ordinary path. Reuse with motion samples the original delta exactly once,
// avoiding a second interpolation and another 10-bit quantisation at each intermediate frame.
extern "C" __global__ void shared_apply_v2(
    const unsigned* source, const unsigned* delta, unsigned* result, int W, int H, int pitch, int format,
    int Hp, int Wp, int split_x, const unsigned* osd, int osd_w, int osd_h, int osd_x, int osd_y,
    int flags, int transfer, float white)
{
    apply_delta(nullptr, source, delta, result, W, H, pitch, format, Hp, Wp, split_x, osd,
                osd_w, osd_h, osd_x, osd_y, flags, transfer, white);
}

extern "C" __global__ void shared_reproject_v1(
    const float2* offsets, const unsigned* source, const unsigned* delta, unsigned* result,
    int W, int H, int pitch, int format, int Hp, int Wp, int split_x, const unsigned* osd,
    int osd_w, int osd_h, int osd_x, int osd_y, int flags, int transfer, float white)
{
    apply_delta(offsets, source, delta, result, W, H, pitch, format, Hp, Wp, split_x, osd,
                osd_w, osd_h, osd_x, osd_y, flags, transfer, white);
}
