// Frame-level stages around the network (one thread per pixel):
//   prep     colour (+ history, motion) -> the 16-channel network input on the network extent
//   compose  network head + colour (+ history) -> new history and the packed result
//
// Recovered contract (features: noise 0-2, one 3, scaled colour 4-6, scaled history 7-9, style 10,
// tone 11, structure 12, skin 13, auto mask 14, zero 15).  The image sits at the origin of the
// network extent; the extension mirrors it without repeating the edge and gets fresh noise.
#include "common.cuh"

#ifndef PREP_MODE
#define PREP_MODE 0     // 0: first frame (history = colour), 1: history at the same pixel, 2: history through motion
#endif
#ifndef COMPOSE_TEMPORAL
#define COMPOSE_TEMPORAL 0
#endif
#ifndef COMPOSE_OUT
#define COMPOSE_OUT 0   // 0: R10G10B10A2 delta (result - colour, 512 = 0, 511 per unit), 1: BGRA8 result
#endif

__device__ __forceinline__ unsigned shift_mix(unsigned v)
{
    const unsigned shift = (v >> 28) + 4u;
    return (v ^ (v >> shift)) * 0x108EF2D9u;
}

__device__ __forceinline__ float uniform24(unsigned v)
{
    const unsigned mixed = shift_mix(v);
    const unsigned bits = (mixed >> 30) ^ (mixed >> 8);
    return (float)(bits + 1u) * 5.960464477539063e-8f;
}

// Deterministic Gaussian noise of a network pixel (three half-rounded channels).
__device__ __forceinline__ void noise3(int y, int x, int frame_index, half* out)
{
    unsigned seed = (unsigned)y * 0xD8163841u;
    seed ^= (unsigned)x * 0x8DA6B343u;
    seed ^= (unsigned)frame_index * 0x9E3779B9u;
    seed ^= 0x243F6A88u;
    const unsigned multiplied = shift_mix(seed);
    const unsigned mixed = multiplied ^ (multiplied >> 22);
    const float radius_a_u = uniform24(mixed * 0xCAA5B80Du + 0x21DD796Bu);
    const float angle_b_u = uniform24(mixed * 0x83232C31u + 0x3463E0ACu);
    const float radius_b_u = uniform24(mixed * 0x2C9277B5u + 0xAC564B05u);
    const float angle_a_u = uniform24(mixed * 0xFA6DC5F9u + 0x4712A88Eu);
    const float radius_a = sqrtf(-2.0f * logf(radius_a_u));
    const float radius_b = sqrtf(-2.0f * logf(radius_b_u));
    const float tau = 6.2831854820251465f;
    const float angle_a = tau * angle_a_u, angle_b = tau * angle_b_u;
    float sa, ca;
    sincosf(angle_a, &sa, &ca);
    out[0] = f2h(radius_b * ca);
    out[1] = f2h(radius_b * sa);
    out[2] = f2h(radius_a * cosf(angle_b));
}

// (half(c) - 0.5) * 0.125 with the reference's half rounding after every step
__device__ __forceinline__ half scaled(float c)
{
    const float centred = h2f(f2h(h2f(f2h(c)) - 0.5f));
    return f2h(centred * 0.125f);
}

__device__ __forceinline__ float3 unpack_bgra(unsigned p)
{
    const float k = 1.0f / 255.0f;
    return make_float3((float)((p >> 16) & 255u) / 255.0f, (float)((p >> 8) & 255u) / 255.0f, (float)(p & 255u) / 255.0f);
}

__device__ __forceinline__ int mirror(int index, int extent)
{
    return index < extent ? index : max(0, 2 * extent - 2 - index);
}

#if PREP_MODE == 2 || defined(NR_LOOK)
struct Catmull { float outer0, middle, outer3, w0, w3, g; };

__device__ __forceinline__ Catmull catmull(float normalized, int dimension)
{
    const float pixel = normalized * (float)dimension - 0.5f;
    const float base_index = floorf(pixel);
    const float t = fminf(fmaxf(pixel - base_index, 0.0f), 1.0f);
    const float square = t * t, cube = square * t;
    const float w0 = -0.5f * t + square - 0.5f * cube;
    const float w1 = 1.0f - 2.5f * square + 1.5f * cube;
    const float w2 = 0.5f * t + 2.0f * square - 1.5f * cube;
    const float w3 = -0.5f * square + 0.5f * cube;
    const float g = w1 + w2;
    const float base = base_index + 0.5f;
    const float lower = 0.5f, upper = (float)dimension - 0.5f;
    Catmull c;
    c.outer0 = fminf(fmaxf(base - 1.0f, lower), upper);
    c.middle = fminf(fmaxf(base + w2 / g, lower), upper);
    c.outer3 = fminf(fmaxf(base + 2.0f, lower), upper);
    c.w0 = w0; c.w3 = w3; c.g = g;
    return c;
}

__device__ __forceinline__ float3 fetch_history(const half* history, int W, int y, int x)
{
    const half* p = history + ((size_t)y * W + x) * 4;
    return make_float3(h2f(p[0]), h2f(p[1]), h2f(p[2]));
}

// bilinear sample at pixel-centre coordinates, clamped to the edge
__device__ __forceinline__ float3 sample_linear(const half* history, int H, int W, float x, float y)
{
    const float px = x - 0.5f, py = y - 0.5f;
    const int x0 = (int)fminf(fmaxf(floorf(px), 0.0f), (float)(W - 1));
    const int y0 = (int)fminf(fmaxf(floorf(py), 0.0f), (float)(H - 1));
    const int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
    const float tx = fminf(fmaxf(px - (float)x0, 0.0f), 1.0f), ty = fminf(fmaxf(py - (float)y0, 0.0f), 1.0f);
    const float3 a = fetch_history(history, W, y0, x0), b = fetch_history(history, W, y0, x1);
    const float3 c = fetch_history(history, W, y1, x0), d = fetch_history(history, W, y1, x1);
    float3 r;
    r.x = (a.x * (1.0f - tx) + b.x * tx) * (1.0f - ty) + (c.x * (1.0f - tx) + d.x * tx) * ty;
    r.y = (a.y * (1.0f - tx) + b.y * tx) * (1.0f - ty) + (c.y * (1.0f - tx) + d.y * tx) * ty;
    r.z = (a.z * (1.0f - tx) + b.z * tx) * (1.0f - ty) + (c.z * (1.0f - tx) + d.z * tx) * ty;
    return r;
}

// five-tap Catmull-Rom (cross of bilinear taps) at normalised coordinates
__device__ __forceinline__ float3 sample_history(const half* history, int H, int W, float u, float v)
{
    const Catmull cx = catmull(u, W), cy = catmull(v, H);
    const float w[5] = {cx.w0 * cy.g, cx.g * cy.w0, cx.g * cy.g, cx.g * cy.w3, cx.w3 * cy.g};
    const float3 t0 = sample_linear(history, H, W, cx.outer0, cy.middle);
    const float3 t1 = sample_linear(history, H, W, cx.middle, cy.outer0);
    const float3 t2 = sample_linear(history, H, W, cx.middle, cy.middle);
    const float3 t3 = sample_linear(history, H, W, cx.middle, cy.outer3);
    const float3 t4 = sample_linear(history, H, W, cx.outer3, cy.middle);
    const float total = w[0] + w[1] + w[2] + w[3] + w[4];
    float3 r;
    r.x = (w[0] * t0.x + w[1] * t1.x + w[2] * t2.x + w[3] * t3.x + w[4] * t4.x) / total;
    r.y = (w[0] * t0.y + w[1] * t1.y + w[2] * t2.y + w[3] * t3.y + w[4] * t4.y) / total;
    r.z = (w[0] * t0.z + w[1] * t1.z + w[2] * t2.z + w[3] * t3.z + w[4] * t4.z) / total;
    return r;
}
#endif

// The optional add-on module uses the same feature encoding as the pack.
// Keep the exported pack's prep/compose signatures unchanged.
extern "C" __global__ void prep(
    const unsigned* __restrict__ color,     // [Hp][Wp] BGRA8
    const half* __restrict__ history,       // [Hp][Wp][4] previous result (PREP_MODE >= 1)
    const float* __restrict__ motion,       // [Hp][Wp][2] normalised history-UV offsets (PREP_MODE == 2)
    half* __restrict__ features,            // [Hn][Wn][16]
    int Hp, int Wp, int Hn, int Wn, int frame_index, float style, float tone, float structure
#ifdef NR_LOOK
    , int mode, float skin
#endif
    )
{
#ifndef NR_LOOK
    constexpr int mode = PREP_MODE;
#endif
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)Hn * Wn) return;
    const int y = (int)(id / Wn), x = (int)(id % Wn);
    const int sy = mirror(y, Hp), sx = mirror(x, Wp);
    const size_t source = (size_t)sy * Wp + sx;

    half f[16];
    noise3(y, x, frame_index, f);
    f[3] = f2h(1.0f);
    const float3 c = unpack_bgra(color[source]);
    f[4] = scaled(c.x); f[5] = scaled(c.y); f[6] = scaled(c.z);
    if (mode == 0) {
        f[7] = f[4]; f[8] = f[5]; f[9] = f[6];
    } else if (mode == 1) {
        const half* hp = history + source * 4;
        f[7] = scaled(h2f(hp[0])); f[8] = scaled(h2f(hp[1])); f[9] = scaled(h2f(hp[2]));
    }
#if PREP_MODE == 2 || defined(NR_LOOK)
    else {
        const float u = ((float)sx + 0.5f) / (float)Wp + motion[source * 2];
        const float v = ((float)sy + 0.5f) / (float)Hp + motion[source * 2 + 1];
        const float3 hs = sample_history(history, Hp, Wp, u, v);
        f[7] = scaled(hs.x); f[8] = scaled(hs.y); f[9] = scaled(hs.z);
    }
#endif
    f[10] = f2h(style); f[11] = f2h(tone); f[12] = f2h(structure);
    f[13] = f2h(-1.0f); f[14] = f2h(-1.0f); f[15] = f2h(0.0f);
#ifdef NR_LOOK
    // Independent face steering turns on the model's own automatic mask.
    // At the stock setting, retain the existing pack's unmasked convention.
    if (skin < 1.0f) {
        f[12] = f2h(1.0f);
        f[13] = f2h(skin);
        f[14] = f2h(structure);
    }
#endif
    const uint4* packed = reinterpret_cast<const uint4*>(f);
    uint4* dst = reinterpret_cast<uint4*>(features + (size_t)id * 16);
    dst[0] = packed[0]; dst[1] = packed[1];
}

__device__ __forceinline__ float clamp01(float v) { return fminf(fmaxf(v, 0.0f), 1.0f); }

#ifdef NR_LOOK
// Fine-tune the change in stops, using a finite black floor. Keep exact
// endpoints, including a zero edit on a frame with non-empty history.
__device__ __forceinline__ float look_linear(float x)
{
    return x <= 0.04045f ? x / 12.92f : powf((x + 0.055f) / 1.055f, 2.4f);
}

__device__ __forceinline__ float look_edit(float input, float result, float strength)
{
    if (strength == 1.0f) return result;
    if (strength == 0.0f) return input;
    const float floor = 1.0f / 1024.0f;
    const float a = look_linear(input), b = look_linear(clamp01(result));
    const float low_a = fmaxf(a, floor), low_b = fmaxf(b, floor);
    const float change = log2f(low_b) - log2f(low_a);
    float adjusted = low_b * exp2f((strength - 1.0f) * change);
    // Near black, fade the curvature of the log edit to zero. Subtracting
    // the floored line keeps the true endpoints even if only one is black.
    if (fminf(a, b) < floor) {
        const float curve = adjusted - (low_a + (low_b - low_a) * strength);
        adjusted = a + (b - a) * strength + curve * (fminf(a, b) / floor);
    }
    adjusted = clamp01(adjusted);
    return adjusted <= 0.0031308f ? 12.92f * adjusted : 1.055f * powf(adjusted, 1.0f / 2.4f) - 0.055f;
}
#endif

extern "C" __global__ void compose(
    const half* __restrict__ head,          // [Hn][Wn][4]
    const unsigned* __restrict__ color,     // [Hp][Wp] BGRA8
    const half* __restrict__ features,      // [Hn][Wn][16] (COMPOSE_TEMPORAL: history in 7..9)
    half* __restrict__ history_out,         // [Hp][Wp][4] the result, for the next frame
    unsigned* __restrict__ out,             // [Hp][Wp] packed delta or result
    int Hp, int Wp, int Wn, float intensity, float blend_scale
#ifdef NR_LOOK
    , int temporal, int output_mode, const unsigned* original, float edit, float extra
#endif
    )
{
#ifndef NR_LOOK
    constexpr int temporal = COMPOSE_TEMPORAL, output_mode = COMPOSE_OUT;
#endif
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)Hp * Wp) return;
    const int y = (int)(id / Wp), x = (int)(id % Wp);
    const size_t net = (size_t)y * Wn + x;
    const uint2 hraw = *reinterpret_cast<const uint2*>(head + net * 4);
    const half* h = reinterpret_cast<const half*>(&hraw);
    float3 c = unpack_bgra(color[id]);
    float3 r;
    r.x = clamp01(c.x + h2f(h[0]) * 0.25f);
    r.y = clamp01(c.y + h2f(h[1]) * 0.25f);
    r.z = clamp01(c.z + h2f(h[2]) * 0.25f);
    if (temporal) {
        const float alpha = clamp01(1.0f / (1.0f + expf(-h2f(h[3]))) * blend_scale);
        const half* fp = features + net * 16 + 7;
        r.x += alpha * ((h2f(fp[0]) * 8.0f + 0.5f) - r.x);
        r.y += alpha * ((h2f(fp[1]) * 8.0f + 0.5f) - r.y);
        r.z += alpha * ((h2f(fp[2]) * 8.0f + 0.5f) - r.z);
    }
    half hist[4] = {f2h(r.x), f2h(r.y), f2h(r.z), f2h(1.0f)};
    *reinterpret_cast<uint2*>(history_out + (size_t)id * 4) = *reinterpret_cast<const uint2*>(hist);

#ifdef NR_LOOK
    // The history above is local to this pass and must not accumulate display edits.
    r.x = look_edit(c.x, r.x, edit);
    r.y = look_edit(c.y, r.y, edit);
    r.z = look_edit(c.z, r.z, edit);
    if (original) {
        // Repeat only the last change. Express the finished stack relative
        // to the untouched game image for Present, scene export and reuse.
        if (extra != 0.0f) {
            r.x = clamp01(r.x + extra * (r.x - c.x));
            r.y = clamp01(r.y + extra * (r.y - c.y));
            r.z = clamp01(r.z + extra * (r.z - c.z));
        }
        c = unpack_bgra(original[id]);
    }
#endif
    const float blend = clamp01(intensity);
    float3 d;   // result - colour
    d.x = blend * (r.x - c.x); d.y = blend * (r.y - c.y); d.z = blend * (r.z - c.z);
    if (output_mode == 0) {
        const unsigned dr = (unsigned)fminf(fmaxf(d.x * 511.0f + 512.5f, 0.0f), 1023.0f);
        const unsigned dg = (unsigned)fminf(fmaxf(d.y * 511.0f + 512.5f, 0.0f), 1023.0f);
        const unsigned db = (unsigned)fminf(fmaxf(d.z * 511.0f + 512.5f, 0.0f), 1023.0f);
        out[id] = dr | (dg << 10) | (db << 20) | 0xC0000000u;
    } else {
        const unsigned rr = (unsigned)(clamp01(c.x + d.x) * 255.0f + 0.5f);
        const unsigned gg = (unsigned)(clamp01(c.y + d.y) * 255.0f + 0.5f);
        const unsigned bb = (unsigned)(clamp01(c.z + d.z) * 255.0f + 0.5f);
        out[id] = bb | (gg << 8) | (rr << 16) | 0xFF000000u;
    }
}
