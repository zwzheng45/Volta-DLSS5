// Byte copies preserve bit patterns on rejected pixels, including half-float colour and alpha.
// The image UAV is private and read/written only by the thread owning the pixel.
#pragma once

static constexpr char kSceneApplyShader[] = R"hlsl(
ByteAddressBuffer inputs : register(t0);
RWByteAddressBuffer image : register(u0);
cbuffer Params : register(b0)
{
    uint2 sceneSize; uint scenePitch; uint sceneFormat;
    uint2 deltaSize; uint deltaPitch; uint splitX;
    uint2 mvSize; uint mvPitch; uint mvOffset;
    uint2 depthSize; uint depthPitch; uint depthOffset;
    uint previousDepthOffset; uint mvBytes; uint inverted; float depthBias;
    float2 mvScale; float2 mvBias;
    float preExposure; float previousExposure; uint previousColorOffset; uint previousColorPitch;
};

float2 loadMotion(uint2 pixel)
{
    uint offset = mvOffset + pixel.y * mvPitch + pixel.x * mvBytes;
    float2 v;
    [branch] if (mvBytes == 4) {
        uint packed = inputs.Load(offset);
        v = f16tof32(uint2(packed & 65535, packed >> 16));
    } else {
        v = asfloat(inputs.Load2(offset));
    }
    return v;
}

float inverseDepth(uint base, uint2 pixel)
{
    float d = asfloat(inputs.Load(base + pixel.y * depthPitch + pixel.x * 4));
    if (!(d >= 0 && d <= 1)) return -1;
    return (inverted ? d : (1 - d)) + depthBias;
}

float sameSurface(float z, uint2 oldPixel)
{
    float oldZ = inverseDepth(previousDepthOffset, oldPixel);
    return oldZ >= 0 && abs(z - oldZ) <= max(1e-6, 0.1 * max(z, oldZ)) ? 1 : 0;
}

uint3 rgb10(uint word)
{
    return uint3(word, word >> 10, word >> 20) & 1023;
}

float3 deltaAt(uint2 pixel)
{
    // delta is the first footprint in inputs, always at offset zero.
    return float3(rgb10(inputs.Load(pixel.y * deltaPitch + pixel.x * 4))) - 512;
}

uint3 unpack11(uint word)
{
    return uint3(word, word >> 11, word >> 22) & uint3(2047, 2047, 1023);
}

// Keep 8-bit colours in storage order until the final RGB delta is added.
float3 unpackColor(uint2 bits)
{
    if (sceneFormat == 3) return f16tof32(uint3(bits.x & 65535, bits.x >> 16, bits.y & 65535));
    if (sceneFormat == 4) return f16tof32(unpack11(bits.x) << uint3(4, 4, 5));
    if (sceneFormat == 2) return float3(rgb10(bits.x)) / 1023.0;
    return float3(uint3(bits.x, bits.x >> 8, bits.x >> 16) & 255) / 255.0;
}

float largest(float3 v) { return max(v.x, max(v.y, v.z)); }

float colorConfidence(float3 raw, uint2 p, bool centre)
{
    uint addr = previousColorOffset + p.y * previousColorPitch + p.x * (sceneFormat == 3 ? 8 : 4);
    uint2 bits;
    [branch] if (sceneFormat == 3) bits = inputs.Load2(addr);
    else bits = uint2(inputs.Load(addr), 0);
    float3 old = unpackColor(bits);
    if (!all(isfinite(old))) return 0;
    // Compare scene light directly, without a second tone map or transfer curve.
    float2 limits = float2(0.065, 0.25);
    if (sceneFormat >= 3) {
        old *= preExposure / previousExposure;
        limits = float2(0.16, 0.42) * (0.03 * preExposure + largest(max(abs(raw), abs(old))));
    }
    float error = largest(abs(raw - old));
    return centre ? 1 - smoothstep(limits.x, limits.y, error) : (error < limits.y ? 1 : 0);
}

// Do not amplify a negligible surviving corner into the entire enhancement.
static const float minSupport = 1.0 / 64.0;

// The fourth component distinguishes a rejected footprint from a valid zero delta.
float4 sampleDelta(float2 uv, float z, float3 raw)
{
    float2 pos = clamp(uv * deltaSize - 0.5, 0, float2(deltaSize - 1));
    uint2 a = uint2(pos), b = min(a + 1, deltaSize - 1);
    float2 t = pos - a;
    float4 weights = float4(1 - t.x, t.x, 1 - t.x, t.x) * float4(1 - t.y, 1 - t.y, t.y, t.y);
    float total = 1;
    [branch] if (depthOffset != 0 || previousColorOffset != 0) {
        // The projected centre may be valid while one or more delta texels
        // belong to the other side of a silhouette. Test their own centres.
        uint2 size = depthOffset != 0 ? depthSize : sceneSize;
        uint2 lo = ((2 * a + 1) * size) / (2 * deltaSize);
        uint2 hi = ((2 * b + 1) * size) / (2 * deltaSize);
        uint2 tr = uint2(hi.x, lo.y), bl = uint2(lo.x, hi.y);
        [branch] if (depthOffset != 0)
            weights *= float4(sameSurface(z, lo), sameSurface(z, tr), sameSurface(z, bl), sameSurface(z, hi));
        else
            weights *= float4(colorConfidence(raw, lo, false), colorConfidence(raw, tr, false),
                              colorConfidence(raw, bl, false), colorConfidence(raw, hi, false));
        total = dot(weights, 1.0);
        weights /= max(total, minSupport);
    }
    float3 delta = weights.x * deltaAt(a) + weights.y * deltaAt(uint2(b.x, a.y)) +
                   weights.z * deltaAt(uint2(a.x, b.y)) + weights.w * deltaAt(b);
    return float4(delta / 511.0, total);
}

float motionConfidence(uint2 p, float2 motion)
{
    // Inspect roughly half a delta texel on either side. Compare velocities,
    // not speed, so even a fast coherent camera pan retains full strength.
    uint2 radius = max(uint2(0.5 * mvSize / deltaSize + 0.5), 1);
    uint2 a = max(p, radius) - radius, b = min(p + radius, mvSize - 1);
    float2 l = loadMotion(uint2(a.x, p.y)), r = loadMotion(uint2(b.x, p.y));
    float2 u = loadMotion(uint2(p.x, a.y)), d = loadMotion(uint2(p.x, b.y));
    if (!all(isfinite(float4(l, r))) || !all(isfinite(float4(u, d)))) return 0.25;
    float2 span = max(max(abs(l - motion), abs(r - motion)), max(abs(u - motion), abs(d - motion)));
    span *= abs(mvScale) * deltaSize;
    return 1 - 0.75 * smoothstep(0.5, 2.0, max(span.x, span.y));
}

// Match kernels/shared.cu's sRGB proxy and hue-preserving roll-off. Scene values are
// pre-exposed linear light, unlike the scRGB swap chain whose white is specified in nits.
float3 enhanceLinear(float3 raw, float3 delta)
{
    float3 light = clamp(raw / preExposure, -65504, 65504);
    float3 positive = max(light, 0);
    float peak = max(max(positive.r, positive.g), positive.b);
    float expand = 1;
    if (peak > 0.75) {
        float rolled = 0.75 + 0.25 * (1 - exp(-4 * (peak - 0.75)));
        positive *= rolled / peak;
        expand = peak / rolled;
    }
    positive = saturate(positive);
    float3 proxy = positive <= 0.0031308 ? 12.92 * positive : 1.055 * pow(positive, 1.0 / 2.4) - 0.055;
    float3 c = saturate(proxy + delta);
    float3 decoded = c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
    return clamp((expand * decoded + min(light, 0)) * preExposure, -65504, 65504);
}

// R11G11B10_FLOAT has the binary16 exponent and 6, 6, 5 fraction bits. Round
// once from float32 to nearest-even. Going through f32tof16 would round twice.
uint packUnsignedFloat(float value, uint fractionBits)
{
    if (value <= 0) return 0;
    uint bits = asuint(value);
    if (bits < 0x38800000u) // below 2^-14, round in units of the subnormal step
        return (uint)round(value * float(1u << (14u + fractionBits)));
    bits -= 0x38000000u; // exponent bias 127 -> 15
    uint shift = 23u - fractionBits;
    uint increment = (1u << (shift - 1u)) - 1u + ((bits >> shift) & 1u);
    return min((bits + increment) >> shift, (31u << fractionBits) - 1u);
}

bool composite(uint2 p)
{
    // Integer point sampling at scene pixel centres avoids mixing velocities across silhouettes.
    uint2 centre = p * 2 + 1, extent = sceneSize * 2;
    uint2 mvPixel = (centre * mvSize) / extent;
    float2 motion = loadMotion(mvPixel);
    float2 prev = (float2(p) + 0.5) / sceneSize + (motion * mvScale + mvBias);
    if (!all(isfinite(prev)) || any(prev < 0) || any(prev >= 1)) return false;
    float z = 0;
    [branch] if (depthOffset != 0) {
        z = inverseDepth(depthOffset, (centre * depthSize) / extent);
        if (z < 0 || sameSurface(z, min(uint2(prev * depthSize), depthSize - 1)) == 0) return false;
    }
    uint addr = p.y * scenePitch + p.x * (sceneFormat == 3 ? 8 : 4);
    uint2 pixel;
    [branch] if (sceneFormat == 3) pixel = image.Load2(addr);
    else pixel = uint2(image.Load(addr), 0);
    float3 raw = unpackColor(pixel);
    if (!all(isfinite(raw))) return false;
    float confidence = 1;
    [branch] if (previousColorOffset != 0) {
        if (sceneFormat >= 3 && !(previousExposure > 0)) return false;
        confidence = colorConfidence(raw, min(uint2(prev * sceneSize), sceneSize - 1), true);
        if (!(confidence > 0)) return false;
    }
    float4 result = sampleDelta(prev, z, raw);
    if (result.w < minSupport) return false;
    float3 delta = result.xyz;
    if (all(delta == 0)) return true;
    [branch] if (previousColorOffset != 0) delta *= confidence * motionConfidence(mvPixel, motion);
    uint word = pixel.x;
    [branch] if (sceneFormat == 3) {
        uint3 halfBits = f32tof16(enhanceLinear(raw, delta));
        image.Store2(addr, uint2(halfBits.r | (halfBits.g << 16), halfBits.b | (pixel.y & 0xffff0000u)));
    } else if (sceneFormat == 4) {
        float3 enhanced = enhanceLinear(raw, delta);
        if (any((asuint(enhanced) & 0x7f800000u) == 0x7f800000u)) return false;
        uint3 c = uint3(packUnsignedFloat(enhanced.r, 6), packUnsignedFloat(enhanced.g, 6),
                        packUnsignedFloat(enhanced.b, 5));
        c = delta == 0 ? unpack11(word) : c;
        image.Store(addr, c.r | (c.g << 11) | (c.b << 22));
    } else if (sceneFormat == 2) {
        uint3 c = uint3(saturate(raw + delta) * 1023.0 + 0.5);
        image.Store(addr, c.x | (c.y << 10) | (c.z << 20) | (word & 0xc0000000u));
    } else {
        if (sceneFormat == 0) delta = delta.bgr;
        uint3 c = uint3(saturate(raw + delta) * 255.0 + 0.5);
        image.Store(addr, c.x | (c.y << 8) | (c.z << 16) | (word & 0xff000000u));
    }
    return true;
}

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 p = id.xy;
    if (any(p >= sceneSize) || p.x < splitX) return;
    bool accepted = composite(p);
#ifdef VOLTA_SCENE_METRICS
    [branch] if (all((p & 15u) == 8u)) {
        uint counters = scenePitch * sceneSize.y, unused;
        image.InterlockedAdd(counters, 1u, unused);
        if (!accepted) image.InterlockedAdd(counters + 4, 1u, unused);
    }
#endif
}
)hlsl";
