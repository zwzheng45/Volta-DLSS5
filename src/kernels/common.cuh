// Shared device helpers for the Volta (sm_70) DLSS-NR kernels.
//
// Tensor-core shape used everywhere: wmma m32n8k16 with half accumulators.  On Volta that shape
// maps one matrix row to one lane for both the A operand (16 halves, x[i] = column i) and the
// half accumulator (8 halves, x[i] = column i): a lane owns a token and every step between two
// GEMMs is lane-local.  B operands are read pre-swizzled ("packed", see vdlss/pack.py): eight
// lane roles of 16 halves per 16x8 fragment, two 16-byte loads per lane.
#pragma once
#include <mma.h>
#include <cuda_fp16.h>

using namespace nvcuda;

typedef wmma::fragment<wmma::matrix_a, 32, 8, 16, half, wmma::row_major> FragA;
typedef wmma::fragment<wmma::matrix_b, 32, 8, 16, half, wmma::row_major> FragB;
typedef wmma::fragment<wmma::accumulator, 32, 8, 16, half> FragC;

#define U32(frag) (reinterpret_cast<unsigned*>((frag).x))
#define FRAG_HALVES 128

__device__ __forceinline__ float h2f(half v) { return __half2float(v); }
__device__ __forceinline__ half f2h(float v) { return __float2half(v); }

__device__ __forceinline__ void zero(FragC& c) { wmma::fill_fragment(c, __float2half(0.0f)); }
__device__ __forceinline__ void mma(FragC& c, const FragA& a, const FragB& b) { wmma::mma_sync(c, a, b, c); }

// Packed B fragment: 16 halves for this lane's role.
__device__ __forceinline__ void load_b(FragB& b, const half* packed, int frag, int role)
{
    const uint4* q = reinterpret_cast<const uint4*>(packed + (size_t)frag * FRAG_HALVES + role * 16);
    uint4 lo = q[0], hi = q[1];
    uint4* d = reinterpret_cast<uint4*>(b.x);
    d[0] = lo; d[1] = hi;
}

// Round two packed halves to 4 significant bits (round-half-even on the 10-bit mantissa).  This is
// the E4M3 publication of the vendor graph without its sub-normal floor and saturation; measured
// on the reference it is indistinguishable from the exact rounding everywhere except on the
// attention probabilities, which use e4m3_pos below.
__device__ __forceinline__ unsigned round4_pair(unsigned w)
{
    return (w + 0x003F003Fu + ((w >> 7) & 0x00010001u)) & 0xFF80FF80u;
}

// Exact E4M3 rounding (round-half-even, sub-normal step 2^-9) of 0 <= a <= 448.
__device__ __forceinline__ float e4m3_pos(float a)
{
    unsigned e = max(__float_as_uint(a), 0x3C800000u) & 0x7F800000u;   // exponent of max(a, 2^-6)
    float c = __uint_as_float(e + (20u << 23));                        // ulp(a + c) = 2^(e-3)
    return (a + c) - c;
}

// Exact E4M3 rounding of any finite value (saturating at 448).
__device__ __forceinline__ float e4m3_any(float x)
{
    return copysignf(e4m3_pos(fminf(fabsf(x), 448.0f)), x);
}

// quadratic gate activation: v * (c * (0.447 - 0.0559 |c|) + 0.8945), c = clamp(v, -4, 4)
__device__ __forceinline__ float gate_act(float v)
{
    float c = fminf(fmaxf(v, -4.0f), 4.0f);
    float lin = fabsf(c) * -0.055908203125f + 0.447265625f;
    return v * (c * lin + 0.89453125f);
}

#define COSINE_NORM_FLOOR 0.00006198883056640625f
#define SOFTMAX_SCALE 0.044921875f
#define SOFTMAX_LO 0x3C20   // half bits of 1.03125
#define SOFTMAX_HI 0x3E47   // half bits of 1.5693359375

// Vendor bit-affine soft-max weight from the clamped affine (half bits): the half whose bit pattern
// is (affine - 1.0) << 5, i.e. a piecewise-linear 2^x, returned as a float.
__device__ __forceinline__ float softmax_weight(half affine)
{
    int h = (int)__half_as_short(affine);
    h = min(max(h, SOFTMAX_LO), SOFTMAX_HI);
    return __uint_as_float(((unsigned)h << 18) + 0x48000000u);   // == ((h - 0x3C00) << 18) + 0x38000000
}

// ---- Packed FP16x2 helpers (Volta sm_70 native HSET2/HADD2/HFMA2/HMUL2) -------------------------
__device__ __forceinline__ unsigned h2_bits(__half2 h) { return *reinterpret_cast<const unsigned*>(&h); }
__device__ __forceinline__ __half2 u32_h2(unsigned u) { return *reinterpret_cast<const __half2*>(&u); }

// Fast FP16x2 quadratic gate activation: v * (c * (0.447265625 - 0.055908203125 * |c|) + 0.89453125),
// c = clamp(v, -4, 4). Uses native sm_70 half2 pipeline with zero F2F conversions.
__device__ __forceinline__ unsigned gate_act_pair(unsigned u)
{
    const unsigned sign = u & 0x80008000u;
    const __half2 v = u32_h2(u);
    const __half2 av = u32_h2(u & 0x7FFF7FFFu);
    const __half2 four = __float2half2_rn(4.0f);
    const __half2 m = __hgt2(av, four);
    const __half2 ac = __hfma2(__hsub2(four, av), m, av);
    const __half2 c = u32_h2(h2_bits(ac) | sign);
    const __half2 lin = __hfma2(ac, __float2half2_rn(-0.055908203125f), __float2half2_rn(0.447265625f));
    const __half2 g = __hfma2(c, lin, __float2half2_rn(0.89453125f));
    return h2_bits(__hmul2(v, g));
}

// Bit-exact packed FP16x2 vendor bit-affine soft-max weight for two half affine values.
__device__ __forceinline__ unsigned softmax_weight_pair(unsigned u)
{
    __half2 v = u32_h2(u);
    const __half2 lo = u32_h2(0x3C203C20u);  // SOFTMAX_LO
    const __half2 hi = u32_h2(0x3E473E47u);  // SOFTMAX_HI
    v = __hfma2(__hsub2(lo, v), __hlt2(v, lo), v);
    v = __hfma2(__hsub2(hi, v), __hgt2(v, hi), v);
    return (h2_bits(v) - 0x3C003C00u) << 5;
}

// Bit-exact packed FP16x2 E4M3 rounding for two non-negative half probabilities in [0, 1].
// Subnormal (< 2^-6 = 0x2400): (p + 2.0h) - 2.0h rounds to exact 2^-9 grid (ULP(2.0h) == 2^-9).
// Normal (>= 2^-6): round4_pair rounds 10-bit mantissa to 3 bits RNE.
__device__ __forceinline__ unsigned e4m3_pos_pair(unsigned u)
{
    const __half2 v = u32_h2(u);
    const __half2 two = __float2half2_rn(2.0f);
    const __half2 sub = __hsub2(__hadd2(v, two), two);
    const __half2 norm = u32_h2(round4_pair(u));
    const __half2 m = __hlt2(v, u32_h2(0x24002400u));
    return h2_bits(__hfma2(__hsub2(sub, norm), m, norm));
}

// Bit-exact packed FP16x2 global attention weight, clamped to [lo_u, hi_u] and masked by keep_mask.
__device__ __forceinline__ unsigned global_weight_pair(unsigned u, unsigned lo_u, unsigned hi_u, unsigned keep_mask)
{
    __half2 v = u32_h2(u);
    const __half2 lo = u32_h2(lo_u);
    const __half2 hi = u32_h2(hi_u);
    v = __hfma2(__hsub2(lo, v), __hlt2(v, lo), v);
    v = __hfma2(__hsub2(hi, v), __hgt2(v, hi), v);
    return ((h2_bits(v) - 0x3C003C00u) << 5) & keep_mask;
}
